"""Los cuatro motores del pipeline, cada uno con una interfaz minima.

Ninguno de estos requiere PyTorch en tiempo de ejecucion: Silero corre sobre
onnxruntime, Whisper y Opus-MT sobre CTranslate2, y Piper sobre onnxruntime.
Torch solo hace falta una vez, durante setup_models.py, para convertir Opus-MT.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Iterator

import numpy as np

from config import MTConfig, STTConfig, TTSConfig, VADConfig

log = logging.getLogger(__name__)


class SileroVAD:
    """Detector de voz. Devuelve una probabilidad por frame de 512 muestras.

    Mantiene estado recurrente entre frames, asi que las llamadas deben ser
    secuenciales sobre el mismo stream. Llama a reset() al cerrar una frase.

    El modelo Silero v5 ONNX espera una entrada de 576 muestras: 512 del frame
    actual + 64 de contexto (las ultimas 64 muestras del frame anterior).
    """

    def __init__(self, cfg: VADConfig, sample_rate: int = 16_000) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        opts.log_severity_level = 3

        self.session = ort.InferenceSession(
            str(cfg.model_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.sample_rate = sample_rate
        self.threshold = cfg.threshold

        names = {i.name for i in self.session.get_inputs()}
        self._v5 = "state" in names
        log.debug("Silero VAD cargado (%s)", "v5" if self._v5 else "v4")

        self._context_size = 64 if sample_rate == 16_000 else 32
        self.reset()

    def reset(self) -> None:
        if self._v5:
            self._state = np.zeros((2, 1, 128), dtype=np.float32)
            self._context = np.zeros((1, self._context_size), dtype=np.float32)
        else:
            self._h = np.zeros((2, 1, 64), dtype=np.float32)
            self._c = np.zeros((2, 1, 64), dtype=np.float32)
            self._context = np.zeros((1, self._context_size), dtype=np.float32)

    def __call__(self, frame: np.ndarray) -> float:
        x = frame.reshape(1, -1).astype(np.float32)
        sr = np.array(self.sample_rate, dtype=np.int64)
        if self._v5:
            x_full = np.concatenate([self._context, x], axis=1)
            out, self._state = self.session.run(
                None, {"input": x_full, "state": self._state, "sr": sr}
            )
            self._context = x_full[:, -self._context_size:]
        else:
            out, self._h, self._c = self.session.run(
                None, {"input": x, "h": self._h, "c": self._c, "sr": sr}
            )
        return float(np.asarray(out).ravel()[0])


class SpeechToText:
    """STT con backend intercambiable.

    Sigue siendo el unico nombre publico: `pipeline.py` construye
    SpeechToText(cfg) sin saber que motor hay debajo. El backend se elige
    con STTConfig.backend.
    """

    def __init__(self, cfg: STTConfig) -> None:
        if cfg.backend == "faster-whisper":
            self._impl = _FasterWhisperSTT(cfg)
        elif cfg.backend == "whispercpp":
            self._impl = _WhisperCppSTT(cfg)
        else:
            raise ValueError(
                f"backend de STT desconocido: {cfg.backend!r}. "
                "Usa 'faster-whisper' o 'whispercpp'."
            )

    def transcribe(self, audio: np.ndarray) -> str:
        return self._impl.transcribe(audio)

    def warmup(self) -> None:
        """La primera inferencia es 3-5x mas lenta. Sacala del camino."""
        self.transcribe(np.zeros(16_000, dtype=np.float32))


class _WhisperCppSTT:
    """pywhispercpp. Elegido solo por `audio_ctx`.

    A contexto completo es mas lento que faster-whisper; lo que lo hace
    valer la pena es poder recortar la ventana del encoder, que es donde
    se va el coste fijo por turno.
    """

    def __init__(self, cfg: STTConfig) -> None:
        try:
            from pywhispercpp.model import Model
        except ImportError as exc:
            raise SystemExit(
                "El backend 'whispercpp' necesita pywhispercpp.\n"
                "  pip install pywhispercpp\n"
                "O vuelve al backend por defecto con --stt-backend faster-whisper."
            ) from exc

        self.cfg = cfg
        self.model = Model(
            cfg.model_size,
            n_threads=cfg.cpu_threads,
            language=cfg.language,
            audio_ctx=cfg.audio_ctx,
            translate=False,
            # Un turno del endpointer es una sola frase: no hay contexto
            # previo que arrastrar (mismo motivo que
            # condition_on_previous_text=False en faster-whisper).
            no_context=True,
            single_segment=True,
            print_progress=False,
            print_realtime=False,
        )

    def transcribe(self, audio: np.ndarray) -> str:
        segments = self.model.transcribe(audio)
        return " ".join(s.text.strip() for s in segments).strip()


class _FasterWhisperSTT:
    """faster-whisper en int8 sobre CPU."""

    def __init__(self, cfg: STTConfig) -> None:
        from faster_whisper import WhisperModel

        self.cfg = cfg
        kwargs = {}
        if cfg.download_root is not None:
            kwargs["download_root"] = str(cfg.download_root)
        self.model = WhisperModel(
            cfg.model_size,
            device="cpu",
            compute_type=cfg.compute_type,
            cpu_threads=cfg.cpu_threads,
            num_workers=1,
            **kwargs,
        )

    def transcribe(self, audio: np.ndarray) -> str:
        segments, _ = self.model.transcribe(
            audio,
            language=self.cfg.language,
            beam_size=self.cfg.beam_size,
            # LISTA, no escalar: faster-whisper solo activa la deteccion de
            # bucles repetitivos (compression_ratio_threshold) si tiene a que
            # temperatura reintentar. Ver STTConfig.temperatures.
            temperature=list(self.cfg.temperatures),
            no_repeat_ngram_size=self.cfg.no_repeat_ngram_size,
            repetition_penalty=self.cfg.repetition_penalty,
            # Critico con audio segmentado por VAD: si lo dejas activado,
            # Whisper entra en bucles de alucinacion repitiendo la frase previa.
            condition_on_previous_text=False,
            # El VAD ya hizo su trabajo aguas arriba.
            vad_filter=False,
            no_speech_threshold=0.6,
            # Sesga el decoder hacia el vocabulario del dominio. Ver
            # STTConfig.initial_prompt: el glosario solo puede proteger lo
            # que el STT transcribio bien, asi que la correccion tiene que
            # empezar aqui, no despues.
            initial_prompt=self.cfg.initial_prompt,
            # Los tokens de timestamp se decodifican y luego se tiran: aqui
            # solo usamos s.text. Suprimirlos acorta el decode sin cambiar
            # la transcripcion.
            without_timestamps=True,
        )
        return " ".join(s.text.strip() for s in segments).strip()


class Translator:
    """Opus-MT (MarianMT) convertido a CTranslate2 int8. ~20-50 ms por frase."""

    def __init__(self, cfg: MTConfig) -> None:
        import ctranslate2
        from transformers import AutoTokenizer

        self.cfg = cfg
        self.tokenizer = AutoTokenizer.from_pretrained(str(cfg.model_dir))
        self.translator = ctranslate2.Translator(
            str(cfg.model_dir),
            device="cpu",
            compute_type="int8",
            inter_threads=1,
            intra_threads=cfg.intra_threads,
        )

    def translate(self, text: str) -> str:
        if not text.strip():
            return ""
        ids = self.tokenizer.encode(text)[: self.cfg.max_input_length]
        tokens = self.tokenizer.convert_ids_to_tokens(ids)
        results = self.translator.translate_batch(
            [tokens], beam_size=self.cfg.beam_size, max_batch_size=1
        )
        out_tokens = results[0].hypotheses[0]
        out_ids = self.tokenizer.convert_tokens_to_ids(out_tokens)
        return self.tokenizer.decode(out_ids, skip_special_tokens=True).strip()


class Glossary:
    """Impide que el MT traduzca nombres propios y terminos tecnicos.

    Sin esto, Opus-MT convierte "SharePoint Framework" en "marco de
    SharePoint". El termino se sustituye por un marcador antes de traducir
    y se restaura despues. Coste ~0 ms: son dos regex.

    EL FORMATO DEL MARCADOR NO ES ARBITRARIO. Medido contra Opus-MT es->en:

        __TERM_0__  ->  __TERM__     el indice se PIERDE
        <<0>>       ->  -0>>         se corrompe
        XX0XX       ->  XX0XX        intacto, tambien con varios por frase
                                     y con indices de dos cifras

    El formato anterior (__TERM_0__) perdia el indice, asi que la
    restauracion no casaba nunca y el marcador salia literal en la
    traduccion: el glosario no protegia, estropeaba.
    """

    PLACEHOLDER = "XX{}XX"
    _PLACEHOLDER_RE = re.compile(r"XX(\d+)XX")

    DEFAULT_TERMS = [
        "SPFx", "SharePoint Framework", "SharePoint", "React", "JavaScript",
        "TypeScript", "HTML", "CSS", "Node", "npm", "webpack", "API", "REST",
        "GraphQL", "Azure", "Microsoft", "Office", "Teams", "Outlook",
        "PowerPoint", "Word", "Excel", "OneDrive", "Fabric", "Copilot",
    ]

    def __init__(self, terms: list[str] | None = None, path=None) -> None:
        self.replacements: dict[str, str] = {}
        if terms is None and path is not None and Path(path).exists():
            terms = self._load_file(Path(path))
        source_terms = terms if terms is not None else list(self.DEFAULT_TERMS)

        # Los mas largos primero: sin esto "SharePoint" casaria dentro de
        # "SharePoint Framework" y partiria el termino compuesto.
        self._terms = sorted({t for t in source_terms if t.strip()},
                             key=len, reverse=True)
        # La entrada del glosario ES la grafia correcta: "OneDrive" escrito
        # asi en el archivo normaliza el "onedrive" que suele entregar el STT.
        # setdefault respeta los mapeos explicitos con "=>", que tienen
        # prioridad por ser deliberados.
        for term in self._terms:
            self.replacements.setdefault(term.lower(), term)
        self._pattern = (
            re.compile(r"\b(" + "|".join(map(re.escape, self._terms)) + r")\b",
                       re.IGNORECASE)
            if self._terms else None
        )

    def _load_file(self, path) -> list[str]:
        """Lee un glosario de disco. Una entrada por linea:

            SharePoint Framework        # se conserva tal cual
            spfx => SPFx                # se normaliza a la forma de la derecha
            # las lineas que empiezan por # son comentarios
        """
        terms = []
        for raw in Path(path).read_text(encoding="utf-8").splitlines():
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            if "=>" in line:
                origen, destino = (p.strip() for p in line.split("=>", 1))
                if origen and destino:
                    terms.append(origen)
                    self.replacements[origen.lower()] = destino
            else:
                terms.append(line)
        log.info("Glosario: %d terminos desde %s", len(terms), path)
        return terms

    def protect(self, text: str) -> tuple[str, dict[int, str]]:
        """Sustituye los terminos por marcadores.

        Devuelve el texto y el mapa indice->forma final. El mapa se construye
        por llamada, no se guarda en el objeto: dos direcciones de traduccion
        comparten glosario y un estado compartido las cruzaria.
        """
        if self._pattern is None:
            return text, {}
        found: dict[int, str] = {}

        def repl(m: re.Match) -> str:
            original = m.group(0)
            # Si el glosario define una forma canonica la usamos; si no,
            # conservamos como lo dijo el hablante. El codigo anterior
            # restauraba la entrada del glosario en minusculas, asi que
            # "SharePoint" volvia como "sharepoint".
            final = self.replacements.get(original.lower(), original)
            idx = len(found)
            found[idx] = final
            return self.PLACEHOLDER.format(idx)

        return self._pattern.sub(repl, text), found

    def restore(self, text: str, found: dict[int, str]) -> str:
        """Devuelve los terminos a su sitio.

        Si el MT deformo un marcador, el indice se pierde y quedaria basura
        visible. Antes de rendirnos barremos los marcadores que sigan en pie
        y avisamos: mejor un log que un "XX3XX" en boca del traductor.
        """
        if not found:
            return text
        for idx, term in found.items():
            text = text.replace(self.PLACEHOLDER.format(idx), term)

        leftovers = self._PLACEHOLDER_RE.findall(text)
        if leftovers:
            log.warning(
                "El MT deformo %d marcador(es) de glosario %s; los limpio. "
                "Terminos afectados: %s",
                len(leftovers), leftovers, list(found.values()),
            )
            text = self._PLACEHOLDER_RE.sub(
                lambda m: found.get(int(m.group(1)), ""), text
            )
        return text

    def as_prompt(self, limit: int = 200) -> str | None:
        """Los terminos, como sugerencia de vocabulario para el STT.

        El glosario arregla la traduccion, pero no puede hacer nada si el
        STT nunca escribio el termino. Sembrando el decoder con esta lista,
        "SPFx" deja de salir como "PFA X".

        Se recorta a `limit` porque un prompt largo consume contexto del
        decoder y lo empuja a alucinar terminos que nadie dijo. Los mas
        cortos primero: caben mas siglas, que son las que peor transcribe.
        """
        if not self._terms:
            return None
        # La forma CANONICA, no la clave de busqueda: sembrar el decoder con
        # "spfx" en minusculas le enseña justo la grafia que queremos evitar.
        canonicos = {self.replacements.get(t.lower(), t) for t in self._terms}
        prompt, cortos = "", sorted(canonicos, key=len)
        for term in cortos:
            candidato = f"{prompt}, {term}" if prompt else term
            if len(candidato) > limit:
                break
            prompt = candidato
        return prompt or None

    def warmup(self) -> None:
        pass


class TextToSpeech:
    """Piper. Emite chunks int16 conforme los sintetiza, sin esperar al final.

    La API de piper-tts cambio entre 1.2 y 1.3; probamos ambas rutas para que
    el PoC no se rompa segun la version que acabe instalada.
    """

    def __init__(self, cfg: TTSConfig) -> None:
        from piper.voice import PiperVoice

        self.cfg = cfg
        self.voice = PiperVoice.load(
            str(cfg.onnx_path), config_path=str(cfg.config_path)
        )
        self.sample_rate = int(self.voice.config.sample_rate)
        self._syn_kwargs = {}
        if cfg.length_scale is not None:
            self._syn_kwargs["length_scale"] = cfg.length_scale

    def stream(self, text: str) -> Iterator[np.ndarray]:
        if not text.strip():
            return

        if hasattr(self.voice, "synthesize_stream_raw"):  # piper-tts 1.2.x
            for raw in self.voice.synthesize_stream_raw(text, **self._syn_kwargs):
                yield np.frombuffer(raw, dtype=np.int16)
            return

        for chunk in self.voice.synthesize(text):  # piper-tts 1.3.x
            raw = getattr(chunk, "audio_int16_bytes", None)
            if raw is not None:
                yield np.frombuffer(raw, dtype=np.int16)
                continue
            arr = getattr(chunk, "audio_int16_array", None)
            if arr is not None:
                yield np.asarray(arr, dtype=np.int16)
                continue
            raise RuntimeError(
                "No reconozco la API de piper-tts instalada. "
                "Fija la version con: pip install piper-tts==1.2.0"
            )

    def warmup(self) -> None:
        for _ in self.stream("warm up"):
            pass
