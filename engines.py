"""Los cuatro motores del pipeline, cada uno con una interfaz minima.

Ninguno de estos requiere PyTorch en tiempo de ejecucion: Silero corre sobre
onnxruntime, Whisper y Opus-MT sobre CTranslate2, y Piper sobre onnxruntime.
Torch solo hace falta una vez, durante setup_models.py, para convertir Opus-MT.
"""

from __future__ import annotations

import logging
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


class LLMPostProcessor:
    """Post-procesa la traducción con glosario de placeholders (casi 0 ms)."""

    def __init__(
        self,
        model: str = "unused",
        base_url: str = "unused",
        glossary: list[str] | None = None,
        timeout: float = 10.0,
    ) -> None:
        import re
        self.glossary = glossary or [
            "spfx", "sharepoint framework", "react", "javascript", "typescript",
            "html", "css", "node", "npm", "webpack", "api", "rest", "graphql",
            "azure", "microsoft", "office", "teams", "outlook", "powerpoint",
            "word", "excel", "onedrive", "sharepoint", "fabric", "copilot",
        ]
        # Ordenar por longitud descendente para coincidir primero los más largos
        self.glossary.sort(key=len, reverse=True)
        self._pattern = re.compile(
            r"\b(" + "|".join(map(re.escape, self.glossary)) + r")\b",
            re.IGNORECASE,
        )
        self._placeholder_fmt = "__TERM_{}__"

    def _protect(self, text: str) -> str:
        """Reemplaza términos del glosario por placeholders antes del MT."""
        def repl(m):
            idx = self.glossary.index(next(t for t in self.glossary if t.lower() == m.group(0).lower()))
            return self._placeholder_fmt.format(idx)
        return self._pattern.sub(repl, text)

    def _restore(self, text: str) -> str:
        """Restaura placeholders a términos originales tras el MT."""
        for idx, term in enumerate(self.glossary):
            text = text.replace(self._placeholder_fmt.format(idx), term)
        return text

    def post_process(self, translation: str) -> str:
        if not translation.strip():
            return translation
        # En este enfoque ligero, la protección se hace ANTES del MT en pipeline.py
        # Aquí solo restauramos si vienen placeholders del MT
        return self._restore(translation)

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
