"""Orquestacion del pipeline de traduccion, potencialmente bidireccional.

Direcciones:
  "out"  ES -> EN   tu voz (microfono)                -> cable virtual / parlantes
  "in"   EN -> ES   el otro participante (loopback)    -> subtitulos + audifonos

La direccion "in" es opcional (se activa dando `routing.loopback_device`).
Cada direccion tiene su propio Endpointer/SileroVAD -- mantienen estado
recurrente por stream de audio, no se pueden compartir -- pero AMBAS
direcciones comparten:

  - un solo hilo de proceso (_process_loop) que atiende turn_q en el orden en
    que llegan los eventos, sin importar de que direccion vengan
  - un solo ThreadPoolExecutor(max_workers=1) para STT especulativo

Esto evita correr dos Whisper en paralelo real cuando ambos hablan casi a la
vez: el CPU nunca disputa mas de una inferencia STT a la vez, y el commit de
una direccion (STT+MT+TTS) bloquea al de la otra hasta terminar -- exactamente
igual a como ya se comportaba un solo turno antes de agregar la segunda
direccion.

TURN-TAKING ESPECULATIVO
------------------------
(sin cambios respecto al diseño original; Endpointer es generico y aplica
igual a ambas direcciones)

    habla ──┬── soft_silence (192 ms) ──> SPECULATIVE: arranca el STT de fondo
            │                             el turno sigue siendo reabrible
            ├── habla sostenida ────────> REOPEN: descarta y sigue acumulando
            └── hard_silence (400 ms) ──> COMMIT: usa el STT ya en vuelo

ECO DE LA DIRECCION ENTRANTE
----------------------------
Si el TTS de "in" suena por el mismo dispositivo que la captura loopback
esta escuchando (tus audifonos), tu propia traduccion al español se
autocapturaria como si fuera "lo que dijo el otro". `gate_in` -- un
half-duplex igual al que ya existia para el microfono -- silencia la
captura loopback mientras ese TTS esta sonando. A diferencia del gate del
microfono (desactivable con --no-gate para quien usa audifonos en modo
call), este no es una preferencia: si hay TTS entrante, el gate siempre
esta activo.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import Enum

import numpy as np
import sounddevice as sd

from config import FRAME_MS, FRAME_SAMPLES, GLOSSARY_PATH, SAMPLE_RATE, AppConfig

# Nivel a partir del cual consideramos que hay voz en un frame descartado.
# No hace falta el VAD: solo queremos saber si el microfono captaba algo
# mientras el gate estaba cerrado, y un RMS basta para eso.
SILENCIO_RMS = 0.02
# Frames seguidos con nivel antes de avisar. 6 x 32 ms ~ 200 ms: por debajo
# de eso es un ruido, no alguien hablando.
FRAMES_PARA_AVISAR = 6
from aec import EchoCanceller
from engines import SileroVAD, SpeechToText, TextToSpeech, Translator, Glossary

log = logging.getLogger(__name__)


class TurnEventKind(Enum):
    PARTIAL = "partial"
    SPECULATIVE = "speculative"
    REOPEN = "reopen"
    COMMIT = "commit"


@dataclass
class TurnEvent:
    kind: TurnEventKind
    turn_id: int
    audio: np.ndarray | None = None
    # Momento en que el evento entro en turn_q. La diferencia con el
    # instante en que se atiende es el jitter: cuanto espero por estar el
    # pipeline ocupado.
    queued_at: float = 0.0
    # "out" = ES->EN (mic->cable), "in" = EN->ES (loopback->audifonos).
    # El Endpointer que genera el evento no conoce su propia direccion; quien
    # lo pone en la cola compartida (_vad_loop) se la asigna.
    direction: str = "out"


@dataclass
class TurnTiming:
    """Latencias de un turno, medidas desde el COMMIT."""

    direction: str = "out"
    audio_seconds: float = 0.0
    # Lo que realmente bloqueaste esperando el STT. Esto es lo que se siente.
    stt_wait_ms: float = 0.0
    # Lo que le costo al modelo de punta a punta. Con especulacion, parte de
    # este tiempo transcurrio antes del commit y no lo pagaste.
    stt_total_ms: float = 0.0
    mt_ms: float = 0.0
    tts_first_chunk_ms: float = 0.0
    total_to_audio_ms: float = 0.0
    # Jitter: lo que el evento espero en turn_q antes de ser atendido. Sube
    # cuando el turno anterior sigue en curso o cuando ambas direcciones
    # compiten. No se ve en TOTAL porque TOTAL arranca en el commit.
    queue_wait_ms: float = 0.0
    # Render: latencia del buffer de salida. No la "esperas", pero el sonido
    # sale del altavoz esto mas tarde que el primer chunk escrito.
    render_ms: float = 0.0
    speculative: bool = False
    source_text: str = ""
    target_text: str = ""

    @property
    def saved_ms(self) -> float:
        return max(0.0, self.stt_total_ms - self.stt_wait_ms)

    def as_row(self) -> str:
        tag = f"real {self.stt_total_ms:.0f}, spec" if self.speculative else "sin spec"
        return (
            f"  [{self.direction}] audio {self.audio_seconds:5.2f}s | "
            f"STT {self.stt_wait_ms:5.0f}ms ({tag}) | "
            f"MT {self.mt_ms:4.0f} | TTS {self.tts_first_chunk_ms:4.0f} | "
            f"TOTAL {self.total_to_audio_ms:5.0f}ms"
        )


class Endpointer:
    """Maquina de estados de tres fases sobre las salidas del VAD.

    Estados: IDLE -> SPEECH -> (SOFT_ENDED <-> SPEECH) -> commit -> IDLE

    Generica respecto a la direccion: no sabe ni le importa si el audio que
    procesa es "out" o "in". Quien la instancia (una por direccion) le pasa
    su propio VAD y su propia config; el estado interno nunca se comparte
    entre direcciones.
    """

    def __init__(self, cfg, vad: SileroVAD) -> None:
        self.cfg = cfg
        self.vad = vad
        f = lambda ms: max(1, ms // FRAME_MS)  # noqa: E731
        self.pre_roll_frames = f(cfg.pre_roll_ms)
        self.min_speech_frames = f(cfg.min_speech_ms)
        self.soft_frames = f(cfg.soft_silence_ms)
        self.hard_frames = max(self.soft_frames + 1, f(cfg.hard_silence_ms))
        self.continuation_frames = f(cfg.min_speech_continuation_ms)
        self.min_spec_frames = f(cfg.min_speculative_ms)
        self.partial_frames = f(getattr(cfg, "partial_interval_ms", 1500))
        self.max_frames = max(1, cfg.max_utterance_ms // FRAME_MS)
        self._turn_id = 0
        self.reset()

    def reset(self) -> None:
        self._pre_roll: list[np.ndarray] = []
        self._buffer: list[np.ndarray] = []
        self._speech_frames = 0
        self._silence_frames = 0
        self._continuation = 0
        # Frames de habla acumulados en el turno. NO es len(self._buffer):
        # el buffer incluye pre-roll y silencios, que inflarian la medida y
        # dejarian pasar frases demasiado cortas al filtro de especulacion.
        self._voiced_frames = 0
        self._triggered = False
        self._soft_ended = False
        self._speculations = 0
        self._voiced_en_ultimo_parcial = 0
        self.vad.reset()

    def _commit(self) -> TurnEvent:
        audio = np.concatenate(self._buffer)
        turn_id = self._turn_id
        self.reset()
        return TurnEvent(TurnEventKind.COMMIT, turn_id, audio)

    def push(self, frame: np.ndarray) -> TurnEvent | None:
        prob = self.vad(frame)
        is_speech = prob >= self.cfg.threshold

        # --- IDLE: esperando a que arranque la voz -------------------------
        if not self._triggered:
            self._pre_roll.append(frame)
            if len(self._pre_roll) > self.pre_roll_frames:
                self._pre_roll.pop(0)

            if is_speech:
                self._speech_frames += 1
                if self._speech_frames >= self.min_speech_frames:
                    self._triggered = True
                    self._turn_id += 1
                    self._buffer = list(self._pre_roll)
                    self._pre_roll = []
                    self._silence_frames = 0
                    self._voiced_frames = self._speech_frames
            else:
                self._speech_frames = 0
            return None

        self._buffer.append(frame)

        # --- Contabilidad de habla / silencio ------------------------------
        if is_speech:
            self._continuation += 1
            self._voiced_frames += 1
            if not self._soft_ended:
                self._silence_frames = 0
            elif self._continuation >= self.continuation_frames:
                # Habla sostenida tras un cierre en blando: era una pausa,
                # no el final. Reabrimos y todo lo especulado se descarta.
                self._soft_ended = False
                self._silence_frames = 0
                self._continuation = 0
                return TurnEvent(TurnEventKind.REOPEN, self._turn_id)
            # Si es habla pero aun no sostenida, congelamos el contador de
            # silencio: ni avanza hacia el commit ni lo reinicia.
        else:
            self._continuation = 0
            self._silence_frames += 1

        # --- Subtitulos parciales ------------------------------------------
        # Solo mientras el turno sigue claramente abierto. Tras el cierre en
        # blando no se emiten: el commit esta a punto de llegar y un parcial
        # en vuelo lo haria esperar a que termine.
        if (
            getattr(self.cfg, "partials", False)
            and not self._soft_ended
            and self._voiced_frames - self._voiced_en_ultimo_parcial >= self.partial_frames
        ):
            self._voiced_en_ultimo_parcial = self._voiced_frames
            return TurnEvent(
                TurnEventKind.PARTIAL, self._turn_id, np.concatenate(self._buffer)
            )

        # --- Corte por longitud maxima -------------------------------------
        if len(self._buffer) >= self.max_frames:
            log.debug("Turno cortado por longitud maxima")
            return self._commit()

        # --- Cierre en blando ----------------------------------------------
        if not self._soft_ended and self._silence_frames >= self.soft_frames:
            self._soft_ended = True
            worth_it = (
                self.cfg.speculative
                and self._voiced_frames >= self.min_spec_frames
                and self._speculations < self.cfg.max_speculations_per_turn
            )
            if worth_it:
                self._speculations += 1
                return TurnEvent(
                    TurnEventKind.SPECULATIVE,
                    self._turn_id,
                    np.concatenate(self._buffer),
                )
            return None

        # --- Commit definitivo ----------------------------------------------
        if self._silence_frames >= self.hard_frames:
            return self._commit()

        return None


@dataclass
class DirectionEngines:
    """Motores y ruteo de una direccion de traduccion (ES->EN o EN->ES)."""

    label_source: str
    label_target: str
    stt: SpeechToText
    mt: Translator
    tts: TextToSpeech | None
    output_device: int | None
    gate: threading.Event
    # Si False, el gate nunca se cierra: no hay TTS propio que autocapturar.
    gate_enabled: bool = True
    # Si False, esta direccion solo imprime subtitulos (sin sintetizar audio).
    speak_enabled: bool = True
    # Protege nombres propios y terminos tecnicos del traductor.
    glossary: Glossary | None = None
    # Cancelador de eco. Si esta puesto, el gate de esta direccion sobra:
    # en vez de tirar el microfono mientras suena el TTS, se le resta el eco.
    aec: EchoCanceller | None = None
    # Stream de salida persistente. Abrir un OutputStream WASAPI cuesta
    # decenas de ms y antes ocurria DENTRO del camino critico, una vez por
    # turno. Se abre perezosamente en el primer _speak (para entonces
    # output_device ya quedo fijado en run()) y se reusa hasta el cierre.
    stream: sd.OutputStream | None = None


class TranslationPipeline:
    # Cola opcional para una interfaz grafica. A nivel de CLASE a proposito:
    # asi cualquier instancia la tiene aunque no pase por __init__ (los tests
    # construyen pipelines minimos), y _emit() no necesita getattr defensivo
    # que taparia errores de verdad.
    ui_events: queue.Queue | None = None
    # Igual que ui_events: a nivel de clase para que exista siempre.
    _partial = None

    def __init__(self, cfg: AppConfig) -> None:
        self.cfg = cfg
        self.turn_q: queue.Queue[TurnEvent] = queue.Queue(maxsize=16)
        self.timings: list[TurnTiming] = []
        self.discarded_speculations = 0
        # Veces que el usuario hablo con el gate cerrado y se perdio.
        self.habla_perdida = 0

        self._stop = threading.Event()
        # (turn_id, t_start, future) de la especulacion viva por direccion.
        self._pending: dict[str, tuple[int, float, object]] = {}
        # Parcial en vuelo. Uno como mucho en todo el pipeline: comparten el
        # unico worker de STT con las especulaciones y los commits.
        self._partial = None

        print("Cargando modelos...")
        t0 = time.perf_counter()

        # El glosario se construye ANTES que los motores: sus terminos
        # siembran el prompt del STT. Corregir la transcripcion en origen es
        # lo unico que arregla "SPFx" -> "PFA X"; el glosario por si solo
        # llega tarde, cuando el termino ya se perdio.
        glosario = Glossary(path=GLOSSARY_PATH)
        prompt = glosario.as_prompt(cfg.stt.max_prompt_chars) if cfg.stt.use_prompt else None
        if prompt:
            cfg.stt.initial_prompt = prompt
            cfg.stt_in.initial_prompt = prompt
            # print y no log.info: cambia lo que el STT produce, asi que
            # el usuario tiene que verlo sin tener que pedir --verbose.
            print(f"Prompt de vocabulario para el STT: {prompt}")

        gate_out = threading.Event()
        gate_out.set()
        self.raw_qs: dict[str, queue.Queue] = {"out": queue.Queue(maxsize=200)}
        self.directions: dict[str, DirectionEngines] = {
            "out": DirectionEngines(
                label_source="ES",
                label_target="EN",
                stt=SpeechToText(cfg.stt),
                mt=Translator(cfg.mt),
                tts=TextToSpeech(cfg.tts),
                output_device=None,  # se fija en run()
                gate=gate_out,
                gate_enabled=cfg.routing.half_duplex,
                glossary=glosario,
                aec=EchoCanceller(block=FRAME_SAMPLES, sample_rate=SAMPLE_RATE)
                if cfg.routing.aec_enabled
                else None,
            )
        }
        self.endpointers: dict[str, Endpointer] = {
            "out": Endpointer(cfg.vad, SileroVAD(cfg.vad, SAMPLE_RATE)),
        }

        self.incoming_enabled = cfg.routing.loopback_device is not None
        if self.incoming_enabled:
            gate_in = threading.Event()
            gate_in.set()
            self.raw_qs["in"] = queue.Queue(maxsize=200)
            tts_in = TextToSpeech(cfg.tts_in) if cfg.routing.incoming_tts_enabled else None
            self.directions["in"] = DirectionEngines(
                label_source="EN",
                label_target="ES",
                stt=SpeechToText(cfg.stt_in),
                mt=Translator(cfg.mt_in),
                tts=tts_in,
                output_device=None,  # se fija en run()
                gate=gate_in,
                gate_enabled=True,  # necesidad, no preferencia: ver docstring del modulo
                speak_enabled=tts_in is not None,
            )
            # El glosario tambien protege la direccion entrante: los nombres
            # de producto no se traducen en ningun sentido.
            self.directions["in"].glossary = glosario
            self.endpointers["in"] = Endpointer(cfg.vad, SileroVAD(cfg.vad, SAMPLE_RATE))

        print(f"Modelos cargados en {time.perf_counter() - t0:.1f}s. Calentando...")
        for eng in self.directions.values():
            eng.stt.warmup()
            if eng.tts is not None:
                eng.tts.warmup()
            if eng.glossary is not None:
                eng.glossary.warmup()
        print("Listo.\n")

    def _emit(self, kind: str, **datos) -> None:
        if self.ui_events is None:
            return
        try:
            self.ui_events.put_nowait({"kind": kind, **datos})
        except queue.Full:
            pass  # la GUI va lenta; perder un refresco no importa

    # -- captura --------------------------------------------------------

    def _on_audio(self, indata, frames, time_info, status) -> None:
        if status:
            log.debug("Estado del stream de entrada: %s", status)
        try:
            self.raw_qs["out"].put_nowait(indata[:, 0].copy())
        except queue.Full:
            log.warning("Cola de audio (out) llena: se descarto un frame")

    def _on_loopback_audio(self, frame: np.ndarray) -> None:
        try:
            self.raw_qs["in"].put_nowait(frame)
        except queue.Full:
            log.warning("Cola de audio (in) llena: se descarto un frame")

    # -- hilo VAD (uno por direccion activa) -----------------------------

    def _vad_loop(self, direction: str) -> None:
        raw_q = self.raw_qs[direction]
        endpointer = self.endpointers[direction]
        eng = self.directions[direction]
        contador = 0
        frames_perdidos = 0
        while not self._stop.is_set():
            try:
                frame = raw_q.get(timeout=0.2)
            except queue.Empty:
                continue

            if eng.gate_enabled and not eng.gate.is_set():
                # El TTS de esta direccion esta sonando: descartamos el frame
                # y reseteamos el endpointer para no arrastrar medio eco al
                # siguiente turno.
                #
                # Esto SIGNIFICA PERDER LO QUE SE DIGA MIENTRAS SUENA LA
                # TRADUCCION, y esa perdida era invisible: el usuario hablaba,
                # no salia nada, y nada explicaba por que. Medir el nivel de
                # lo descartado cuesta un RMS por frame y permite avisar.
                nivel = float(np.sqrt(np.mean(np.square(frame))))
                self._emit("level", direction=direction, rms=nivel, muted=True)
                if nivel > SILENCIO_RMS:
                    frames_perdidos += 1
                    if frames_perdidos == FRAMES_PARA_AVISAR:
                        self.habla_perdida += 1
                        self._emit("muted_speech")
                        log.warning(
                            "Hablaste mientras sonaba la traduccion: ese audio "
                            "se descarta (gate half-duplex). Usa --aec para "
                            "mantener el microfono abierto."
                        )
                else:
                    frames_perdidos = 0
                if endpointer._triggered:
                    endpointer.reset()
                continue
            frames_perdidos = 0

            if eng.aec is not None:
                frame = eng.aec.process(frame)

            # VU meter. Uno de cada 3 frames: ~10 refrescos por segundo, que
            # el ojo ya percibe como continuo, y evita inundar la cola.
            contador += 1
            if contador % 3 == 0:
                self._emit("level", direction=direction,
                           rms=float(np.sqrt(np.mean(np.square(frame)))))

            event = endpointer.push(frame)
            if event is not None:
                event.direction = direction
                event.queued_at = time.perf_counter()
                try:
                    self.turn_q.put_nowait(event)
                except queue.Full:
                    log.warning(
                        "Pipeline saturado (%s): se descarto un evento", direction
                    )

    # -- hilo de proceso (compartido entre direcciones) ------------------

    def _process_loop(self) -> None:
        # Un solo worker para TODAS las direcciones: en CPU no queremos dos
        # Whisper -- de cualquier direccion -- peleando por nucleos.
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="stt")
        try:
            while not self._stop.is_set():
                try:
                    event = self.turn_q.get(timeout=0.2)
                except queue.Empty:
                    continue
                try:
                    self._handle_event(event, executor)
                except Exception as exc:
                    log.exception(
                        "Fallo procesando un evento de turno (%s)", event.direction
                    )
                    self._emit("error", text=str(exc))
        finally:
            executor.shutdown(wait=False)

    def _handle_event(self, event: TurnEvent, executor: ThreadPoolExecutor) -> None:
        if event.kind is TurnEventKind.PARTIAL:
            self._handle_partial(event, executor)
            return

        if event.kind is TurnEventKind.SPECULATIVE:
            if event.direction in self._pending:
                return  # ya hay una especulacion en vuelo para esta direccion
            log.debug(
                "Especulando sobre el turno %d (%s)", event.turn_id, event.direction
            )
            eng = self.directions[event.direction]
            future = executor.submit(eng.stt.transcribe, event.audio)
            self._pending[event.direction] = (event.turn_id, time.perf_counter(), future)
            return

        if event.kind is TurnEventKind.REOPEN:
            pending = self._pending.get(event.direction)
            if pending is not None and pending[0] == event.turn_id:
                log.debug(
                    "Turno %d (%s) reabierto: descarto la especulacion",
                    event.turn_id,
                    event.direction,
                )
                pending[2].cancel()  # solo funciona si aun no arranco
                del self._pending[event.direction]
                self.discarded_speculations += 1
            return

        self._handle_commit(event, executor)

    def _handle_partial(self, event: TurnEvent, executor: ThreadPoolExecutor) -> None:
        """Texto provisional mientras el turno sigue abierto.

        Se DESCARTA en vez de encolarse si el worker esta ocupado. Encolarlo
        seria peor que no emitirlo: el commit del turno pasa por ese mismo
        worker, asi que un parcial en cola retrasa la traduccion de verdad --
        y el parcial que saliera ya iria por detras de lo que estas diciendo.

        Nunca sintetiza voz. Un parcial se corrige con el siguiente, y oir la
        traduccion repetirse y rectificarse a media frase es peor que esperar.
        """
        if self._partial is not None and not self._partial.done():
            return
        if event.direction in self._pending:
            return  # hay una especulacion en vuelo; esa manda

        eng = self.directions[event.direction]
        audio = event.audio
        turn_id = event.turn_id
        direction = event.direction

        def trabajo() -> None:
            fuente = eng.stt.transcribe(audio)
            if not fuente:
                return
            protegido, terminos = (
                eng.glossary.protect(fuente) if eng.glossary else (fuente, {})
            )
            destino = eng.mt.translate(protegido)
            if not destino:
                return
            if eng.glossary:
                destino = eng.glossary.restore(destino, terminos)
            self._emit("partial", direction=direction, turn_id=turn_id,
                       source=fuente, target=destino)
            print(f"·· {destino}")

        self._partial = executor.submit(trabajo)

    def _handle_commit(self, event: TurnEvent, executor: ThreadPoolExecutor) -> None:
        eng = self.directions[event.direction]
        t_commit = time.perf_counter()
        timing = TurnTiming(
            direction=event.direction, audio_seconds=len(event.audio) / SAMPLE_RATE
        )
        if event.queued_at:
            timing.queue_wait_ms = (t_commit - event.queued_at) * 1000

        pending = self._pending.pop(event.direction, None)

        if pending is not None and pending[0] == event.turn_id:
            # El STT ya venia corriendo. Solo esperamos lo que le falte.
            # El audio del commit trae mas silencio de cola que el especulado,
            # pero silencio de cola no cambia la transcripcion.
            _, t_started, future = pending
            timing.speculative = True
            source = future.result()
            now = time.perf_counter()
            timing.stt_wait_ms = (now - t_commit) * 1000
            timing.stt_total_ms = (now - t_started) * 1000
        else:
            if pending is not None:
                # cancel() devuelve False si la especulacion YA arranco, y en
                # ese caso sigue corriendo en el hilo del executor. Antes esto
                # se ignoraba y la linea siguiente entraba a transcribe() por
                # el hilo de proceso: dos inferencias a la vez sobre el mismo
                # modelo. faster-whisper lo toleraba en silencio; whisper.cpp
                # aborta el proceso (GGML_ASSERT(!sched->is_alloc)).
                # Ningun motor de STT aqui es thread-safe.
                pending[2].cancel()
                self.discarded_speculations += 1
            # Pasar SIEMPRE por el executor de un worker, aunque no haya nada
            # que reaprovechar: es lo que serializa las inferencias. Si quedo
            # una especulacion viva, esto hace cola detras de ella en vez de
            # pisarla.
            source = executor.submit(eng.stt.transcribe, event.audio).result()
            timing.stt_wait_ms = (time.perf_counter() - t_commit) * 1000
            timing.stt_total_ms = timing.stt_wait_ms

        if not source:
            return
        timing.source_text = source
        print(f"{eng.label_source}  {source}")
        self._emit("source", direction=event.direction,
                   label=eng.label_source, text=source)

        # Proteger terminos tecnicos ANTES del MT. El mapa vive en esta
        # llamada: no se guarda en el objeto, que es compartido entre turnos.
        protected, terms = (
            eng.glossary.protect(source) if eng.glossary is not None else (source, {})
        )

        t = time.perf_counter()
        target = eng.mt.translate(protected)
        timing.mt_ms = (time.perf_counter() - t) * 1000
        if not target:
            return

        # Restaurar los terminos protegidos tras el MT
        if eng.glossary is not None:
            target = eng.glossary.restore(target, terms)

        timing.target_text = target
        print(f"{eng.label_target}  {target}")
        self._emit("target", direction=event.direction,
                   label=eng.label_target, text=target)

        self._speak(event.direction, target, t_commit, timing)

        self.timings.append(timing)
        self._emit("turn", timing=timing)
        if self.cfg.show_timings:
            print(timing.as_row())
        print()

    @staticmethod
    def _a_referencia(chunk: np.ndarray, sample_rate: int) -> np.ndarray:
        """Convierte un chunk del TTS a lo que el AEC espera: float32 a 16 kHz.

        Piper sintetiza int16 a 22050 Hz y el microfono captura a 16000. El
        cancelador compara ambas señales muestra a muestra, asi que la
        referencia tiene que estar en la misma escala y la misma tasa o el
        filtro no encuentra ninguna correlacion que anular.
        """
        x = np.asarray(chunk, dtype=np.float32).ravel() / 32768.0
        if sample_rate == SAMPLE_RATE or len(x) == 0:
            return x
        n = max(1, round(len(x) * SAMPLE_RATE / sample_rate))
        return np.interp(
            np.linspace(0.0, 1.0, n, endpoint=False),
            np.linspace(0.0, 1.0, len(x), endpoint=False),
            x,
        ).astype(np.float32)

    def _output_stream(self, eng: DirectionEngines) -> sd.OutputStream:
        """Devuelve el stream de salida de la direccion, abriendolo si hace
        falta. Se abre una sola vez: abrir WASAPI cuesta decenas de ms y en
        la version anterior ese costo caia en cada turno, dentro del camino
        critico que mide `tts_first_chunk_ms`."""
        if eng.stream is None:
            eng.stream = self._open_stream(eng)
            eng.stream.start()
        return eng.stream

    def _open_stream(self, eng: DirectionEngines) -> sd.OutputStream:
        """Abre la salida pidiendo la menor latencia que el dispositivo acepte.

        WASAPI da 25 ms donde MME da 183, pero rechaza los 22050 Hz de Piper
        salvo que se le pida conversion automatica. Se intenta con ella y, si
        el dispositivo no es WASAPI o la rechaza, se reintenta sin nada
        especial: preferimos una salida algo mas lenta a no tener salida.
        """
        base = dict(
            samplerate=eng.tts.sample_rate,
            channels=1,
            dtype="int16",
            device=eng.output_device,
            blocksize=0,
            latency=self.cfg.routing.output_latency,
        )
        if self._is_wasapi(eng.output_device):
            try:
                return sd.OutputStream(
                    **base, extra_settings=sd.WasapiSettings(auto_convert=True)
                )
            except Exception:
                log.debug("WASAPI con auto_convert fallo; reintento sin el",
                          exc_info=True)
        try:
            return sd.OutputStream(**base)
        except Exception:
            log.warning(
                "El dispositivo rechazo latency=%r; uso la del sistema",
                self.cfg.routing.output_latency,
            )
            base.pop("latency")
            return sd.OutputStream(**base)

    def _open_input_stream(self, device) -> sd.InputStream:
        """Abre la captura del microfono.

        Silero VAD exige 16 kHz exactos y frames de 512 muestras, pero WASAPI
        solo acepta la frecuencia nativa del dispositivo (48 kHz aqui). Sin
        auto_convert, pedir 16 kHz sobre un dispositivo WASAPI revienta con
        'Invalid sample rate'. Misma solucion que en la salida, y la misma
        cadena de reintentos: nunca dejar al usuario sin microfono por querer
        afinar la latencia.
        """
        base = dict(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=FRAME_SAMPLES,
            device=device,
            callback=self._on_audio,
        )
        intentos = []
        if self._is_wasapi(device, want_input=True):
            intentos.append(
                dict(base, latency=self.cfg.routing.output_latency,
                     extra_settings=sd.WasapiSettings(auto_convert=True))
            )
        intentos.append(dict(base, latency=self.cfg.routing.output_latency))
        intentos.append(base)

        for i, kwargs in enumerate(intentos):
            try:
                return sd.InputStream(**kwargs)
            except Exception:
                if i == len(intentos) - 1:
                    raise
                log.debug("Intento %d de abrir el microfono fallo", i, exc_info=True)
        raise RuntimeError("inalcanzable")

    @staticmethod
    def _is_wasapi(device, want_input: bool = False) -> bool:
        try:
            if device is None:
                device = sd.default.device[0 if want_input else 1]
            return "WASAPI" in sd.query_hostapis(sd.query_devices(device)["hostapi"])["name"]
        except Exception:
            return False

    def _close_stream(self, eng: DirectionEngines) -> None:
        stream, eng.stream = eng.stream, None
        if stream is None:
            return
        try:
            stream.stop()
            stream.close()
        except Exception:
            log.debug("Error cerrando el stream de salida", exc_info=True)

    def _speak(self, direction: str, text: str, t_start: float, timing: TurnTiming) -> None:
        """Sintetiza y reproduce en streaming, con el gate de esta direccion
        cerrado. Si la direccion no habla (solo subtitulos), no sintetiza
        nada y solo registra el tiempo hasta el subtitulo."""
        eng = self.directions[direction]
        if not eng.speak_enabled or eng.tts is None:
            timing.total_to_audio_ms = (time.perf_counter() - t_start) * 1000
            return

        if eng.gate_enabled:
            eng.gate.clear()

        self._emit("status", text="Reproduciendo", busy=True)
        try:
            stream = self._output_stream(eng)
            timing.render_ms = stream.latency * 1000
            first = True
            for chunk in eng.tts.stream(text):
                if first:
                    now = time.perf_counter()
                    timing.total_to_audio_ms = (now - t_start) * 1000
                    timing.tts_first_chunk_ms = (
                        timing.total_to_audio_ms - timing.stt_wait_ms - timing.mt_ms
                    )
                    first = False
                if eng.aec is not None:
                    eng.aec.push_reference(self._a_referencia(chunk, eng.tts.sample_rate))
                stream.write(chunk.reshape(-1, 1))
            # write() solo encola. Antes, el stop() por turno bloqueaba hasta
            # drenar el buffer; al reusar el stream ese drenado desaparecio y
            # el ultimo chunk seguiria sonando cuando el gate se reabre --
            # nuestro propio TTS entrando por el microfono. Esperar la
            # latencia del stream lo compensa.
            time.sleep(stream.latency)
            if eng.aec is not None:
                # Lo que quede en la cola de referencia ya no va a sonar:
                # conservarlo desalinearia el filtro en el siguiente turno.
                eng.aec.reset_reference()
        except Exception:
            # El stream persistente pudo quedar en mal estado (dispositivo
            # desconectado, cambio de default de Windows). Lo tiramos para
            # que el proximo turno abra uno limpio en vez de heredar el fallo.
            log.exception("Fallo reproduciendo (%s): reinicio el stream", direction)
            self._close_stream(eng)
            raise
        finally:
            if eng.gate_enabled:
                time.sleep(self.cfg.routing.gate_margin_ms / 1000)
                # Vacia lo que se capturo en esta direccion durante la
                # reproduccion (mic para "out", loopback para "in").
                raw_q = self.raw_qs[direction]
                while not raw_q.empty():
                    try:
                        raw_q.get_nowait()
                    except queue.Empty:
                        break
                self.endpointers[direction].reset()
                eng.gate.set()
            self._emit("status", text="Escuchando", busy=False)

    # -- ciclo de vida ------------------------------------------------------

    def run(
        self,
        input_device=None,
        output_device=None,
        incoming_output_device=None,
    ) -> None:
        self.directions["out"].output_device = output_device
        if "in" in self.directions:
            self.directions["in"].output_device = incoming_output_device

        threads = [
            threading.Thread(
                target=self._vad_loop, args=("out",), name="vad-out", daemon=True
            ),
            threading.Thread(target=self._process_loop, name="proc", daemon=True),
        ]

        loopback = None
        if self.incoming_enabled:
            from loopback import LoopbackCapture

            loopback = LoopbackCapture(
                self.cfg.routing.loopback_device,
                FRAME_SAMPLES,
                SAMPLE_RATE,
                on_frame=self._on_loopback_audio,
            )
            threads.append(
                threading.Thread(
                    target=self._vad_loop, args=("in",), name="vad-in", daemon=True
                )
            )

        for t in threads:
            t.start()
        if loopback is not None:
            loopback.start()

        with self._open_input_stream(input_device):
            mode = "especulativo" if self.cfg.vad.speculative else "clasico"
            extra = " + EN->ES (loopback)" if self.incoming_enabled else ""
            print(f"Escuchando en modo {mode}{extra}. Habla en español. Ctrl+C para salir.\n")
            try:
                while not self._stop.is_set():
                    time.sleep(0.2)
            except KeyboardInterrupt:
                pass

        self._stop.set()
        if loopback is not None:
            loopback.stop()
        for t in threads:
            t.join(timeout=1.0)
        for eng in self.directions.values():
            self._close_stream(eng)
        self.print_summary()

    def print_summary(self) -> None:
        if not self.timings:
            print("\nNo se proceso ningun turno.")
            return

        present = sorted({t.direction for t in self.timings})
        labels = {"out": "ES->EN", "in": "EN->ES"}
        for direction in present:
            rows = [t for t in self.timings if t.direction == direction]
            print(f"\n--- Resumen {labels.get(direction, direction)} sobre {len(rows)} turnos ---")
            self._print_stats(rows)

        if len(present) > 1:
            print(f"\n--- Resumen combinado sobre {len(self.timings)} turnos ---")
            self._print_stats(self.timings)
            print(f"\n  Especulaciones descartadas (todas las direcciones): {self.discarded_speculations}")

        print(
            f"\n  TOTAL = desde el commit del turno hasta el primer audio (o hasta\n"
            "  el subtitulo, si esa direccion no sintetiza voz). Sumale los "
            f"{self.cfg.vad.hard_silence_ms} ms de silencio que el VAD espera\n"
            "  para confirmar el fin de frase."
        )
        if self.habla_perdida:
            print()
            print(f"  AVISO: hablaste {self.habla_perdida} vez/veces mientras sonaba")
            print("  la traduccion. Ese audio se descarto: el gate half-duplex")
            print("  silencia el microfono mientras reproduce, para que el sistema")
            print("  no se traduzca a si mismo.")
            print("  Para mantener el microfono abierto:  --aec")
        self._print_video_delay()

    def _print_video_delay(self) -> None:
        """Retardo que habria que aplicar al VIDEO para que cuadre el lip-sync.

        Si algun dia emites video junto a la voz traducida, el video va en
        tiempo real y la voz llega tarde. La solucion no es acelerar el audio
        sino RETRASAR el video la misma cantidad:

            retardo_video = latencia_E2E_del_audio

        Esta funcion solo calcula la cifra a partir de lo medido de verdad en
        esta sesion. El buffer de fotogramas en si no existe aqui: este
        pipeline no toca video. Para OBS, es el valor del filtro "Retardo de
        video (async)" sobre tu fuente de camara.
        """
        rows = [t for t in self.timings if t.direction == "out"]
        if not rows:
            return

        def p90(attr: str) -> float:
            vals = sorted(getattr(t, attr) for t in rows)
            return vals[min(int(0.9 * len(vals)), len(vals) - 1)]

        # E2E percibido = silencio que espera el VAD + lo que tarda el
        # pipeline + lo que el buffer de salida retiene. Se usa p90 y no la
        # media: si ajustas al caso medio, el 10% peor queda desincronizado,
        # y de-sincronizar es mas visible que un retardo algo mayor.
        e2e = self.cfg.vad.hard_silence_ms + p90("total_to_audio_ms") + p90("render_ms")
        print(
            f"\n  Retardo de video para lip-sync (si emites video):\n"
            f"    {e2e:.0f} ms   = {self.cfg.vad.hard_silence_ms} ms silencio VAD"
            f" + {p90('total_to_audio_ms'):.0f} ms pipeline (p90)"
            f" + {p90('render_ms'):.0f} ms render\n"
            f"    En OBS: filtro 'Retardo de video (async)' sobre la camara.\n"
            f"    A 30 fps son {e2e * 30 / 1000:.0f} fotogramas; a 60 fps, "
            f"{e2e * 60 / 1000:.0f}."
        )

    def _print_stats(self, rows: list[TurnTiming]) -> None:
        n = len(rows)

        def avg(attr: str) -> float:
            return sum(getattr(t, attr) for t in rows) / n

        def p90(attr: str) -> float:
            vals = sorted(getattr(t, attr) for t in rows)
            return vals[min(int(0.9 * n), n - 1)]

        hits = sum(1 for t in rows if t.speculative)

        for label, attr in (
            ("Jitter (cola)", "queue_wait_ms"),
            ("STT esperado ", "stt_wait_ms"),
            ("STT real     ", "stt_total_ms"),
            ("MT           ", "mt_ms"),
            ("TTS          ", "tts_first_chunk_ms"),
            ("Render       ", "render_ms"),
            ("TOTAL        ", "total_to_audio_ms"),
        ):
            print(f"  {label}  media {avg(attr):6.0f} ms   p90 {p90(attr):6.0f} ms")

        if self.cfg.vad.speculative:
            print(
                f"  Especulacion util en {hits}/{n} turnos "
                f"({100 * hits / n:.0f}%), ahorro medio {avg('saved_ms'):.0f} ms"
            )
