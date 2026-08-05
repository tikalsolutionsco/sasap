"""Configuracion central del PoC de traduccion de voz ES<->EN.

La direccion "out" (ES->EN, tu voz) esta siempre activa. La direccion "in"
(EN->ES, el otro participante via loopback) es opcional y se activa dando
`routing.loopback_device`.

Todos los valores estan pensados para Windows sobre CPU. Los que mas impacto
tienen en la latencia estan marcados con [TUNE].
"""

from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

# Glosario de terminos que el traductor NO debe traducir (nombres de
# producto, siglas). Opcional: si no existe se usa la lista por defecto de
# engines.Glossary. Formato: una entrada por linea, "origen => destino" para
# normalizar la forma, "#" para comentarios.
GLOSSARY_PATH = BASE_DIR / "glossary.txt"

# --- Idiomas ----------------------------------------------------------------
# El par de idiomas decide tres cosas a la vez: el idioma que se le declara a
# Whisper, que modelo Opus-MT hace falta, y que voz de Piper sintetiza. Antes
# estaban cableados por separado en tres sitios y cambiarlos exigia editar los
# tres sin olvidarse de ninguno.
#
# La clave es el codigo ISO de dos letras que usa Whisper. El valor es la ruta
# de la voz dentro de rhasspy/piper-voices.
PIPER_VOICES = {
    "en": "en/en_US/lessac/medium/en_US-lessac-medium",
    "es": "es/es_MX/ald/medium/es_MX-ald-medium",
    "fr": "fr/fr_FR/siwis/medium/fr_FR-siwis-medium",
    "de": "de/de_DE/thorsten/medium/de_DE-thorsten-medium",
    "it": "it/it_IT/paola/medium/it_IT-paola-medium",
    "pt": "pt/pt_BR/faber/medium/pt_BR-faber-medium",
    "nl": "nl/nl_NL/mls_7432/low/nl_NL-mls_7432-low",
    "pl": "pl/pl_PL/darkman/medium/pl_PL-darkman-medium",
    "ru": "ru/ru_RU/dmitri/medium/ru_RU-dmitri-medium",
    "tr": "tr/tr_TR/dfki/medium/tr_TR-dfki-medium",
    "zh": "zh/zh_CN/huayan/medium/zh_CN-huayan-medium",
}


def piper_voice_path(lang: str) -> str:
    """Ruta de la voz dentro del repositorio de Piper."""
    if lang not in PIPER_VOICES:
        disponibles = ", ".join(sorted(PIPER_VOICES))
        raise SystemExit(
            f"No tengo voz Piper para el idioma {lang!r}.\n"
            f"Disponibles: {disponibles}\n"
            "Para anadir una, busca en https://huggingface.co/rhasspy/"
            "piper-voices y agrega la ruta a PIPER_VOICES en config.py."
        )
    return PIPER_VOICES[lang]


def piper_voice_name(lang: str) -> str:
    return piper_voice_path(lang).rsplit("/", 1)[-1]


def mt_model_dir(source: str, target: str) -> Path:
    return MODELS_DIR / f"opus-mt-{source}-{target}-ct2"


def hf_mt_model(source: str, target: str) -> str:
    """Modelo de HuggingFace para el par. No todos los pares existen: los que
    faltan suelen cubrirse via ingles (es->en->de), pero eso encadenaria dos
    traducciones y aqui no se hace."""
    return f"Helsinki-NLP/opus-mt-{source}-{target}"

# --- Audio -----------------------------------------------------------------
# Silero VAD v5 exige exactamente 512 muestras por frame a 16 kHz.
SAMPLE_RATE = 16_000
FRAME_SAMPLES = 512
FRAME_MS = FRAME_SAMPLES * 1000 // SAMPLE_RATE  # 32 ms


@dataclass
class VADConfig:
    model_path: Path = MODELS_DIR / "silero_vad.onnx"
    # [TUNE] Subelo si el ruido de fondo dispara falsos positivos.
    threshold: float = 0.5
    # Descarta rafagas cortas (toses, golpes de teclado).
    min_speech_ms: int = 250
    # Corta a la fuerza para que Whisper no reciba audio interminable.
    max_utterance_ms: int = 8_000
    # Audio capturado ANTES de que el VAD dispare, para no comerte la primera
    # silaba. Sin esto "Hola" se convierte en "ola".
    pre_roll_ms: int = 300

    # --- Turn-taking especulativo -----------------------------------------
    # En vez de esperar el silencio completo para arrancar el STT, cerramos el
    # turno "en blando" mucho antes y lanzamos la transcripcion de fondo. Si
    # resultaste estar solo tomando aire, reabrimos el turno y descartamos.
    speculative: bool = True

    # [TUNE] Cierre en blando -> arranca el STT especulativo.
    # La referencia de HF usa 64 ms, pero ellos tienen GPU: cada especulacion
    # fallida les sale gratis. En CPU una especulacion desperdiciada te roba
    # nucleos, asi que 192 ms queda por encima de las pausas entre palabras
    # y aun asi te ahorra ~200 ms.
    soft_silence_ms: int = 192

    # [TUNE] Commit definitivo. Este es el silencio que realmente esperas.
    hard_silence_ms: int = 400

    # Habla sostenida necesaria para reabrir un turno cerrado en blando.
    # Sin esto, cualquier chasquido reabre el turno.
    min_speech_continuation_ms: int = 192

    # [TUNE] No especules sobre fragmentos cortos: el STT costaria mas de lo
    # que ahorra y la probabilidad de reapertura es alta. A 700 ms se quedaban
    # fuera demasiados turnos cortos (medido: 3 de 8 no especulaban); 400 ms
    # deja pasar la frase corta tipica sin especular sobre monosilabos.
    min_speculative_ms: int = 400

    # Tope de especulaciones por turno. Acota el desperdicio de CPU cuando
    # hablas entrecortado.
    max_speculations_per_turn: int = 2

    # --- Subtitulos parciales ----------------------------------------------
    # Texto provisional mientras sigues hablando, sin esperar a que cierres la
    # frase. SOLO subtitulos: nunca se sintetizan. Un parcial se corrige con
    # el siguiente, y oir la voz repetirse y rectificarse a media frase es
    # peor que esperar.
    #
    # Desactivado por defecto porque NO es gratis: un parcial ocupa el mismo
    # worker de STT que necesita el commit, asi que si el commit llega con un
    # parcial en vuelo, espera a que termine. Medido, el STT cuesta ~825 ms
    # con `base`, y ese es el retraso maximo que puede sumar al turno final.
    partials: bool = False

    # [TUNE] Cada cuanto habla acumulada se emite un parcial. NO puede ser
    # menor que lo que tarda una transcripcion o la cola crece sin limite:
    # el STT cuesta lo mismo (coste fijo del encoder de 30 s) sin importar
    # cuanto audio le des. Suelo medido: ~500 ms con tiny, ~825 ms con base.
    partial_interval_ms: int = 1500


@dataclass
class STTConfig:
    # [TUNE] Motor de STT:
    #   "faster-whisper" (default) CTranslate2. Robusto y bien optimizado,
    #       pero su encoder procesa SIEMPRE una ventana de 30 s: medido en
    #       un i7-8550U, 1 s de audio cuesta lo mismo que 8 s (~790 ms).
    #       Ese coste fijo es el suelo de latencia del pipeline.
    #   "whispercpp"     pywhispercpp. Mas lento a contexto completo
    #       (~1135 ms), pero es el unico que expone `audio_ctx` para
    #       recortar la ventana del encoder. Con audio_ctx=512 baja a
    #       ~630 ms sin perder calidad. Requiere: pip install pywhispercpp
    backend: str = "faster-whisper"

    # [TUNE] Solo para backend="whispercpp". 0 = ventana completa (1500).
    # Relacion: segundos_visibles = audio_ctx / 50. DEBE cubrir
    # VADConfig.max_utterance_ms o los turnos largos se truncan en silencio.
    #
    # AVISO: 512 se valido contra habla SINTETIZADA con Piper (limpia,
    # articulacion uniforme, sin ruido) y ahi no perdia calidad. Contra un
    # microfono real la transcripcion SI se degrada de forma notoria. Recortar
    # el encoder le quita al modelo justo el margen que necesita con audio
    # sucio. Si usas este backend, sube audio_ctx hasta que la calidad
    # aguante -- pero por encima de ~768 ya es mas lento que faster-whisper y
    # deja de tener sentido.
    audio_ctx: int = 512

    # [TUNE] tiny | base | small. En CPU arranca con base.
    model_size: str = "base"
    compute_type: str = "int8"
    # [TUNE] Deja 2 nucleos libres para el resto del pipeline.
    cpu_threads: int = 4
    # beam_size=1 (greedy) es ~2x mas rapido que 5 con un costo bajo de WER.
    beam_size: int = 1
    language: str = "es"
    # Carpeta de cache de faster-whisper. None = cache global de HuggingFace.
    download_root: Path | None = None

    # [TUNE] Vocabulario de dominio sugerido al decoder. Whisper tiende a
    # producir los terminos del prompt cuando el audio se les parece. Sin
    # esto, "SPFx" sale transcrito como "PFA X" y el glosario NO puede
    # arreglarlo: solo protege terminos que el STT ya escribio bien.
    # Se rellena solo desde glossary.txt; None lo desactiva.
    initial_prompt: str | None = None
    # [TUNE] Desactivado por defecto: el coste en latencia esta MEDIDO
    # (+130 ms en una frase larga) y el beneficio NO esta demostrado con voz
    # real -- el banco sintetico no sirve aqui, porque Piper tampoco sabe
    # pronunciar "SPFx". Activalo con --stt-prompt y compara con tu voz.
    use_prompt: bool = False
    # Tope de caracteres del prompt. Uno largo se come contexto del decoder y
    # aumenta el riesgo de que alucine terminos que nadie dijo.
    max_prompt_chars: int = 200

    # --- Anti-alucinacion ---------------------------------------------------
    # Whisper entra en bucles repitiendo una palabra cuando le llega audio sin
    # voz clara (ruido de fondo, ventilador, musica). Tres defensas, de mas
    # barata a mas cara:
    #
    # 1) [TUNE] Prohibe repetir n-gramas dentro de una misma transcripcion.
    #    Corta el bucle durante el decode, sin reintentos: coste ~0 ms.
    #    3 es seguro para habla natural; 2 empieza a romper repeticiones
    #    legitimas ("no, no, no").
    no_repeat_ngram_size: int = 3
    # 2) Penaliza suavemente repetir tokens ya emitidos. Tambien coste ~0 ms.
    repetition_penalty: float = 1.1
    # 3) [TUNE] Escalera de temperaturas. faster-whisper detecta el bucle por
    #    compression_ratio y reintenta con la siguiente temperatura -- pero
    #    solo si esto es una LISTA. Con un escalar la deteccion queda
    #    desconectada y el bucle se devuelve tal cual.
    #    Solo se pagan decodes extra cuando la salida ya salio repetitiva,
    #    asi que el turno normal no cuesta nada. Escalera corta para acotar
    #    el peor caso en CPU: 3 intentos, no los 6 del default.
    temperatures: tuple[float, ...] = (0.0, 0.2, 0.4)


@dataclass
class MTConfig:
    model_dir: Path = MODELS_DIR / "opus-mt-es-en-ct2"
    intra_threads: int = 2
    beam_size: int = 1
    max_input_length: int = 512


@dataclass
class TTSConfig:
    onnx_path: Path = MODELS_DIR / "piper" / "en_US-lessac-medium.onnx"
    config_path: Path = MODELS_DIR / "piper" / "en_US-lessac-medium.onnx.json"
    # [TUNE] 1.0 = velocidad natural. Valores <1 aceleran el habla y recortan
    # el tiempo total del turno, a costa de naturalidad.
    length_scale: float | None = None


@dataclass
class RoutingConfig:
    """Como entra y sale el audio.

    modo 'call'     -> el TTS va al cable virtual (VB-CABLE) y de ahi a Zoom.
    modo 'inperson' -> el TTS va a los parlantes fisicos, para que tu
                       interlocutor lo escuche directamente.
    """

    # [TUNE] Par de idiomas. `source` es lo que hablas tu; `target`, lo que sale
    # por el cable o los parlantes. La direccion entrante usa el par invertido.
    # Ver PIPER_VOICES para los idiomas con voz disponible.
    source_lang: str = "es"
    target_lang: str = "en"

    mode: str = "call"
    # Subcadena del nombre del dispositivo. None = dispositivo por defecto.
    # Corre `python main.py --list-devices` para ver los nombres exactos.
    input_device: str | None = None
    output_device: str | None = None
    # Half-duplex: silencia el microfono mientras el TTS suena. En modo
    # 'inperson' es OBLIGATORIO o entras en bucle de eco. En 'call' con
    # audifonos puedes desactivarlo.
    half_duplex: bool = True
    # Margen extra de mute antes y despues de reproducir.
    gate_margin_ms: int = 200

    # [TUNE] Cancelacion de eco acustico. Al activarla, el gate half-duplex
    # de la direccion saliente se APAGA: ese es el proposito -- poder hablar
    # mientras la traduccion suena, en vez de que el microfono se descarte.
    #
    # Desactivada por defecto. El cancelador es propio (ver aec.py: ninguna
    # libreria de AEC compila en Windows sin toolchain de C) y da 22 dB de
    # ERLE con eco sintetico. Una sala real, con un altavoz que satura y un
    # camino acustico que cambia al moverte, es bastante mas dura que eso.
    # Si al activarla oyes que se traduce a si mismo, vuelve al gate.
    aec_enabled: bool = False

    # [TUNE] Latencia pedida al buffer de salida: "low" | "high".
    # Medido en este equipo, con la voz Piper a 22050 Hz:
    #     MME          high  183 ms   <- lo que se usaba por defecto
    #     MME          low    91 ms
    #     DirectSound  low   120 ms
    #     WASAPI       low    25 ms
    # Es latencia REAL: el sonido sale del altavoz ese tiempo despues de que
    # el pipeline escriba el primer chunk. Bajarla acerca el limite de
    # underrun (cortes); si oyes chasquidos, pon "high".
    output_latency: str = "low"

    # --- Direccion entrante EN->ES (opcional, solo modo 'call') -----------
    # Indice o subcadena del dispositivo de captura LOOPBACK (WASAPI) donde
    # se reproduce el audio del otro participante (ej. lo que Zoom te manda).
    # None = la direccion entrante esta desactivada por completo.
    loopback_device: str | None = None
    # Indice o subcadena de donde debe sonar el TTS en español (tus
    # audifonos). None = dispositivo de salida por defecto del sistema.
    incoming_output_device: str | None = None
    # [TUNE] Si el CPU se satura con ambos hablando casi a la vez, desactiva
    # esto (--no-incoming-tts) y te quedas solo con subtitulos para la
    # direccion entrante.
    incoming_tts_enabled: bool = True


@dataclass
class AppConfig:
    vad: VADConfig = field(default_factory=VADConfig)

    # --- Direccion "out": ES -> EN (tu voz, mic -> cable/parlantes) --------
    stt: STTConfig = field(default_factory=STTConfig)
    mt: MTConfig = field(default_factory=MTConfig)
    tts: TTSConfig = field(default_factory=TTSConfig)

    # --- Direccion "in": EN -> ES (el otro participante, loopback) ---------
    # Mismas clases que arriba, solo que apuntando al modelo/voz opuestos.
    stt_in: STTConfig = field(default_factory=lambda: STTConfig(language="en"))
    mt_in: MTConfig = field(
        default_factory=lambda: MTConfig(model_dir=MODELS_DIR / "opus-mt-en-es-ct2")
    )
    # Voz Piper es_MX-ald-medium: calidad "medium" para paridad de latencia
    # con la voz en ingles. Si ya no esta disponible en el repo, revisa
    # https://huggingface.co/rhasspy/piper-voices/tree/main/es y actualiza
    # esta ruta (y la de setup_models.py).
    tts_in: TTSConfig = field(
        default_factory=lambda: TTSConfig(
            onnx_path=MODELS_DIR / "piper" / "es_MX-ald-medium.onnx",
            config_path=MODELS_DIR / "piper" / "es_MX-ald-medium.onnx.json",
        )
    )

    routing: RoutingConfig = field(default_factory=RoutingConfig)
    # Imprime la tabla de latencias por turno.
    show_timings: bool = True

    def apply_languages(self) -> None:
        """Propaga el par de idiomas a los motores.

        Un idioma toca tres sitios: el que se le declara a Whisper, la carpeta
        del modelo Opus-MT y la voz de Piper. Centralizarlo aqui evita el fallo
        clasico de cambiar dos de los tres y quedarse traduciendo al idioma
        correcto con la voz equivocada.

        Idempotente: se puede llamar tras cargar la configuracion y otra vez
        tras aplicar las banderas.
        """
        src = self.routing.source_lang
        tgt = self.routing.target_lang
        if src == tgt:
            raise SystemExit(
                f"El idioma de origen y el de destino son el mismo ({src!r}). "
                "No habria nada que traducir."
            )

        self.stt.language = src
        self.stt_in.language = tgt

        self.mt.model_dir = mt_model_dir(src, tgt)
        self.mt_in.model_dir = mt_model_dir(tgt, src)

        # La direccion saliente habla en el idioma de destino; la entrante, en
        # el de origen. Se mutan las rutas en vez de reemplazar el TTSConfig
        # para no perder ajustes como length_scale.
        piper = MODELS_DIR / "piper"
        salida = piper_voice_name(tgt)
        entrada = piper_voice_name(src)
        self.tts.onnx_path = piper / f"{salida}.onnx"
        self.tts.config_path = piper / f"{salida}.onnx.json"
        self.tts_in.onnx_path = piper / f"{entrada}.onnx"
        self.tts_in.config_path = piper / f"{entrada}.onnx.json"
