"""Punto de entrada del PoC.

    python main.py --list-devices
    python main.py --mode call     --output "CABLE Input"
    python main.py --mode inperson --output "Altavoces"
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import sounddevice as sd

import settings
from config import AppConfig


def list_devices() -> None:
    print(f"{'idx':>4}  {'in':>3} {'out':>3}  {'sr':>6}  nombre")
    print("-" * 76)
    for idx, dev in enumerate(sd.query_devices()):
        api = sd.query_hostapis(dev["hostapi"])["name"]
        print(
            f"{idx:>4}  {dev['max_input_channels']:>3} "
            f"{dev['max_output_channels']:>3}  "
            f"{int(dev['default_samplerate']):>6}  {dev['name']}  [{api}]"
        )

    print("\nDispositivos de captura LOOPBACK (para --loopback, direccion EN->ES):")
    try:
        import pyaudiowpatch as pyaudio

        pa = pyaudio.PyAudio()
        try:
            found = list(pa.get_loopback_device_info_generator())
            if not found:
                print("  ninguno detectado")
            for d in found:
                print(f"  [{d['index']}] {d['name']}  ({int(d['defaultSampleRate'])} Hz)")
        finally:
            pa.terminate()
    except ImportError:
        print("  instala PyAudioWPatch para listarlos:  pip install PyAudioWPatch")

    print(
        "\nModo 'call':     --output debe ser 'CABLE Input (VB-Audio Virtual Cable)'\n"
        "                 y en Zoom/Meet eliges 'CABLE Output' como microfono.\n"
        "Modo 'inperson': --output son tus parlantes fisicos.\n"
        "--loopback:      dispositivo de reproduccion donde suena el otro\n"
        "                 participante (normalmente tus audifonos). Activa\n"
        "                 la direccion EN->ES."
    )


def resolve_device(name: str | None, want_input: bool) -> int | None:
    """Acepta un indice, un nombre exacto o una subcadena."""
    if name is None:
        return None
    if name.isdigit():
        return int(name)

    key = "max_input_channels" if want_input else "max_output_channels"
    matches = [
        (i, d)
        for i, d in enumerate(sd.query_devices())
        if name.lower() in d["name"].lower() and d[key] > 0
    ]
    if not matches:
        # Con configuracion guardada esto pasa al desenchufar unos auriculares
        # o cambiar de docking: el nombre guardado deja de existir. Decir que
        # hacer, no solo que fallo.
        sys.exit(
            f"No encontre un dispositivo de "
            f"{'entrada' if want_input else 'salida'} que contenga '{name}'.\n\n"
            f"Puede que lo hayas desconectado, o que cambiara de nombre.\n"
            f"  python main.py --list-devices        ver los disponibles\n"
            f"  python main.py --show-config         ver lo que hay guardado\n"
            f"  python main.py --save-config ...     guardar el nombre nuevo"
        )

    # Un mismo altavoz aparece bajo varias APIs de audio, y MME sale primero
    # en la enumeracion. Medido en este equipo con la voz Piper: MME 183 ms
    # de latencia de salida, WASAPI 25 ms. Coger la primera coincidencia
    # elegia siempre la peor.
    def api_de(i: int) -> str:
        return sd.query_hostapis(sd.query_devices(i)["hostapi"])["name"]

    preferidos = [m for m in matches if "WASAPI" in api_de(m[0])]
    elegido = (preferidos or matches)[0]

    if len(matches) > 1:
        print(f"Aviso: '{name}' coincide con {len(matches)} dispositivos, uso [{elegido[0]}]:")
        for i, d in matches:
            marca = " <-" if i == elegido[0] else "  "
            print(f"   [{i}] {d['name']}  [{api_de(i)}]{marca}")
    return elegido[0]


def physical_name(device_name: str) -> str:
    """Nombre del aparato, sin la API de audio ni los adornos del driver.

    El mismo altavoz aparece como '[4] Altavoz (Conexant ISST Audio)' bajo MME
    y '[10] Altavoz (Conexant ISST Audio)' bajo WASAPI, y como
    'Altavoz (Conexant ISST Audio) [Loopback]' en PyAudioWPatch. Comparar
    indices no detecta que son el mismo aparato; comparar este nombre si.
    """
    limpio = device_name.lower().replace("[loopback]", "")
    return " ".join(limpio.split())


def check_no_feedback_loop(cfg: AppConfig, out_dev: int | None) -> None:
    """Impide que la salida traducida alimente a la captura loopback.

    Si el TTS saliente suena por el mismo aparato que --loopback escucha, el
    sistema se traduce a si mismo en bucle: verificado en pruebas, el ingles
    que acababa de sintetizar volvia a entrar y salia otra vez en español.

    El gate half-duplex NO cubre este caso. `gate_in` silencia la captura
    loopback mientras suena el TTS *entrante*; el saliente es otra direccion
    y otro gate, y ninguno de los dos vigila al otro.

    En uso normal no ocurre -- la salida va al cable virtual y el loopback
    escucha los audifonos -- pero apuntarlos al mismo sitio es un error facil
    de cometer y hasta ahora era silencioso.
    """
    if cfg.routing.loopback_device is None or out_dev is None:
        return

    salida = physical_name(sd.query_devices(out_dev)["name"])
    pedido = cfg.routing.loopback_device.strip().lower()

    try:
        import pyaudiowpatch as pyaudio
    except ImportError:
        return

    pa = pyaudio.PyAudio()
    try:
        candidatos = list(pa.get_loopback_device_info_generator())
    finally:
        pa.terminate()

    if pedido.isdigit():
        elegido = next((c for c in candidatos if c["index"] == int(pedido)), None)
    else:
        elegido = next((c for c in candidatos if pedido in c["name"].lower()), None)
    if elegido is None:
        return  # loopback.py dara un error mas claro que el que daria yo aqui

    if physical_name(elegido["name"]) == salida:
        sys.exit(
            f"El audio traducido saldria por '{sd.query_devices(out_dev)['name']}' y "
            f"--loopback escucha ese MISMO aparato.\n"
            f"El sistema se traduciria a si mismo en bucle.\n\n"
            f"En videollamada: --output debe ser el cable virtual "
            f"('CABLE Input') y --loopback tus audifonos.\n"
            f"Son dispositivos distintos a proposito: uno va a Zoom, el otro "
            f"escucha lo que Zoom te manda."
        )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="PoC traductor de voz ES<->EN")
    p.add_argument("--list-devices", action="store_true", help="lista los dispositivos y sale")
    p.add_argument(
        "--mode",
        choices=["call", "inperson"],
        default=None,
        help="call | inperson (default: lo guardado, o call)",
    )
    p.add_argument("--input", dest="input_device", help="indice o nombre del microfono")
    p.add_argument("--output", dest="output_device", help="indice o nombre de la salida")
    p.add_argument("--model", default=None, help="tiny | base | small (default: base)")
    p.add_argument("--threads", type=int, default=None, help="hilos de CPU para Whisper")
    p.add_argument("--silence", type=int, default=None, help="ms de silencio para el commit (hard)")
    p.add_argument("--soft-silence", type=int, default=None, help="ms de silencio para el cierre en blando")
    p.add_argument("--no-speculative", action="store_true", help="desactiva el turn-taking especulativo")
    p.add_argument(
        "--vad-threshold",
        type=float,
        default=None,
        help="umbral del VAD, 0.0-1.0 (default 0.5). Subelo a 0.6-0.7 si el "
        "ruido de fondo abre turnos y Whisper alucina",
    )
    p.add_argument(
        "--min-speech",
        type=int,
        default=None,
        help="ms de habla continua para abrir un turno (default 250). Subelo "
        "para filtrar golpes y rafagas cortas",
    )
    p.add_argument("--no-gate", action="store_true", help="desactiva el half-duplex")
    p.add_argument(
        "--loopback",
        dest="loopback",
        default=None,
        help="indice o nombre/subcadena del dispositivo de captura loopback; "
        "activa la direccion entrante EN->ES",
    )
    p.add_argument(
        "--incoming-output",
        dest="incoming_output_device",
        default=None,
        help="indice o nombre del dispositivo donde suena el TTS en español "
        "(default: salida por defecto del sistema)",
    )
    p.add_argument(
        "--no-incoming-tts",
        action="store_true",
        help="desactiva el TTS de la direccion entrante (deja solo subtitulos)",
    )
    p.add_argument(
        "--stt-backend",
        choices=["faster-whisper", "whispercpp"],
        default=None,
        help="motor de STT. 'whispercpp' permite recortar la ventana del "
        "encoder con --audio-ctx (mas rapido); 'faster-whisper' es el default",
    )
    p.add_argument(
        "--audio-ctx",
        type=int,
        default=None,
        help="solo con --stt-backend whispercpp: tamaño de la ventana del "
        "encoder. 0 = completa. segundos_visibles = audio-ctx / 50",
    )
    p.add_argument(
        "--stt-prompt",
        action="store_true",
        help="siembra el decoder del STT con los terminos de glossary.txt. "
        "Puede mejorar siglas como SPFx, pero cuesta latencia: compara con tu voz",
    )
    p.add_argument(
        "--save-config",
        action="store_true",
        help="guarda estos ajustes y sal. Los siguientes arranques no "
        "necesitaran repetir las banderas",
    )
    p.add_argument(
        "--config",
        dest="config_path",
        default=None,
        help="ruta alternativa del archivo de configuracion",
    )
    p.add_argument(
        "--no-config",
        action="store_true",
        help="ignora el archivo guardado y usa solo los valores por defecto",
    )
    p.add_argument(
        "--show-config",
        action="store_true",
        help="imprime los ajustes efectivos y sal",
    )
    p.add_argument(
        "--aec",
        action="store_true",
        help="activa la cancelacion de eco y APAGA el gate half-duplex de "
        "salida: permite hablar mientras la traduccion suena. Experimental",
    )
    p.add_argument(
        "--gui",
        action="store_true",
        help="abre la ventana con subtitulos en vivo, niveles y latencias",
    )
    p.add_argument(
        "--partials",
        action="store_true",
        help="muestra traduccion provisional mientras hablas (solo subtitulos, "
        "nunca voz). Puede retrasar el turno final: comparte el worker de STT",
    )
    p.add_argument(
        "--source",
        default=None,
        help="idioma que hablas tu (es, en, fr, de, it, pt, ...). Default: es",
    )
    p.add_argument(
        "--target",
        default=None,
        help="idioma al que se traduce. Default: en",
    )
    p.add_argument("--verbose", action="store_true")
    return p


def main() -> None:
    args = build_parser().parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )

    if args.list_devices:
        list_devices()
        return

    cfg = AppConfig()

    # Precedencia: defaults de config.py < archivo guardado < banderas CLI.
    # Por eso el archivo se carga ANTES de aplicar args, y por eso las
    # banderas con valor tienen default None: hay que poder distinguir
    # "no la pasaste" de "la pasaste con el mismo valor que el default".
    config_path = Path(args.config_path) if args.config_path else None
    loaded_from = None if args.no_config else settings.load_into(cfg, config_path)

    if args.mode:
        cfg.routing.mode = args.mode
    if args.model:
        cfg.stt.model_size = args.model
    if args.threads:
        cfg.stt.cpu_threads = args.threads
    if args.silence:
        cfg.vad.hard_silence_ms = args.silence
    if args.soft_silence:
        cfg.vad.soft_silence_ms = args.soft_silence
    if args.no_speculative:
        cfg.vad.speculative = False
    if args.vad_threshold is not None:
        if not 0.0 <= args.vad_threshold <= 1.0:
            sys.exit(f"--vad-threshold debe estar entre 0.0 y 1.0 (diste {args.vad_threshold}).")
        cfg.vad.threshold = args.vad_threshold
    if args.min_speech is not None:
        cfg.vad.min_speech_ms = args.min_speech
    if args.source:
        cfg.routing.source_lang = args.source.lower()
    if args.target:
        cfg.routing.target_lang = args.target.lower()
    # Despues de las banderas y del archivo: el par de idiomas decide el modelo
    # de traduccion y la voz, y ambos pueden venir de cualquiera de los dos.
    cfg.apply_languages()

    if args.partials:
        cfg.vad.partials = True
    if args.aec:
        # El AEC sustituye al gate, no lo acompaña: con el gate puesto, el
        # microfono se descarta mientras suena el TTS y el cancelador nunca
        # llega a ver el eco que deberia restar.
        cfg.routing.aec_enabled = True
        cfg.routing.half_duplex = False
        print("AEC activado: el gate half-duplex queda apagado y podras hablar")
        print("mientras suena la traduccion. Es experimental -- da 22 dB de ERLE")
        print("con eco sintetico, pero una sala real es mas dura. Si oyes que se")
        print("traduce a si mismo, quita --aec y vuelve al gate.")
        print()
    if args.stt_prompt:
        cfg.stt.use_prompt = cfg.stt_in.use_prompt = True
    if args.stt_backend:
        cfg.stt.backend = cfg.stt_in.backend = args.stt_backend
    if args.audio_ctx is not None:
        cfg.stt.audio_ctx = cfg.stt_in.audio_ctx = args.audio_ctx

    # El encoder recortado solo "ve" audio_ctx/50 segundos. Si eso no cubre
    # el turno mas largo que el VAD puede entregar, la cola de la frase se
    # transcribe como silencio: rapido y equivocado, que es peor que lento.
    if cfg.stt.backend == "whispercpp" and cfg.stt.audio_ctx > 0:
        visible_ms = cfg.stt.audio_ctx * 20  # 1500 ctx <-> 30_000 ms
        if visible_ms < cfg.vad.max_utterance_ms:
            sys.exit(
                f"--audio-ctx {cfg.stt.audio_ctx} solo cubre {visible_ms/1000:.1f}s, "
                f"pero un turno puede durar hasta {cfg.vad.max_utterance_ms/1000:.1f}s "
                f"(VADConfig.max_utterance_ms).\n"
                f"Los turnos largos se truncarian sin aviso. Usa "
                f"--audio-ctx {-(-cfg.vad.max_utterance_ms // 20)} o mas, "
                f"o baja max_utterance_ms en config.py."
            )

    if cfg.vad.soft_silence_ms >= cfg.vad.hard_silence_ms:
        sys.exit(
            "El cierre en blando debe ser menor que el commit "
            f"({cfg.vad.soft_silence_ms} >= {cfg.vad.hard_silence_ms} ms). "
            "Sin margen entre ambos, la especulacion no ahorra nada."
        )

    # En presencial el parlante realimenta el microfono siempre. Permitimos
    # apagar el gate solo en modo llamada, donde asumimos audifonos.
    if args.no_gate and cfg.routing.mode == "inperson":
        print("Aviso: --no-gate en modo presencial provoca bucle de eco. Lo ignoro.")
    elif args.no_gate:
        cfg.routing.half_duplex = False

    if args.loopback and cfg.routing.mode == "inperson":
        sys.exit(
            "--loopback solo aplica al modo 'call' (necesita un segundo par "
            "STT/MT para el otro participante, capturado del audio del "
            "sistema; en modo presencial no hay tal audio separado)."
        )
    if args.loopback:
        cfg.routing.loopback_device = args.loopback
    if args.no_incoming_tts:
        cfg.routing.incoming_tts_enabled = False

    # Se guarda el NOMBRE, no el indice: los indices cambian al conectar o
    # desconectar cualquier dispositivo, y un config.json con indices dejaria
    # de valer en cuanto enchufes unos auriculares.
    if args.input_device:
        cfg.routing.input_device = args.input_device
    if args.output_device:
        cfg.routing.output_device = args.output_device
    if args.incoming_output_device:
        cfg.routing.incoming_output_device = args.incoming_output_device

    settings.mirror_stt(cfg)

    if args.show_config:
        origen = loaded_from or "(ninguno: valores por defecto)"
        print(f"Archivo: {origen}")
        print()
        print(json.dumps(settings.to_dict(cfg), indent=2, ensure_ascii=False))
        return

    if args.save_config:
        destino = settings.save(cfg, config_path)
        print(f"Ajustes guardados en {destino}")
        print("A partir de ahora basta con:  python main.py")
        return

    if not cfg.vad.model_path.exists():
        sys.exit("Faltan los modelos. Corre primero:  python setup_models.py")

    par = f"{cfg.routing.source_lang}->{cfg.routing.target_lang}"
    receta = (
        f"  python setup_models.py --source {cfg.routing.source_lang}"
        f" --target {cfg.routing.target_lang}"
    )
    if not (cfg.mt.model_dir / "model.bin").exists():
        sys.exit(f"Falta el modelo de traduccion {par}.\n{receta}")
    if not cfg.tts.onnx_path.exists():
        sys.exit(f"Falta la voz de {cfg.routing.target_lang}.\n{receta}")

    if cfg.routing.loopback_device is not None:
        if not (cfg.mt_in.model_dir / "model.bin").exists():
            sys.exit(
                "Falta el modelo EN->ES. Corre primero:  python setup_models.py"
            )
        if cfg.routing.incoming_tts_enabled and not cfg.tts_in.onnx_path.exists():
            sys.exit(
                "Falta la voz Piper en español. Corre primero:  "
                "python setup_models.py  (o usa --no-incoming-tts)"
            )

    if loaded_from:
        print(f"Configuracion cargada de {loaded_from}")
    elif not args.no_config:
        # Primer arranque: va a funcionar con los valores por defecto, pero
        # sin saber cuales son tus dispositivos. Decirlo ahora ahorra una
        # sesion entera preguntandose por que suena por donde no toca.
        print(
            "Sin configuracion guardada: uso los valores por defecto.\n"
            "Para no repetir banderas en cada arranque:\n"
            "  python main.py --save-config --mode inperson "
            '--input "Microfono" --output "Altavoz"\n'
        )

    in_dev = resolve_device(cfg.routing.input_device, want_input=True)
    out_dev = resolve_device(cfg.routing.output_device, want_input=False)
    incoming_out_dev = resolve_device(cfg.routing.incoming_output_device, want_input=False)

    if cfg.routing.mode == "call" and out_dev is None:
        print("Aviso: sin --output el audio traducido sale por tu dispositivo por")
        print("       defecto, no por el cable virtual. Zoom no lo va a escuchar.\n")

    check_no_feedback_loop(cfg, out_dev)

    from pipeline import TranslationPipeline

    pipeline = TranslationPipeline(cfg)

    if args.gui:
        import gui

        gui.lanza(
            pipeline,
            config_path=config_path,
            primera_vez=loaded_from is None,
            input_device=in_dev,
            output_device=out_dev,
            incoming_output_device=incoming_out_dev,
        )
        return

    pipeline.run(
        input_device=in_dev,
        output_device=out_dev,
        incoming_output_device=incoming_out_dev,
    )


if __name__ == "__main__":
    main()
