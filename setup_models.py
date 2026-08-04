"""Descarga y prepara todos los modelos. Correr una sola vez.

    python setup_models.py

Descarga ~750 MB en total:
  - Silero VAD  (~2 MB)
  - Whisper base int8 via faster-whisper  (~150 MB)
  - Opus-MT es->en convertido a CTranslate2 int8  (~80 MB)
  - Voz Piper en_US-lessac-medium  (~65 MB)
  - Opus-MT en->es convertido a CTranslate2 int8  (~80 MB) -- direccion EN->ES
  - Voz Piper es_MX-ald-medium  (~65 MB) -- direccion EN->ES

Los dos ultimos solo hacen falta si vas a usar --loopback (traduccion
bidireccional). Si solo usas ES->EN, el script los descarga igual (son
pocos MB extra) para que --loopback funcione sin correr setup_models.py de
nuevo despues.

La conversion de Opus-MT necesita PyTorch. Es el UNICO paso que lo necesita:
puedes desinstalarlo despues y el pipeline sigue funcionando.
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

from config import MODELS_DIR, AppConfig, MTConfig, STTConfig, TTSConfig

SILERO_URL = (
    "https://raw.githubusercontent.com/snakers4/silero-vad/master/"
    "src/silero_vad/data/silero_vad.onnx"
)

PIPER_BASE = "https://huggingface.co/rhasspy/piper-voices/resolve/main"
PIPER_VOICE_EN = "en/en_US/lessac/medium/en_US-lessac-medium"
# Si esta voz ya no esta en el repo, revisa
# https://huggingface.co/rhasspy/piper-voices/tree/main/es y ajusta esto y
# `tts_in` en config.py.
PIPER_VOICE_ES = "es/es_MX/ald/medium/es_MX-ald-medium"

HF_MT_MODEL_ES_EN = "Helsinki-NLP/opus-mt-es-en"
HF_MT_MODEL_EN_ES = "Helsinki-NLP/opus-mt-en-es"


def download(url: str, dest: Path) -> None:
    if dest.exists():
        print(f"  ya existe: {dest.name}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  descargando {dest.name} ...")
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(dest)


def setup_vad() -> None:
    print("[1/6] Silero VAD")
    download(SILERO_URL, MODELS_DIR / "silero_vad.onnx")


def setup_whisper() -> None:
    print("[2/6] Whisper (faster-whisper)")
    from faster_whisper import WhisperModel

    cfg = STTConfig()
    kwargs = {}
    if cfg.download_root is not None:
        kwargs["download_root"] = str(cfg.download_root)
    WhisperModel(cfg.model_size, device="cpu", compute_type=cfg.compute_type, **kwargs)
    print(f"  modelo '{cfg.model_size}' listo en cache")


def _convert_mt(hf_model: str, model_dir: Path) -> None:
    if (model_dir / "model.bin").exists():
        print("  ya convertido")
        return
    try:
        from ctranslate2.converters import TransformersConverter
        from transformers import AutoTokenizer
    except ImportError as exc:
        sys.exit(
            f"  falta una dependencia ({exc.name}).\n"
            "  Instala: pip install transformers sentencepiece "
            "torch --index-url https://download.pytorch.org/whl/cpu"
        )

    print("  convirtiendo (esto tarda 1-2 min y necesita torch)...")
    converter = TransformersConverter(hf_model)
    converter.convert(str(model_dir), quantization="int8", force=True)

    print("  guardando tokenizer junto al modelo...")
    AutoTokenizer.from_pretrained(hf_model).save_pretrained(str(model_dir))


def setup_mt() -> None:
    print("[3/6] Opus-MT es->en -> CTranslate2 int8")
    _convert_mt(HF_MT_MODEL_ES_EN, MTConfig().model_dir)


def setup_mt_in() -> None:
    print("[5/6] Opus-MT en->es -> CTranslate2 int8 (direccion entrante)")
    _convert_mt(HF_MT_MODEL_EN_ES, AppConfig().mt_in.model_dir)


def setup_piper() -> None:
    print("[4/6] Voz Piper (ingles)")
    cfg = TTSConfig()
    download(f"{PIPER_BASE}/{PIPER_VOICE_EN}.onnx", cfg.onnx_path)
    download(f"{PIPER_BASE}/{PIPER_VOICE_EN}.onnx.json", cfg.config_path)


def setup_piper_in() -> None:
    print("[6/6] Voz Piper (español, direccion entrante)")
    cfg = AppConfig().tts_in
    download(f"{PIPER_BASE}/{PIPER_VOICE_ES}.onnx", cfg.onnx_path)
    download(f"{PIPER_BASE}/{PIPER_VOICE_ES}.onnx.json", cfg.config_path)


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    setup_vad()
    setup_whisper()
    setup_mt()
    setup_piper()
    setup_mt_in()
    setup_piper_in()
    print("\nTodo listo. Corre:  python main.py --list-devices")


if __name__ == "__main__":
    main()
