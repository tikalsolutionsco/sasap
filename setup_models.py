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

from config import (
    MODELS_DIR,
    AppConfig,
    STTConfig,
    hf_mt_model,
    piper_voice_name,
    piper_voice_path,
)

SILERO_URL = (
    "https://raw.githubusercontent.com/snakers4/silero-vad/master/"
    "src/silero_vad/data/silero_vad.onnx"
)

PIPER_BASE = "https://huggingface.co/rhasspy/piper-voices/resolve/main"
# Las voces y los modelos ya no son constantes: dependen del par de idiomas
# elegido. Ver config.PIPER_VOICES y config.hf_mt_model().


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


def setup_mt(source: str, target: str, n: int) -> None:
    print(f"[{n}/6] Opus-MT {source}->{target} -> CTranslate2 int8")
    _convert_mt(hf_mt_model(source, target), MODELS_DIR / f"opus-mt-{source}-{target}-ct2")


def setup_piper(lang: str, n: int) -> None:
    nombre = piper_voice_name(lang)
    print(f"[{n}/6] Voz Piper ({lang}: {nombre})")
    destino = MODELS_DIR / "piper"
    download(f"{PIPER_BASE}/{piper_voice_path(lang)}.onnx", destino / f"{nombre}.onnx")
    download(f"{PIPER_BASE}/{piper_voice_path(lang)}.onnx.json",
             destino / f"{nombre}.onnx.json")


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(
        description="Descarga los modelos del par de idiomas elegido"
    )
    p.add_argument("--source", default="es", help="idioma que hablas (default: es)")
    p.add_argument("--target", default="en", help="idioma destino (default: en)")
    args = p.parse_args()
    src, tgt = args.source.lower(), args.target.lower()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    setup_vad()
    setup_whisper()
    # Se descargan AMBOS sentidos: la direccion entrante (--loopback) usa el
    # par invertido, y son pocos MB extra frente a tener que volver a correr
    # esto mas adelante.
    setup_mt(src, tgt, 3)
    setup_piper(tgt, 4)
    setup_mt(tgt, src, 5)
    setup_piper(src, 6)
    print(f"\nTodo listo para {src}->{tgt}. Corre:  python main.py --list-devices")


if __name__ == "__main__":
    main()
