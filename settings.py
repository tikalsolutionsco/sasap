"""Persistencia de configuracion.

Sin esto cada arranque exige reescribir media docena de banderas, y en la
practica eso hace que se prueben configuraciones distintas de las que uno
cree estar probando.

Precedencia, de menor a mayor:

    valores por defecto de config.py  <  archivo guardado  <  banderas CLI

El archivo vive en %APPDATA%\\Traslate\\config.json (o ~/.traslate/config.json
fuera de Windows). Es JSON legible y editable a mano a proposito: es la via
para desactivar algo que se guardo activado, porque las banderas de tipo
--no-gate solo saben encender o apagar en un sentido.

Solo se guardan los ajustes que el usuario elige. Las rutas a modelos NO se
persisten: dependen de donde este instalado el proyecto, y un config.json
copiado entre maquinas apuntaria a carpetas que no existen.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

from config import AppConfig

log = logging.getLogger(__name__)

SCHEMA_VERSION = 1

# Lista blanca por seccion. Anadir un campo aqui basta para que se persista;
# lo que no este listado se queda en el default de config.py.
PERSISTED: dict[str, tuple[str, ...]] = {
    "routing": (
        "source_lang",
        "target_lang",
        "mode",
        "input_device",
        "output_device",
        "loopback_device",
        "incoming_output_device",
        "half_duplex",
        "gate_margin_ms",
        "incoming_tts_enabled",
        "output_latency",
        "aec_enabled",
    ),
    "vad": (
        "threshold",
        "min_speech_ms",
        "max_utterance_ms",
        "pre_roll_ms",
        "speculative",
        "soft_silence_ms",
        "hard_silence_ms",
        "min_speech_continuation_ms",
        "min_speculative_ms",
        "max_speculations_per_turn",
        "partials",
        "partial_interval_ms",
    ),
    "stt": (
        "backend",
        "audio_ctx",
        "model_size",
        "compute_type",
        "cpu_threads",
        "beam_size",
        "use_prompt",
        "max_prompt_chars",
        "no_repeat_ngram_size",
        "repetition_penalty",
    ),
}

# Ajustes del STT que valen para ambas direcciones. `language` NO esta aqui:
# es lo unico que distingue stt de stt_in.
MIRRORED_TO_STT_IN = (
    "backend", "audio_ctx", "model_size", "compute_type", "cpu_threads",
    "beam_size", "use_prompt", "max_prompt_chars", "no_repeat_ngram_size",
    "repetition_penalty",
)


def default_path() -> Path:
    appdata = os.environ.get("APPDATA")
    base = Path(appdata) / "Traslate" if appdata else Path.home() / ".traslate"
    return base / "config.json"


def to_dict(cfg: AppConfig) -> dict[str, Any]:
    data: dict[str, Any] = {"version": SCHEMA_VERSION}
    for section, fields in PERSISTED.items():
        obj = getattr(cfg, section)
        data[section] = {f: getattr(obj, f) for f in fields}
    data["show_timings"] = cfg.show_timings
    return data


def load_into(cfg: AppConfig, path: Path | None = None) -> Path | None:
    """Aplica el archivo guardado sobre `cfg`. Devuelve la ruta usada, o None.

    Un archivo corrupto no debe impedir arrancar: se avisa y se sigue con los
    valores por defecto. Perder los ajustes es molesto; no poder hablar, peor.
    """
    path = path or default_path()
    if not path.exists():
        return None

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        print(f"Aviso: no pude leer {path} ({exc}). Uso los valores por defecto.")
        return None

    version = data.get("version")
    if version != SCHEMA_VERSION:
        print(
            f"Aviso: {path} es de la version {version!r} y esta es la "
            f"{SCHEMA_VERSION}. Ignoro lo que no reconozca."
        )

    for section, fields in PERSISTED.items():
        saved = data.get(section) or {}
        obj = getattr(cfg, section)
        for field, value in saved.items():
            if field not in fields:
                log.debug("Ignoro campo desconocido %s.%s", section, field)
                continue
            setattr(obj, field, value)

    if isinstance(data.get("show_timings"), bool):
        cfg.show_timings = data["show_timings"]

    mirror_stt(cfg)
    # El par de idiomas guardado decide modelo y voz: hay que propagarlo antes
    # de que nadie construya un motor con las rutas por defecto.
    cfg.apply_languages()
    return path


def mirror_stt(cfg: AppConfig) -> None:
    """Propaga a la direccion entrante los ajustes de STT que comparten.

    stt_in existe para traducir al otro participante, pero su modelo, hilos y
    backend son los mismos: son propiedades de la maquina, no del idioma.
    """
    for field in MIRRORED_TO_STT_IN:
        setattr(cfg.stt_in, field, getattr(cfg.stt, field))


def save(cfg: AppConfig, path: Path | None = None) -> Path:
    path = path or default_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    # Escritura atomica: un corte a medias dejaria un JSON truncado que el
    # siguiente arranque no podria leer.
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps(to_dict(cfg), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)
    return path
