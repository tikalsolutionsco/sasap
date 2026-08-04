"""Pruebas de la persistencia de configuracion.

No necesita microfono ni modelos: solo toca JSON y dataclasses.

    python test_settings.py
"""
import json
import tempfile
from pathlib import Path

import settings
from config import AppConfig

ok = 0


def check(nombre, cond, detalle=""):
    global ok
    print(f"  {'PASS' if cond else 'FAIL'}  {nombre}  {detalle}")
    assert cond, nombre
    ok += 1


tmp = Path(tempfile.mkdtemp(prefix="traslate-test-"))

print("1) ida y vuelta")
cfg = AppConfig()
cfg.routing.mode = "inperson"
cfg.routing.input_device = "Micrófono"
cfg.routing.output_device = "Altavoz"
cfg.vad.threshold = 0.65
cfg.vad.hard_silence_ms = 320
cfg.vad.soft_silence_ms = 64
cfg.stt.model_size = "base"
cfg.stt.cpu_threads = 3

path = settings.save(cfg, tmp / "config.json")
check("el archivo existe", path.exists(), str(path))

limpio = AppConfig()
usado = settings.load_into(limpio, path)
check("devuelve la ruta cargada", usado == path)
check("recupera el modo", limpio.routing.mode == "inperson")
check("recupera acentos sin romperse", limpio.routing.input_device == "Micrófono",
      limpio.routing.input_device)
check("recupera floats", limpio.vad.threshold == 0.65)
check("recupera enteros", limpio.vad.hard_silence_ms == 320)
check("recupera el modelo", limpio.stt.model_size == "base")

print("\n2) lo que NO se guarda")
data = json.loads(path.read_text(encoding="utf-8"))
# Las rutas a modelos dependen de donde este instalado el proyecto: un
# config.json copiado a otra maquina apuntaria a carpetas inexistentes.
check("no persiste rutas de modelos",
      not any("path" in k or "dir" in k for sec in data.values()
              if isinstance(sec, dict) for k in sec),
      str(list(data.keys())))
check("el idioma no se persiste (distingue stt de stt_in)",
      "language" not in data["stt"])

print("\n3) stt_in hereda los ajustes de maquina")
c3 = AppConfig()
c3.stt.model_size = "small"
c3.stt.cpu_threads = 2
settings.mirror_stt(c3)
check("propaga el modelo", c3.stt_in.model_size == "small")
check("propaga los hilos", c3.stt_in.cpu_threads == 2)
check("NO propaga el idioma", c3.stt.language == "es" and c3.stt_in.language == "en",
      f"{c3.stt.language}/{c3.stt_in.language}")

print("\n4) archivos rotos no impiden arrancar")
malo = tmp / "roto.json"
malo.write_text("{esto no es json", encoding="utf-8")
c4 = AppConfig()
check("un JSON corrupto devuelve None", settings.load_into(c4, malo) is None)
check("y deja los valores por defecto", c4.vad.hard_silence_ms == 400,
      str(c4.vad.hard_silence_ms))

ausente = tmp / "no-existe.json"
check("un archivo ausente devuelve None", settings.load_into(AppConfig(), ausente) is None)

print("\n5) campos desconocidos se ignoran, no revientan")
raro = tmp / "raro.json"
raro.write_text(json.dumps({
    "version": settings.SCHEMA_VERSION,
    "vad": {"hard_silence_ms": 555, "campo_inventado": 1},
    "seccion_inventada": {"x": 1},
}), encoding="utf-8")
c5 = AppConfig()
settings.load_into(c5, raro)
check("aplica lo que si conoce", c5.vad.hard_silence_ms == 555)
check("no crea atributos nuevos", not hasattr(c5.vad, "campo_inventado"))

print("\n6) escritura atomica")
c6 = AppConfig()
destino = tmp / "sub" / "dir" / "config.json"
settings.save(c6, destino)
check("crea los directorios que falten", destino.exists())
check("no deja el temporal a medias", not destino.with_suffix(".json.tmp").exists())


print("\n7) deteccion del bucle de realimentacion")
import main as m

# El mismo altavoz aparece bajo varias APIs y con adornos del driver. Comparar
# indices no detecta que son el mismo aparato; physical_name() si.
check("normaliza el sufijo de loopback",
      m.physical_name("Altavoz (Conexant ISST Audio) [Loopback]")
      == m.physical_name("Altavoz (Conexant ISST Audio)"))
check("normaliza mayusculas y espacios sobrantes",
      m.physical_name("  ALTAVOZ   (Conexant)  ") == m.physical_name("Altavoz (Conexant)"))
check("no confunde aparatos distintos",
      m.physical_name("LED MONITOR (Intel)") != m.physical_name("Altavoz (Conexant)"))

print()
print(f"{ok} comprobaciones OK")
