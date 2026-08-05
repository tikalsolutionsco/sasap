"""Integracion del hilo de proceso: la especulacion debe ahorrar tiempo real."""
import sys, types, importlib.util, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np

sys.modules['sounddevice'] = types.ModuleType('sounddevice')
eng = types.ModuleType('engines')
eng.SileroVAD = eng.SpeechToText = eng.TextToSpeech = eng.Translator = object
eng.Glossary = object
sys.modules['engines'] = eng
spec = importlib.util.spec_from_file_location('pl', 'pipeline.py')
pl = importlib.util.module_from_spec(spec); sys.modules['pl'] = pl
spec.loader.exec_module(pl)
K = pl.TurnEventKind

STT_MS = 600   # coste simulado del modelo
GAP_MS = 208   # ventaja soft->hard (400-192)

class FakeSTT:
    calls = 0
    def transcribe(self, audio):
        FakeSTT.calls += 1
        time.sleep(STT_MS / 1000)
        return "hola que tal"

class Pipe(pl.TranslationPipeline):
    def __init__(self):
        from config import AppConfig
        self.cfg = AppConfig()
        self.timings = []; self.discarded_speculations = 0
        self._pending = {}
        eng = pl.DirectionEngines(
            label_source="ES", label_target="EN",
            stt=FakeSTT(),
            mt=types.SimpleNamespace(translate=lambda t: "hello how are you"),
            tts=None, output_device=None,
            gate=types.SimpleNamespace(),
        )
        self.directions = {"out": eng}
        self.spoke = []
    def _speak(self, direction, text, t_start, timing):
        timing.total_to_audio_ms = (time.perf_counter() - t_start) * 1000
        self.spoke.append(text)

audio = np.zeros(16000 * 2, dtype=np.float32)
ex = ThreadPoolExecutor(max_workers=1)

print("A) con especulacion")
p = Pipe(); FakeSTT.calls = 0
p._handle_event(pl.TurnEvent(K.SPECULATIVE, 1, audio), ex)
time.sleep(GAP_MS / 1000)                       # transcurre la ventana soft->hard
p._handle_event(pl.TurnEvent(K.COMMIT, 1, audio), ex)
t = p.timings[0]
print(f"   STT esperado {t.stt_wait_ms:.0f} ms | real {t.stt_total_ms:.0f} ms | ahorro {t.saved_ms:.0f} ms")
assert t.speculative, "no reuso la especulacion"
assert t.stt_wait_ms < STT_MS * 0.75, f"no ahorro nada: {t.stt_wait_ms:.0f} ms"
assert abs(t.saved_ms - GAP_MS) < 80, f"ahorro fuera de rango: {t.saved_ms:.0f}"
assert FakeSTT.calls == 1, f"corrio el STT {FakeSTT.calls} veces"
print("   PASS  reusa el future y ahorra ~la ventana completa")

print("\nB) sin especulacion (baseline)")
p2 = Pipe(); FakeSTT.calls = 0
p2._handle_event(pl.TurnEvent(K.COMMIT, 2, audio), ex)
t2 = p2.timings[0]
print(f"   STT esperado {t2.stt_wait_ms:.0f} ms | real {t2.stt_total_ms:.0f} ms")
assert not t2.speculative
assert t2.stt_wait_ms > STT_MS * 0.9
print("   PASS  el baseline paga el STT completo")

print(f"\n   ganancia medida: {t2.stt_wait_ms - t.stt_wait_ms:.0f} ms")

print("\nC) reapertura: la especulacion se descarta y se re-transcribe")
p3 = Pipe(); FakeSTT.calls = 0
p3._handle_event(pl.TurnEvent(K.SPECULATIVE, 3, audio), ex)
p3._handle_event(pl.TurnEvent(K.REOPEN, 3), ex)
assert "out" not in p3._pending, "quedo una especulacion viva tras la reapertura"
assert p3.discarded_speculations == 1
p3._handle_event(pl.TurnEvent(K.COMMIT, 3, audio), ex)
assert not p3.timings[0].speculative, "reuso una especulacion invalidada"
print(f"   PASS  descarta y re-transcribe (STT llamado {FakeSTT.calls} veces)")

print("\nD) especulacion de un turno viejo no contamina el siguiente")
p4 = Pipe(); FakeSTT.calls = 0
p4._handle_event(pl.TurnEvent(K.SPECULATIVE, 4, audio), ex)
p4._handle_event(pl.TurnEvent(K.COMMIT, 5, audio), ex)   # turn_id distinto
assert not p4.timings[0].speculative, "uso la transcripcion de otro turno"
print("   PASS  el turn_id protege contra cruces")

ex.shutdown(wait=False)

# F) PARCIALES: emiten texto provisional, nunca voz, y se descartan si el
#    worker esta ocupado (encolarlos retrasaria el commit de verdad).
print("")
print("F) parciales: texto provisional sin voz")

import queue as _q

p6 = Pipe()
p6.ui_events = _q.Queue(maxsize=50)
p6.directions['out'].glossary = None
ex6 = ThreadPoolExecutor(max_workers=1)
FakeSTT.calls = 0
p6.spoke = []

p6._handle_event(pl.TurnEvent(K.PARTIAL, 1, audio), ex6)
p6._partial.result()
eventos = []
while not p6.ui_events.empty():
    eventos.append(p6.ui_events.get_nowait())
parciales = [e for e in eventos if e['kind'] == 'partial']
assert len(parciales) == 1, f'esperaba 1 parcial, hubo {len(parciales)}'
assert parciales[0]['target'] == 'hello how are you', parciales[0]
print(f"   PASS  emite el texto provisional: {parciales[0]['target']!r}")
assert p6.spoke == [], f'un parcial NO debe sintetizar voz: {p6.spoke}'
print("   PASS  no sintetiza voz")

# Con un parcial en vuelo, el siguiente se descarta en vez de encolarse.
p7 = Pipe()
p7.ui_events = _q.Queue(maxsize=50)
p7.directions['out'].glossary = None
ex7 = ThreadPoolExecutor(max_workers=1)
FakeSTT.calls = 0
p7._handle_event(pl.TurnEvent(K.PARTIAL, 1, audio), ex7)
time.sleep(0.05)
p7._handle_event(pl.TurnEvent(K.PARTIAL, 1, audio), ex7)
p7._partial.result()
time.sleep(0.05)
assert FakeSTT.calls == 1, f'el segundo parcial debio descartarse, hubo {FakeSTT.calls} STT'
print("   PASS  descarta el parcial si el worker esta ocupado")
ex6.shutdown(wait=False); ex7.shutdown(wait=False)

print("\nIntegracion OK")

# E) REGRESION: una especulacion que YA arranco no puede solaparse con el
#    transcribe del commit. Future.cancel() devuelve False una vez que la
#    tarea empezo, y antes ese valor se ignoraba: el hilo de proceso entraba
#    a transcribe() mientras el executor seguia dentro de la especulacion
#    vieja. Ningun motor de STT aqui es thread-safe; whisper.cpp lo detecta
#    y aborta el proceso (GGML_ASSERT(!sched->is_alloc)).
print("\nE) especulacion viva + commit de otro turno: nunca se solapan")

import threading

class ConcurrencySTT:
    def __init__(self):
        self.lock = threading.Lock()
        self.activos = 0
        self.max_activos = 0
        self.calls = 0
    def transcribe(self, audio):
        with self.lock:
            self.calls += 1
            self.activos += 1
            self.max_activos = max(self.max_activos, self.activos)
        time.sleep(0.25)
        with self.lock:
            self.activos -= 1
        return "hola que tal"

p5 = Pipe()
vigia = ConcurrencySTT()
p5.directions["out"].stt = vigia
ex5 = ThreadPoolExecutor(max_workers=1)

# Especulacion del turno 1: arranca de inmediato en el executor.
p5._handle_event(pl.TurnEvent(K.SPECULATIVE, 1, audio), ex5)
time.sleep(0.05)          # dejar que la tarea ENTRE en transcribe
# Commit de un turno DISTINTO: el turn_id no casa, asi que el codigo intenta
# cancelar la especulacion viva -- que ya no se puede cancelar -- y transcribe.
p5._handle_event(pl.TurnEvent(K.COMMIT, 2, audio), ex5)

assert vigia.calls == 2, f"esperaba 2 transcripciones, hubo {vigia.calls}"
assert vigia.max_activos == 1, (
    f"DOS STT SOLAPADOS: concurrencia maxima observada {vigia.max_activos}")
print(f"   PASS  nunca hubo dos STT a la vez (maximo {vigia.max_activos}, "
      f"{vigia.calls} transcripciones)")
ex5.shutdown(wait=False)
