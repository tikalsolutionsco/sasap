"""Pruebas de la orquestacion multi-direccion (ES->EN + EN->ES).

Sin hardware ni modelos reales: VAD/STT/MT simulados, igual que
test_endpointer.py y test_speculation.py.
"""
import sys, types, importlib.util, time, threading, queue
from concurrent.futures import ThreadPoolExecutor
import numpy as np

sys.modules['sounddevice'] = types.ModuleType('sounddevice')
eng_mod = types.ModuleType('engines')
eng_mod.SileroVAD = eng_mod.SpeechToText = eng_mod.TextToSpeech = eng_mod.Translator = object
eng_mod.LLMPostProcessor = object
sys.modules['engines'] = eng_mod

spec = importlib.util.spec_from_file_location('pl', 'pipeline.py')
pl = importlib.util.module_from_spec(spec); sys.modules['pl'] = pl
spec.loader.exec_module(pl)
K = pl.TurnEventKind

ok = 0
def check(name, cond, detail=""):
    global ok
    print(f"  {'PASS' if cond else 'FAIL'}  {name}  {detail}")
    assert cond, name
    ok += 1


_concurrency_lock = threading.Lock()
_concurrency = {'current': 0, 'max': 0}


class FakeSTT:
    """Cuenta cuantas transcripciones corren AL MISMO TIEMPO (para probar
    que el executor compartido de 1 worker las serializa de verdad)."""
    def __init__(self, tag, ms=150):
        self.tag = tag
        self.ms = ms
        self.calls = 0

    def transcribe(self, audio):
        self.calls += 1
        with _concurrency_lock:
            _concurrency['current'] += 1
            _concurrency['max'] = max(_concurrency['max'], _concurrency['current'])
        time.sleep(self.ms / 1000)
        with _concurrency_lock:
            _concurrency['current'] -= 1
        return f"{self.tag}-text"


def make_pipeline():
    from config import AppConfig
    p = object.__new__(pl.TranslationPipeline)
    p.cfg = AppConfig()
    p.timings = []
    p.discarded_speculations = 0
    p._pending = {}
    p._stop = threading.Event()
    p.turn_q = queue.Queue()
    p.raw_qs = {"out": queue.Queue(), "in": queue.Queue()}

    gate_out = threading.Event(); gate_out.set()
    gate_in = threading.Event(); gate_in.set()

    p.directions = {
        "out": pl.DirectionEngines(
            label_source="ES", label_target="EN",
            stt=FakeSTT("out"),
            mt=types.SimpleNamespace(translate=lambda t: f"{t}-mt"),
            tts=None, output_device=None, gate=gate_out, gate_enabled=True,
        ),
        "in": pl.DirectionEngines(
            label_source="EN", label_target="ES",
            stt=FakeSTT("in"),
            mt=types.SimpleNamespace(translate=lambda t: f"{t}-mt"),
            tts=None, output_device=None, gate=gate_in, gate_enabled=True,
        ),
    }
    spoken = []
    p._speak = lambda direction, text, t_start, timing: (
        timing.__setattr__('total_to_audio_ms', 0.0),
        spoken.append((direction, text)),
    )
    p.spoken = spoken
    return p


audio = np.zeros(16000, dtype=np.float32)
ex = ThreadPoolExecutor(max_workers=1, thread_name_prefix="stt")

# 1. Los eventos de cada direccion usan el motor correcto -------------------
print("1) despacho por direccion")
p = make_pipeline()
p._handle_event(pl.TurnEvent(K.COMMIT, 1, audio, direction="out"), ex)
p._handle_event(pl.TurnEvent(K.COMMIT, 1, audio, direction="in"), ex)
check(
    "cada direccion produjo su propio texto",
    p.timings[0].source_text == "out-text" and p.timings[1].source_text == "in-text",
    str([(t.direction, t.source_text) for t in p.timings]),
)
check(
    "cada direccion hablo por su propia salida",
    p.spoken == [("out", "out-text-mt"), ("in", "in-text-mt")],
    str(p.spoken),
)

# 2. El executor compartido nunca corre 2 STT en paralelo real -------------
print("\n2) executor compartido serializa ambas direcciones")
_concurrency['current'] = 0
_concurrency['max'] = 0
p2 = make_pipeline()

def submit_out():
    p2._handle_event(pl.TurnEvent(K.SPECULATIVE, 10, audio, direction="out"), ex)

def submit_in():
    p2._handle_event(pl.TurnEvent(K.SPECULATIVE, 20, audio, direction="in"), ex)

t_out = threading.Thread(target=submit_out)
t_in = threading.Thread(target=submit_in)
t_out.start(); time.sleep(0.02); t_in.start()
t_out.join(); t_in.join()
# Ambas especulaciones quedan en vuelo (una corriendo, otra encolada en el
# executor de 1 solo worker); esperamos a que ambas terminen.
for turn_id, direction in ((10, "out"), (20, "in")):
    pending = p2._pending.get(direction)
    if pending is not None:
        pending[2].result()
check(
    "el executor de 1 worker nunca ejecuto 2 STT a la vez",
    _concurrency['max'] == 1,
    f"maximo de concurrencia observado: {_concurrency['max']}",
)

# 3. gate_in descarta frames de loopback mientras suena el TTS entrante -----
# Usa el _vad_loop REAL (no una reimplementacion), para no perder cobertura
# si la logica de gating cambia ahi.
print("\n3) gate_in silencia la captura loopback durante el TTS entrante")
p3 = make_pipeline()

class FakeEndpointer:
    def __init__(self):
        self._triggered = True
        self.reset_calls = 0
        self.pushed = []
    def reset(self):
        self.reset_calls += 1
        self._triggered = False
    def push(self, frame):
        self.pushed.append(frame)
        return None

ep_in = FakeEndpointer()
p3.endpointers = {"in": ep_in}

gate_in = p3.directions["in"].gate
gate_in.clear()  # simula "el TTS entrante esta sonando"

t = threading.Thread(target=p3._vad_loop, args=("in",), daemon=True)
t.start()
try:
    p3.raw_qs["in"].put(np.zeros(512, dtype=np.float32))
    time.sleep(0.1)
    check("el frame no llega al endpointer con el gate cerrado", len(ep_in.pushed) == 0)
    check("el endpointer entrante se reseteo", ep_in.reset_calls == 1)

    gate_in.set()  # el TTS termino
    p3.raw_qs["in"].put(np.zeros(512, dtype=np.float32))
    time.sleep(0.1)
    check("el frame se procesa con el gate abierto", len(ep_in.pushed) == 1)
finally:
    p3._stop.set()
    t.join(timeout=1.0)

ex.shutdown(wait=False)
print(f"\n{ok} comprobaciones OK")
