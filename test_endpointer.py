"""Pruebas de la maquina de estados con un VAD simulado."""
import sys, types, importlib.util
import numpy as np

sys.modules['sounddevice'] = types.ModuleType('sounddevice')
eng = types.ModuleType('engines')
eng.SileroVAD = eng.SpeechToText = eng.TextToSpeech = eng.Translator = object
eng.Glossary = object
sys.modules['engines'] = eng

from config import FRAME_SAMPLES, FRAME_MS, VADConfig
spec = importlib.util.spec_from_file_location('pl', 'pipeline.py')
pl = importlib.util.module_from_spec(spec); sys.modules['pl'] = pl
spec.loader.exec_module(pl)
K = pl.TurnEventKind

class FakeVAD:
    def __init__(self): self.seq = []; self.i = 0
    def reset(self): pass
    def __call__(self, f):
        v = self.seq[self.i] if self.i < len(self.seq) else 0.0
        self.i += 1
        return v

FRAME = np.ones(FRAME_SAMPLES, dtype=np.float32)

def run(seq, cfg=None):
    cfg = cfg or VADConfig()
    vad = FakeVAD(); vad.seq = seq
    ep = pl.Endpointer(cfg, vad)
    events = []
    for i in range(len(seq)):
        e = ep.push(FRAME)
        if e: events.append((i, e.kind, None if e.audio is None else round(len(e.audio)/16000, 2)))
    return events, ep

def sp(n): return [0.9]*n
def si(n): return [0.0]*n

ok = 0
def check(name, cond, detail=""):
    global ok
    print(f"  {'PASS' if cond else 'FAIL'}  {name}  {detail}")
    assert cond, name
    ok += 1

print(f"frame = {FRAME_MS} ms\n")
cfg = VADConfig()
ep0 = pl.Endpointer(cfg, FakeVAD())
print(f"umbrales en frames: soft={ep0.soft_frames} hard={ep0.hard_frames} "
      f"cont={ep0.continuation_frames} min_spec={ep0.min_spec_frames} max={ep0.max_frames}\n")

# 1. Frase limpia: debe especular y luego commitear reusando la especulacion
print("1) frase limpia de 2 s")
ev, _ = run(si(5) + sp(62) + si(20))
kinds = [k for _, k, _ in ev]
check("emite SPECULATIVE antes que COMMIT", kinds == [K.SPECULATIVE, K.COMMIT], str(kinds))
i_spec = ev[0][0]; i_commit = ev[1][0]
check("el adelanto es real", (i_commit - i_spec) * FRAME_MS >= 150,
      f"{(i_commit - i_spec) * FRAME_MS} ms de ventaja")

# 2. Pausa para tomar aire: debe reabrir, no cortar
print("\n2) pausa de 256 ms a mitad de frase")
ev, _ = run(si(5) + sp(40) + si(8) + sp(40) + si(20))
kinds = [k for _, k, _ in ev]
# Tras reabrir, vuelve a especular sobre el audio extendido: es lo correcto.
check("reabre en vez de cortar", kinds == [K.SPECULATIVE, K.REOPEN, K.SPECULATIVE, K.COMMIT], str(kinds))
check("re-especula sobre el audio extendido", kinds.count(K.SPECULATIVE) == 2)
check("el commit trae la frase completa", ev[-1][2] > 2.5, f"{ev[-1][2]} s de audio")

# 3. Chasquido durante el cierre en blando: NO debe reabrir
print("\n3) chasquido de 32 ms tras el cierre en blando")
ev, _ = run(si(5) + sp(40) + si(7) + sp(1) + si(20))
kinds = [k for _, k, _ in ev]
check("ignora el ruido corto", K.REOPEN not in kinds, str(kinds))
check("igual llega al commit", kinds[-1] is K.COMMIT)

# 4. Fragmento corto: no vale la pena especular.
# La longitud se deriva de la config: si se ajusta min_speculative_ms, el
# caso sigue probando lo que dice probar en vez de un valor fosilizado.
short_frames = max(cfg.min_speech_ms // FRAME_MS + 1, cfg.min_speculative_ms // FRAME_MS - 2)
print(f"\n4) frase de {short_frames * FRAME_MS} ms (bajo min_speculative_ms={cfg.min_speculative_ms})")
ev, _ = run(si(5) + sp(short_frames) + si(20))
kinds = [k for _, k, _ in ev]
check("no especula sobre fragmentos", kinds == [K.COMMIT], str(kinds))

# 5. Tope de especulaciones por turno
print("\n5) habla entrecortada (4 pausas)")
seq = si(5) + (sp(30) + si(8)) * 4 + si(20)
ev, _ = run(seq)
n_spec = sum(1 for _, k, _ in ev if k is K.SPECULATIVE)
check("respeta max_speculations_per_turn", n_spec <= cfg.max_speculations_per_turn,
      f"{n_spec} especulaciones")

# 6. Monologo largo: corte forzado
print("\n6) monologo de 400 frames")
ev, _ = run(sp(400))
check("corta por longitud maxima", any(k is K.COMMIT for _, k, _ in ev))
commit = [a for _, k, a in ev if k is K.COMMIT][0]
check("respeta max_utterance_ms", commit <= 8.4, f"{commit} s")

# 7. turn_id consistente entre eventos del mismo turno
print("\n7) coherencia de turn_id")
cfgx = VADConfig(); vad = FakeVAD(); vad.seq = si(5) + sp(40) + si(8) + sp(40) + si(20)
ep = pl.Endpointer(cfgx, vad)
ids = []
for _ in range(len(vad.seq)):
    e = ep.push(FRAME)
    if e: ids.append(e.turn_id)
check("un solo turn_id para spec/reopen/commit", len(set(ids)) == 1, f"ids={ids}")

# 8. Modo clasico desactiva la especulacion
print("\n8) --no-speculative")
ev, _ = run(si(5) + sp(62) + si(20), VADConfig(speculative=False))
kinds = [k for _, k, _ in ev]
check("solo emite COMMIT", kinds == [K.COMMIT], str(kinds))


# 9. Subtitulos parciales
print("")
print("9) parciales durante habla sostenida")
cfgp = VADConfig(partials=True, partial_interval_ms=320)  # 10 frames
ev, _ = run(si(5) + sp(62) + si(20), cfgp)
kinds = [k for _, k, _ in ev]
n_par = kinds.count(K.PARTIAL)
check("emite parciales mientras hablas", n_par >= 4, f"{n_par} parciales")
check("el turno igual llega al commit", kinds[-1] is K.COMMIT, str(kinds[-1]))

# El commit no debe competir con un parcial: tras el cierre en blando no
# se emiten mas. Uno ahi retrasaria la traduccion de verdad.
idx_spec = next(i for i, (_, k, _) in enumerate(ev) if k is K.SPECULATIVE)
tras_soft = [k for _, k, _ in ev[idx_spec + 1:]]
check("no emite parciales tras el cierre en blando",
      K.PARTIAL not in tras_soft, str(tras_soft))

print("")
print("10) sin partials el comportamiento no cambia")
ev, _ = run(si(5) + sp(62) + si(20), VADConfig(partials=False))
kinds = [k for _, k, _ in ev]
check("ningun PARTIAL", K.PARTIAL not in kinds, str(kinds))
check("identico al de siempre", kinds == [K.SPECULATIVE, K.COMMIT], str(kinds))

print(f"\n{ok} comprobaciones OK")
