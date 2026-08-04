import sounddevice as sd
import numpy as np
from config import VADConfig, SAMPLE_RATE, FRAME_SAMPLES
from engines import SileroVAD

cfg = VADConfig()
vad = SileroVAD(cfg, SAMPLE_RATE)
thr = cfg.threshold

count = 0
hits = 0
max_prob = 0.0
max_amp = 0.0


def cb(indata, frames, t, status):
    global count, hits, max_prob, max_amp
    frame = indata[:, 0]
    prob = vad(frame)
    amp = float(np.max(np.abs(frame)))
    max_prob = max(max_prob, prob)
    max_amp = max(max_amp, amp)
    count += 1
    if prob >= thr:
        hits += 1


dev = int(input("device (ej 1): ") or 1)
print(f"Escuchando {35}s en device {dev}. HABLA EN EL MIC...")
with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                    blocksize=FRAME_SAMPLES, device=dev, callback=cb):
    sd.sleep(35000)

print(f"\nframes={count}  con VAD>= {thr}: {hits} ({100*hits/max(1,count):.1f}%)")
print(f"max prob VAD={max_prob:.3f}   max amp={max_amp:.4f}")
