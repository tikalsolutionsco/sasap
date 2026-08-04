"""Pruebas del cancelador de eco.

Aqui SI vale medir con señales sintetizadas, al reves que con la calidad de
transcripcion: el ERLE sobre una mezcla conocida es una propiedad matematica
del filtro, no un juicio perceptual. Sabemos exactamente cual es el eco
porque lo generamos nosotros, asi que podemos restarlo y medir lo que queda.

No necesita microfono ni modelos.

    python test_aec.py
"""
import numpy as np

from aec import EchoCanceller

BLOCK = 512
SR = 16_000
ok = 0


def check(nombre, cond, detalle=""):
    global ok
    print(f"  {'PASS' if cond else 'FAIL'}  {nombre}  {detalle}")
    assert cond, f"{nombre} — {detalle}"
    ok += 1


def voz_sintetica(n, seed=0):
    """Ruido filtrado con espectro parecido al de la voz. Sirve de referencia
    porque el filtro adaptativo no necesita que sea habla real: solo necesita
    que tenga energia repartida en frecuencia."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    # Paso bajo suave: la voz no tiene energia plana hasta 8 kHz.
    for _ in range(3):
        x = np.convolve(x, np.ones(8) / 8, mode="same")
    env = 0.5 + 0.5 * np.sin(2 * np.pi * 2.5 * np.arange(n) / SR)
    return (x / (np.max(np.abs(x)) + 1e-9) * env).astype(np.float64)


def camino_acustico(x, retardo_muestras=160, seed=1):
    """Simula altavoz -> aire -> microfono: un retardo y una cola reverberante."""
    rng = np.random.default_rng(seed)
    h = rng.standard_normal(96) * np.exp(-np.arange(96) / 24.0)
    h /= np.linalg.norm(h)
    eco = np.convolve(x, h, mode="full")[: len(x)]
    return np.concatenate([np.zeros(retardo_muestras), eco])[: len(x)] * 0.6


def corre(aec, ref, mic):
    """Pasa la señal por el AEC bloque a bloque, como haria el pipeline."""
    salida = []
    for i in range(0, len(ref) - BLOCK + 1, BLOCK):
        aec.push_reference(ref[i:i + BLOCK])
        salida.append(aec.process(mic[i:i + BLOCK]))
    return np.concatenate(salida)


print("1) converge y cancela un eco puro")
n = SR * 6
ref = voz_sintetica(n)
eco = camino_acustico(ref)
aec = EchoCanceller(block=BLOCK, partitions=4)
residuo = corre(aec, ref, eco)

# La primera mitad incluye la convergencia; la segunda es el regimen util.
mitad = len(residuo) // 2
erle_final = EchoCanceller.erle_db(eco[mitad:len(residuo)], residuo[mitad:])
erle_inicial = EchoCanceller.erle_db(eco[:mitad], residuo[:mitad])
print(f"     ERLE primera mitad {erle_inicial:5.1f} dB | segunda mitad {erle_final:5.1f} dB")
check("cancela mas de 10 dB una vez convergido", erle_final > 10, f"{erle_final:.1f} dB")
check("mejora con el tiempo", erle_final > erle_inicial,
      f"{erle_inicial:.1f} -> {erle_final:.1f} dB")

print("\n2) respeta la voz cercana (no la borra)")
# Doble conversacion: hablas mientras suena la traduccion. Un AEC no debe
# comerse tu voz aunque no consiga cancelar bien el eco en ese tramo.
cerca = voz_sintetica(n, seed=7) * 0.5
aec2 = EchoCanceller(block=BLOCK, partitions=4)
salida2 = corre(aec2, ref, eco + cerca)
m = len(salida2)
correlacion = float(np.corrcoef(salida2[mitad:], cerca[mitad:m])[0, 1])
print(f"     correlacion con la voz cercana: {correlacion:.3f}")
check("la voz cercana sobrevive", correlacion > 0.5, f"r={correlacion:.3f}")

print("\n3) sin referencia, el frame pasa intacto")
aec3 = EchoCanceller(block=BLOCK)
frame = voz_sintetica(BLOCK, seed=3).astype(np.float32)
salida3 = aec3.process(frame)
check("devuelve el mismo audio", np.allclose(salida3, frame, atol=1e-6))
check("no cuenta el frame como procesado con referencia",
      aec3.frames_con_referencia == 0)

print("\n4) no diverge con silencio en la referencia")
aec4 = EchoCanceller(block=BLOCK)
silencio = np.zeros(SR * 2)
salida4 = corre(aec4, silencio, voz_sintetica(SR * 2, seed=5))
check("la salida es finita", np.all(np.isfinite(salida4)))
check("no amplifica", np.max(np.abs(salida4)) < 2.0, f"pico {np.max(np.abs(salida4)):.2f}")

print("\n5) coste por frame")
import time
aec5 = EchoCanceller(block=BLOCK, partitions=4)
ref5 = voz_sintetica(SR * 2, seed=9)
mic5 = camino_acustico(ref5)
t0 = time.perf_counter()
corre(aec5, ref5, mic5)
ms_por_frame = (time.perf_counter() - t0) * 1000 / (len(ref5) // BLOCK)
presupuesto = BLOCK / SR * 1000  # 32 ms de audio por frame
print(f"     {ms_por_frame:.2f} ms por frame de {presupuesto:.0f} ms "
      f"({100 * ms_por_frame / presupuesto:.1f}% del tiempo real)")
check("cabe de sobra en tiempo real", ms_por_frame < presupuesto / 4,
      f"{ms_por_frame:.2f} ms")

print()
print(f"{ok} comprobaciones OK")
