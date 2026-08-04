"""Cancelacion de eco acustico (AEC) por filtro adaptativo.

POR QUE ESTA ESCRITO A MANO
---------------------------
Ninguna de las librerias habituales se instala en este equipo: WebRTC APM y
speexdsp necesitan compilarse contra su libreria nativa, y en Windows sin
toolchain de C fallan al construir la wheel. Asi que aqui va un cancelador
propio en numpy.

Es un PBFDAF (Partitioned Block Frequency-Domain Adaptive Filter). Un NLMS
muestra a muestra seria inviable en Python -- 16000 iteraciones por segundo en
el bucle del interprete -- pero por bloques y en frecuencia son cuatro FFT de
1024 puntos por cada 32 ms de audio, que si cabe de sobra.

QUE HACE Y QUE NO
-----------------
Hace: estimar como suena el altavoz al llegar al microfono y restarlo. Sirve
para hablar mientras la traduccion suena, que es justo lo que el gate
half-duplex impide hoy.

No hace: manejar bien la doble conversacion, ni la distorsion no lineal de un
altavoz saturado, ni cambios bruscos del camino acustico. Un WebRTC APM cubre
esas tres cosas y este filtro no. Por eso el gate sigue existiendo: el AEC lo
complementa, no lo sustituye.

ALINEAMIENTO
------------
La referencia (lo que mandamos al altavoz) llega al microfono mas tarde: el
buffer de salida (~25 ms medidos), el aire, y el buffer de entrada (~64 ms).
No se estima ese retardo explicitamente: basta con que la cola del filtro sea
mas larga que el retardo total, y el propio filtro coloca la energia donde
toca. Con 4 particiones de 512 muestras son 128 ms de cola a 16 kHz.
"""

from __future__ import annotations

import logging
import threading

import numpy as np

log = logging.getLogger(__name__)


class EchoCanceller:
    """Filtro adaptativo por bloques en el dominio de la frecuencia.

    Uso:
        aec = EchoCanceller(block=512)
        aec.push_reference(lo_que_se_va_a_reproducir)   # desde el hilo de TTS
        limpio = aec.process(frame_del_microfono)       # desde el hilo de VAD
    """

    def __init__(
        self,
        block: int = 512,
        partitions: int = 4,
        # [TUNE] Paso de adaptacion. Medido con eco sintetico, 4 s de señal:
        #     mu=1.00  diverge (pico 437, ERLE -28 dB)
        #     mu=0.50  inestable (ERLE  7.7 dB)
        #     mu=0.20  ERLE 19.0 dB   <- optimo
        #     mu=0.05  ERLE 11.2 dB   (converge demasiado despacio)
        # Mas paso no es mas cancelacion: pasado el punto de estabilidad, el
        # filtro persigue el ruido y amplifica en vez de restar.
        mu: float = 0.2,
        sample_rate: int = 16_000,
    ) -> None:
        self.block = block
        self.partitions = partitions
        self.mu = mu
        self.sample_rate = sample_rate

        self._fft_size = 2 * block
        self._bins = self._fft_size // 2 + 1

        # Historia de la referencia y pesos del filtro, uno por particion.
        self._X = np.zeros((partitions, self._bins), dtype=np.complex128)
        self._W = np.zeros((partitions, self._bins), dtype=np.complex128)
        # Potencia suavizada por bin, para normalizar el paso.
        self._power = np.zeros(self._bins, dtype=np.float64)
        # Overlap-save: cada FFT necesita el bloque anterior de referencia.
        self._x_prev = np.zeros(block, dtype=np.float64)

        # La referencia la escribe el hilo que reproduce y la consume el hilo
        # del VAD. Cola simple protegida por lock: son arrays pequeños y el
        # contador de bloques nunca pasa de unas decenas.
        self._ref_lock = threading.Lock()
        self._ref_buffer = np.zeros(0, dtype=np.float64)

        self.frames_procesados = 0
        self.frames_con_referencia = 0
        self.divergencias = 0

        # Deteccion de divergencia sostenida (ver process()).
        self._ema_e = 0.0
        self._ema_mic = 0.0
        self._bloques_malos = 0
        # 10 bloques de 32 ms: 320 ms de anomalia continuada antes de rendirse.
        self._max_bloques_malos = 10

    # -- referencia -----------------------------------------------------

    def push_reference(self, samples: np.ndarray) -> None:
        """Encola lo que esta a punto de sonar por el altavoz.

        Se llama desde el hilo de reproduccion, justo antes de escribir al
        stream. Guardar mas de lo que cabe en la cola no sirve de nada: si la
        referencia se acumula es que nadie la esta consumiendo, y quedarnos
        con la vieja desalinearia el filtro.
        """
        x = np.asarray(samples, dtype=np.float64).ravel()
        maximo = self.block * (self.partitions + 8)
        with self._ref_lock:
            self._ref_buffer = np.concatenate([self._ref_buffer, x])[-maximo:]

    def reset_reference(self) -> None:
        """Descarta la referencia pendiente. Al terminar de reproducir, lo que
        quede en la cola ya no corresponde a nada que vaya a sonar."""
        with self._ref_lock:
            self._ref_buffer = np.zeros(0, dtype=np.float64)

    def _take_reference(self) -> np.ndarray | None:
        with self._ref_lock:
            if len(self._ref_buffer) < self.block:
                return None
            x = self._ref_buffer[: self.block].copy()
            self._ref_buffer = self._ref_buffer[self.block:]
        return x

    # -- procesado ------------------------------------------------------

    def process(self, mic: np.ndarray) -> np.ndarray:
        """Devuelve el frame del microfono con el eco restado.

        Si no hay referencia disponible -- el caso normal, cuando no se esta
        reproduciendo nada -- devuelve el frame tal cual y NO adapta: dejar
        que el filtro aprenda contra silencio lo llevaria hacia cero y habria
        que reaprender en cuanto vuelva a sonar algo.
        """
        mic = np.asarray(mic, dtype=np.float64).ravel()
        if len(mic) != self.block:
            return mic.astype(np.float32)

        self.frames_procesados += 1
        x = self._take_reference()
        if x is None:
            return mic.astype(np.float32)
        self.frames_con_referencia += 1

        # Overlap-save: la FFT toma el bloque anterior y el actual.
        buf = np.concatenate([self._x_prev, x])
        self._x_prev = x
        X_k = np.fft.rfft(buf)

        self._X[1:] = self._X[:-1]
        self._X[0] = X_k

        # Estimacion del eco: suma de las particiones filtradas.
        Y = np.sum(self._W * self._X, axis=0)
        y = np.fft.irfft(Y, n=self._fft_size)[self.block:]

        e = mic - y

        # Guarda de divergencia. Un filtro adaptativo que se desestabiliza no
        # falla en silencio: mete ruido AMPLIFICADO en la cadena, y aguas
        # abajo estan el VAD y Whisper.
        #
        # Se mide sobre potencias suavizadas y se exige que la anomalia
        # PERSISTA. Un primer intento comparaba bloque contra bloque y
        # reiniciaba al primer pico: saltaba durante la convergencia normal y
        # tiraba lo aprendido cada vez, dejando el ERLE en 6 dB en vez de 19.
        # La divergencia de verdad es sostenida; un pico aislado no lo es.
        p_e = float(np.mean(np.square(e)))
        p_mic = float(np.mean(np.square(mic)))
        self._ema_e = 0.9 * self._ema_e + 0.1 * p_e
        self._ema_mic = 0.9 * self._ema_mic + 0.1 * p_mic

        if self._ema_e > 10.0 * self._ema_mic + 1e-12:
            self._bloques_malos += 1
        else:
            self._bloques_malos = 0

        if self._bloques_malos >= self._max_bloques_malos:
            self.divergencias += 1
            log.warning(
                "AEC divergiendo (%d veces): reinicio el filtro", self.divergencias
            )
            self._W[:] = 0.0
            self._power[:] = 0.0
            self._ema_e = self._ema_mic = 0.0
            self._bloques_malos = 0
            return mic.astype(np.float32)

        # Adaptacion normalizada por potencia. El suavizado evita que un pico
        # aislado dispare el paso y desestabilice el filtro.
        self._power = 0.9 * self._power + 0.1 * np.sum(np.abs(self._X) ** 2, axis=0)
        E = np.fft.rfft(np.concatenate([np.zeros(self.block), e]))
        grad = np.conj(self._X) * E
        self._W += self.mu * grad / (self._power + 1e-6)

        # Proyeccion: el filtro solo debe tener cola en la primera mitad. Sin
        # esto el error circular de la FFT se acumula y el filtro deriva.
        w_t = np.fft.irfft(self._W, n=self._fft_size, axis=1)
        w_t[:, self.block:] = 0.0
        self._W = np.fft.rfft(w_t, n=self._fft_size, axis=1)

        return e.astype(np.float32)

    # -- diagnostico ----------------------------------------------------

    @staticmethod
    def erle_db(eco: np.ndarray, residuo: np.ndarray) -> float:
        """Echo Return Loss Enhancement: cuantos dB de eco se quitaron.

        Es la medida estandar de un AEC. 0 dB = no hizo nada; 10 dB = el eco
        quedo a un tercio de amplitud; 20 dB = a la decima parte.
        """
        p_eco = float(np.mean(np.square(eco)))
        p_res = float(np.mean(np.square(residuo)))
        if p_res <= 0 or p_eco <= 0:
            return 0.0
        return 10.0 * np.log10(p_eco / p_res)
