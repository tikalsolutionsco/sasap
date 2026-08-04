"""Captura loopback WASAPI via PyAudioWPatch.

Sirve para escuchar lo que el SISTEMA esta reproduciendo (ej. la voz del
otro participante que Zoom/Meet manda a tus audifonos), a diferencia de
sounddevice.InputStream que capta un microfono.

PyAudioWPatch expone los dispositivos de reproduccion tambien como
dispositivos de "grabacion" loopback (con isLoopbackDevice=True). Su tasa de
muestreo nativa casi nunca es 16 kHz mono, que es lo que exigen Silero VAD y
faster-whisper aguas abajo, asi que este modulo remuestrea con interpolacion
lineal (numpy, sin dependencias nuevas). Es suficiente para voz; si la
calidad de transcripcion sufre, cambiar a scipy.signal.resample_poly.
"""

from __future__ import annotations

import logging
from typing import Callable

import numpy as np

log = logging.getLogger(__name__)


def _find_loopback_device(pa, name: str | None) -> dict:
    """Resuelve un dispositivo loopback por indice, nombre/subcadena, o el
    dispositivo de reproduccion por defecto si name es None."""
    import pyaudiowpatch as pyaudio

    if name is not None and name.isdigit():
        info = pa.get_device_info_by_index(int(name))
        if not info.get("isLoopbackDevice"):
            raise SystemExit(
                f"El dispositivo {name} ('{info['name']}') no es un "
                "dispositivo loopback. Corre `python main.py --list-devices` "
                "para ver cuales si lo son."
            )
        return info

    candidates = list(pa.get_loopback_device_info_generator())
    if not candidates:
        raise SystemExit(
            "No se encontro ningun dispositivo de captura loopback.\n"
            "Verifica que PyAudioWPatch este instalado "
            "(pip install PyAudioWPatch) y que Windows tenga WASAPI "
            "habilitado en el dispositivo de reproduccion."
        )

    if name is None:
        wasapi_info = pa.get_host_api_info_by_type(pyaudio.paWASAPI)
        default = pa.get_device_info_by_index(wasapi_info["defaultOutputDevice"])
        for c in candidates:
            if default["name"] in c["name"]:
                return c
        log.warning(
            "No pude emparejar el dispositivo de reproduccion por defecto "
            "('%s') con un loopback; uso el primero de la lista.",
            default["name"],
        )
        return candidates[0]

    matches = [c for c in candidates if name.lower() in c["name"].lower()]
    if not matches:
        names = "\n".join(f"  [{c['index']}] {c['name']}" for c in candidates)
        raise SystemExit(
            f"No encontre un dispositivo loopback que contenga '{name}'.\n"
            f"Disponibles:\n{names}"
        )
    if len(matches) > 1:
        print(
            f"Aviso: '{name}' coincide con {len(matches)} dispositivos "
            "loopback, uso el primero:"
        )
        for c in matches:
            print(f"   [{c['index']}] {c['name']}")
    return matches[0]


class LoopbackCapture:
    """Abre un stream de captura loopback y empuja frames mono al tamaño y
    tasa de muestreo pedidos, via el callback `on_frame` (igual forma que el
    callback de entrada de sounddevice: un array float32 por frame)."""

    def __init__(
        self,
        device_name: str | None,
        frame_samples: int,
        target_rate: int,
        on_frame: Callable[[np.ndarray], None],
    ) -> None:
        import pyaudiowpatch as pyaudio

        self._pyaudio = pyaudio
        self._pa = pyaudio.PyAudio()
        try:
            self._device = _find_loopback_device(self._pa, device_name)
        except Exception:
            self._pa.terminate()
            raise

        self._native_rate = int(self._device["defaultSampleRate"])
        self._channels = int(self._device["maxInputChannels"])
        self._target_rate = target_rate
        self._frame_samples = frame_samples
        self._on_frame = on_frame
        # Cola de muestras remuestreadas que no alcanzaron a formar un frame
        # completo en el callback anterior.
        self._carry = np.zeros(0, dtype=np.float32)

        log.info(
            "Loopback: %s (%d Hz, %d canal(es))",
            self._device["name"],
            self._native_rate,
            self._channels,
        )

        self._stream = self._pa.open(
            format=pyaudio.paInt16,
            channels=self._channels,
            rate=self._native_rate,
            frames_per_buffer=0,
            input=True,
            input_device_index=self._device["index"],
            stream_callback=self._callback,
        )

    def _callback(self, in_data, frame_count, time_info, status):
        samples = np.frombuffer(in_data, dtype=np.int16).astype(np.float32) / 32768.0
        if self._channels > 1:
            samples = samples.reshape(-1, self._channels).mean(axis=1)

        if self._native_rate != self._target_rate:
            n_out = max(1, round(len(samples) * self._target_rate / self._native_rate))
            x_old = np.linspace(0.0, 1.0, num=len(samples), endpoint=False)
            x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
            samples = np.interp(x_new, x_old, samples).astype(np.float32)

        buf = np.concatenate([self._carry, samples])
        n_frames = len(buf) // self._frame_samples
        for i in range(n_frames):
            frame = buf[i * self._frame_samples : (i + 1) * self._frame_samples]
            self._on_frame(frame.copy())
        self._carry = buf[n_frames * self._frame_samples :]

        return (None, self._pyaudio.paContinue)

    def start(self) -> None:
        self._stream.start_stream()

    def stop(self) -> None:
        try:
            self._stream.stop_stream()
            self._stream.close()
        finally:
            self._pa.terminate()
