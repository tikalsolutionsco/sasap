"""Vista en vivo con tkinter.

POR QUE TKINTER
---------------
Viene con Python. Dear PyGui o CustomTkinter se ven mejor, pero anaden una
dependencia mas que instalar -- y en este proyecto ya hemos visto tres
librerias que no compilan en esta maquina. Una interfaz que no arranca no se
ve bien de ninguna manera.

COMO HABLA CON EL PIPELINE
--------------------------
En un solo sentido y por cola. tkinter solo tolera llamadas desde su propio
hilo, y el pipeline vive en tres hilos distintos (captura, VAD, proceso). Asi
que el pipeline publica diccionarios en `ui_events` y esta ventana los drena
desde `after()`, que sí corre en el hilo de tkinter.

Nada aqui bloquea: si el pipeline va rapido y la cola se llena, se pierden
refrescos de VU meter y no pasa nada. Lo que no se puede perder -- los textos
y los tiempos -- llega en eventos aparte y la cola es lo bastante grande.
"""

from __future__ import annotations

import queue
import threading
import tkinter as tk
from tkinter import ttk

# Paleta sobria: la ventana va a estar horas abierta al lado de una
# videollamada, asi que nada que llame la atencion sin motivo.
FONDO = "#1e1e2e"
PANEL = "#282a36"
TEXTO = "#e6e6e6"
TENUE = "#8a8fa3"
ACENTO = "#5aa9e6"
VERDE = "#79c47a"
AMBAR = "#e0a458"
ROJO = "#e06c75"


class VUMeter(tk.Canvas):
    """Barra de nivel. Muestra el pico reciente ademas del valor actual:
    sin el pico, un nivel que sube y baja rapido parece que no se mueve."""

    def __init__(self, master, ancho=180, alto=14, color=ACENTO):
        super().__init__(master, width=ancho, height=alto,
                         bg=PANEL, highlightthickness=0)
        self.ancho, self.alto, self.color = ancho, alto, color
        self._pico = 0.0
        self._barra = self.create_rectangle(0, 0, 0, alto, fill=color, width=0)
        self._marca = self.create_line(0, 0, 0, alto, fill=TEXTO, width=1)

    def set(self, rms: float) -> None:
        # Escala logaritmica: en lineal, la voz normal apenas despega del
        # cero y el medidor no dice nada util.
        nivel = min(1.0, max(0.0, (20 * (rms + 1e-9) ** 0.5)))
        self._pico = max(nivel, self._pico * 0.92)
        self.coords(self._barra, 0, 0, self.ancho * nivel, self.alto)
        x = self.ancho * self._pico
        self.coords(self._marca, x, 0, x, self.alto)


class LiveView(tk.Tk):
    def __init__(self, pipeline, run_kwargs: dict):
        super().__init__()
        self.pipeline = pipeline
        self.run_kwargs = run_kwargs
        self.eventos: queue.Queue = queue.Queue(maxsize=500)
        pipeline.ui_events = self.eventos
        self._hilo: threading.Thread | None = None

        self.title("Traslate — ES ↔ EN")
        self.configure(bg=FONDO)
        self.geometry("760x560")
        self.minsize(620, 420)

        self._construye()
        self.protocol("WM_DELETE_WINDOW", self._cerrar)
        self.after(50, self._drena)

    # -- construccion ---------------------------------------------------

    def _construye(self) -> None:
        cab = tk.Frame(self, bg=FONDO)
        cab.pack(fill="x", padx=14, pady=(12, 6))

        self.estado = tk.Label(cab, text="Cargando modelos…", bg=FONDO,
                               fg=AMBAR, font=("Segoe UI", 12, "bold"))
        self.estado.pack(side="left")

        self.boton = tk.Button(cab, text="Detener", command=self._cerrar,
                               bg=PANEL, fg=TEXTO, relief="flat",
                               activebackground=ROJO, padx=14, pady=4)
        self.boton.pack(side="right")

        niveles = tk.Frame(self, bg=PANEL)
        niveles.pack(fill="x", padx=14, pady=6)
        tk.Label(niveles, text="Micrófono", bg=PANEL, fg=TENUE,
                 font=("Segoe UI", 9)).grid(row=0, column=0, sticky="w", padx=10, pady=8)
        self.vu_out = VUMeter(niveles, color=ACENTO)
        self.vu_out.grid(row=0, column=1, padx=10)
        tk.Label(niveles, text="Remoto", bg=PANEL, fg=TENUE,
                 font=("Segoe UI", 9)).grid(row=0, column=2, sticky="w", padx=10)
        self.vu_in = VUMeter(niveles, color=VERDE)
        self.vu_in.grid(row=0, column=3, padx=10)

        cuerpo = tk.Frame(self, bg=FONDO)
        cuerpo.pack(fill="both", expand=True, padx=14, pady=6)
        self.texto = tk.Text(cuerpo, bg=PANEL, fg=TEXTO, relief="flat",
                             wrap="word", font=("Segoe UI", 11),
                             padx=12, pady=10, state="disabled")
        barra = ttk.Scrollbar(cuerpo, command=self.texto.yview)
        self.texto.configure(yscrollcommand=barra.set)
        barra.pack(side="right", fill="y")
        self.texto.pack(side="left", fill="both", expand=True)

        self.texto.tag_configure("origen", foreground=TENUE,
                                 font=("Segoe UI", 10), spacing1=8)
        self.texto.tag_configure("destino", foreground=TEXTO,
                                 font=("Segoe UI", 12, "bold"), spacing3=2)
        self.texto.tag_configure("entrante", foreground=VERDE,
                                 font=("Segoe UI", 12, "bold"), spacing3=2)
        self.texto.tag_configure("tiempos", foreground=TENUE,
                                 font=("Consolas", 9), spacing3=6)
        self.texto.tag_configure("fallo", foreground=ROJO,
                                 font=("Segoe UI", 10))

        self.pie = tk.Label(self, text="", bg=FONDO, fg=TENUE,
                            font=("Consolas", 9), anchor="w")
        self.pie.pack(fill="x", padx=14, pady=(0, 10))

    # -- ciclo de vida --------------------------------------------------

    def arranca(self) -> None:
        """Lanza el pipeline en su propio hilo y entra en el bucle de tkinter.

        El pipeline tarda ~10 s en cargar modelos. Hacerlo aqui y no antes de
        crear la ventana es deliberado: se ve algo en pantalla desde el primer
        segundo en vez de diez segundos de nada.
        """
        self._hilo = threading.Thread(
            target=self._corre_pipeline, name="pipeline", daemon=True
        )
        self._hilo.start()
        self.mainloop()

    def _corre_pipeline(self) -> None:
        # COM por hilo. En Windows, WASAPI y WDM-KS son APIs COM y PortAudio
        # exige que el hilo que abre el stream tenga COM inicializado. tkinter
        # se queda con el hilo principal, asi que el pipeline corre en uno
        # nuevo -- y sin esta llamada falla con un error que no dice nada del
        # problema real:
        #
        #   PortAudioError: Error starting stream: Unanticipated host error
        #   [PaErrorCode -9999] ... [Windows WDM-KS error -9999]
        #
        # Por consola no pasaba porque ahi el stream se abre en el hilo
        # principal, donde Python ya inicializo COM.
        try:
            import ctypes

            # COINIT_APARTMENTTHREADED. S_OK(0), S_FALSE(1) y RPC_E_CHANGED_MODE
            # son todos aceptables: significan que COM ya quedo listo.
            ctypes.windll.ole32.CoInitializeEx(None, 0x2)
        except (AttributeError, OSError):
            pass  # fuera de Windows no aplica

        try:
            self.pipeline.run(**self.run_kwargs)
        except Exception as exc:  # que un fallo no deje la ventana muda
            self.eventos.put({"kind": "error", "text": f"{type(exc).__name__}: {exc}"})

    def _cerrar(self) -> None:
        self.pipeline._stop.set()
        self.estado.config(text="Cerrando…", fg=AMBAR)
        self.update_idletasks()
        if self._hilo is not None:
            self._hilo.join(timeout=3.0)
        self.destroy()

    # -- eventos --------------------------------------------------------

    def _drena(self) -> None:
        # Tope por pasada: si el pipeline produce mas rapido de lo que
        # dibujamos, mejor perder refrescos que congelar la ventana.
        for _ in range(80):
            try:
                ev = self.eventos.get_nowait()
            except queue.Empty:
                break
            self._maneja(ev)
        self.after(50, self._drena)

    def _maneja(self, ev: dict) -> None:
        kind = ev.get("kind")
        if kind == "level":
            (self.vu_in if ev["direction"] == "in" else self.vu_out).set(ev["rms"])
        elif kind == "status":
            self.estado.config(text=ev["text"],
                               fg=AMBAR if ev.get("busy") else VERDE)
        elif kind == "source":
            self._escribe(f'{ev["label"]}  {ev["text"]}\n', "origen")
        elif kind == "target":
            tag = "entrante" if ev["direction"] == "in" else "destino"
            self._escribe(f'{ev["label"]}  {ev["text"]}\n', tag)
        elif kind == "turn":
            t = ev["timing"]
            self._escribe(
                f"     STT {t.stt_wait_ms:.0f} ms · MT {t.mt_ms:.0f} · "
                f"TTS {t.tts_first_chunk_ms:.0f} · TOTAL {t.total_to_audio_ms:.0f} ms\n",
                "tiempos",
            )
            self.pie.config(
                text=f"ultimo turno: {t.total_to_audio_ms:.0f} ms   |   "
                f"turnos: {len(self.pipeline.timings)}   |   "
                f"media: {sum(x.total_to_audio_ms for x in self.pipeline.timings) / len(self.pipeline.timings):.0f} ms"
            )
        elif kind == "error":
            self._escribe(f'⚠  {ev["text"]}\n', "fallo")
            self.estado.config(text="Error", fg=ROJO)

    def _escribe(self, texto: str, tag: str) -> None:
        self.texto.config(state="normal")
        self.texto.insert("end", texto, tag)
        # Recorte: una sesion larga acumularia megabytes en el widget y
        # tkinter se vuelve lento mucho antes de quedarse sin memoria.
        if float(self.texto.index("end-1c").split(".")[0]) > 600:
            self.texto.delete("1.0", "200.0")
        self.texto.see("end")
        self.texto.config(state="disabled")


def lanza(pipeline, **run_kwargs) -> None:
    ventana = LiveView(pipeline, run_kwargs)
    ventana.estado.config(text="Escuchando", fg=VERDE)
    ventana.arranca()
