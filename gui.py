"""Interfaz grafica: vista en vivo y ajustes.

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
desde `after()`, que si corre en el hilo de tkinter.

Nada aqui bloquea: si el pipeline va rapido y la cola se llena, se pierden
refrescos de VU meter y no pasa nada. Lo que no se puede perder -- los textos
y los tiempos -- llega en eventos aparte y la cola es lo bastante grande.

QUE SE PUEDE CAMBIAR EN CALIENTE
--------------------------------
Casi nada, y la pestana de Ajustes lo dice en vez de fingir. El umbral del
VAD si (el Endpointer lo lee de la config en cada frame), pero los silencios
se convierten a numero de frames al construirlo, y el modelo y los
dispositivos se fijan al arrancar. Lo demas se guarda y se aplica al
reiniciar.
"""

from __future__ import annotations

import json
import queue
import threading
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, ttk

import sounddevice as sd

import settings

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


def dispositivos(entrada: bool) -> list[str]:
    """Nombres de dispositivo para los desplegables, sin duplicar.

    El mismo aparato sale una vez por API de audio. Se muestra el nombre a
    secas porque es lo que se guarda en la configuracion: los indices cambian
    al enchufar cualquier cosa, los nombres no.
    """
    clave = "max_input_channels" if entrada else "max_output_channels"
    vistos, salida = set(), []
    for d in sd.query_devices():
        nombre = d["name"]
        if d[clave] > 0 and nombre not in vistos:
            vistos.add(nombre)
            salida.append(nombre)
    return salida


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
    def __init__(self, pipeline, run_kwargs: dict, config_path: Path | None = None):
        super().__init__()
        self.pipeline = pipeline
        self.cfg = pipeline.cfg
        self.run_kwargs = run_kwargs
        self.config_path = config_path
        self.eventos: queue.Queue = queue.Queue(maxsize=500)
        pipeline.ui_events = self.eventos
        self._hilo: threading.Thread | None = None

        self.title("Traslate — ES ↔ EN")
        self.configure(bg=FONDO)
        self.geometry("780x620")
        self.minsize(660, 480)

        self._estilo()
        self._construye()
        self.protocol("WM_DELETE_WINDOW", self._cerrar)
        self.after(50, self._drena)

    # -- construccion ---------------------------------------------------

    def _estilo(self) -> None:
        s = ttk.Style(self)
        # 'clam' es el unico tema de ttk que deja repintar de verdad; con el
        # nativo de Windows los colores se ignoran y quedan widgets claros
        # sobre fondo oscuro.
        s.theme_use("clam")
        s.configure("TNotebook", background=FONDO, borderwidth=0)
        s.configure("TNotebook.Tab", background=PANEL, foreground=TENUE,
                    padding=(16, 7), borderwidth=0)
        s.map("TNotebook.Tab", background=[("selected", FONDO)],
              foreground=[("selected", TEXTO)])
        s.configure("TCombobox", fieldbackground=PANEL, background=PANEL,
                    foreground=TEXTO, arrowcolor=TENUE, borderwidth=0)
        # En estado 'readonly' -- que es como estan todos -- ttk aplica una
        # paleta distinta que ignora configure(). Sin este map, el texto sale
        # oscuro sobre fondo oscuro y los desplegables se ven vacios.
        s.map("TCombobox",
              fieldbackground=[("readonly", PANEL)],
              foreground=[("readonly", TEXTO)],
              selectbackground=[("readonly", PANEL)],
              selectforeground=[("readonly", TEXTO)])
        # La lista desplegable es un Listbox de Tk clasico, no un widget ttk:
        # no hereda del tema y se configura por option database.
        self.option_add("*TCombobox*Listbox.background", PANEL)
        self.option_add("*TCombobox*Listbox.foreground", TEXTO)
        self.option_add("*TCombobox*Listbox.selectBackground", ACENTO)
        self.option_add("*TCombobox*Listbox.selectForeground", FONDO)
        s.configure("TScale", background=FONDO, troughcolor=PANEL)
        s.configure("Vertical.TScrollbar", background=PANEL, troughcolor=FONDO,
                    arrowcolor=TENUE, borderwidth=0)

    def _construye(self) -> None:
        self.tabs = ttk.Notebook(self)
        # Sin esto, Ctrl+Tab no cambia de pestana: ttk no habilita el
        # recorrido por teclado por defecto.
        self.tabs.enable_traversal()
        self.tabs.pack(fill="both", expand=True, padx=10, pady=10)

        vivo = tk.Frame(self.tabs, bg=FONDO)
        contenedor = tk.Frame(self.tabs, bg=FONDO)
        self.tabs.add(vivo, text="En vivo")
        self.tabs.add(contenedor, text="Ajustes")

        self._construye_vivo(vivo)
        self._construye_ajustes(self._con_scroll(contenedor))

    def _con_scroll(self, contenedor):
        """Devuelve un marco desplazable dentro de `contenedor`.

        Los ajustes no caben en la ventana: en la primera version el boton de
        Guardar quedaba por debajo del borde inferior y no habia forma de
        llegar a el. Y la lista solo va a crecer.
        """
        lienzo = tk.Canvas(contenedor, bg=FONDO, highlightthickness=0)
        barra = ttk.Scrollbar(contenedor, orient="vertical", command=lienzo.yview)
        interior = tk.Frame(lienzo, bg=FONDO)

        ventana = lienzo.create_window((0, 0), window=interior, anchor="nw")
        lienzo.configure(yscrollcommand=barra.set)
        barra.pack(side="right", fill="y")
        lienzo.pack(side="left", fill="both", expand=True)

        interior.bind("<Configure>",
                      lambda e: lienzo.configure(scrollregion=lienzo.bbox("all")))
        # Que el interior siga el ancho del lienzo, o los widgets quedan
        # apretados a la izquierda al maximizar.
        lienzo.bind("<Configure>",
                    lambda e: lienzo.itemconfigure(ventana, width=e.width))
        # Rueda del raton. bind_all seria mas comodo pero robaria la rueda a
        # la pestana de subtitulos, que tiene su propio scroll.
        for w in (lienzo, interior):
            w.bind("<MouseWheel>",
                   lambda e: lienzo.yview_scroll(-int(e.delta / 120), "units"))
        return interior

    def _construye_vivo(self, raiz) -> None:
        cab = tk.Frame(raiz, bg=FONDO)
        cab.pack(fill="x", padx=4, pady=(8, 6))

        self.estado = tk.Label(cab, text="Cargando modelos…", bg=FONDO,
                               fg=AMBAR, font=("Segoe UI", 12, "bold"))
        self.estado.pack(side="left")

        tk.Button(cab, text="Detener", command=self._cerrar, bg=PANEL,
                  fg=TEXTO, relief="flat", activebackground=ROJO,
                  padx=14, pady=4).pack(side="right")
        tk.Button(cab, text="Exportar sesión", command=self._exporta, bg=PANEL,
                  fg=TEXTO, relief="flat", activebackground=ACENTO,
                  padx=14, pady=4).pack(side="right", padx=8)

        niveles = tk.Frame(raiz, bg=PANEL)
        niveles.pack(fill="x", padx=4, pady=6)
        tk.Label(niveles, text="Micrófono", bg=PANEL, fg=TENUE,
                 font=("Segoe UI", 9)).grid(row=0, column=0, sticky="w", padx=10, pady=8)
        self.vu_out = VUMeter(niveles, color=ACENTO)
        self.vu_out.grid(row=0, column=1, padx=10)
        tk.Label(niveles, text="Remoto", bg=PANEL, fg=TENUE,
                 font=("Segoe UI", 9)).grid(row=0, column=2, sticky="w", padx=10)
        self.vu_in = VUMeter(niveles, color=VERDE)
        self.vu_in.grid(row=0, column=3, padx=10)

        # Linea provisional: se sobreescribe con cada parcial y se vacia al
        # cerrar el turno. Va en su propia etiqueta y NO en el transcript,
        # porque un parcial se corrige con el siguiente: si se insertara en el
        # texto habria que borrarlo y reescribirlo, y el usuario veria la
        # traduccion parpadear.
        self.provisional = tk.Label(raiz, text="", bg=FONDO, fg=AMBAR,
                                    font=("Segoe UI", 11, "italic"),
                                    anchor="w", justify="left", wraplength=700)
        self.provisional.pack(fill="x", padx=6, pady=(2, 0))

        cuerpo = tk.Frame(raiz, bg=FONDO)
        cuerpo.pack(fill="both", expand=True, padx=4, pady=6)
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

        self.pie = tk.Label(raiz, text="", bg=FONDO, fg=TENUE,
                            font=("Consolas", 9), anchor="w")
        self.pie.pack(fill="x", padx=4, pady=(0, 6))

    def _construye_ajustes(self, raiz) -> None:
        self.campos: dict[str, tk.Variable] = {}
        r = 0

        def seccion(titulo):
            nonlocal r
            tk.Label(raiz, text=titulo, bg=FONDO, fg=ACENTO,
                     font=("Segoe UI", 10, "bold")).grid(
                row=r, column=0, columnspan=3, sticky="w", padx=8, pady=(14, 4))
            r += 1

        def combo(etiqueta, clave, valores, valor):
            nonlocal r
            tk.Label(raiz, text=etiqueta, bg=FONDO, fg=TEXTO,
                     font=("Segoe UI", 10)).grid(row=r, column=0, sticky="w", padx=(16, 8), pady=3)
            var = tk.StringVar(value=valor or "")
            ttk.Combobox(raiz, textvariable=var, values=valores, width=42,
                         state="readonly").grid(row=r, column=1, sticky="w", pady=3)
            self.campos[clave] = var
            r += 1

        def escala(etiqueta, clave, desde, hasta, valor, resolucion=1):
            nonlocal r
            tk.Label(raiz, text=etiqueta, bg=FONDO, fg=TEXTO,
                     font=("Segoe UI", 10)).grid(row=r, column=0, sticky="w", padx=(16, 8), pady=3)
            var = tk.DoubleVar(value=valor)
            marco = tk.Frame(raiz, bg=FONDO)
            marco.grid(row=r, column=1, sticky="w", pady=3)
            eco = tk.Label(marco, text=str(valor), bg=FONDO, fg=TENUE,
                           font=("Consolas", 9), width=6)
            tk.Scale(marco, from_=desde, to=hasta, resolution=resolucion,
                     orient="horizontal", variable=var, length=280,
                     bg=FONDO, fg=TEXTO, troughcolor=PANEL, highlightthickness=0,
                     showvalue=False, command=lambda v: eco.config(
                         text=f"{float(v):g}")).pack(side="left")
            eco.pack(side="left", padx=6)
            self.campos[clave] = var
            r += 1

        def casilla(etiqueta, clave, valor):
            nonlocal r
            var = tk.BooleanVar(value=valor)
            tk.Checkbutton(raiz, text=etiqueta, variable=var, bg=FONDO,
                           fg=TEXTO, selectcolor=PANEL, activebackground=FONDO,
                           activeforeground=TEXTO, font=("Segoe UI", 10),
                           highlightthickness=0, bd=0).grid(
                row=r, column=0, columnspan=2, sticky="w", padx=(14, 8), pady=2)
            self.campos[clave] = var
            r += 1

        rt, vad, stt = self.cfg.routing, self.cfg.vad, self.cfg.stt

        seccion("Dispositivos")
        combo("Micrófono", "input_device", dispositivos(True), rt.input_device)
        combo("Salida traducida", "output_device", dispositivos(False), rt.output_device)
        combo("Loopback (audio remoto)", "loopback_device",
              [""] + dispositivos(False), rt.loopback_device)
        combo("Salida del TTS entrante", "incoming_output_device",
              [""] + dispositivos(False), rt.incoming_output_device)
        combo("Modo", "mode", ["call", "inperson"], rt.mode)

        seccion("Reconocimiento")
        combo("Modelo", "model_size", ["tiny", "base", "small"], stt.model_size)
        escala("Hilos de CPU", "cpu_threads", 1, 8, stt.cpu_threads)
        casilla("Sembrar el decoder con el glosario (--stt-prompt)",
                "use_prompt", stt.use_prompt)

        seccion("Detección de voz")
        escala("Umbral del VAD", "threshold", 0.1, 0.9, vad.threshold, 0.05)
        escala("Silencio para cerrar (ms)", "hard_silence_ms", 150, 800, vad.hard_silence_ms, 10)
        escala("Cierre en blando (ms)", "soft_silence_ms", 32, 400, vad.soft_silence_ms, 32)
        casilla("Turn-taking especulativo", "speculative", vad.speculative)
        casilla("Subtítulos parciales mientras hablas", "partials", vad.partials)
        escala("Intervalo de parciales (ms)", "partial_interval_ms",
               800, 3000, vad.partial_interval_ms, 100)

        seccion("Audio")
        casilla("Cancelación de eco (experimental)", "aec_enabled", rt.aec_enabled)
        casilla("Gate half-duplex", "half_duplex", rt.half_duplex)
        casilla("Voz para la dirección entrante", "incoming_tts_enabled",
                rt.incoming_tts_enabled)

        r += 1
        pie = tk.Frame(raiz, bg=FONDO)
        pie.grid(row=r, column=0, columnspan=3, sticky="we", padx=8, pady=16)
        tk.Button(pie, text="Guardar ajustes", command=self._guarda, bg=ACENTO,
                  fg=FONDO, relief="flat", padx=18, pady=6,
                  font=("Segoe UI", 10, "bold")).pack(side="left")
        self.aviso_ajustes = tk.Label(
            pie,
            text="El umbral del VAD se aplica al momento; el resto, al reiniciar.",
            bg=FONDO, fg=TENUE, font=("Segoe UI", 9))
        self.aviso_ajustes.pack(side="left", padx=14)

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

    # -- ajustes --------------------------------------------------------

    def _guarda(self) -> None:
        rt, vad, stt = self.cfg.routing, self.cfg.vad, self.cfg.stt
        v = {k: var.get() for k, var in self.campos.items()}

        # Los desplegables opcionales usan "" para decir "ninguno"; la config
        # espera None, y guardar "" haria que resolve_device buscara un
        # dispositivo cuyo nombre contiene la cadena vacia -- o sea, el primero.
        for clave in ("input_device", "output_device", "loopback_device",
                      "incoming_output_device"):
            setattr(rt, clave, v[clave].strip() or None)
        rt.mode = v["mode"]
        rt.aec_enabled = v["aec_enabled"]
        rt.half_duplex = v["half_duplex"]
        rt.incoming_tts_enabled = v["incoming_tts_enabled"]

        stt.model_size = v["model_size"]
        stt.cpu_threads = int(v["cpu_threads"])
        stt.use_prompt = v["use_prompt"]

        vad.threshold = float(v["threshold"])
        vad.hard_silence_ms = int(v["hard_silence_ms"])
        vad.soft_silence_ms = int(v["soft_silence_ms"])
        vad.speculative = v["speculative"]
        vad.partials = v["partials"]
        vad.partial_interval_ms = int(v["partial_interval_ms"])

        if vad.soft_silence_ms >= vad.hard_silence_ms:
            self.aviso_ajustes.config(
                text="El cierre en blando debe ser menor que el silencio de cierre.",
                fg=ROJO)
            return

        settings.mirror_stt(self.cfg)
        destino = settings.save(self.cfg, self.config_path)
        self.aviso_ajustes.config(
            text=f"Guardado en {destino.name}. El umbral del VAD ya está activo; "
                 f"el resto, al reiniciar.", fg=VERDE)

    def _exporta(self) -> None:
        """Vuelca la sesion a JSONL: una linea por turno, con textos y tiempos.

        JSONL y no JSON para que un volcado a medias siga siendo legible linea
        a linea, y para poder concatenar sesiones sin reparsear nada.
        """
        if not self.pipeline.timings:
            self.pie.config(text="No hay turnos que exportar todavía.")
            return
        sugerido = f"traslate-{datetime.now():%Y%m%d-%H%M}.jsonl"
        ruta = filedialog.asksaveasfilename(
            defaultextension=".jsonl", initialfile=sugerido,
            filetypes=[("JSON Lines", "*.jsonl"), ("Todos", "*.*")])
        if not ruta:
            return
        with open(ruta, "w", encoding="utf-8") as f:
            for t in self.pipeline.timings:
                f.write(json.dumps({
                    "direccion": t.direction,
                    "origen": t.source_text,
                    "destino": t.target_text,
                    "audio_s": round(t.audio_seconds, 2),
                    "stt_esperado_ms": round(t.stt_wait_ms),
                    "stt_real_ms": round(t.stt_total_ms),
                    "mt_ms": round(t.mt_ms),
                    "tts_ms": round(t.tts_first_chunk_ms),
                    "jitter_ms": round(t.queue_wait_ms),
                    "render_ms": round(t.render_ms),
                    "total_ms": round(t.total_to_audio_ms),
                    "especulativo": t.speculative,
                }, ensure_ascii=False) + "\n")
        self.pie.config(text=f"Exportados {len(self.pipeline.timings)} turnos a {ruta}")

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
            vu = self.vu_in if ev["direction"] == "in" else self.vu_out
            vu.set(ev["rms"])
            # Gris mientras el gate esta cerrado: el medidor sigue moviendose
            # con tu voz, pero ese audio NO se esta grabando. Sin la señal de
            # color, ver la barra subir invita a pensar que si.
            vu.itemconfigure(vu._barra,
                             fill=TENUE if ev.get("muted") else vu.color)
        elif kind == "muted_speech":
            self.provisional.config(
                text="⚠  Estás hablando mientras suena la traducción: ese audio "
                     "se descarta. Activa la cancelación de eco en Ajustes.",
                fg=ROJO)
            # Se limpia sola: es un aviso, no un estado permanente.
            self.after(4000, lambda: self.provisional.config(text="", fg=AMBAR))
        elif kind == "status":
            self.estado.config(text=ev["text"],
                               fg=AMBAR if ev.get("busy") else VERDE)
        elif kind == "partial":
            self.provisional.config(text=f'··  {ev["target"]}')
        elif kind == "source":
            # Llego el texto definitivo: el provisional ya no aporta nada.
            self.provisional.config(text="")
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
            tiempos = self.pipeline.timings
            self.pie.config(
                text=f"ultimo turno: {t.total_to_audio_ms:.0f} ms   |   "
                f"turnos: {len(tiempos)}   |   "
                f"media: {sum(x.total_to_audio_ms for x in tiempos) / len(tiempos):.0f} ms"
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


def lanza(pipeline, config_path=None, primera_vez=False, **run_kwargs) -> None:
    ventana = LiveView(pipeline, run_kwargs, config_path)
    ventana.estado.config(text="Escuchando", fg=VERDE)
    if primera_vez:
        # Sin configuracion guardada, lo primero que hace falta es elegir
        # dispositivos: abrir en "En vivo" dejaria al usuario mirando una
        # ventana que no sabe por donde escucha ni por donde habla.
        ventana.tabs.select(1)
    ventana.arranca()
