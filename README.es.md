# Traslate — traductor de voz ES↔EN, local y en CPU

> Versión en español. El README principal está en [inglés](README.md).

![Vista en vivo](docs/img/live.png)

Tu voz en español entra por el micrófono y sale en inglés por el cable virtual
(videollamada) o por los parlantes (presencial). Todo corre en local: sin
nube, sin claves de API, sin coste por minuto y sin conexión.

Opcionalmente **bidireccional**: con `--loopback` captura lo que dice el otro
participante y te lo traduce al español, en subtítulos y/o voz.

## Latencia medida

En un **i7-8550U** (4 núcleos, 15 W), modelo `base`, salida WASAPI:

| Etapa | media | p90 |
|---|---|---|
| Jitter (cola) | 0 ms | 0 ms |
| STT esperado | 571 ms | 852 ms |
| STT real | 825 ms | 1110 ms |
| MT | 37 ms | 70 ms |
| TTS | 107 ms | 205 ms |
| Render | 25 ms | 25 ms |
| **TOTAL** | **716 ms** | **939 ms** |

Percibido = `TOTAL` + los 320 ms que el VAD espera para confirmar el fin de
frase ≈ **1,0 s**. Con `--model tiny` baja a ~0,8 s, a costa de transcribir
bastante peor.

`STT esperado` es lo que **bloqueas**; `STT real` lo que costó el modelo. La
diferencia es lo que ahorra la especulación (§4).

## 1. Instalar VB-CABLE

Solo para videollamada. Descarga [VB-CABLE](https://vb-audio.com/Cable/) →
descomprime → clic derecho en `VBCABLE_Setup_x64.exe` → **Ejecutar como
administrador** → reinicia.

| Dispositivo | Qué es | Quién lo usa |
|---|---|---|
| `CABLE Input` | reproducción | tu app escribe el TTS aquí |
| `CABLE Output` | grabación | Zoom/Meet lo elige como micrófono |

## 2. Entorno

Python 3.10–3.12 (3.13 aún tiene huecos de wheels en este stack).

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu
python setup_models.py
```

`torch` solo hace falta para convertir Opus-MT a CTranslate2. Después del
setup puedes hacer `pip uninstall torch` y el pipeline sigue corriendo.

## 3. Correr

**La forma más simple: doble clic en `traslate-gui.bat`.** Abre la ventana
usando el `venv` del proyecto, sin activar nada.

Desde la terminal, los comandos de este README asumen que **activaste el
entorno**:

```powershell
venv\Scriptsctivate
```

Sin eso, `python main.py` usa el Python del sistema y falla con
`ModuleNotFoundError: No module named 'sounddevice'`. Si prefieres no
activarlo, usa los lanzadores (`traslate.bat`, `traslate-gui.bat`) o la ruta
completa: `.env\Scripts\python.exe main.py`.

```powershell
python main.py --list-devices
```

Un mismo altavoz aparece varias veces, una por API de audio. **Da el nombre,
no el índice**: el programa prefiere WASAPI automáticamente, que es la que
menos latencia tiene (25 ms frente a 183 ms de MME).

```powershell
# Presencial: el inglés sale por los parlantes
python main.py --mode inperson --input "Micrófono" --output "Altavoz"

# Videollamada: el inglés va al cable, tú con audífonos
python main.py --mode call --input "Micrófono" --output "CABLE Input"

# Videollamada bidireccional
python main.py --mode call --input "Micrófono" --output "CABLE Input" ^
    --loopback "Altavoz" --incoming-output "Audífonos"
```

En Zoom/Meet/Teams elige **`CABLE Output`** como micrófono.

### Guarda tus ajustes una vez

Repetir seis banderas en cada arranque es la vía rápida a probar una
configuración distinta de la que crees. Guárdalas:

```powershell
python main.py --save-config --mode inperson --input "Micrófono" --output "Altavoz" ^
    --model base --threads 3 --soft-silence 64 --silence 320 --vad-threshold 0.65
```

A partir de ahí basta con:

```powershell
python main.py
```

Con ventana en vez de consola:

```powershell
python main.py --gui
```

Dos pestañas:

- **En vivo** — subtítulos, nivel del micrófono y del audio remoto, latencias
  por turno y media acumulada. El botón *Exportar sesión* vuelca todo a JSONL:
  una línea por turno, con los textos y los tiempos de cada etapa.
- **Ajustes** — dispositivos, modelo, hilos, umbrales del VAD, AEC y gate.
  *Guardar* escribe el mismo `config.json` que `--save-config`.

Usa `tkinter`, que viene con Python: sin dependencias que instalar.

Casi nada se aplica en caliente, y la pestaña lo dice en vez de fingir: el
umbral del VAD sí (el endpointer lo lee en cada frame), pero los silencios se
convierten a número de frames al construirlo, y el modelo y los dispositivos
se fijan al arrancar. Lo demás se guarda y se aplica al reiniciar.

Sin configuración guardada, la ventana abre directamente en *Ajustes*: lo
primero que hace falta es elegir por dónde escucha y por dónde habla.

Los dos lanzadores, para doble clic:

| Archivo | Qué abre |
|---|---|
| `traslate-gui.bat` | la ventana (consola minimizada detrás) |
| `traslate.bat` | solo consola; pausa al final para leer el resumen |

Ambos aceptan banderas: `traslate-gui.bat --model tiny`.

| Bandera | Qué hace |
|---|---|
| `--save-config` | guarda los ajustes actuales y sale |
| `--show-config` | imprime los ajustes efectivos y sale |
| `--no-config` | ignora el archivo, usa solo los valores por defecto |
| `--config RUTA` | usa otro archivo (útil para tener varios perfiles) |

Precedencia: **defaults de `config.py` < archivo guardado < banderas**. Así que
puedes probar algo puntual sin reescribir nada:

```powershell
python main.py --model tiny          # todo lo guardado, pero con tiny
```

El archivo vive en `%APPDATA%\Traslate\config.json`, es JSON legible y se
puede editar a mano — que es la forma de desactivar algo que guardaste
activado, porque banderas como `--no-gate` solo apagan, no encienden. Bórralo
para volver a los valores por defecto.

Varios perfiles, con `--config`:

```powershell
python main.py --config perfiles\teams.json
python main.py --config perfiles\presencial.json
```

`--threads 3` importa: son 4 núcleos físicos y Whisper compite con el MT, el
VAD y el TTS. Con `--threads 6` el STT costaba 1226 ms; con 3, 493 ms.

### 3.1 Dirección entrante (EN→ES, `--loopback`)

Captura por WASAPI loopback lo que tu sistema reproduce —es decir, al otro
participante—, lo transcribe, lo traduce e imprime subtítulos. Con TTS salvo
que uses `--no-incoming-tts`.

Ambas direcciones comparten un solo hilo de proceso y **un solo worker de
STT**: nunca corren dos transcripciones a la vez. Si ambos hablan casi
simultáneamente, una espera en vez de competir por núcleos.

**Sobre el eco:** mientras el TTS entrante suena, la captura loopback se
silencia sola. Es automático.

Lo que ese gate **no** cubre: si el TTS *saliente* suena por el mismo aparato
que `--loopback` escucha, el sistema se traduce a sí mismo en bucle —
verificado, el inglés recién sintetizado vuelve a entrar y sale otra vez en
español. Son dos direcciones con dos gates y ninguno vigila al otro, así que
el programa detecta esa combinación al arrancar y se niega a seguir.

`--output` y `--loopback` tienen que ser aparatos distintos a propósito: uno
va a Zoom, el otro escucha lo que Zoom te manda. La comprobación compara el
nombre del aparato, no el índice, porque el mismo altavoz aparece con varios
índices (uno por API de audio).

## 4. Turn-taking especulativo

El endpointer clásico espera todo el silencio antes de arrancar el STT. Ese
tiempo es latencia pura. Aquí el turno se cierra en dos etapas:

```
habla ──┬── soft_silence ──> SPECULATIVE: arranca el STT de fondo
        │                    el turno sigue siendo reabrible
        ├── habla sostenida ─> REOPEN: descarta y sigue acumulando
        └── hard_silence ────> COMMIT: usa el STT que ya viene en vuelo
```

El ahorro **no puede superar `hard_silence - soft_silence`**. Con 320/64 el
techo son 256 ms y se alcanza el 100% de las veces. Bajar más `soft_silence`
da 32 ms; subir `hard_silence` cuesta 1:1 en latencia percibida. Esta vía
está agotada.

Desactívalo con `--no-speculative` para medir la diferencia.

## 5. Subtítulos parciales (`--partials`)

Por defecto el traductor **espera a que calles**. Whisper trabaja por turno
cerrado: el VAD detecta el fin de frase, cierra el turno, y sólo entonces
transcribe. Mientras hablas no sale nada.

`--partials` muestra traducción provisional mientras sigues hablando:

```
··  we are going to work on the SharePoint compo      ← provisional
ES  vamos a trabajar sobre el componente de SharePoint Framework
EN  we are going to work on the SharePoint Framework component
```

**Sólo subtítulos, nunca voz.** Un parcial se corrige con el siguiente, y oír
la traducción repetirse y rectificarse a media frase es peor que esperar.

**No es gratis, y por eso va desactivado.** Un parcial ocupa el mismo worker
de STT que necesita el turno final, así que si el commit llega con un parcial
en vuelo, espera a que termine. El STT cuesta ~825 ms con `base` y ~500 ms
con `tiny` — coste fijo, no depende de cuánto audio le des — y ése es el
retraso máximo que puede sumar.

Dos salvaguardas: si el worker está ocupado, el parcial **se descarta** en vez
de encolarse, y **no se emiten parciales tras el cierre en blando**, cuando el
commit ya está a punto de llegar.

`partial_interval_ms` (1500 ms por defecto) **no puede bajar del coste del
STT** o la cola crece sin límite. Con `base`, no bajes de 1000.

## 6. Glosario

[`glossary.txt`](glossary.txt) lista términos que el traductor **no** debe
traducir. Una entrada por línea:

```
SharePoint Framework      # se protege y vuelve tal cual
spfx => SPFx              # además normaliza la grafía
# comentario
```

Los términos se sustituyen por marcadores antes del MT y se restauran
después. **El formato del marcador importa**, medido contra Opus-MT:

| marcador | sobrevive |
|---|---|
| `__TERM_0__` | no — pierde el índice |
| `<<0>>` | no — se corrompe |
| `XX0XX` | sí |

La grafía del archivo normaliza lo que entrega el STT: `onedrive` → `OneDrive`.

**Límite importante:** el glosario solo protege términos que el STT ya
transcribió bien. Si dices *SPFx* y Whisper escribe *PFA X*, no hay nada que
casar. Para eso está `--stt-prompt`, que siembra el decoder con estos mismos
términos. Va desactivado por defecto: compáralo con tu voz antes de adoptarlo.

## 7. Motores

| Etapa | Modelo | Runtime |
|---|---|---|
| VAD | Silero v5 | onnxruntime |
| STT | faster-whisper int8 | CTranslate2 |
| MT | Helsinki Opus-MT | CTranslate2 |
| TTS | Piper | onnxruntime |

Ninguno necesita PyTorch en ejecución.

### Backend alternativo de STT

El encoder de Whisper procesa **siempre una ventana de 30 s**: medido, 1 s de
audio cuesta lo mismo que 8 s. Ese coste fijo es el suelo del pipeline.
`whisper.cpp` es el único que permite recortar esa ventana (`--audio-ctx`).

**No se recomienda.** A contexto completo es más lento que faster-whisper, y
recortado degrada la transcripción con micrófono real. Se deja disponible
tras `--stt-backend whispercpp` por si cambia el hardware o el modelo.

## 8. Ajustar

| Síntoma | Qué tocar |
|---|---|
| Transcripción con errores | `--model base` o `small` |
| STT lento | `--threads` = núcleos físicos − 1 |
| Te corta a media frase | `--silence 400`, o baja `min_speech_continuation_ms` |
| Espera demasiado al final | `--silence 250` |
| Se dispara con ruido | `--vad-threshold 0.65`, `--min-speech 350` |
| Whisper repite una palabra | sube `--vad-threshold`; ver §10 |
| Se come la primera sílaba | sube `pre_roll_ms` en `config.py` |
| Cortes o chasquidos en la voz | `output_latency = "high"` en `config.py` |
| Siglas mal transcritas | añádelas a `glossary.txt` y prueba `--stt-prompt` |
| Se traduce a sí mismo | usa audífonos, o verifica que el gate esté activo |

En `config.py` los parámetros con más impacto están marcados `[TUNE]`.

## 9. Cancelación de eco (`--aec`)

El gate half-duplex descarta el micrófono mientras suena la traducción: no
puedes hablar encima. `--aec` lo sustituye por un cancelador que estima el
eco del altavoz y lo resta, dejando el canal abierto en ambos sentidos.

Está implementado en `aec.py` con numpy — un filtro adaptativo particionado
en frecuencia. No es por gusto: ninguna librería de AEC se instala aquí.
`webrtc-audio-processing` y `speexdsp` necesitan compilarse contra su
librería nativa, y sin toolchain de C en Windows fallan al construir la wheel.

Medido sobre eco sintético (`python test_aec.py`):

| | |
|---|---|
| ERLE | 22,3 dB una vez convergido |
| Doble conversación | la voz cercana sobrevive, r = 0,92 |
| Coste | 0,23 ms por frame de 32 ms — 0,7% del tiempo real |

**Experimental.** Una sala real, con un altavoz que satura y un camino
acústico que cambia al moverte, es bastante más dura que un banco sintético.
Si al activarlo oyes que se traduce a sí mismo, quita `--aec` y vuelve al gate.

## 10. Anti-alucinación

Con ruido de fondo, Whisper entra en bucles repitiendo una palabra. Tres
defensas, de más barata a más cara:

1. **VAD** — que el ruido no abra turno (`--vad-threshold`, `--min-speech`).
   Lo que no entra al STT no cuesta nada.
2. **Decode** — `no_repeat_ngram_size=3` corta el bucle sin reintentos.
3. **Fallback** — `temperatures=(0.0, 0.2, 0.4)`. faster-whisper detecta el
   bucle por `compression_ratio` pero solo reintenta si esto es una **lista**;
   con un escalar la detección queda desconectada. Los decodes extra solo se
   pagan cuando la salida ya salió repetitiva.

## 11. Pruebas

```powershell
python test_endpointer.py      # maquina de estados: reapertura, ruido, cortes
python test_speculation.py     # el future se reusa; y no hay dos STT a la vez
python test_bidirectional.py   # despacho por direccion, executor compartido
python test_glossary.py        # marcadores, grafia, e integracion con el MT real
python test_settings.py        # persistencia: ida y vuelta, archivos rotos, precedencia
python test_aec.py             # cancelacion de eco: ERLE, doble conversacion, coste
```

Todas menos `test_glossary.py` corren sin micrófono ni modelos. `test_glossary.py`
necesita los modelos para su sección 3 — y esa sección es la que importa,
porque el bug que tenía el glosario era invisible con un traductor simulado.

**Los tests no cubren el audio.** Los tres primeros stubbean `sounddevice`
entero, así que el código de apertura de streams no se ejecuta en ninguna
suite. Cualquier cambio ahí hay que probarlo corriendo `main.py`.

## 12. Qué NO hace todavía

Ver [ROADMAP.md](ROADMAP.md) para el plan y las restricciones medidas.

- **Streaming real.** Los parciales re-transcriben el turno entero cada vez;
  un streaming de verdad (emitir texto sin repetir trabajo) exige política
  LocalAgreement-2 y un modelo pensado para ello.
- **Presencial bidireccional.** `--loopback` solo aplica a `--mode call`.
