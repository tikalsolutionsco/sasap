# PoC — traductor de voz ES↔EN (Windows, CPU)

Pipeline de salida completo: tu voz en español entra por el micrófono, sale en
inglés por el cable virtual (videollamada) o por los parlantes (presencial).
Instrumentado para que midas latencias reales en tu máquina.

En modo `call` además es **opcionalmente bidireccional**: si le das
`--loopback`, captura lo que el otro participante dice en inglés (el audio
que Zoom/Meet reproduce en tus audífonos) y te lo traduce a español —
subtítulos en consola y/o voz, a elección. Ver sección 4.1.

## 1. Instalar VB-CABLE

Descarga [VB-CABLE](https://vb-audio.com/Cable/) → descomprime → clic derecho en
`VBCABLE_Setup_x64.exe` → **Ejecutar como administrador** → reinicia.

Te aparecen dos dispositivos nuevos:

| Dispositivo | Qué es | Quién lo usa |
|---|---|---|
| `CABLE Input` | reproducción | tu app escribe el TTS aquí |
| `CABLE Output` | grabación | Zoom/Meet lo selecciona como micrófono |

## 2. Entorno

Python 3.10–3.12 (3.13 todavía tiene huecos de wheels en este stack).

```powershell
cd traductor-poc
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu
python setup_models.py
```

`torch` solo hace falta para convertir Opus-MT a CTranslate2. Después del setup
puedes hacer `pip uninstall torch` y el pipeline sigue corriendo.

`requirements.txt` incluye `PyAudioWPatch`, necesario solo si vas a usar
`--loopback` (dirección entrante EN→ES). Es Windows-only, así que si algún
día corres esto en otro SO puedes quitarlo sin afectar ES→EN.

## 3. Correr

```powershell
python main.py --list-devices
```

Busca en la lista el nombre exacto de tu micrófono y del cable (y, si vas a
usar la dirección entrante, el dispositivo loopback — aparece en su propia
sección de la lista), y arranca:

```powershell
# Videollamada: el inglés va al cable, tú con audífonos
python main.py --mode call --input "Micrófono" --output "CABLE Input"

# Presencial: el inglés sale por los parlantes
python main.py --mode inperson --output "Altavoces"

# Videollamada bidireccional: además traduce lo que el otro dice
python main.py --mode call --input "Micrófono" --output "CABLE Input" ^
    --loopback "Audífonos" --incoming-output "Audífonos"
```

En Zoom/Meet/Teams elige **`CABLE Output`** como micrófono.

### 3.1 Dirección entrante (EN→ES, `--loopback`)

Sin `--loopback` el comportamiento es idéntico al de siempre: una sola
dirección ES→EN. Al darlo, se activa una segunda dirección que:

1. Captura, vía WASAPI loopback (PyAudioWPatch), el audio que tu sistema está
   reproduciendo — es decir, lo que Zoom/Meet te manda del otro participante.
2. Lo transcribe en inglés, lo traduce a español, e imprime subtítulos en
   consola.
3. Si no desactivaste `--no-incoming-tts`, además sintetiza esa traducción en
   voz y la reproduce por `--incoming-output` (por defecto, tu salida de
   audio del sistema).

Ambas direcciones comparten un solo hilo de proceso y un solo worker de STT
especulativo — nunca corren dos transcripciones a la vez, así que si ambos
hablan casi simultáneamente, una espera a la otra en vez de competir por
núcleos. Si notas que el CPU no da abasto, `--no-incoming-tts` te deja solo
con subtítulos entrantes, que es bastante más liviano.

**Sobre el eco:** si el TTS entrante suena por el mismo dispositivo que
`--loopback` está escuchando (típicamente tus audífonos), tu propia
traducción al español se autocapturaría como si fuera "lo que dijo el otro".
Por eso, mientras ese TTS habla, la captura loopback se silencia sola
(equivalente al gate que ya existía para el micrófono) — no hay nada que
configurar, es automático.

## 4. Turn-taking especulativo

El endpointer clásico espera 400 ms de silencio antes de arrancar el STT. Ese
tiempo es latencia pura. Aquí el turno se cierra en dos etapas:

```
habla ──┬── 192 ms de silencio ──> SPECULATIVE: arranca el STT de fondo
        │                          el turno sigue siendo reabrible
        ├── habla sostenida ─────> REOPEN: descarta y sigue acumulando
        └── 400 ms de silencio ──> COMMIT: usa el STT que ya viene en vuelo
```

Cuando llega el commit, el STT lleva ~208 ms de ventaja. Ese es el ahorro, y es
gratis salvo cuando el turno se reabre: ahí se desperdicia una transcripción
parcial. Por eso `min_speculative_ms` (no especular sobre fragmentos) y
`max_speculations_per_turn` (acotar el desperdicio).

La referencia de HuggingFace usa 64 ms para el cierre en blando, pero corre
sobre GPU, donde una especulación fallida sale gratis. En CPU te roba núcleos,
así que 192 ms queda por encima de las pausas entre palabras y aún así ahorra.

Desactívalo con `--no-speculative` para medir la diferencia en tu máquina.

## 5. Leer la salida

Cada turno imprime:

```
ES  buenos días, gracias por tomarse el tiempo
EN  good morning, thank you for taking the time
  audio  2.35s | STT   404ms (real 612, spec) | MT   31 | TTS  142 | TOTAL   577ms
```

`STT` es lo que **bloqueaste** esperando; entre paréntesis, lo que realmente
costó el modelo. La diferencia es lo que la especulación te ahorró.

`TOTAL` va desde el commit del turno hasta el primer audio. Súmale los 400 ms
de `hard_silence_ms`: esa es la latencia que percibes. Al salir con `Ctrl+C`
obtienes media, p90, y el porcentaje de turnos donde la especulación sirvió.

## 6. Ajustar

Empieza midiendo con los valores por defecto y muévete de uno en uno.

| Síntoma | Qué tocar |
|---|---|
| STT >1000 ms | `--model tiny`, o `--threads` = núcleos físicos − 2 |
| Transcripción con errores | `--model small` (paga ~2x en tiempo) |
| Te corta a media frase | `--silence 600` |
| Espera demasiado al final | `--silence 300` |
| Muchas especulaciones descartadas | sube `--soft-silence` a 250–300 |
| CPU al tope | `--no-speculative`, o baja `max_speculations_per_turn` |
| Se dispara con ruido | sube `VADConfig.threshold` a 0.6–0.7 en `config.py` |
| Se come la primera sílaba | sube `pre_roll_ms` a 400–500 |
| Se traduce a sí mismo | usa audífonos, o verifica que el gate esté activo |
| La dirección entrante llega tarde/atropellada cuando ambos hablan a la vez | esperado: comparten un solo worker de STT. Prueba `--no-incoming-tts` |
| STT entrante con errores raros | el resample loopback→16kHz es interpolación lineal simple; si la calidad no alcanza, cambiar a `scipy.signal.resample_poly` en `loopback.py` |

En `config.py` los parámetros con mayor impacto están marcados `[TUNE]`.

## 7. Pruebas

La máquina de estados es la parte con más riesgo de romperse al ajustar
parámetros. Corre esto después de cada cambio en `config.py`, el endpointer o
`pipeline.py`:

```powershell
python test_endpointer.py      # 13 casos: reapertura, ruido, cortes, turn_id
python test_speculation.py     # el future se reusa y ahorra tiempo medible
python test_bidirectional.py   # despacho por direccion, executor compartido, gate_in
```

No necesitan micrófono ni modelos: usan un VAD y un STT simulados.

## 8. Qué NO hace todavía

- **Presencial bidireccional.** `--loopback` solo aplica a `--mode call`. En
  presencial no hay un audio "del otro" separado del tuyo — se necesitaría
  detección de idioma por turno sobre un único micrófono compartido.
- **Hipótesis parciales.** Whisper aquí trabaja por turno cerrado. El streaming
  real requiere política LocalAgreement-2 (ver `whisper_streaming`). La
  especulación adelanta el arranque, pero no emite texto parcial.
- **Glosario** de nombres propios y términos técnicos.
- **UI.** Todo va por consola; el overlay de subtítulos sería PySide6.
- **AEC real.** El gate half-duplex es un sustituto burdo. Para presencial serio,
  WebRTC APM o SpeexDSP.

## Nota

El código no pudo probarse contra hardware de audio real, así que espera algún
ajuste en la primera corrida — sobre todo en nombres de dispositivos y en la
versión de `piper-tts` (por eso está fijada en 1.2.0). El bloque de errores más
probable es la conversión de Opus-MT; si falla, el mensaje te dice qué falta.

La dirección entrante (`--loopback`) tampoco se probó contra hardware real ni
contra el listado vigente de voces Piper. Si `setup_models.py` falla
descargando `es_MX-ald-medium`, revisa
[rhasspy/piper-voices](https://huggingface.co/rhasspy/piper-voices/tree/main/es)
y ajusta `PIPER_VOICE_ES` ahí y `tts_in` en `config.py`.
