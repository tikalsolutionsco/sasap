# De PoC a producción — plan y restricciones medidas

Estado del plan de transformación: qué ya existe, qué falta, y qué **no es
viable en este hardware** según lo que llevamos medido.

## 1. Auditoría: qué ya está hecho

| Propuesta | Estado |
|---|---|
| Loopback WASAPI dedicado para entrada remota | **ya existe** — `loopback.py` |
| Dos streams independientes, cada uno con su VAD/Endpointer | **ya existe** — `raw_qs`, `endpointers`, `directions` por dirección |
| `LoopbackCapture` reutilizado para "in" | **ya existe** |
| MT rápido, batch=1 | **ya existe** — 37 ms de media |
| `TextToSpeech.stream()` emite chunks | **ya existe** |
| Glosario técnico | **ya existe** — `glossary.txt`, §5 del README |
| Bidireccional simultáneo (`mode: meeting`) | **ya existe** de facto: `--mode call --loopback X` corre ambas direcciones a la vez |
| Jitter buffer | **medido**: jitter = 0 ms. Los turnos nunca se encolan. No hace falta |
| Latencias por etapa en ms | **ya existe** — incluye jitter y render |
| AEC real | falta |
| Hipótesis parciales / streaming incremental | falta — ver §2, hay un problema serio |
| GUI | falta |
| Persistencia de configuración | falta |
| Hotkeys, perfiles, reconexión de dispositivos | falta |
| Diarización, detección de idioma | falta — ver §4 |

Dos aclaraciones sobre el plan original:

- **`mode: meeting` es casi solo un nombre.** `--mode call --loopback` ya
  activa ambas direcciones simultáneas. Lo que sí hace falta es limpieza:
  `routing.mode` se asigna en `main.py` y **nunca se lee** en `pipeline.py`.
  El modo hoy solo condiciona validaciones de CLI.
- **`aec_enabled` y `partial_interval_ms` son los únicos campos de
  `RoutingConfig` que realmente faltan.** El resto ya está.

## 2. Streaming incremental: el plan tal cual está NO es viable

Esta es la objeción importante. La propuesta pide emitir parciales **cada
500 ms**. Medido en este equipo:

```
STT real, modelo base:  825 ms de media, 1110 ms en p90
STT real, modelo tiny:  433-538 ms
```

Y el coste es **fijo**, no proporcional a la duración del audio: el encoder de
Whisper procesa siempre una ventana de 30 s. Medido, 1 s de audio cuesta lo
mismo que 8 s.

Consecuencias:

1. Con `base`, una transcripción tarda **más** que el intervalo de 500 ms
   entre parciales. La cola crecería sin límite.
2. Con `tiny` cabría por poco, pero saturaría el único worker de STT — que es
   precisamente lo que impide que dos inferencias compitan por los núcleos.
   La dirección entrante se quedaría sin CPU.
3. Cada parcial re-transcribe el turno **entero** desde el principio. No es
   trabajo incremental: es trabajo repetido, y crece con la longitud del turno.

**Además, sintetizar los parciales con TTS es mala idea aunque hubiera CPU.**
Un parcial se contradice con el siguiente: oirías la voz repetirse y
corregirse a media frase. Los parciales sirven para **subtítulos**, no para
voz.

### Alternativa realista

- Parciales **solo para subtítulos**, nunca para TTS.
- Intervalo de **1,5–2 s**, no 500 ms, y solo en turnos que ya superen ese
  tiempo (un turno corto se cierra antes de que el parcial sirva de nada).
- Presupuesto explícito: si el worker de STT está ocupado, **saltarse** el
  parcial en vez de encolarlo.

Un streaming real (emitir texto conforme hablas, sin re-transcribir) exige
política LocalAgreement-2 y un modelo pensado para ello. Es un proyecto
aparte, no un ajuste de este.

## 3. AEC: viable, pero es la pieza más difícil

El gate half-duplex actual funciona pero es burdo: mientras el TTS suena, el
micrófono se descarta entero. Si hablas encima, se pierde.

Un AEC real necesita, además de la librería:

- **La señal de referencia** (lo que se está reproduciendo) alineada en el
  tiempo con la captura del micrófono. Con dos streams WASAPI independientes
  ese alineamiento no viene dado: hay que estimarlo y corregir la deriva.
- Latencias conocidas de entrada y salida. Ya las medimos: 64 ms de captura,
  25 ms de render. Es un punto de partida, no la solución.

Sobre las librerías propuestas: **`webrtcvad` no es un AEC**, es un detector
de voz — es la parte de WebRTC que ya cubre Silero. Lo que hace falta es
WebRTC APM (`webrtc-audio-processing`), que en Windows no tiene wheels y hay
que compilar, o SpeexDSP (`speexdsp-python`), más simple y más débil.

Recomendación: empezar por SpeexDSP, que es instalable, y medir cuánta
supresión da antes de invertir en compilar WebRTC APM.

## 4. Correcciones al resto del plan

- **Diarización con pyannote/whisperx**: ambas arrastran PyTorch. Hoy el
  runtime no lo necesita —es una propiedad de diseño que abarata el
  arranque y el tamaño— y añadirlo por diarización es caro. Si hace falta
  separar oradores, mirar primero alternativas ONNX.
- **Detección de idioma con `language=None`**: Whisper la hace sobre los
  primeros segundos y con turnos cortos se equivoca a menudo. Además cuesta
  una pasada extra de encoder. Medir antes de adoptarlo.
- **"Red: Ollama URL, modelo LLM"** en Settings: ya no aplica. Lo que había
  se llamaba `LLMPostProcessor` pero nunca tuvo un LLM dentro; hoy es
  `Glossary`, regex puro, ~0 ms. No hay nada que configurar ahí.
- **Métricas Prometheus/OpenTelemetry**: para una app de escritorio de un
  solo usuario es infraestructura sin consumidor. La exportación de sesión a
  JSONL que propones en "Logs / Debug" cubre la necesidad real.

## 5. Orden recomendado

Distinto del propuesto, y por una razón: **empezar por lo que se puede
verificar**.

1. **Persistencia de configuración** (`config/`). Hoy cada prueba exige
   reescribir seis banderas, y eso ya está frenando la validación de todo lo
   demás. Es la pieza más barata y la que más acelera el resto.
2. **GUI mínima**: dashboard en vivo (VU meters, texto ES/EN, latencias por
   etapa) y selección de dispositivos. Sin settings completos todavía.
3. **AEC con SpeexDSP**, medido contra el gate actual. Si no mejora, se sabe
   pronto y barato.
4. **Parciales solo para subtítulos**, con el presupuesto de CPU del §2.
5. **Modo meeting explícito** + limpiar `routing.mode`, que hoy es código
   muerto.
6. Hotkeys, perfiles, reconexión de dispositivos.

## 6. Reestructuración de carpetas

La estructura por paquetes que propones es correcta para el tamaño al que
esto va. Pero moverla **antes** de tener GUI y persistencia significa
reescribir imports dos veces.

Recomendación: hacerla en el paso 1, junto con `config/`, y en un commit que
**solo** mueva archivos, sin cambios de lógica. Así el diff es revisable y
cualquier regresión posterior se puede aislar.

## 7. Restricción de fondo

El hardware es un i7-8550U de 4 núcleos y 15 W. Todo lo de arriba compite por
esos núcleos con Whisper, que ya consume ~825 ms fijos por turno. Cada
funcionalidad nueva que corra en el mismo proceso —AEC, parciales, VU meters
a 60 fps— sale de ese presupuesto.

Antes de dar por buena cualquier mejora de calidad de audio o transcripción:
**validarla con voz real**. El banco con habla sintetizada por Piper sirve
para medir tiempos, pero ya nos engañó dos veces sobre calidad
(`audio_ctx=512` parecía seguro y degradaba con micrófono real).
