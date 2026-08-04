# Diseño: traducción bidireccional ES↔EN (modo call)

Fecha: 2026-08-03
Estado: aprobado por el usuario, sección por sección, en sesión de brainstorming.

## Contexto

El PoC existente traduce ES→EN: tu voz por el micrófono sale traducida al inglés
por VB-CABLE (modo `call`) o por los parlantes (modo `inperson`). El propio
README (sección "Qué NO hace todavía") ya señalaba la dirección faltante:
inglés→español, con captura loopback del audio del sistema.

Este documento cubre agregar esa segunda dirección, con foco en el escenario
de **videollamada**: tú hablas español (mic→cable, ya existe); el otro
participante habla inglés (audio de Zoom/Meet, nuevo) y necesitas oírlo/verlo
en español.

## Decisiones tomadas

1. **Escenario**: videollamada (`call`). No se aborda `inperson` bidireccional
   en este diseño.
2. **Salida de la dirección entrante (EN→ES)**: texto (subtítulos en consola)
   **y** voz (TTS por audífonos), ambos a la vez.
3. **Concurrencia de CPU**: un solo worker compartido entre ambas direcciones
   (nunca dos Whisper corriendo en paralelo real).
4. **Captura loopback**: PyAudioWPatch (según ya recomendaba el README).
5. **Voz Piper en español**: calidad "medium" (paridad de latencia con la voz
   en inglés existente), acento a elección de mejor balance calidad/latencia
   disponible — el archivo exacto se confirma contra el listado vigente de
   `rhasspy/piper-voices` al implementar `setup_models.py`.

## Riesgo técnico identificado (no es una preferencia, es una necesidad)

Si el TTS de la dirección entrante suena por tus audífonos, y la captura
loopback también escucha lo que se reproduce en tus audífonos, tu propia
traducción al español se auto-capturaría como si fuera "lo que dijo el otro".
Se resuelve con una segunda compuerta half-duplex (`gate_in`), simétrica a la
que ya existe para el micrófono (`gate_out`), que silencia la captura loopback
mientras el TTS entrante está sonando.

## Arquitectura

- **`Direction`**: etiqueta (`"out"` = ES→EN mic→cable, `"in"` = EN→ES
  loopback→subtítulos+audífonos) que viaja en cada `TurnEvent`.
- **Dos frentes de captura, una sola cola de turnos (`turn_q`)**:
  - Captura de mic existente (`sounddevice.InputStream`) → `Endpointer`
    instancia "out" → `turn_q` con `direction="out"`.
  - Captura loopback nueva (PyAudioWPatch) → `Endpointer` instancia "in"
    (misma clase, reutilizada) → `turn_q` con `direction="in"`.
- **Un solo hilo `_process_loop`** consume `turn_q` en orden de llegada. Esto
  serializa el trabajo de ambas direcciones sin locks adicionales.
- **Un solo `ThreadPoolExecutor(max_workers=1)`** para STT especulativo,
  compartido entre direcciones. Si ambas especulan casi a la vez, la segunda
  espera en la cola del executor — así se cumple "un worker compartido".
- **Motores duplicados por dirección**, sin cambios a `engines.py` (las
  clases ya son genéricas — reciben su config): `SpeechToText(es)` /
  `SpeechToText(en)`, `Translator(es→en)` / `Translator(en→es)`,
  `TextToSpeech(voz en)` / `TextToSpeech(voz es)`.
- **Dos compuertas half-duplex independientes**: `gate_out` (existente) y
  `gate_in` (nueva, ver riesgo técnico arriba).

## Flujo de datos

Cada dirección se agrupa en un bundle (`stt`, `mt`, `tts`, `output_device`,
`gate`, slot de especulación pendiente). `_handle_event`/`_handle_commit`
dejan de estar cableados a ES→EN: miran `event.direction` y usan el bundle
correspondiente. `_pending` pasa de tupla única a diccionario por dirección
(cada dirección trackea su propio turno especulativo, pero ambas comparten el
mismo executor de un solo trabajador).

## Configuración y CLI

`config.py`: instancias adicionales de los dataclasses existentes (no se
tocan las clases) — `STTConfig(language="en")`, `MTConfig(model_dir=.../
opus-mt-en-es-ct2)`, `TTSConfig` con voz española. `RoutingConfig` gana
`loopback_device`, `incoming_output_device`, `incoming_tts_enabled` (default
`True`, toggle para caer a solo-subtítulos si el CPU se satura).

`main.py`: nuevas flags `--loopback <nombre/indice>`, `--incoming-output
<nombre>`, `--no-incoming-tts`. `--list-devices` señala cuáles dispositivos
son loopback.

**Compatibilidad**: sin `--loopback`, el comportamiento es idéntico al actual
(una sola dirección ES→EN).

`setup_models.py`: pasos [5/6] y [6/6] — conversión `opus-mt-en-es` a
CTranslate2 (misma función ya usada) y descarga de la voz Piper en español.

## Manejo de errores

- Falta PyAudioWPatch o no hay dispositivo loopback que matchee `--loopback`
  → `sys.exit` con mensaje claro (mismo patrón que `resolve_device`).
- Faltan los modelos EN→ES o la voz Piper ES → mismo patrón que el chequeo
  actual de modelos faltantes.
- Saturación de CPU con ambos hablando a la vez no es un error: se degrada en
  latencia (el turno más tardío espera en cola) y se mitiga con
  `--no-incoming-tts`.

## Testing

- `test_endpointer.py` y `test_speculation.py` no cambian — la lógica que
  prueban es genérica por dirección.
- Nuevo `test_bidirectional.py`: despacho de eventos al bundle correcto según
  `direction`; el executor compartido nunca corre dos STT especulativos en
  paralelo real; `gate_in` descarta frames de loopback mientras el TTS
  entrante suena.
