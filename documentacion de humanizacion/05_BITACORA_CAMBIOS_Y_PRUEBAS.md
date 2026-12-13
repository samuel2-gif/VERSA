# 05 — Bitácora Cronológica de Cambios, Hallazgos y Pruebas Reales

> **Fuente de Datos Reales:** `app/config/learning_data.json` (`scale_version: 10`)  
> **Detectores Externos Utilizados en Pruebas:** ZeroGPT, GPTZero, Turnitin, Originality.ai y Copyleaks

---

---

## 1. Evolución Cronológica de la Arquitectura (De 100% IA a 32% IA / 53% Humano)

A lo largo del desarrollo y las 19 pruebas de calibración registradas en `config/learning_data.json`, el motor de humanización atravesó **cinco generaciones arquitectónicas** claramente diferenciadas:

```text
[Fase 1: Paráfrasis Directa + Sinónimos]      --> Resultado Externo: 88% - 100% IA (ZeroGPT / GPTZero)
                  |
                  v
[Fase 2: Parches Mecánicos y Frases Fijas]    --> Resultado Externo: 73% - 100% IA (Pérdida de coherencia)
                  |
                  v
[Fase 3: Triaje + Best-of-N + Reglas 3+3]     --> Resultado Externo: 58% - 72% IA (Saturación del modelo 3B)
                  |
                  v
[Fase 4: Destilación Simple en Viñetas]       --> Resultado Externo: 63% IA (2 párrafos Humanos, pero "estilo telegrama")
                  |
                  v
[Fase 5: Destilación + Doble Encuadre A||B    --> Resultado Externo: 32% IA / 53% Humano (Salto de calidad real)
         + Juez 3 Capas + Glosario + 90% Long]
```

---

### Fase 1: Paráfrasis Directa y Sustitución de Sinónimos (100% IA — Bloqueo en 88%–100% IA)
- **Enfoque inicial:** Enviar el párrafo completo de ChatGPT a `qwen2.5:3b` pidiendo cambiar vocabulario y variar la longitud de las oraciones.
- **Resultado en detectores externos:** **100% IA** en ZeroGPT (`2026-11-20 14:23:01`) y **88%–100% IA** en pruebas subsecuentes.
- **Causa raíz descubierta:**
  - Al ver el texto original en el prompt, `qwen2.5:3b` actuaba como un traductor frase por frase. Conservaba intacto el árbol sintáctico de ChatGPT (`"No solo X, sino que también Y"`, `"En este contexto, cabe resaltar..."`) y solo reemplazaba sustantivos por palabras raras o inventadas (`"caldificativo"`, `"preceptibles"`, `"mundoides"`).

### Fase 2: Parches Mecánicos, Preguntas Inventadas y Bloqueo Erróneo de Sustantivos (36%–73% IA con Errores de Coherencia)
- **Enfoque:** Se intentó romper la uniformidad inyectando frases cortas prefabricadas al inicio/final (*"El cambio ya se nota"*, *"¿Qué pasa en el terreno?"*) y bloqueando palabras repetidas.
- **Resultado en detectores externos:** Bajó momentáneamente a **36% IA** en ZeroGPT (`2026-11-20 14:33:37`), pero subió a **73% IA** (`2026-11-20 14:43:34`) con alta proporción en zona incierta.
- **Lecciones aprendidas (registradas en `feedback_history`):**
  1. **Las preguntas retóricas inventadas (`¿?`) no funcionan jamás:** Los detectores las marcan inmediatamente como patrón de IA y cortan el flujo del texto.
  2. **Peligro de bloquear sustantivos temáticos:** Al bloquear palabras del tema como *"mundos"*, *"niveles"* o *"escenarios"*, se obligó al modelo local a inventar palabras deformes (*"mundoides"*).
  3. **Solución aplicada:** Se eliminaron al 100% las frases prefabricadas inyectadas por código (`BANNED_INJECTED_FILLERS`) y se creó la lista blanca `COMMON_THEMATIC_NOUNS_WHITELIST` en `core/learning_manager.py`.

### Fase 3: Triaje Local (`< 45% IA`), Reglas Dinámicas 3+3 y Saturación del Modelo 3B (72%–100% IA en Textos Técnicos)
- **Enfoque:** Se implementó el triaje rápido por párrafo, el procesamiento paralelo y la selección de reglas `reglas_positivas` y `reglas_negativas`.
- **Fallo detectado (`2026-11-21 22:06:51` y `22:18:59`, Química Orgánica — 100% IA en GPTZero):**
  - Para cumplir la regla de acortar oraciones, `qwen2.5:3b` empezó a **borrar artículos definidos** (*"en vida"*, *"Química orgánica nos permite"*) y a deformar términos científicos reales (*"electrones de valencia"* fue transformado en *"electrones valiosos"*).
  - Además, el Juez Interno ya estaba perfectamente calibrado (predijo `99.6% IA` cuando GPTZero dio `100.0% IA`, error de apenas `0.4%`), demostrando que el cuello de botella ya no era el medidor sino la **persistencia sintáctica del párrafo original durante la generación**.

### Fase 4: Primera Iteración de Destilación en Viñetas (Bajó a 63%–72% IA con 2 Párrafos Humanos, pero Surgió el "Estilo Telegrama")
- **Enfoque (`2026-11-21 22:57:51` y `23:04:45`, Biología Marina *Hippocampus* y Mecánica de Frenos):**
  - Se introdujo el paso previo de destilación en viñetas telegráficas para borrar la huella sintáctica del original.
- **Resultado:** Dos párrafos completos fueron aprobados como **100% Humanos**, bajando el detector a **63% IA**, pero en párrafos técnicos aparecieron dos efectos secundarios:
  1. **Estilo telegrama roto:** Al recibir viñetas sin artículos, el modelo de narración redactó omitiendo artículos (*"junto a rueda"*, *"indica que material está sobrecalentado, precisa cambiar"*) y repitiendo palabras (*"inversión de roles de roles"*).
  2. **Residuos Markdown:** Dejó pasar viñetas con asteriscos (`"- **Orgánicas:**"`).

### Fase 5: Arquitectura Actual de 3 Llamadas Independientes (`destilacion` $\rightarrow$ `narracion_A` $\parallel$ `narracion_B`), Juez de 3 Capas y Meta del 90% (**Logro: 32% IA / 53% Humano**)
- **Enfoque (`2026-11-22 00:06:49` y actualización arquitectónica final de 9 pasos):**
  - Separación estricta en 3 funciones sin estado compartido (`destilacion`, `narracion_A` con encuadre oral y `narracion_B` con encuadre de nota técnica) ejecutadas en paralelo (`ThreadPoolExecutor`).
  - Limpiador Regex obligatorio (`strip_markdown_clean`) **antes y después** de cada llamada a Ollama para erradicar `*`, `**`, `#`, viñetas y prefijos de chat (*"Sí, acabo de leer estos puntos..."*).
  - Extracción automática de `{terminos_tecnicos}` (sustantivos de $>3$ sílabas repetidos $>1$ vez + fórmulas/siglas como `CO2`, `H2O`, `ATP`) y `{longitud_objetivo}` al **90%** de las palabras originales (con reintento al 95% si cae de 85%).
  - Exigencia explícita en prompt y código de usar todos los artículos definidos (`el`, `la`, `los`, `un`, `una`) sin estilo telegrama.
  - **Juez Interno de 3 Capas** con penalización dura e independiente (`-10` a `-15` pts) para las Familias A, B y C, archivo independiente `logs/debug_candidatas.json` y refuerzo dinámico con ejemplos contrastados de los 3 patrones más frecuentes.

---

---

## 2. Tabla Resumen de Hitos de Calibración Reales (`feedback_history`)

| Fecha y Hora | Detector Externo | Tema / Fragmento Probado | % Estimado App (IA) | % Real Externo | Margen Error | Resultado y Hallazgo Clave |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| `2026-11-20 14:02` | **Turnitin** | Automatización empresarial | `3.0% IA` | `58.0% IA` | `55.0%` | Inicio de calibración de sesgo contra Turnitin (`+14.0%` rigor). |
| `2026-11-20 14:02` | **GPTZero** | Automatización (ritmo variado) | `2.8% IA` | **`4.0% IA`** | **`1.2%`** | **Acierto Preciso (`+5 pts`)**: Validada estructura de frase corta + punto y coma. |
| `2026-11-20 14:33` | **ZeroGPT** | Historia de videojuegos 3D | `2.7% IA` | **`36.0% IA`** | `33.3%` | Se detectó que signos `**`, `#` y preguntas finales (`¿?`) disparan la alerta de IA. |
| `2026-11-21 22:18` | **GPTZero** | Química orgánica (Carbono) | `99.6% IA` | `100.0% IA` | **`0.4%`** | **Acierto Preciso del Juez (`+5 pts`)**: El Juez Interno predijo con `99.6%` de exactitud el fallo de paráfrasis directa. Nace la arquitectura de **Destilación**. |
| `2026-11-21 22:57` | **GPTZero** | Biología (*Hippocampus*) | `65.0% IA` | `72.0% IA` (`25% Hum`) | **`7.0%`** | **Zona Neutra (`0 pts`)**: 2 párrafos aprobados como Humanos; se corrige el *"estilo telegrama"* exigiendo artículos completos. |
| `2026-11-22 00:06` | **ZeroGPT / GPTZero** | Herramientas de análisis de memoria | `73.3% IA` | **`32% IA / 53% Humano`** (ZeroGPT) • `40% IA / 50% Hum` (GPTZero) | — | **Mejor marca en texto técnico:** La destilación + doble narración bajó la detección a **32% IA y 53% Humano**. Se blindó contra repetición de palabras y eco de prompts. |

---

---

## 3. Hallazgos Regla de Oro para Modelos Locales 3B (`qwen2.5:3b`)

1. **Nunca mostrar el párrafo original al modelo que redacta la versión final:** Solo debe ver las viñetas de `destilacion()`.
2. **Comprimir al 90% de palabras elimina la paja de IA:** Forzar `Máximo {longitud_objetivo} palabras` (90% del original) impide que el modelo agregue introducciones ceremonialmente vacías o cierres moralizantes.
3. **Ejemplos contrastados superan a reglas abstractas:** Decirle a `qwen2.5:3b` *"No uses construcciones correlativas"* falla con frecuencia; inyectarle desde `logs/debug_candidatas.json` *"No escribas: «no solo reduce costos sino que también mejora la velocidad» → Escribe así: «reduce costos y además mejora la velocidad»"* corrige el patrón de inmediato.
4. **Prohibir el eco del prompt:** Los modelos 3B tienden a responder conversacionalmente al inicio (*"Sí, acabo de leer estos puntos sobre..."*). El limpiador Regex post-Ollama y las reglas negativas deben purgar cualquier saludo o confirmación inicial.

---

---

## 4. Plantilla Viva para Registrar Futuras Pruebas y Versiones

> **[ACTUALIZAR AQUÍ — Registro de Nuevas Sesiones de Prueba]**  
> Copia y rellena el siguiente bloque cada vez que realices una nueva prueba de calibración o ajuste en el motor:

```markdown
### Prueba #[NÚMERO] — [FECHA YYYY-MM-DD]
- **Modo de Intensidad Usado:** [Suave / Medio / Fuerte]
- **Tipo de Texto y Longitud:** [Académico / Narrativo / Descriptivo — X palabras, Y párrafos]
- **Términos Técnicos Extraídos (`{terminos_tecnicos}`):** `[lista]`
- **Candidata Ganadora por Párrafo:** `[Narración A (Oral) / Narración B (Nota Técnica)]`
- **Estimación del Juez Interno (3 Capas):**
  - `% Humano Estimado`: `XX.X%` | `% Incierto Estimado`: `XX.X%` | `% IA Estimado`: `XX.X%`
  - `Patrones Capa 3 Detectados/Rechazados`: `[Ninguno / Familia A / Familia B / Familia C]`
- **Resultado en Detector Externo ([ZeroGPT / GPTZero / Turnitin]):**
  - `% Humano Real`: `XX.X%` | `% Incierto Real`: `XX.X%` | `% IA Real`: `XX.X%`
  - `Margen de Error y Puntos`: `XX.X% error -> [+5 / 0 / -X pts]`
- **Observaciones y Ajustes Aplicados:**
  - [ACTUALIZAR AQUÍ: Describir si algún giro sonó robótico, qué se registró en logs/debug_candidatas.json y qué regla pasó al Sandbox A/B]
```


---

---

## Entrada `2026-12-05` — Rediseño Integral **VERSA (Versa Prose Processor)**, Optimización de Rendimiento y Corrección de Bugs

### 1. Identidad de Marca y Rediseño Estético/UX (`app/assets/brand/`, `app/ui/`)
- **Rebranding completo a VERSA:** Se reemplazó el título anterior por **VERSA (Versa Prose Processor)** y se generaron los assets vectoriales/raster de la pluma + letra `V` en degradado coral-naranja (`#E86A33`) y azul-grisáceo (`versa_mark.png`, `versa_mark_64.png`, `versa_icon.ico`, `versa_mark.svg`, `versa_logo_full.png`), integrados en la barra superior y el icono de ventana (`page.window.icon`).
- **Estética Dark Mode limpia sin emojis:** Nueva paleta en `app/ui/theme.py` (`#0F1117` base, `#171A21` tarjetas, `#262B36` bordes, radio `12px`, texto claro `#E6E8EC` en `Salida`, coral `#E86A33` exclusivo para `"Analizar"` y módulo activo). Se eliminaron al 100% los emojis de `main.py`, `app_shell.py` y `text_view.py`, sustituyéndolos por iconos vectoriales planos (`ft.Icons.*`).
- **Arquitectura de 3 vistas únicas sin duplicados:** Se eliminaron las pestañas duplicadas y badges redundantes de `"MODO CRÍTICO"`. El `NavigationRail` izquierdo controla directamente `Texto`, `Auditoría` y `Laboratorio` (además de `Color`, `Imagen` y `PDF / Canva` en modo diferido con etiqueta `"Próximamente"`).
- **Controles UX diarios:** Botón rojo `"Cancelar"` en vivo (`threading.Event`), renderizado progresivo por párrafo (`on_paragraph_ready`), Mapa de Calor opcional con resaltado traslúcido sin emojis, Modo Pantalla Completa (`F11` + botón en cabecera), atajo `Ctrl+Enter`, autoguardado de borrador (`config/draft_autosave.json`), tarjetas colapsables en `Auditoría` (auto-expandidas solo si hay Veto / `>45%` IA / fallo) con chips rápidos `% IA Real` (`0%`–`100%`), y 4 acordeones `ft.ExpansionTile` en `Laboratorio`.

### 2. Optimizaciones de Rendimiento y Corrección de Bugs (`app/core/`)
- **Arranque Diferido (*Lazy Startup*):** La ventana de Flet se dibuja inmediatamente y ejecuta en segundo plano (`daemon=True`) la carga de `LearningManager`, sincronización vectorial y detección de Ollama (`/api/tags`), habilitando `"Analizar"` en cuanto el motor queda listo.
- **Unificación a Modelo Único (`qwen2.5:3b`):** Se eliminó el intercambio con `qwen2.5:1.5b` en destilación para evitar *thrashing* de recarga de pesos en RAM/VRAM de Ollama.
- **Caché en RAM y Regex Precompilados:** `LearningManager` mantiene `_STATE_CACHE` y `_PATTERNS_CACHE` protegidos con `RLock` (reduciendo lecturas de ~5ms en disco a ~1ms en RAM); `TextPostProcessor` y `StrictAdversarialAuditor` precompilan todas sus expresiones regulares al cargar la clase.
- **Base Vectorial NumPy con `rules_hash` persistente (`app/core/vector_rules_store.py`):** Guarda un hash SHA-256 en `index_meta.json` (`schema_version: 2`) y omite la reindexación al iniciar cuando las reglas no han cambiado (`skipped_unchanged: True`).
- **Binoculars opcional (OFF por defecto):** Desactivado por defecto (`binoculars_enabled: False`) con interruptor en `Laboratorio > Motor & Debug`.
- **Bucle estricto $\le 45\%$ IA optimizado:** Limitado a un máximo de **3 intentos por párrafo** (`MAX_PARAGRAPH_CORRECTION_ATTEMPTS = 3`) con **Early Stopping** automático si un intento no mejora al menos **4.0 puntos** (`EARLY_STOPPING_MIN_DELTA = 4.0`).
- **Bug de saltos de línea al pegar desde PDF/Word corregido:** `split_paragraphs_strict()` ejecuta `_merge_orphan_line_breaks()` para unir fragmentos partidos a mitad de oración (sin puntuación terminal + siguiente línea en minúscula, ej. `"el manejo del\n\nestrés, la administración..."`).

### 3. Verificación Automatizada y Arranque Real
- **Suite integral de 14 comprobaciones:** `14/14 PASS` (assets VERSA, 0 emojis en UI, paleta exacta, unión de saltos huérfanos, caché RAM `v10`, autoguardado de borrador, `rules_hash` skip, regex precompilados + Binoculars OFF, modelo único `qwen2.5:3b`, cancelación inmediata, renderizado progresivo, fórmula de calibración intacta, exportación `.docx` limpia e instanciación headless de `AppShell` con *Lazy Startup*, cambio entre 3 vistas y pantalla completa).
- **Prueba de arranque real (`python app/main.py`):** Ventana principal en estado `RUNNING` sin errores; copias del Escritorio (`ai_detector.py`, `evaluator_service.py`, `learning_manager.py`, `text_humanizer.py`) sincronizadas.

---

---

## Entrada `2026-12-05 (v10.2)` — Pantalla Completa Real, Fix de Tarjeta Gris, Subrayador Interactivo IA/Humano, Blindaje Anti-Fugas del Juez y Reporte Desplegable

### 1. Pantalla Completa Real sin Bordes Nativos (`app/main.py`, `app/ui/app_shell.py`)
- Al activar pantalla completa (botón superior o `F11`), `AppShell._toggle_fullscreen()` fija `page.window.title_bar_hidden = True`, `page.window.title_bar_buttons_hidden = True`, `page.window.frameless = True`, `page.window.full_screen = True`, `page.padding = 0`, `page.spacing = 0`, `page.bgcolor = "#0F1117"` y `page.window.bgcolor = "#0F1117"`, eliminando la barra de título nativa y los bordes blancos laterales.
- Al salir de pantalla completa, restaura limpiamente `full_screen = False`, `frameless = False`, `title_bar_hidden = False` y `title_bar_buttons_hidden = False`.

### 2. Corrección de Renderizado en Auditoría y Subrayador Interactivo por Párrafo (`app/ui/text_view.py`, `app/core/learning_manager.py`)
- **Eliminación del rectángulo gris gigante:** Se retiró `expand=True` del campo de observaciones dentro de `ft.Row(wrap=True)` (causa del desbordamiento de layout en Flutter/Flet), ubicándolo en un contenedor acotado (`height=50`, fondo `#171A21`), se fijó `bgcolor="#171A21"` y `collapsed_bgcolor="#171A21"` en las tarjetas `ExpansionTile`, y se amplió `% IA Real (Párrafo #N)` (`width=210, height=48`) para evitar recortes de etiqueta.
- **Subrayador interactivo de palabras/frases:** Cada tarjeta de párrafo incorpora la barra de 3 botones (**`Marcar IA`** con `#59E86A33` / borde `#E86A33`, **`Marcar Humano`** con `#4D2ECC71` / borde `#2ECC71`, y **`Limpiar marcas`**) sobre el texto renderizado como tokens clicables en `ft.Row(wrap=True, spacing=4, run_spacing=4)`. Agrupa automáticamente palabras consecutivas del mismo color en `ai_marked_phrases` y `human_marked_phrases` con contador en vivo (`"Marcadas: X frases IA | Y frases Humanas"`).
- **Desintoxicación en `LearningManager.record_paragraph_feedbacks()`:** Las frases marcadas se envían al calibrar aplicando `COMMON_THEMATIC_NOUNS_WHITELIST`, filtro anti-outliers y Curador en 2 etapas: las frases IA ingresan al Sandbox A/B como candidatas a evitar (`polarity="negativa"`) y las frases Humanas se guardan como señales positivas de estilo (`positive_human_style_signals` + Sandbox positivo).

### 3. Blindaje Anti-Fugas del Juez en 3 Capas y Reporte Desplegable (`app/core/text_humanizer.py`, `app/core/post_processor.py`, `app/core/ai_detector.py`, `app/ui/text_view.py`)
- **Capa 1 (Prompt limpio en `system_prompt`):** `_translate_failures_to_style_instructions()` traduce los fallos del bucle correctivo a instrucciones cortas de estilo en `system_prompt` sin mencionar jamás al *"juez"*, *"rechazó"*, *"penalización"* ni pegar diagnósticos literales, añadiendo la prohibición explícita de filtrar meta-comentarios.
- **Capa 2 (Filtro precompilado y rechazo automático):** `TextPostProcessor.JUDGE_META_LEAK_REGEX` + `detect_judge_meta_leaks()` / `strip_judge_meta_leaks()` limpian y descartan cualquier frase con fugas (*"el juez rechazó"*, *"presencia de errores"*, *"estos datos clave"*, *"siguiendo las instrucciones"*, *"versión corregida"*). `StrictAdversarialAuditor.audit_text()` rechaza automáticamente cualquier candidata con fuga (`approved_under_45 = False`).
- **Capa 3 (Registro exclusivo y Reporte Desplegable):** Toda decisión, reintento o *Early Stopping* del Juez se guarda únicamente en `judge_decisions_log`. En la vista principal `Texto`, **`Reporte de Auditoría Final`** ahora inicia **colapsado por defecto** con un resumen compacto de 1 línea y, al expandirse, muestra el checklist pre-copiado más la subsección dedicada **`Decisiones del Juez Interno`**.

### 4. Verificación (`9/9 PASS`)
- Suite `verify_5_fixes.py`: `9/9 PASS` (pantalla completa real + restauración, tarjetas `#171A21` sin desbordamiento gris, agrupación de frases IA/Humanas + `Limpiar marcas`, protección de whitelist `"mundos"` en `record_paragraph_feedbacks`, traductor de `system_prompt`, filtro + rechazo automático anti-fugas, `judge_decisions_log` sin fugas y Reporte de Auditoría desplegable colapsado por defecto).

---

---

## Entrada `2026-12-05 (v10.3)` — Banco de Ejemplos Humanos por Modalidad, Limpiador Automático de WhatsApp e Inyección Few-Shot Anti-Contaminación

### 1. Almacenamiento Dedicado con Caché en RAM (`app/config/human_reference_examples.json`, `app/core/learning_manager.py`)
- Se creó el archivo `config/human_reference_examples.json` respaldado por caché thread-safe en RAM (`LearningManager._HUMAN_EXAMPLES_CACHE` y `_HUMAN_STYLE_BASELINE_CACHE`, lectura en ~`0.17ms` tras carga inicial).
- Cada ejemplo guarda `id`, `modality` (`estandar`, `fluido`, `academico`, `tecnico`, `narrativo`, `descriptivo`), `framing` (`cualquiera`, `narracion_a`, `narracion_b`), `text`, `source: "manual_curated"` (protegido contra borrado/sobrescritura automática), `word_count` y `created_at`.
- **Precarga real de 50 ejemplos curados** desde las 3 carpetas del usuario:
  - `estandar` (`16` ejemplos de artículos reales de Medium, media `22.9` pal./oración, burstiness `0.346`).
  - `fluido` (`15` ejemplos limpios de 5 chats exportados de WhatsApp sin fechas ni remitentes, media `9.0` pal./oración, burstiness `0.618`).
  - `academico` (`19` ejemplos de artículos académicos PDF en español, media `31.9` pal./oración, burstiness `0.487`).

### 2. Limpiador Automático de Chats de WhatsApp (`clean_whatsapp_chat_to_human_text`)
- Elimina encabezados de fecha, hora y remitente en formatos Android e iOS (12h/24h, `a. m.`/`p. m.`/`AM`/`PM`, nombres con emojis y teléfonos), mensajes del sistema/multimedia (`<Multimedia omitido>`, `<sticker omitido>`, `[Llamada]`, cifrado extremo a extremo, mensajes eliminados/editados), URLs sueltas y muletillas/risas aisladas de 1–2 palabras (`jaja`, `ok`, `sí`).
- Agrupa mensajes cortos consecutivos en bloques humanos coherentes de 50–120 palabras o conserva mensajes largos como ejemplos independientes.

### 3. Inyección Few-Shot Rotativa, Anti-Contaminación y Referencia del Juez (`core/text_humanizer.py`, `core/post_processor.py`, `core/ai_detector.py`)
- `narracion_A()` y `narracion_B()` seleccionan 1 ejemplo de la modalidad activa priorizando coincidencia con `framing` y rotándolo por `para_idx`, inyectándolo con la regla estricta `REFERENCIA DE ESTILO HUMANO (...) PROHIBIDO copiar el tema, nombres o datos`.
- `TextPostProcessor.check_reference_example_contamination()` valida que no se filtren palabras distintivas, nombres propios ni trigramas del ejemplo de referencia al párrafo generado; ante contaminación, el motor reintenta automáticamente sin el bloque Few-Shot.
- `StrictAdversarialAuditor.audit_text(..., modality=...)` adjunta `human_style_reference` con la longitud media y el *burstiness* promedio de la modalidad activa sin alterar el techo $\le 45\%$ IA ni la fórmula de puntos.

### 4. Gestor en Laboratorio (`app/ui/text_view.py`) y Verificación (`6/6 PASS`)
- Se añadió en `Laboratorio` el acordeón limpio y sin emojis **`Banco de Ejemplos Humanos por Modalidad`** con filtro y conteo por modalidad, formulario rápido con checkbox **`Limpiar formato de WhatsApp`** activado por defecto, botón **`Importar lote (.txt / .json)`** (soporta `.txt`, `.md`, `.json` y `.pdf`) y lista compacta con vista previa, **`Editar`** y **`Eliminar`**.
- Suite `verify_human_examples_bank.py`: `6/6 PASS`. Copias del Escritorio sincronizadas y `app/main.py` relanzado.

---

---

## Entrada `2026-12-05 (v10.4)` — Diagnóstico y Corrección de `[NO HUMANIZADO - FALLO DE MOTOR]` + Optimizaciones Seguras de Rendimiento

### 1. Causa Raíz Exacta del Error `[NO HUMANIZADO - FALLO DE MOTOR]`
- **Ubicación:** `app/core/text_humanizer.py` en `destilacion()` (`timeout=20`), `_call_model_candidate()` (`timeout=22`), y la combinación de doble `ThreadPoolExecutor` anidado sin semáforo en `humanize_text()` (`max_workers=2`) × `_generate_paragraph_variants_by_micro_blocks()` (`max_workers=2`).
- **Motivo técnico exacto:**
  1. En modo **Medio/Fuerte**, 2 párrafos en paralelo × 2 narraciones (`narracion_A` y `narracion_B`) enviaban **4 peticiones simultáneas** a `/api/generate` en Ollama local sin control de concurrencia.
  2. La medición directa en caliente sobre `qwen2.5:3b` mostró que una llamada en cola puede tardar ~`32.5s`, superando el timeout previo de `20s`/`22s`. Esto disparaba `requests.exceptions.ReadTimeout`, que era silenciado por `except Exception: return None, None` y terminaba marcando `fallback_failed=True` (`[NO HUMANIZADO - FALLO DE MOTOR]`).
  3. Faltaba `num_ctx: 4096` explícito en `options` (evitando recortes silenciosos en prompts con Few-Shot + reglas 3+3) y en `narracion_A`/`narracion_B` no se conservaba la mejor candidata válida previa antes de rendirse si un reintento fallaba.

### 2. Correcciones y Optimizaciones Aplicadas
- **`app/core/text_humanizer.py`:**
  - Semáforo global `threading.Semaphore(2)` (`_OLLAMA_SEMAPHORE`) envolviendo todas las llamadas a Ollama `/api/generate`.
  - Timeout HTTP seguro `timeout=(10, 110)` (`OLLAMA_HTTP_TIMEOUT`), `num_ctx: 4096` y `keep_alive: "10m"` en `destilacion()` y `_call_model_candidate()`.
  - Conexiones HTTP reutilizables mediante `requests.Session()` con `HTTPAdapter(pool_connections=4, pool_maxsize=4)`.
  - Log real de excepciones en `app/logs/engine_errors.log` (`_log_engine_error`) y propagación del motivo técnico real a `judge_decisions_log` (visible solo en el Reporte de Auditoría, nunca en el texto final).
  - Conservación de `best_valid_raw` en `narracion_A()`/`narracion_B()` antes de declarar `fallback_failed=True`.
  - Caché LRU ligera en RAM (`_PARAGRAPH_LRU_CACHE`, máx. 128 entradas) indexada por `(hash_parrafo, intensidad, modalidad, perfil_voz)` con invalidación automática al usar `Rehacer solo este párrafo`.
- **`app/ui/text_view.py`:**
  - Actualización granular con `control.update()` sobre `progress_status_text`, `parallel_progress_bar` y `output_field` durante el renderizado progresivo en lugar de `page.update()` global repetitivo.

### 3. Prueba de Validación Controlada (4 Párrafos contra Ollama Local)
- **Modo Medio (4 párrafos):** `102.07s` | **`0` fallos de motor** | `40.8% IA` ($\le 45\%$ IA).
- **Modo Medio + Caché LRU (1 párrafo editado, 3 sin cambios):** `35.65s` (**-65.1% de tiempo**, `3` aciertos de caché RAM) | **`0` fallos de motor**.
- **Modo Fuerte (4 párrafos):** `131.85s` | **`0` fallos de motor** | `21.7% IA` ($\le 45\%$ IA).
- **`logs/engine_errors.log`:** `0` errores registrados.

---

---

## Entrada `2026-12-05 (v10.5)` — Arquitectura de Procesamiento Híbrido (Determinista + spaCy `es_core_news_sm` + Neural) y Añadidos Anti-Detección

### 1. Módulo NLP con spaCy (`app/core/nlp_guard.py` + `app/ui/app_shell.py`)
- Se instalaron `spacy 3.8.18` y el modelo `es_core_news_sm 3.8.0` en el entorno Python.
- Se creó `core/nlp_guard.py` (`SpacyNLPGuard`, patrón Singleton con `disable=["ner"]` cargado en el hilo de *Lazy Startup* de `AppShell._run_lazy_startup` y fallback silencioso a Regex).
- Escudo de placeholders alfanuméricos sin guiones bajos (`XCITA1X`, `XTERM1X`) compatible con spaCy y Regex.
- 4 funciones obligatorias implementadas:
  1. Corte seguro de oraciones `>30` palabras (`safe_split_long_sentences`, exige `>= 6` palabras y `VerbForm=Fin` en ambas mitades).
  2. Guardián de concordancia directa `DET + NOUN` (`fix_det_noun_agreement`, con lista blanca de 'a' tónica inicial: *agua, área, arma, alma, aula, águila, hambre, hacha, hada*).
  3. Detector real de gerundios de cola (`VerbForm=Ger` tras coma) y oraciones sin verbo conjugado (`detect_tail_gerunds_and_verbless_sentences`).
  4. Diversidad sintáctica de aperturas (`analyze_opening_syntactic_diversity`, clasifica `pos_` inicial y alerta ante `>= 3` inicios consecutivos iguales).

### 2. Flujo Híbrido Pre/Post-Procesador, Muestreo Diferenciado y Memoria de Documento (`core/post_processor.py`, `core/text_humanizer.py`, `core/ai_detector.py`)
- **Pre-procesador (`preprocess_hybrid_deterministic`):** blinda `XCITA/XTERM`, rota semánticamente conectores Capa 2 y patrones Capa 3 (3–5 alternativas naturales) y corta oraciones `>30` palabras con spaCy.
- **Post-procesador (`postprocess_hybrid_deterministic`):** doble limpieza post-Ollama, tabla rotada de palabras comodín de IA (`crucial`, `fundamental`, `robusto`, `panorama`, `ámbito`, `optimizar`, `implementar`, `multifacético`, `significativo`) respetando género/número, Guardián `DET + NOUN`, corte seguro spaCy, detector Anti-Resumen de cierres de moraleja vacíos (`detect_and_trim_moral_closing`), semáforo `patch_count > 4` (`excess_patches`) y restauración de placeholders.
- **Mejoras neurales y anti-fugas:** muestreo diferenciado (`narracion_A`: `temperature=0.65, min_p=0.06, repeat_penalty=1.15`; `narracion_B`: `temperature=0.85, min_p=0.08, repeat_penalty=1.20`), memoria anti-repetición a nivel documento (primeras 3 palabras y conectores recientes en RAM), eliminación de etiquetas técnicas/numeradas en `ROTATING_OPENING_DIRECTIVES` y ampliación de `JUDGE_META_LEAK_REGEX` (`directiva de apertura`, `en la rotación X`, `encuadre A/B`, `instrucciones del sistema`).
- **Juez Interno (`core/ai_detector.py`):** integra penalizaciones por oraciones sin verbo conjugado, baja diversidad sintáctica de aperturas, `patch_count > 4` y cierres de moraleja vacíos, exponiendo `spacy_nlp_audit`.

### 3. Validación Controlada (`10/10 PASS`)
- Suite `verify_hybrid_spacy_arch.py`: `10/10 PASS` (carga `es_core_news_sm`, roundtrip `XCITA1X/XTERM1X`, corte seguro `VerbForm=Fin`, concordancia `DET+NOUN` preservando *el agua/el área/el aula*, gerundios de cola + oraciones sin verbo, diversidad `pos_`, comodines + recorte de moraleja + `excess_patches`, filtro anti-fugas ampliado, señales en Juez y prueba en vivo de 4 párrafos contra Ollama en `80.48s` con **`0` fugas de prompt, `0` errores `DET+NOUN`, `0` oraciones sin verbo y `0` fallos de motor**).

---

---

## Entrada `2026-12-05 (v10.6)` — Tubería Completa de Fine-Tuning LoRA (`versa-3b` sobre `qwen2.5:3b`) e Integración Multi-Modelo en VERSA

### 1. Tubería de Entrenamiento LoRA (`lora_training/`)
- **`lora_training/build_dataset.py`:** Generador de dataset por **generación inversa** ejecutable desde consola o invocable desde `Laboratorio → Motor & Debug`.
  - Lee automáticamente todos los ejemplos limpios de `app/config/human_reference_examples.json` y admite archivos `.txt` adicionales en `lora_training/raw_human_texts/` (con inferencia automática de modalidad por nombre/subcarpeta).
  - Filtra fragmentos cortos (`<40` palabras) o sucios (timestamps de chat crudo, exceso de URLs, baja proporción alfabética o código) y limpia caracteres Unicode invisibles.
  - Llama al servidor Ollama local (`qwen2.5:3b`) usando `requests.Session()` con *connection pooling* y `threading.Semaphore` de concurrencia (`ThreadPoolExecutor`) para producir la contraparte robotizada (conectores de ensayo formal conservando hechos, cifras y datos exactos).
  - Exporta pares en formato JSONL compatible con Alpaca/Unsloth (`lora_training/dataset_versa.jsonl`) con **checkpointing incremental** basado en hash SHA-256 del `output` (reanudable tras `Ctrl+C` o cortes) y resumen final por modalidad.
- **`lora_training/train_versa_lora.ipynb`:** Notebook válido (`nbformat 4`, 7 celdas de código comentadas en español) listo para **Google Colab (GPU T4 gratuita)** con Unsloth:
  1. Instalación de `unsloth` y dependencias compatibles con T4.
  2. Carga de `dataset_versa.jsonl` (botón de subida de Colab o Google Drive).
  3. Carga de `unsloth/Qwen2.5-3B-Instruct-bnb-4bit` en 4-bit (`max_seq_length=2048`) con plantilla nativa ChatML Qwen2.5.
  4. Configuración LoRA de estilo (`r=16`, `lora_alpha=16`, `lora_dropout=0`, proyecciones `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`).
  5. Entrenamiento con `SFTTrainer` (`num_train_epochs=3`, `learning_rate=2e-4`, `per_device_train_batch_size=2`, `gradient_accumulation_steps=4`, `fp16`/`bf16` automático).
  6. Prueba rápida de inferencia antes de exportar sobre un párrafo cargado de clichés de IA.
  7. Fusión y exportación directa a GGUF cuantizado (`q4_k_m`) generando `versa-3b-q4_k_m.gguf`.
- **`lora_training/Modelfile` y `lora_training/README_LORA.md`:** Receta de Ollama apuntando a `./versa-3b-q4_k_m.gguf` con plantilla ChatML de Qwen2.5 y parámetros optimizados para VERSA (`temperature 0.7`, `min_p 0.06`, `repeat_penalty 1.15`, `num_ctx 4096`), junto a la guía paso a paso (1 a 4).

### 2. Integración en VERSA (`app/core/learning_manager.py`, `app/core/text_humanizer.py`, `app/ui/text_view.py`, `app/ui/app_shell.py`)
- **`LearningManager`:** Se incorporó `"versa-3b"` a `SUPPORTED_OLLAMA_MODELS` y la persistencia de `multi_model_duel_enabled` (`get_multi_model_duel_enabled` / `set_multi_model_duel_enabled`).
- **`TextHumanizerEngine`:**
  - Nuevos métodos `normalize_ollama_model_name()` y `list_installed_ollama_models()` que consultan `/api/tags`, detectan dinámicamente los modelos instalados y calculan `has_versa`, `has_qwen` y `can_multi_model_duel`.
  - La caché LRU en RAM (`_build_paragraph_cache_key`) ahora incluye el modelo activo y el modo Duelo para evitar colisiones al cambiar de modelo, manteniendo 100% intactos spaCy, el pre/post-procesador híbrido y el Juez $\le 45\%$ IA.
  - En `_generate_paragraph_variants()`, cuando el **Modo Duelo Multi-Modelo** está activo y ambos modelos están instalados, `narracion_A` se ejecuta con `versa-3b` y `narracion_B` con `qwen2.5:3b` en paralelo para que el Juez elija la mejor candidata.
- **`Laboratorio → Motor & Debug` (`app/ui/text_view.py`) y Semáforo Superior (`app/ui/app_shell.py`):**
  - Selector dinámico **`Modelo Local Activo`** poblado desde `/api/tags` con botón de re-escaneo manual.
  - Interruptor **`Modo Duelo Multi-Modelo (Narración A: versa-3b vs. Narración B: qwen2.5:3b)`** habilitado automáticamente solo cuando ambos modelos están presentes en Ollama.
  - Botón opcional **`Generar dataset LoRA (versa-3b)`** para lanzar `build_dataset.py` en segundo plano con progreso en vivo.
  - Semáforo superior actualizado dinámicamente para mostrar `<modelo> activo` (ej. `versa-3b activo`, `qwen2.5:3b activo` o `versa-3b vs qwen2.5:3b activo`).

### 3. Validación Ejecutada
- **`python lora_training/build_dataset.py --dry-run`:** `50/50` ejemplos humanos válidos detectados en `app/config/human_reference_examples.json` (`estandar`: `16`, `fluido`: `15`, `academico`: `19`), `0` descartes (`>=40` palabras, rango 53–116 palabras).
- **`py_compile` + importación en vivo + `/api/tags`:** `0` errores de sintaxis; `train_versa_lora.ipynb` validado (`nbformat 4`, 15 celdas, 7 de código); `detect_active_engine()` reportó Ollama online con `qwen2.5:3b` activo (`has_qwen: True`, `has_versa: False`, `can_multi_model_duel: False`).

---

---

## Entrada `2026-12-06 (v10.7)` — Corpus Humano v2 Organizado, Lector PDF/TXT + Clasificación Ollama en `build_dataset.py` y Correcciones Colab en `train_versa_lora.ipynb`

### 1. Organización de Corpus y Filtrado Estricto de WhatsApp (`lora_training/raw_human_texts/`)
- Se crearon las subcarpetas `academico/`, `estandar/` y `fluido/` dentro de `lora_training/raw_human_texts/`:
  - `academico/`: `49` archivos `.pdf` copiados desde `ejemplos para lo academico`.
  - `estandar/`: `6` archivos de divulgación/técnicos (`HTML desde 0.txt`, `la paradoja de fermi.txt`, `limites dek viaje espacial.txt`, `matematicas con juan correccion a daniel carreon.txt`, `python desde 0.txt`, `textos de medium.pdf`).
  - `fluido/`: `8` guiones de reseña/opinión de YouTube + `whatsapp_filtrado.txt` con **`12` párrafos humanos limpios** (60–138 palabras, español bien puntuado, sin timestamps, remitentes, multimedia, enlaces, risas, listas ni abreviaturas informales, y con anonimización de nombres/teléfonos/correos).

### 2. Tubería v2 de Generación de Dataset (`lora_training/build_dataset.py`)
- Escaneo recursivo de `.txt`, `.md` y `.pdf` (vía `pymupdf` con fallback `pypdf`), tomando la subcarpeta (`academico`, `estandar`, `fluido`) como modalidad base.
- Limpieza de PDFs: unión de saltos de línea rotos (incluyendo palabras con guion), eliminación de encabezados/pies repetidos, números de página, URLs, correos, tablas sueltas y corte automático en `Referencias` / `Bibliografía` / `References`.
- Limpieza de `.txt`/`.md`: eliminación de timestamps (`00:12`, `[1:05]`) y saludos/despedidas de YouTube, más segmentación por oraciones de bloques largos puntuados.
- Filtro de calidad (`60–170` palabras en español, puntuación válida al final, sin listas ni citas puras), tope de `4` párrafos distribuidos por archivo fuente y balanceo por modalidad (`MAX_POR_MODALIDAD = 90`).
- Clasificación previa por contenido con Ollama (`qwen2.5:3b`, `format: "json"`) que confirma/corrige `modalidad` y asigna `dominio` (`tecnologia`, `ciencia`, `salud`, `historia`, `derecho`, `cultura`, `divulgacion`), guardando metadatos junto al formato Alpaca/ChatML e imprimiendo conteo final por modalidad y dominio.

### 3. Correcciones en Notebook Colab (`lora_training/train_versa_lora.ipynb`) e Integración UI (`app/ui/text_view.py`)
- Celda de instalación actualizada para instalar explícitamente `unsloth`, `unsloth_zoo`, `trl`, `peft`, `accelerate` y `bitsandbytes`.
- Celda de exportación GGUF (`q4_k_m`) actualizada para buscar recursivamente en `/content/**/*.gguf` y mover/renombrar el archivo a `/content/versa-3b-q4_k_m.gguf`.
- Botón **`Generar dataset LoRA (versa-3b)`** en `Laboratorio → Motor & Debug` actualizado para mostrar progreso granular y el resumen final por modalidad y dominio.
- **Validación:** `py_compile` (`0` errores), validación JSON del notebook (`NOTEBOOK_CHECK_OK`) y prueba `--dry-run` / importación dinámica UI (`174` párrafos humanos listos: `academico: 90`, `estandar: 35`, `fluido: 49`, leídos de `64` archivos en `4.81s`).

---

---

## Entrada `2026-12-06 (v10.8)` — Modo Duelo Flexible (`versa-3b-v2` vs `versa-3b`), Candado de Persona Gramatical, Divisor Subordinado Seguro y Reescritura Profunda de Cierres

### 1. Selector Dinámico y Modo Duelo Flexible (`Laboratorio → Motor & Debug`)
- **`app/core/learning_manager.py`:** Se priorizó `versa-3b-v2` en `SUPPORTED_OLLAMA_MODELS` y se añadieron los campos `duel_contender_a` / `duel_contender_b` con los métodos `get_duel_contenders()` y `set_duel_contenders()`.
- **`app/core/text_humanizer.py`:** `list_installed_ollama_models()` ordena los modelos de `/api/tags` priorizando `versa-3b-v2`, `versa-3b` y `qwen2.5:3b`; `resolve_smart_duel_defaults()` elige automáticamente **A: `versa-3b-v2` vs B: `versa-3b`** cuando ambos existen (con fallback automático a `qwen2.5:3b` si falta alguno); `detect_active_engine()` resuelve ambos contendientes dinámicamente.
- **`app/ui/text_view.py`:** Exclusivamente dentro de `Laboratorio → Motor & Debug`, se reemplazó el enfrentamiento fijo por dos selectores dinámicos (**`Contendiente A`** y **`Contendiente B`**) poblados desde `/api/tags`, junto al desplegable `Modelo Local Activo` que prioriza `versa-3b-v2`.

### 2. Candado de Persona Gramatical (Modos `estandar` y `academico`)
- **`app/core/post_processor.py`:** Se incorporaron `FIRST_PERSON_MARKERS_RE`, `detect_first_person_markers()` y `check_grammatical_person_lock()` para detectar intrusiones de primera persona (`me preocupa`, `creo que`, `en mi opinión`, `pienso que`, `yo`, `nosotros`, etc.) cuando el párrafo original es impersonal o en tercera persona.
- **`app/core/ai_detector.py`:** El Juez Interno aplica una penalización directa de `+22.0` puntos de IA (`-22` pts Humanidad) y registra el fallo en `detected_patterns` y `hard_validation_failures` si se viola el candado en modo `estandar` o `academico`.
- **`app/core/text_humanizer.py`:** `_translate_failures_to_style_instructions()` inyecta la regla estricta de prohibición de 1ª persona en el `system_prompt` de `narracion_A` y `narracion_B`.

### 3. Blindaje del Divisor de Oraciones Largas y Reparación Subordinada
- **`app/core/nlp_guard.py`:** `safe_split_long_sentences()` prohíbe dividir oraciones antes de pronombres relativos o conectores subordinantes (`Donde`, `Que`, `Cual`, `Quienes`, `Cuyo`, `Pero`, `Aunque`, `Porque`, etc.), y se añadió `repair_broken_subordinate_periods()` para corregir automáticamente `. Donde ` → `, donde `, `. Que ` → `, que `, `. Pero ` → `, pero `, etc.
- **`app/core/post_processor.py` y `app/core/text_humanizer.py`:** Se integró `repair_broken_subordinate_periods()` en `clean_format_and_punctuation()`, `enforce_final_burstiness_pass()` y `_enforce_citation_and_sentence_length_safety()` (eliminando la heurística previa que cortaba justo antes de `donde`/`porque`/`aunque`/`pero`).

### 4. Reescritura Profunda en Párrafos de Cierre y Enumeraciones Largas
- **`app/core/text_humanizer.py`:** Se añadió `_detect_closing_or_long_enumeration()` (detecta el último párrafo del documento o enumeraciones de 3+ elementos con tono conclusivo) e inyecta en `system_prompt` la directiva de reestructuración profunda del orden de oraciones en lugar de simples cambios de sinónimos.

### 5. Validación y Sincronización
- Copias de escritorio (`ai_detector.py`, `evaluator_service.py`, `learning_manager.py`, `text_humanizer.py`) sincronizadas y compiladas con `py_compile` (`0` errores).
- Validación integral ejecutada (`verify_v10_6.py`, exit code `0`):
  - `/api/tags`: `['versa-3b-v2', 'versa-3b', 'qwen2.5:3b']` con default inteligente `('versa-3b-v2', 'versa-3b')`.
  - UI headless (`TextHumanizerView`): confirmados `Contendiente A = versa-3b-v2` y `Contendiente B = versa-3b` en `Motor & Debug`.
  - Divisor subordinado: `5/5` reparaciones (`. Donde `, `. Que `, `. Pero `, `. Aunque `, `. Porque `) y `0` cortes ilegales.
  - Candado 1ª persona: penalización exacta de `+22.0` pts IA (`75.0%` en `estandar` vs `53.0%` en `fluido`).
  - Prueba real con Ollama en modo `Estándar Natural` con Duelo `versa-3b-v2` vs `versa-3b`: `0` patrones `. Donde ` / subordinados rotos y `0` fugas de primera persona.

---

---

## Entrada `2026-12-06 (v10.9)` — Base de Módulos Visuales y PDFs: Sanitizador de Metadatos, Auditor Visual de PDFs, Motor de Color WCAG 2.1 y Gestor de Tipografía

### 1. Nuevos Módulos Core (`app/core/`)
- **`app/core/pdf_sanitizer.py` (`PDFMetadataSanitizer`, `extract_and_clean_pdf_images`, `strip_image_metadata_pillow`):**
  - Limpieza profunda de metadatos estándar del PDF (`author`, `creator`, `producer`, `subject`, `keywords`, `title`, `creationDate`, `modDate`, `trapped`) + eliminación de firma oculta XMP vía `doc.del_xml_metadata()` con soporte para limpieza doble (Entrada y Salida).
  - Extracción y limpieza de metadatos EXIF/C2PA/XMP de imágenes embebidas con `Pillow` reconstruyendo los píxeles limpios en memoria o carpeta temporal.
- **`app/core/visual_auditor.py` (`PDFVisualAuditor`, `VisualAuditReport`):**
  - Evalúa `box_saturation_ratio` (alerta estética Bento/IA > 70%), `density_burstiness` (desviación estándar de densidad/espacio en blanco entre páginas), `palette_profile` + `dominant_hex` (5 colores dominantes en HEX/HSV a `zoom=0.5`, clasificando Cliché IA/SaaS vs. Editorial/Técnico/Infográfico), `clipping_alerts` (bloques tocando márgenes) y `prompt_leaks` (`ZONA \d+`, `REGLA DE ORO`, `PARTE \d+ EXPOSITOR` y párrafos > 25 palabras sin puntuación final).
  - Incluye `extract_structured_text_for_humanizer()` para preparar párrafos limpios rumbo a `versa-3b-v2`.
- **`app/core/color_engine.py` (`ColorEngine`):**
  - 3 perfiles base (`Editorial / Cálido`, `Técnico / Académico`, `Infográfico / Visual`), validador de contraste WCAG 2.1 (`>= 4.5:1` texto normal, `>= 3.0:1` títulos) con auto-ajuste, extractor de paleta desde imagen de referencia y edición manual en HEX de los 7 roles (`fondo`, `texto_principal`, `texto_secundario`, `acento_primario`, `acento_secundario`, `superficie_suave`, `borde`) persistidos en `app/config/color_palette_state.json`.
- **`app/core/typography_manager.py` (`TypographyManager`):**
  - Banco curado de 6 tipografías seguras en Windows con soporte completo de español (`Georgia`, `Segoe UI`, `Cambria`, `Trebuchet MS`, `Garamond`, `Calibri`), regla estricta de 1 sola familia por PDF, modo `auto` con rotación sin repetición en `app/config/typography_state.json` y modo `manual`.

### 2. Integración en la Interfaz Flet (`app/ui/`)
- **`app/ui/visual_audit_view.py` + `app/ui/text_view.py`:** Sub-pestaña **`Auditoría Visual (PDF)`** en `Auditoría` con carga de PDF, puntaje 0–100, 5 muestras HEX dominantes, alertas detalladas y botón rápido **`Limpiar Metadatos del PDF`**.
- **`app/ui/color_view.py`:** Conectado a `ColorEngine` con los 3 perfiles, extractor desde imagen, 7 campos HEX editables con vista previa en vivo del documento y validador WCAG 2.1 con auto-ajuste.
- **`app/ui/pdf_view.py` + `app/ui/app_shell.py`:** Panel inicial de configuración en `PDF / Canva` con selector de modo tipográfico + vista previa, indicador de paleta activa enlazada a `Color`, switch activado por defecto de **`Limpieza doble de metadatos (Entrada + Salida)`** y zona de carga/extracción que envía el texto directo al editor de `versa-3b-v2`.
- **Validación:** `py_compile` (`0` errores), suite `verify_visual_suite.py` (`ALL_VISUAL_SUITE_TESTS_PASSED`), arranque real de `app/main.py` en Flet sin errores y motor de texto (`versa-3b-v2` / Modo Duelo) 100% intacto.

---

---

## Entrada `2026-12-06 (v10.10)` — Presets "Mis Estilos", Extractor Estructural + Escudo Estructural (`pdf_extractor.py`) y Ampliación de `PDF / Canva`

### 1. Presets "Mis Estilos" (`app/core/color_engine.py` + `app/ui/color_view.py`)
- Se añadieron `list_user_presets()`, `save_user_preset()`, `load_user_preset()` y `delete_user_preset()` sobre `app/config/user_presets.json`, guardando los 7 roles HEX junto con la tipografía activa de `TypographyManager`.
- En la pestaña **Color**, se añadió la sección **`5. Mis Estilos`** con campo de nombre, botón **`Guardar estilo`**, desplegable de presets, **`Cargar estilo`** y **`Eliminar`**.

### 2. Extractor Estructural y Miniaturas (`app/core/pdf_extractor.py`)
- Clasificación jerárquica con `PyMuPDF` (`titulo`, `subtitulo`, `parrafo`, `lista`, `tabla`) usando tamaños de fuente, negritas y coordenadas.
- **Escudo Estructural** configurable que protege automáticamente `Portada`, `Tabla numérica`, `Ecuación / Fórmula` y `Bibliografía / Referencias` para excluirlos del texto enviado a `versa-3b-v2`.
- `render_pdf_thumbnails_b64()` genera miniaturas PNG ligeras en base64/memoria liberando explícitamente `del pix` y `del png_bytes` al terminar cada página.

### 3. Ampliación de la Pestaña `PDF / Canva` (`app/ui/pdf_view.py`)
- Selector de formato de lienzo (`Documento Vertical (Carta/A4)`, `Presentación (16:9 Horizontal)`, `Infografía (Vertical larga)`).
- Switch activado por defecto de **`Escudo estructural (proteger portada, tablas y referencias)`**.
- Vista previa en miniatura de las páginas cargadas y conteo en vivo de bloques editables vs. protegidos.
- Selector de exportación preparado para la siguiente fase (**`PDF reconstruido`** vs. **`Canva editable (.pptx / .csv)`**).
- **Validación:** `py_compile` (`0` errores), `verify_v10_10.py` (`ALL_V10_10_TESTS_PASSED`) y arranque real de `app/main.py` en Flet sin errores.

---

---

## Entrada `2026-12-06 (v10.11)` — Rediseño UX Autocontenido de `PDF / Canva` (3 Pasos), Integración de Color en Acordeón y Progreso Real en Vivo

### 1. Eliminación de Pestaña Separada de Color (`app/ui/app_shell.py`)
- Se eliminó el destino independiente **`Color`** de la barra lateral (`NavigationRail`) y barra móvil (`NavigationBar`), dejando una navegación limpia de 5 destinos: `Texto`, `Auditoría`, `Laboratorio`, `Imagen`, `PDF / Canva`.

### 2. Flujo Lineal Autocontenido en 3 Pasos (`app/ui/pdf_view.py`)
- **Paso 1 — Cargar PDF (arriba del todo):** Zona destacada de carga + botón de muestra; ejecuta automáticamente en segundo plano la sanitización de entrada y extracción estructural, mostrando resumen (páginas, bloques editables vs. protegidos) y miniaturas horizontales.
- **Paso 2 — Ajustes rápidos + Acordeón Visual:** Fila compacta con formato de lienzo (`Documento Vertical`, `Presentación 16:9`, `Infografía`) y los 2 switches (`Limpieza doble de metadatos`, `Escudo estructural`). Debajo, el acordeón **`Personalización Visual (Color y Tipografía)`** (`ft.ExpansionTile`, cerrado por defecto) con resumen compacto en el encabezado (fuente activa + círculos de la paleta + estado WCAG) y edición completa al abrirlo (tipografía, 3 perfiles base, extractor desde imagen, 7 HEX editables, validador WCAG 2.1 con auto-ajuste, vista previa en vivo y presets **"Mis Estilos"**).
- **Paso 3 — Humanizar PDF directamente aquí + Progreso Real:** Se eliminó el botón de enviar a `Texto` y se reemplazó por **`Humanizar PDF ahora`** con selectores rápidos de modo (`Estándar`, `Académico`, `Fluido`) y nivel (`Medio`, `Alto`), ejecutando `versa-3b-v2` / Modo Duelo en segundo plano sobre los bloques editables.
- **Feedback visual continuo:** `ft.ProgressRing` + `ft.ProgressBar` real avanzando bloque por bloque con texto en vivo (`"Humanizando bloque X de N con ..."`), deshabilitación de botones durante el proceso, banner verde al finalizar (`"¡Listo! N bloques humanizados. Ya puedes revisar o exportar."`), alternador rápido **`Humanizado`** / **`Original`** y bloque de **Exportación** (`PDF reconstruido` / `Canva editable (.pptx / .csv)`).
- **Validación:** `py_compile` (`0` errores), `UX_REDESIGN_TESTS_PASSED` y arranque real de `app/main.py` en Flet sin errores.

---

---

## Entrada `2026-12-06 (v10.12)` — Exportación Real (`pdf_builder.py`: PDF Limpio + Canva `.pptx`/`.csv`), Visor Grande 50/50 y Batching Rápido por Página

### 1. Motor de Exportación Real (`app/core/pdf_builder.py`)
- **PDF Reconstruido (`export_reconstructed_pdf`):** Genera HTML/CSS editorial de lienzo abierto (sin tarjetas Bento), aplicando la paleta de `ColorEngine`, la tipografía única de `TypographyManager`, el formato de lienzo seleccionado e imágenes limpias rescatadas. Renderiza a PDF con Edge/Chrome headless en Windows (fallback `PyMuPDF Story`) y ejecuta obligatoriamente `PDFMetadataSanitizer.sanitize_output_pdf()` para garantizar 0 metadatos Info + 0 XMP.
- **Canva Editable `.pptx` (`export_canva_pptx`) y `.csv` (`export_canva_csv`):** Genera presentaciones 100% editables con `python-pptx` (`1.0.2`, añadido a `app/requirements.txt`) aplicando fondo, colores HEX, tipografía única, textos humanizados e imágenes, además de exportación CSV UTF-8 BOM (`Pagina,Titulo,Contenido`) para Creación en lote.

### 2. Espacio de Trabajo 50% / 50% y Optimización de Velocidad (`app/ui/pdf_view.py` + `app/core/pdf_extractor.py`)
- **Visor Grande (`zoom=1.5`) + Editor de Página Activa:** Reemplaza la tira de miniaturas por 2 columnas 50/50 con controles `◀ Anterior`, `Siguiente ▶`, indicador `Página X de Y`, salto rápido `Ir a`, toggle `Humanizado / Original` y edición manual en vivo con liberación explícita de buffers (`del pix`).
- **Optimización de Velocidad (`humanize_pdf_pages_batched`):**
  - Filtro de bloques cortos: omite títulos, subtítulos, tablas, protegidos y fragmentos `< 12` palabras.
  - Agrupación por página (Batching): envía los párrafos elegibles de cada página en una sola llamada con separador `<<<BLOQUE>>>`.
  - Switch activado por defecto **`Modo rápido PDF (solo versa-3b-v2, sin Duelo)`** en el Paso 3.
- **Exportación conectada a `FilePicker.save_file`:** Barra de progreso y botones **`Abrir archivo`** / **`Abrir carpeta`** al finalizar (sin etiqueta "(Siguiente fase)").

---

---

## Entrada `2026-12-06 (v10.13)` — Corrección Integral de 6 Errores Críticos en PDF / Canva (Deduplicación, Transparencia RGBA, Humanización Garantizada, 5 Layouts, Imágenes por Página y Velocidad)

### 1. Deduplicación de Sombras Canva y Preservación de Listas (`app/core/pdf_extractor.py`)
- Se añadió deduplicación a nivel de línea y bloque para textos superpuestos o desplazados `<= 15 px` (eliminando sombras/negritas falsas como `¿Qué es? ¿Quées? ¿Qué es?` o `Conclusión Conclusión`).
- Se preservan intactos los saltos de línea de viñetas y listas numeradas (`•`, `-`, `01`, `1.`), y se condicionó `page.find_tables()` a páginas con `>= 6` trazos vectoriales, reduciendo la subida + extracción de 5 páginas de `3.75s` a **`0.119s`**.

### 2. Transparencia Real de Imágenes (`app/core/pdf_sanitizer.py`)
- `strip_image_metadata_pillow()` preserva siempre el canal alfa en `PNG` (`RGBA`) cuando detecta transparencia (sin convertir sobre fondo negro), y `_extract_image_bytes_preserving_alpha()` recompone máscaras suaves (`smask`) de PDFs de Canva en `RGBA` real.

### 3. Humanización Garantizada y 5 Layouts Editoriales (`app/core/pdf_builder.py`)
- Umbral de bloques editables bajado de `12` a **`5` palabras**; fallback automático bloque por bloque cuando `<<<BLOQUE>>>` falla o devuelve texto sin cambios, con conteo real `actually_modified_count` (alerta ámbar en UI si es `0`).
- Eliminado por completo el encabezado robótico `PÁGINA 1/2/3` en PDF y `.pptx`.
- Motor de **5 layouts editoriales distintos** sin repetición consecutiva: `portada`, `cita_pausa`, `asimetrico_izq`/`asimetrico_der` (2 columnas Texto + Imagen), `lista_limpia` (numeración `01, 02...` con líneas finas) y `lienzo_editorial`.
- Orientación 16:9 horizontal estricta verificada (`960 x 540 pt`) con sanitización rápida en memoria (`0` Info + `0` XMP).

### 4. Reemplazo Opcional de Imágenes por Página y Carga Lazy (`app/ui/pdf_view.py`)
- Bloque **"Imágenes de esta página"** en el Paso 3 con **`Reemplazar / Agregar imagen`** (limpia EXIF preservando transparencia) y **`Quitar imagen`**, reflejándose en PDF y `.pptx`.
- Carga instantánea (solo renderiza Página 1 al abrir) + renderizado lazy con caché ligera de 3 páginas en RAM.
- **Validación real multipágina (5 págs.):** subida+extracción en `0.119s`, `0` títulos duplicados, transparencia `RGBA` `(0,0,0,0)` preservada, `5/5` bloques humanizados con `versa-3b-v2`, exportación 16:9 horizontal (`960 x 540 pt`, `0` metadatos, `0` XMP) y arranque limpio en Flet.

---

---

## Entrada `2026-12-06 (v10.14)` — Refactorización de Rendimiento PDF (Triaje <35% IA, `ThreadPoolExecutor(2)`, Timeout 45s, Cancelar y Generador Nativo `fpdf2`)

### 1. Extracción Instantánea Solo PyMuPDF (`app/core/pdf_extractor.py`)
- Eliminado `page.find_tables()` (solo extracción pura con `fitz` sin OCR ni renderizado masivo), añadiendo protección automática de **`Índice / Contenido`** al Escudo Estructural.

### 2. Triaje Rápido + Procesamiento Concurrente Tolerante a Fallos (`app/core/pdf_builder.py` + `app/ui/pdf_view.py`)
- **Triaje previo sin LLM:** páginas protegidas (portada, índice, bibliografía, sin bloques editables) o con `< 35%` IA estimada por `StrictAdversarialAuditor` se marcan `"Conservada (ya humana / protegida)"` y se saltan sin llamar a Ollama.
- **Chunking por página (`<= 380` palabras)**, **`ThreadPoolExecutor(max_workers=2)`**, **timeout estricto de `45s`** + máximo `1` reintento, tolerancia a fallos (página fallida conserva original y marca `"Fallida"`), y botón **`Cancelar`** operativo (`threading.Event`) en vivo junto a la barra de progreso.

### 3. Generador Nativo Ligero con `fpdf2` (`app/core/pdf_builder.py`)
- Se reemplazó Edge/Chrome headless por **`fpdf2` (`2.9.0`, añadido a `app/requirements.txt`)** 100% nativo en Python con fuentes TrueType de Windows, 5 layouts editoriales sin `PÁGINA X`, transparencia PNG `RGBA` nativa, texto 100% seleccionable y sanitización final en memoria (`0` Info + `0` XMP).

### 4. Benchmark Real Cronometrado (`c:\Users\jsama\Downloads\5 CALIDAD PERSONAL.pdf` — 11 páginas)
- **Carga + extracción + Página 1:** **`1.128 s`** (meta `< 2.0 s`).
- **Humanización completa con triaje (`versa-3b-v2`, `max_workers=2`):** **`38.06 s`** (meta `< 3 min`; `5` pág. saltadas por triaje, `6` completadas, `0` fallidas).
- **Generación + sanitización PDF final (`fpdf2` nativo):** **`1.663 s`** (meta `< 5.0 s`; `11` pág., `960 x 540 pt`, `520` palabras seleccionables, `0` metadatos, `0` XMP).
- **Arranque Flet (`app/main.py`):** `FLET_APP_RUNNING_CLEANLY`.

---

---

## Entrada `2026-12-06 (v10.15)` — Auditoría de Rendimiento (Profiling Real) y Rediseño Completo Entrada/Humanización/Salida PDF

### 1. Profiling Real Antes vs. Después (`5 CALIDAD PERSONAL.pdf` — 11 páginas)
- **Tiempo total de flujo:** `72.463 s` → **`33.863 s`** (`-53.3%`).
- **Carga inicial (Sanitización + Extracción + Pág. 1):** `26.656 s` → **`1.073 s`** (`24.8x` más rápida al diferir imágenes al Export y usar `Image.frombytes()`).
- **Limpieza de imágenes (`Pillow`):** `25.306 s` → **`2.157 s`** (`11.7x` más rápida al sustituir `putdata(list(getdata()))` por `Image.frombytes(work.mode, work.size, work.tobytes())`).
- **Triaje + Ollama (`6` llamadas, `versa-3b-v2`):** `43.135 s` (`8.71 s`/llamada) → **`28.819 s`** (`4.55 s`/llamada) con `num_predict <= 1.25x` y modo conciso de presentación.
- **Generación + sanitización `fpdf2`:** `2.668 s` → **`1.813 s`**.
- **Pico RAM (`tracemalloc`):** `286.9 MB` → **`109.6 MB`** (`-61.8%`).

### 2. Correcciones de Calidad de Raíz
- **`app/core/pdf_extractor.py`:** Extracción en 1 sola pasada con `fitz`, deduplicación global de líneas superpuestas por página (`tol=18 px`, eliminando `ESTRATEGIAS PARA LOGRAR / LA CALIDAD PERSONAL` duplicado), descarte de basura suelta (`111`, `?`), autodetección `presentacion` vs. `documento` y campo atómico `texto_final` por bloque `id`.
- **`app/core/pdf_builder.py`:** Reemplazo atómico 1 a 1 (`texto_final`), preservación real de numeración (`01`..`06` sin reiniciar a `01`), eliminación de `.upper()` en párrafos, control estricto `num_predict <= 1.25x` y modo conciso para diapositivas.
- **`app/ui/pdf_view.py`:** Inventario ligero de `image_xrefs` en carga (`0 ms`) y limpieza de imágenes en memoria únicamente al exportar.
- **Validación:** `ALL_QUALITY_AND_SPEED_CHECKS_PASSED` y `FLET_APP_RUNNING_CLEANLY`.

---

---

## Entrada `2026-12-06 (v10.16)` — Reemplazo Atómico por `block_id`, Protección Estructural Estricta y Detector `prosa` vs. `diapositivas` (5 Pasos + `cProfile`)

### 1. Reemplazo Atómico por `block_id` (`app/core/pdf_extractor.py` + `app/core/pdf_builder.py`)
- Cada bloque extraído se indexa con `block_id = f"p{page_num}_b{block_index}"` dentro del diccionario `bloques[block_id] = {"original": ..., "humanized": None, "protected": ...}`.
- Al humanizar se escribe directamente en `bloques[block_id]["humanized"]` (con guardián anti-fuga entre bloques vecinos y recorte limpio a la última oración completa si `done_reason == "length"`).
- Al renderizar el PDF final se lee únicamente `humanized` si no es `None`, o `original` en caso contrario (cero concatenación de original + humanizado).

### 2. Protección de Elementos Estructurales (`app/core/pdf_extractor.py`)
- Se marca `"protected": True` automáticamente para: títulos/encabezados (MAYÚSCULAS o fuente mayor al cuerpo), numeración secuencial (`01`..`06`, `01 AUTOCONOCIMIENTO`), autores/fechas (`-Carlos Llano`) y bloques `< 4` palabras.

### 3. Detector `prosa` vs. `diapositivas` (`classify_pdf_document_type`)
- Calcula 3 métricas globales antes de Ollama (`avg_block_words`, `bullet_ratio_pct`, `avg_words_per_page`). Si `avg_block_words < 25` o `bullet_ratio_pct > 40%`, clasifica como `diapositivas` (prompt conciso + `num_predict <= 1.2x`); si no, como `prosa`.
- **Benchmark `cProfile` (`5 CALIDAD PERSONAL.pdf` — 11 págs.):** `25.348 s` total (`< 180 s`), clasificado como `diapositivas` (`avg_block_words=8.73`, `bullet_ratio_pct=19.5%`, `avg_words_per_page=32.5`), `0` duplicados, páginas 1/3/8 intactas, páginas 4/10 concisas sin cortes, `342` palabras seleccionables, `0` metadatos, `has_xmp=False`, y arranque limpio en Flet.

---

---

## Entrada `2026-12-06 (v10.17)` — Diagnóstico Raíz del Módulo PDF y Limpieza/Optimización Segura Sin Regresiones

### 1. Diagnóstico Raíz Documentado
- Se auditaron `app/core/pdf_extractor.py`, `app/core/pdf_builder.py`, `app/core/pdf_sanitizer.py` y `app/ui/pdf_view.py` sin alterar la lógica funcional ni el motor principal (`versa-3b-v2` / Modo Duelo).
- Causas raíz identificadas de desorden/referencias perdidas: descarte silencioso por `set_auto_page_break(auto=False)` + `y >= max_y`, descarte de coordenadas `bbox` y orden multicolumna al pasar a 5 plantillas sintéticas, colocación de solo 1 imagen por página (`page_imgs[0]`) + deduplicación global `seen_xrefs`, protección sobre-agresiva en títulos/mayúsculas y estado permanente `in_references_section`, y pérdida de `bbox`/roles al editar manualmente con `\n\n` en `_on_editor_text_change`.

### 2. Limpieza y Optimización Segura Aplicada
- **`app/core/pdf_builder.py`**: Eliminadas 2 funciones muertas (`_split_list_items`, `_split_indices_into_word_chunks`), cierre explícito de buffers `io.BytesIO` en `_place_image_fit` y `export_canva_pptx`, liberación inmediata `del raw_pdf_bytes` en `export_reconstructed_pdf`, y reutilización del pool HTTP `TextHumanizerEngine._get_http_session()` en `_call_ollama_strict`.
- **`app/core/pdf_sanitizer.py`**: Eliminada apertura redundante de `fitz.open()` en `sanitize_pdf()` (de 3 aperturas a 2), unificación de extracción con canal alpha (`_extract_image_bytes_preserving_alpha`) cuando `clean_embedded_images=True`, y cierre/liberación explícita de imágenes Pillow y buffers `BytesIO` (`work.close()`, `clean_img.close()`, `del raw_bytes`).
- **`app/ui/pdf_view.py`**: Eliminado atributo muerto `self.page_images_map`.
- **Verificación sin regresiones (`5 CALIDAD PERSONAL.pdf`):** `py_compile` OK, `SAN_IN 0.350s` (`7` campos limpiados, `XMP` eliminado), `EXTRACT 0.656s` (`11` págs., `41` bloques), `EXPORT_PDF 3.565s` (`11` págs., `0` metadatos, `has_xmp=False`, texto seleccionable), `EXPORT_PPTX 2.815s` (`1.42 MB`), y `FLET_APP_RUNNING_CLEANLY`.

---

---

## v10.17 — Diagnóstico Raíz y Limpieza de Optimización Segura del Módulo PDF (2026-12-06)

### Cambios seguros aplicados (sin modificar lógica funcional, `versa-3b-v2`, Modo Duelo ni UI)
- `app/core/pdf_extractor.py`:
  - `extract_structured_pdf()`: paso de `flags=fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES` a `page.get_text("dict", ...)` para evitar copiar bytes crudos de imágenes dentro de diccionarios Python que luego se descartaban (`type != 0`).
  - Cacheo local `p_item_rects` en el bucle de deduplicación de bloques (evita reconstruir `fitz.Rect(prev_item["bbox"])` en cada iteración) y `raw_page_dicts.clear()` explícito antes de cerrar `doc`.
- `app/core/pdf_sanitizer.py`:
  - `strip_image_metadata_pillow()`: cierre explícito de buffers Pillow intermedios (`rgba_work`, `canvas`, `composited`) en la rama de composición alpha→JPEG.
  - `extract_and_clean_pdf_images()`: `del clean_bytes` explícito cuando `in_memory=False`.
  - `PDFMetadataSanitizer.sanitize_pdf()`: eliminación garantizada de `tmp_path` si falla `doc.save()` en modo `in_place`.
- `app/core/pdf_builder.py`:
  - `export_reconstructed_pdf()` y `export_canva_pptx()`: liberación explícita de `pdf` (`del pdf`) y limpieza de diccionarios locales `images_by_page` al concluir la exportación.
- `app/ui/pdf_view.py`:
  - Nuevo método `_cleanup_temp_sanitized_input()` llamado al cargar un nuevo PDF para borrar carpetas temporales previas `versa_pdf_in_*` y evitar acumulación en `%TEMP%`.
  - Liberación explícita `del raw_b` en `replace_active_page_image()` y `merged_imgs.clear()` en `finally` de `_export_worker()`.

### Verificación
- `py_compile`: OK en los 4 archivos modificados.
- Smoke test sobre `5 CALIDAD PERSONAL.pdf` (11 páginas): `san_in=0.320s | extract=0.118s | page1=0.200s | export_pdf=3.121s | blocks=41 (ed=14, prot=27)`, exportación PDF (0 metadatos + 0 XMP), PPTX y CSV OK.
- Arranque real Flet (`app/main.py`): `FLET_APP_RUNNING_CLEANLY`.


---

---

## Entrada `2026-12-07 (v10.18)` — Cierre de Producción del Módulo PDF / Canva: Redacción Transparente, Auto-ajuste Estricto (`rc >= 0`), Tope $\le 15\%$ y Blindaje Anti-Alucinaciones

### 1. Cero Pérdida de Texto por Recortes (`app/core/pdf_builder.py` y `app/core/pdf_surgical_editor.py`)
- **Tope estricto $\le 15\%$ y guardia anti-recorte (`app/core/pdf_builder.py`):** Se estableció `max_length_factor = 1.15` (caracteres y palabras) para bloques con `bbox` fijo, junto con `_looks_cut_off_or_incomplete()` (rechaza salidas truncadas por `num_predict` o palabras cortadas como `"...con múlt."`) y `_has_hallucinated_numbers_or_coords()` (descarta cualquier salida que invente números o coordenadas ausentes en el original).
- **Auto-ajuste pre-verificado `rc >= 0` (`app/core/pdf_surgical_editor.py`):** `_find_fitting_textbox_layout()` valida en seco (`page.new_shape()`) antes de redactar cada bloque, reduciendo `fontsize` en pasos de `0.5 pt` hasta `6.5 pt` y expandiendo `y1` solo en el espacio libre sin invadir bloques vecinos. Si aun así `rc < 0`, el bloque no se redacta ni se toca (conservando el original intacto, cero recortes).

### 2. Filtro de Microformatos, Deduplicación y Escudo de Definiciones Matemáticas (`app/core/pdf_extractor.py`)
- **Microformatos y variables indexadas:** Protección automática de microformatos (`< 7 pt`), bloques `< 4` palabras y pares de variables indexadas como `(ai; bi)`.
- **Deduplicación de bloques (`_dedupe_page_pre_blocks`):** Elimina bloques consecutivos o solapados con texto idéntico o contenido entre sí, conservando la versión más completa.
- **Escudo de definiciones cortas matemáticas (`MATH_DEF_KEYWORDS_RE` + `prev_was_math_block`):** Protege bloques de $\le 10$ palabras que acompañan encabezados matemáticos (ej. `Incógnitas (x; y):` $\rightarrow$ `Coordenadas del punto común de intersección.`, `Términos independientes; desplazan las rectas.`), erradicando alucinaciones de coordenadas falsas.

### 3. Redacción Transparente — Adiós Cuadros Blancos (`app/core/pdf_surgical_editor.py`)
- Se eliminó `_sample_border_bg_rgb()` (y su dependencia de `numpy` / renderizado de pixmaps en exportación).
- Todas las redacciones usan `page.add_redact_annot(redact_r, fill=None)` y `page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE, graphics=fitz.PDF_REDACT_LINE_ART_NONE)`, preservando al 100% degradados, fondos, imágenes e ilustraciones vectoriales.

### 4. Resultados de Benchmark y Verificación Post-Cambios
- **`py_compile`:** `OK` en `pdf_extractor.py`, `pdf_builder.py`, `pdf_surgical_editor.py` y `pdf_view.py`.
- **Carga real en Flet 1.1.2 (`5 CALIDAD PERSONAL.pdf` — 11 págs.):** `0.242 s` (carga #1) y `0.236 s` (carga #2), `< 1 s`.
- **`Infografia_1_Sistemas_Ecuaciones_Lineales_Arroyo_Gonzalez_Jose_Samuel.pdf` (1 pág.):** Extracción `0.068 s` (`55/57` bloques protegidos, `2` editables), Humanización `20.38 s`, Exportación transparente `0.133 s` (`0` alucinaciones, `0` palabras cortadas, `skipped_overflow=0`, `0` metadatos Info + `0` XMP).
- **`5 CALIDAD PERSONAL.pdf` (11 págs.):** Extracción `0.099 s`, Humanización `29.07 s` (`15.4 tok/s`, meta $\le 35$ s), Exportación transparente `0.284 s` (`max_char_ratio=1.03`, `skipped_overflow=0`, `0` metadatos Info + `0` XMP, ilustraciones vectoriales intactas en págs. 4 y 5: `89->89` y `37->37` drawings).
- **Arranque de escritorio:** `FLET_APP_RUNNING_CLEANLY`.

---

---

## v10.18 — Fase 1: Pre-carga de Auditor, `fitz.Document` Compartido y Protección de Citas Inline (2026-12-06)

### Cambios quirúrgicos aplicados (sin modificar maquetación, `versa-3b-v2`, Modo Duelo ni UI)
1. **Pre-carga única del auditor en triaje (`app/core/pdf_builder.py`):**
   - `humanize_pdf_pages_batched()` instancia `triage_auditor = StrictAdversarialAuditor()` y ejecuta `SpacyNLPGuard.warmup()` una sola vez antes del ciclo de triaje de páginas, conservando intacto el umbral y la lógica de decisión.
2. **Objeto `fitz.Document` compartido (`app/core/pdf_sanitizer.py`, `app/core/pdf_extractor.py`, `app/ui/pdf_view.py`):**
   - `inspect_metadata()`, `sanitize_pdf()`, `sanitize_input_pdf()`, `extract_and_clean_pdf_images()`, `extract_structured_pdf()` y `render_pdf_page_b64()` aceptan `doc: fitz.Document | None = None` (con fallback 100% compatible si se pasa una ruta `str`/`Path`).
   - `sanitize_pdf()` inspecciona los metadatos limpios directamente sobre el handle abierto (elimina la reapertura en disco tras guardar) y soporta `return_open_doc=True`.
   - `PDFHumanizerView._load_pdf_worker()` comparte una única instancia `shared_doc` durante sanitización de entrada, extracción estructural y render de página 1, garantizando `shared_doc.close()` en `finally`.
3. **Protección de citas inline con placeholders (`app/core/pdf_builder.py`):**
   - `_protect_inline_citations()` y `_restore_inline_citations()` protegen citas bibliográficas tipo `(Autor, 2024)`, `(Autor et al., 2023, p. 12)` y `[1]` / `[1, 2]` con `[[CITA_1]]`, `[[CITA_2]]`, ... antes de enviar bloques a `versa-3b-v2`.
   - Si el modelo altera o elimina algún placeholder, se registra advertencia (`logging.warning`) y se protege el bloque conservando el texto original íntegro.

### Validación
- `py_compile`: OK en los 4 archivos modificados.
- `5 CALIDAD PERSONAL.pdf` (11 páginas): `fitz_opens=1`, carga completa (sanitización + extracción + render pág. 1) = `0.681s` (`san_in=0.332s`, `extract=0.139s`, `page1=0.210s`); triaje = `4.489s` en frío (`preload_once=3.882s` + `loop(7p)=0.606s`; en caliente dentro de la app el bucle toma `0.606s`).
- Prueba de citas `(Autor, 2024)` y `[1]` con `versa-3b-v2`: citas preservadas 100% intactas (prueba unitaria + prueba real LLM).
- Arranque Flet (`app/main.py`): `FLET_APP_RUNNING_CLEANLY`.


---

---

## Entrada `2026-12-07 (v10.19)` — Actualización Integral: Modelo Único `versa-3b-v2`, Botón "Cancelar carga", Editor de Bloques con Comparación/Estilo/Imágenes, y Formato APA 7 en 2 Niveles

### 1. Limpieza de Modelo Único, Paleta Global y Correcciones Visuales
- **Modelo único `versa-3b-v2` (`app/ui/app_shell.py`, `app/core/text_humanizer.py`, `app/core/pdf_builder.py`, `app/ui/pdf_view.py`):** Eliminado por completo el modelo obsoleto `versa-3b`, el Modo Duelo y el switch `Modo rápido PDF (solo versa-3b-v2, sin Duelo)`. La barra superior muestra exclusivamente `versa-3b-v2 activo`.
- **Eliminación de paleta global en PDF (`app/ui/pdf_view.py`):** Removidos el acordeón global de paletas de color, la franja residual (`Fuente: ... • WCAG 5/5`) y todos sus callbacks asociados.
- **Fixes visuales (`app/core/pdf_surgical_editor.py`, `app/core/pdf_extractor.py`, `app/core/pdf_builder.py`):**
  - Padding de `add_redact_annot` reducido a `0.0 pt` (máx. `+0.3 pt` solo si no traslapa ningún bloque vecino), garantizando cero recortes en bloques protegidos/adyacentes (págs. 1 y 3 de `5 CALIDAD PERSONAL.pdf`).
  - `_merge_split_sentence_blocks` y `BULLET_LINE_RE` bloquean la fusión de viñetas (`•`, `-`, `▪`, `●`, `▸`) en un solo párrafo (pág. 4).
  - `_fix_spanish_conjunctions()` corrige conjunciones erróneas como `"e actitudes"` $\rightarrow$ `"y actitudes"` preservando `"e inteligencia"`.

### 2. Botón "Cancelar carga" y Optimización de Cargas (`app/ui/pdf_view.py`)
- Se añadió el botón inmediato **`Cancelar carga`** junto al indicador de progreso, respaldado por `_load_cancel_event` (verificado entre `fitz.open`, `extract_structured_pdf` y `render_pdf_page_b64`) y `_load_token` incremental para descartar al instante cualquier carga abortada y liberar la UI sin bloqueos.

### 3. Nuevo Panel Derecho: Editor de Bloques, Comparación, Estilo e Imágenes (`app/ui/pdf_view.py`, `app/core/pdf_surgical_editor.py`, `app/core/pdf_builder.py`)
- **Tarjetas editables por bloque** con toggle visual **`Original vs. Humanizado`** (en memoria de sesión, sin releer disco; al exportar siempre usa el texto humanizado) y botón compacto **`Regenerar solo este bloque`** (`humanize_single_pdf_block`) con historial de versiones en caché (`v1/v2...`).
- **Candado rápido de términos por sesión** (campo con comas en la parte superior del editor; memoria de sesión únicamente, sin escribir en `learning_data.json`).
- **2 controles opcionales de estilo por página** (`Color de texto` y `Tamaño fuente`), visibles únicamente cuando la página tiene bloques editados y aplicados solo al texto humanizado en `apply_surgical_edits_to_pdf()`.
- **Reemplazo manual de imágenes bajo demanda (`xref`):** Evaluado solo al visualizar la página; si hay imágenes raster con `xref` válido habilita **`Reemplazar imagen`** (`page.replace_image`), y si la página solo tiene vectores muestra el aviso `"Esta página contiene ilustraciones vectoriales que no se pueden reemplazar como imagen."`.

### 4. Formato APA 7 en Dos Niveles
- **Nivel 1 — PDF (`app/ui/pdf_view.py`, `app/core/pdf_builder.py`):** Toggle **`Modo APA 7`** con protección estricta de citas inline, tono académico en tercera persona y filtro de muletillas informales (`APA7_INFORMAL_FILLERS_RE`).
- **Nivel 2 — Word `.docx` (`app/ui/text_view.py`, `app/core/docx_exporter.py`):** Toggle **`Formato APA 7`** junto a **`Exportar .docx`** con márgenes de **2.54 cm**, **Times New Roman 12 pt** (o Calibri 11 pt), **interlineado doble (`2.0`)**, **sangría de primera línea de 1.27 cm** en cuerpo y **sangría francesa de 1.27 cm** automática desde `Referencias` o `Bibliografía` hasta el final.

### 5. Verificación Integral (Bloque 5)
- `py_compile` `OK` en los 10 módulos modificados.
- `verify_integral_update.py`: `7/7 PASS` (modelo único `versa-3b-v2`, 0 paleta global / 0 Duelo, conjunciones, `Cancelar carga` + 2.ª carga en `0.124 s`, panel derecho completo, regeneración individual `success=True` en `4.51 s` conservando término protegido, exportación quirúrgica en `0.303 s` sin recortes en págs. 1/3/4, y `.docx` APA 7 verificado con `python-docx`).
- **Carga real Flet 1.1.2 (`5 CALIDAD PERSONAL.pdf`, 11 págs.):** `0.246 s` (#1) y `0.222 s` (#2) (`< 1 s`).
- **Arranque escritorio:** `FLET_APP_RUNNING_CLEANLY`.

---

---

## v10.19 — Fase 2: Motor de Maquetación Fiel a la Estructura Original, Geometría Real y Filtro Anti-Clichés (2026-12-06)

### Cambios aplicados (sin modificar `versa-3b-v2`, Modo Duelo, Fase 1 ni el flujo de 3 pasos de la UI)
1. **Geometría real y detección de columnas (`app/core/pdf_extractor.py`, `app/core/pdf_sanitizer.py`):**
   - Cada página extraída guarda `page_width`, `page_height`, `layout_columns` (1 o 2), `column_split_ratio` y `body_font_size`.
   - `_sort_blocks_by_columns()` reemplaza el ordenamiento simple `(y0, x0)` por detección de canal vertical (separa encabezados/pies de ancho completo y ordena columna izquierda completa antes de columna derecha).
   - `structural_shield` ahora controla estrictamente todas las reglas de protección (`structural_shield=False` produce `0` bloques protegidos) y `ANNEX_HEADER_RE` resetea `in_references_section` si aparecen anexos/apéndices posteriores.
   - `extract_and_clean_pdf_images()` deduplica `xref` **por página** (con caché en memoria para no re-decodificar) y registra `bbox`, `rel_x/y/w/h`, `size_class` (`icon` / `side` / `wide`), `zone` y `v_zone` mediante `page.get_image_rects(xref)`.
2. **Motor de maquetación fiel en `app/core/pdf_builder.py`:**
   - Eliminados `_choose_page_layout` y la alternancia forzada `asym_flip` tanto en PDF como en PPTX.
   - Nueva subclase `_VersaFPDF` que pinta automáticamente el fondo activo en páginas de continuación (`auto_page_break=True` en documentos verticales) y escalado proporcional automático en diapositivas 16:9 (`_find_best_slide_scale`): **cero recortes silenciosos** (`if pdf.get_y() >= max_y: break` eliminado) y **tablas completas** (eliminado `rows_raw[:10]`).
   - Respeta 1 columna o 2 columnas reales (por `column` o texto + imagen lateral en su lado original y proporción real), coloca **todas** las imágenes válidas sin inflar íconos pequeños, y conserva jerarquía real vía `_resolve_block_font_size()`.
3. **Filtro anti-clichés IA, Constantia `.ttf` nativa y preservación de edición manual:**
   - `_sanitize_output_block_text()` elimina etiquetas sintéticas (`ZONA \d+`, `REGLA DE ORO`, `PÁGINA \d+`, `BLOQUE \d+`) y verifica puntuación terminal en párrafos de prosa (respetando títulos).
   - `app/core/typography_manager.py` y `WINDOWS_TTF_MAP` reemplazan `"cambria"` (`.ttc`) por **`Constantia`** (`constan.ttf`, `constanb.ttf`, `constani.ttf`), migrando automáticamente configuraciones heredadas.
   - `app/ui/pdf_view.py` (`_on_editor_text_change`) empareja bloques editados por afinidad para conservar `bbox`, `column`, `font_size`, `max_font_size`, `is_bold` y `role` aunque cambie el número de saltos de línea.

### Validación
- `py_compile`: OK en los 5 archivos modificados.
- `validate_phase2.py`: `GEOM_SHIELD_OK (pages=11, 2col_pages=[8], prot_on=27, prot_off=0)`, `COL_DETECT_OK`, `IMAGES_GEOM_OK (5 instancias con bbox/size_class)`, `ANTI_CLICHE_OK`, `FONT_CONSTANTIA_OK`, `ZERO_TRUNC_VERT_OK (Fila_15=YES, Para_15=YES, 2 páginas automáticas)`, `REAL_EXPORT_OK (11 páginas, 0 metadatos + 0 XMP, PPTX OK)`.
- Arranque Flet (`app/main.py`): `FLET_APP_RUNNING_CLEANLY`.


---

---

## Entrada `2026-12-07 (v10.20)` — Navegación Fluida entre Pestañas: Caché en `ft.Stack`, Esqueleto Diferido, `animate_opacity` y Debounce No Bloqueante (120 ms)

### 1. Caché de Vistas en `ft.Stack` y Esqueleto Ligero (`app/ui/app_shell.py`)
- Se reemplazó el intercambio destructivo de `active_view_holder.content` por `_view_cache: dict[int, ft.Control]` montado sobre un `ft.Stack(expand=True)` (`self.view_stack`).
- Cada pestaña se construye una sola vez y se reutiliza en memoria conservando texto, scroll y estado.
- En la **primera** apertura de vistas pesadas (`Laboratorio`, `PDF / Canva`), se muestra al instante `_skeleton_overlay` (`ft.ProgressRing` centrado) y se hidrata la vista real dentro del event loop principal de Flet (`page.run_task(_finish_heavy_tab_load)`), alternando `visible=True`/`False` con un único `page.update()`.

### 2. Transición Suave `animate_opacity` (`app/ui/app_shell.py`, `app/ui/text_view.py`, `app/ui/pdf_view.py`, `app/ui/image_view.py`)
- Se añadió `animate_opacity=ft.Animation(150, ft.AnimationCurve.EASE_IN_OUT)` (sintaxis nativa de Flet 1.1.2, sin deprecaciones) en el contenedor raíz de cada vista principal y en los sub-contenedores de `TextHumanizerView` (`editor_wrap`, `auditoria_wrap`, `laboratorio_wrap`).
- Cada cambio alterna `opacity=1.0` + `visible=True` en la vista entrante y `opacity=0.0` + `visible=False` en las salientes (cero capas invisibles bloqueando clics).

### 3. `nav_token` y Debounce No Bloqueante de 120 ms (`app/ui/app_shell.py`)
- `_request_tab_switch` incrementa `_nav_token`, actualiza de inmediato el estado visual de la barra lateral (`nav_rail` / `nav_bar`) y aplica debounce asíncrono no bloqueante de `120 ms` (`_deferred_nav_transition` con `asyncio.sleep(0.12)`, cero `time.sleep()`), descartando cualquier transición obsoleta (`local_token != self._nav_token`) antes de llamar a `page.update()`.

### 4. Verificación en Flet 1.1.2 Real (`3/3 PASS`)
- `py_compile`: `PY_COMPILE_NAV_OK` en `app_shell.py`, `text_view.py`, `pdf_view.py`, `image_view.py`.
- **Prueba 1 (Clics rápidos `1 -> 4 -> 3` en `105 ms`):** Barra lateral y vista visible (`Imagen`) 100% sincronizadas; solo 1 control visible en `ft.Stack` (`0` capas bloqueando clics).
- **Prueba 2 (Persistencia `Texto -> Auditoría -> Texto`):** Misma instancia `TextHumanizerView` y texto de entrada intacto sin reconstrucción.
- **Prueba 3 (`Laboratorio` 1.ª vs. 2.ª apertura):** 1.ª apertura mostró esqueleto inmediato e hidrató en **`268.6 ms`** (`< 300 ms`); 2.ª apertura desde caché sin esqueleto en **`22.22 ms`**.
- **Arranque escritorio:** `FLET_APP_RUNNING_CLEANLY`.

---

---

## v10.20 — Optimización de Rendimiento Post-Fase 2 (2026-12-06)

### Optimizaciones aplicadas (sin modificar diseño de Fase 2 ni funciones de Fase 1)
- `app/core/pdf_builder.py`:
  - `_find_best_slide_scale()`: eliminada la instanciación de `_VersaFPDF`, `add_font()` y re-incrustación de imágenes en bucle; reemplazada por cálculo aritmético con `pdf.get_string_width()` sobre la única instancia cargada + búsqueda binaria (máximo 4 iteraciones).
  - `_place_image_fit()`: reutiliza `width`/`height` ya cacheados en `img_dict` en lugar de reabrir cada imagen con Pillow.
  - Inferencia Ollama: `max_workers=1` secuencial por defecto (elimina contención en Ollama local), `keep_alive: "5m"`, `timeout=(5.0, timeout_sec)` estricto, `num_predict` acotado a `<= 1.3x` y omisión total de `StrictAdversarialAuditor`/`SpacyNLPGuard` si ninguna página tiene bloques editables.
- `app/core/pdf_sanitizer.py`:
  - `strip_image_metadata_pillow()`: redimensionado proporcional `max_side_px=1400` con `LANCZOS` antes de re-codificar y PNG rápido (`compress_level=4`) sin EXIF/C2PA.
- `app/ui/pdf_view.py`:
  - `max_workers=1` al invocar `humanize_pdf_pages_batched()`.

### Benchmark `5 CALIDAD PERSONAL.pdf` (11 páginas) — Antes vs. Después
- Carga + sanitización de entrada + extracción: `0.239s` → **`0.244s`** (meta `< 1.5s`)
- Humanización Ollama (6 llamadas): `26.07s` (`workers=2`) → **`12.18s`** (`workers=1`, `1.04s–2.16s`/llamada; meta `< 90s`)
- Exportación PDF completa (imágenes + render + sanitización salida): `9.539s` → **`2.924s`** (`validate_phase2.py`: `10.34s` → **`1.85s`**; meta `< 4s`)
- `add_font` en exportación: `37` llamadas (`2.002s`) → **`1` llamada (`0.095s`)**
- `py_compile`, `validate_phase2.py` y Flet (`FLET_APP_RUNNING_CLEANLY`): OK.


---

---

## Entrada `2026-12-07 (v10.21)` — Limpieza Integral de Código Muerto, Huérfanos y Verificación Pre-Empaquetado v1.0

### 1. Limpieza de Código Muerto y Huérfanos (Fase 1)
- **`app/core/pdf_builder.py` y `app/ui/pdf_view.py`:** Eliminado el parámetro muerto `doc_type` de `humanize_pdf_pages_batched` y su envío desde `pdf_view.py`. Confirmado `0` residuos de `asym_flip`, `_choose_page_layout`, plantillas artificiales, `qwen2.5:1.5b`, `_ui_lock` y panel global de colores.
- **`app/core/learning_manager.py`:** Eliminado `modelo_destilacion`, referencias a `qwen2.5:1.5b`, bloque comentado residual sobre `force_idea_inversion` en calibración y rutas de migración obsoletas (`scale_version < 9`; conservada únicamente la migración `scale_version == 9 -> 10`).
- **`app/core/text_humanizer.py`:** Eliminadas 6 funciones legacy sin ninguna llamada en el proyecto (`split_paragraph_into_micro_blocks`, `_surgical_sentence_rewrite`, `_enforce_level_rhythm`, `build_system_prompt`, `_call_ollama_fast`, `_call_cloud_fast`; `-108` líneas).
- **`app/core/ai_detector.py` y `app/core/evaluator_service.py`:** Eliminados imports sin uso (`difflib` en `ai_detector.py`, `re` en `evaluator_service.py`). Binoculars se mantuvo intacto por ser configurable desde `Laboratorio > Motor & Debug`.
- **`app/core/post_processor.py`:** Eliminados los 2 métodos públicos sin referencias en todo el proyecto (`clean_markdown_and_chat_symbols`, `validate_no_hallucinations`; `-100` líneas).
- **Módulos huérfanos:** Eliminado `app/ui/color_view.py` (`0` referencias) y eliminada la clase muerta `PDFHumanizerEngine` en `app/core/pdf_humanizer.py` y `app/core/__init__.py` (conservando `ensure_sample_canva_pdf`, usada por `app_shell.py` y `pdf_view.py`, y conservando `app/ui/visual_audit_view.py`, usada activamente por `app/ui/text_view.py`).

### 2. Verificación Completa Sin Regresiones (Fase 2–3)
- `py_compile`: `PY_COMPILE_FASE2_OK` en los 11 módulos clave (`pdf_builder`, `pdf_view`, `learning_manager`, `text_humanizer`, `ai_detector`, `evaluator_service`, `post_processor`, `pdf_humanizer`, `__init__`, `app_shell`, `text_view`).
- `verify_integral_update.py`: `7/7 PASS` (`ALL_INTEGRAL_CHECKS_PASSED` — modelo único `versa-3b-v2`, `Cancelar carga`, exportación quirúrgica `0.671 s`, `.docx` APA 7 validado).
- **Arranque real de escritorio:** `FLET_APP_RUNNING_CLEANLY`.

---

---

## v10.21 — Motor de Edición Quirúrgica sobre PDF Original + Modos 1 y 2 (2026-12-06)

### Cambios implementados (sin modificar `versa-3b-v2`, Modo Duelo ni eliminar `pdf_builder.py`)
1. **Color y alineación original en `app/core/pdf_extractor.py`:**
   - Cada bloque extraído guarda ahora `text_color_rgb` (tupla normalizada `0.0–1.0` ponderada por caracteres a partir de `span["color"]`) y `align` (`"left"` / `"center"` / `"right"`).
2. **Motor de Edición Quirúrgica (`app/core/pdf_surgical_editor.py`):**
   - `apply_surgical_edits_to_pdf(source_pdf_path, pages_data, output_pdf_path, font_family=None, clean_output_metadata=True)`:
     - Regla de oro: omite cualquier bloque sin cambios reales (`humanized == original` o `humanized is None`).
     - Muestrea el color de fondo predominante del borde del `bbox` (`clip=rect` a `zoom=1.0`, mediana con NumPy).
     - Borra solo el texto viejo mediante `add_redact_annot(rect, fill=bg_rgb)` + `apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE)` sin dañar ilustraciones ni fondos gráficos.
     - Inserta el texto nuevo con `shape.insert_textbox(...)` usando `text_color_rgb` original y auto-ajuste gradual (`-0.5 pt` hasta caber sin desborde ni duplicación).
     - Ejecuta `PDFMetadataSanitizer.sanitize_output_pdf` para garantizar 0 metadatos Info + 0 XMP.
3. **Modos 1 y 2 + selector de exportación (`app/core/pdf_builder.py`, `app/ui/pdf_view.py`):**
   - `humanize_pdf_pages_batched()` agrega `processing_mode`:
     - `humanize_all` (Modo 1): omite salto por triaje y envía todos los bloques editables a `versa-3b-v2`.
     - `judge_surgical` (Modo 2): evalúa bloque por bloque con `StrictAdversarialAuditor` + detector de clichés IA (`>= 45% IA` o clichés/puntuación rota).
   - `PDFHumanizerView` incorpora selector de Modo 1 / Modo 2 en el Paso 3 y deja `Diseño Original (Quirúrgico)` como exportación por defecto, manteniendo `Rediseño Editorial (Desde cero)` (`fpdf2`), `Canva (.pptx)` y `Canva (.csv)`.

### Validación (`5 CALIDAD PERSONAL.pdf`, 11 páginas)
- `py_compile`: OK en los 5 archivos modificados.
- **Modo 1:** `7` llamadas (`27.05s`), **`3` bloques tocados / `38` intactos**, exportación quirúrgica **`0.590s`** (`< 2s`), `5/5` imágenes preservadas, `2547` caracteres seleccionables, 0 Info + 0 XMP.
- **Modo 2:** `5` llamadas (`10.63s`), **`2` bloques tocados / `39` intactos**, exportación quirúrgica **`0.437s`** (`< 2s`), `5/5` imágenes preservadas, `2621` caracteres seleccionables, 0 Info + 0 XMP.
- Arranque Flet (`app/main.py`): `FLET_APP_RUNNING_CLEANLY`.


---

---

## Entrada `2026-12-07 (v10.22)` — Fase 3: 6 Optimizaciones Generales y Auditoría Final Pre-Empaquetado v1.0

### 1. Las 6 Optimizaciones Aplicadas
1. **Regex precompiladas a nivel de clase (`app/core/post_processor.py`, `app/core/ai_detector.py`):** Movidas 3 regex de `repair_tail_gerunds` a constantes de clase (`_COMPILED_PAST_MARKERS`, `_COMPILED_TAIL_GERUND_KNOWN`, `_COMPILED_TAIL_GERUND_GENERIC`); confirmada caché `_LAYER3_REGEX_CACHE` en `ai_detector.py`.
2. **Reutilización de `learning_data.json` en memoria (`app/core/learning_manager.py`):** Añadido parámetro opcional `data: dict | None = None` en `get_force_idea_inversion()` y `get_binoculars_enabled()` (sobre la caché `_STATE_CACHE` en RAM), eliminando lecturas redundantes por flujo.
3. **Consolidación de `page.update()` (`app/ui/pdf_view.py`, `app/ui/text_view.py`):** Consolidado `_on_cancel_load_click` en `pdf_view.py` de 2 actualizaciones a 1 único `page.update()`, preservando heartbeats granulares durante humanización.
4. **Apertura de PDF en memoria sin bloqueo de archivo en Windows (`app/ui/pdf_view.py`, `app/core/pdf_surgical_editor.py`, `app/core/pdf_sanitizer.py`):** `_read_pdf_off_main_thread` y `apply_surgical_edits_to_pdf` ahora abren el PDF desde `stream=bytes` (`fitz.open(stream=..., filetype="pdf")`) cerrándolo en `finally` (1 sola apertura en carga compartida entre `extract_structured_pdf` y `render_pdf_page_b64`, y 1 sola apertura en exportación).
5. **Imports a nivel de módulo + `# lazy import` (`app/core/`):** Movido `SpacyNLPGuard` a nivel de módulo en `text_humanizer.py`; anotados con `# lazy import` todos los imports perezosos intencionales (`spacy`, `PIL`, `numpy`, `pptx`, `llama_cpp`, `pymupdf` y ciclos en `learning_manager`/`color_engine`) preservando el arranque rápido (`~0.20–0.26 s`).
6. **Singleton del Auditor en PDF (`app/core/pdf_builder.py`):** Añadido `_get_pdf_auditor()` (Singleton con `threading.Lock`) compartido entre `preanalyze_pdf_pages` y `humanize_pdf_pages_batched` (`0` instanciaciones en bucles).

### 2. Verificación Post-Optimización (Pre-Build v1.0)
- `py_compile`: `PY_COMPILE_FASE3_OK` en 12 módulos.
- `verify_nav_transitions.py`: `3/3 PASS` (`ALL_NAV_TESTS_PASSED` — clics rápidos `93 ms`, persistencia OK, `Laboratorio` 1.ª apertura `287.8 ms`, 2.ª apertura `48.38 ms`).
- `verify_integral_update.py`: `7/7 PASS` (`ALL_INTEGRAL_CHECKS_PASSED` — carga tras cancelar `0.238 s`, exportación quirúrgica `0.445 s`, `.docx` APA 7 verificado).
- **Arranque escritorio:** `FLET_APP_RUNNING_CLEANLY`.
- **Veredicto:** Proyecto limpio (`0` scripts temporales en raíz ni en `app/`), dependencias verificadas (`flet 1.1.2`, `pymupdf 2.1`, `spacy 3.8.18 + es_core_news_sm 3.8.0`, `versa-3b-v2`), **LISTO para empaquetado v1.0 en Windows**.

---

---

## v10.22 — Corrección de Pantalla Completa y Optimización de Inferencia Ollama PDF (2026-12-06)

### Cambios aplicados
1. **Pantalla completa sin cancelar ni reiniciar `PDFHumanizerView` (`app/ui/app_shell.py`, `app/ui/pdf_view.py`):**
   - `AppShell._toggle_fullscreen()` ahora alterna únicamente `page.window.full_screen` + ícono/tooltip + `page.update()` (eliminando mutaciones simultáneas de `frameless`/`title_bar_hidden`/`title_bar_buttons_hidden` que recreaban el marco nativo en Windows y cortaban updates de hilos activos).
   - `AppShell.sync_responsive_mode()` ignora eventos repetidos de `on_resize` si el breakpoint `is_mobile` no cambió (evita tormentas de `page.update()`).
   - `PDFHumanizerView` incorpora propiedad `is_processing`, `will_unmount()` protegido cuando `self._is_busy` es `True` (nunca cancela `_cancel_event` ni limpia el estado) y `_safe_update()` protegido con `threading.Lock`.
2. **Optimización de velocidad Ollama en módulo PDF (`app/core/pdf_builder.py`):**
   - `_call_ollama_strict()` envía `keep_alive: "10m"`, `options.num_ctx: 1536`, `num_predict` acotado a `max(32, int(palabras * 1.5) + 15)` y reutiliza una instancia persistente de `requests.Session()` creada por ejecución del worker PDF.
   - Agrupamiento de bloques editables (`>= 4` palabras, no protegidos) en 1 llamada por página (con fallback individual automático solo si falla el split `<<<BLOQUE>>>`) en ejecución secuencial (`max_workers=1`).

### Validación (`5 CALIDAD PERSONAL.pdf`, 11 páginas)
- `py_compile`: OK en `app_shell.py`, `pdf_view.py` y `pdf_builder.py`.
- Pantalla completa + resize + `will_unmount` con proceso activo: `FULLSCREEN_PRESERVE_OK (is_processing=True, cancel_event=False, data_intact=True)`.
- **Modo 1:** `39.32s` total (`16.92s` carga en frío + llamadas subsecuentes en `0.40s–2.45s`; `18` llamadas incluyendo fallback individual donde el modelo omitió separador; promedio `2.09s`/llamada, `1.22s` en caliente).
- **Modo 2 (Solo Juez):** `13.69s` total, `5` llamadas a Ollama (0 llamadas en páginas sin sospechosos), promedio **`1.79s`/llamada**.
- Arranque Flet (`app/main.py`): `FLET_APP_RUNNING_CLEANLY`.


---

---

## Entrada `2026-12-07 (v10.23)` — Veto de Coherencia + Reparación Quirúrgica, Reescritura PDF con 2 Reintentos, Limpieza Total de Micro-Marcas y Fade Real en 2 Frames

### 1. Juez de Coherencia + Reparación Quirúrgica (`app/core/ai_detector.py`, `app/core/text_humanizer.py`)
- **`StrictAdversarialAuditor.audit_coherence_and_leaks()`:** Veto obligatorio que detecta fugas de meta-instrucción/autoría inventada (`"Habla de..."`, `"Redactado por..."`, nombres propios compuestos inventados ausentes en el original como `"Diego Mena"`), palabras inventadas (`"expansionable"`, `"mundoides"`, `"riesga"`), errores graves de concordancia y redundancia alta entre párrafos consecutivos ($\ge 58\%$ Jaccard de contenido).
- **`TextHumanizerEngine.surgical_repair_coherence_and_leaks()`:** Segunda pasada quirúrgica con `versa-3b-v2` (temperatura baja `0.30`) que corrige únicamente los errores señalados manteniendo intacto el resto del texto (sin regenerar desde cero), más red de seguridad determinista.

### 2. PDF con Reescritura Obligatoria + 2 Reintentos Dirigidos y Filtro de Calidad (`app/core/pdf_builder.py`)
- Se añadió `_passes_pdf_block_quality()` (valida coherencia, cero ecos de prompt y anclaje temático al original) y hasta **2 reintentos dirigidos** por bloque editable cuando falla el primer intento (sin `continue` prematuro por `done_reason == "length"`).

### 3. Limpieza Total de Micro-Marcas de IA (`app/core/post_processor.py`, `app/core/docx_exporter.py`, `app/core/pdf_builder.py`, `app/core/text_humanizer.py`)
- **`TextPostProcessor.sanitize_final_ai_micro_marks()`** integrado como último paso obligatorio antes de mostrar en UI, copiar al portapapeles, exportar `.docx` o insertar en PDF: elimina caracteres invisibles/ancho cero (`\u200b-\u200f`, `\ufeff`, `\u2060`, `\u00ad`, `\u202a-\u202e`), normaliza espacios Unicode no estándar (`\u00a0`, `\u2000-\u200a`, `\u202f`, `\u205f`, `\u3000`), limpia guiones tipográficos (`—`, `–`) y comillas raras (respetando citas protegidas) y colapsa dobles espacios.

### 4. Animación Real en 2 Frames al Cambiar de Pestaña (`app/ui/app_shell.py`, `app/ui/text_view.py`, `app/ui/pdf_view.py`, `app/ui/image_view.py`)
- Actualizado `animate_opacity=ft.Animation(180, ft.AnimationCurve.EASE_OUT)` en los contenedores raíz.
- `_show_view_in_stack()` aplica **Frame 1** (`visible=True, opacity=0.0` + `page.update()`) y **Frame 2** (`_fade_in_view` tras `await asyncio.sleep(0.02)`, verificando `local_token == self._nav_token`, subiendo `opacity=1.0` + `target_ctrl.update()`).

### 5. Verificación Real (`v10.23`)
- `py_compile`: `PY_COMPILE_V1023_OK` en los 9 módulos modificados.
- **Nintendo 64 (con fugas simuladas):** Veto activado (`4` hallazgos: `"Habla de Nintendo 64."`, `"expansionable"`, `"Redactado por mi amigo Diego Mena..."`, `"Diego Mena"`); reparación quirúrgica limpió solo los errores dejando el cuerpo intacto (`'En 1996 la consola cambió la industria con gráficos 3D, muy fluidos, y un mando analógico innovador. Su memoria era expansible gracias a un módulo adicional.'`) y **`0` micro-marcas**.
- **`5 CALIDAD PERSONAL.pdf`:** `6/7` bloques editables reescritos con coherencia (`p2_b2`, `p5_b2`, `p5_b3`, `p9_b2`, `p10_b2`, `p11_b2`) y **`0` micro-marcas invisibles** (`p4_b2` de 6 ítems infinitivos conservado intacto al agotar los 2 reintentos dentro del límite de caja).
- **Fade 2 frames en Flet 1.1.2:** `[PASS FADE 2-FRAMES] Frame 1: visible=True, opacity=0.0 -> Frame 2: visible=True, opacity=1.0 (180ms EASE_OUT)`.
- **Arranque escritorio:** `FLET_APP_RUNNING_CLEANLY`.

---

---

## v10.23 — Cierre de Producción del Módulo PDF / Canva: Solo Edición Quirúrgica, Escudo Matemático Blindado y Exportación Sin Congelamiento (2026-12-07)

### Cambios aplicados (sin tocar `versa-3b-v2`, Modo Duelo ni optimizaciones previas)
1. **Eliminación de `fpdf2` y consolidación en Edición Quirúrgica (`app/ui/pdf_view.py`, `app/core/pdf_builder.py`):**
   - Eliminada la opción `"Rediseño Editorial (Desde cero)"` de `PDFHumanizerView`; el **Motor de Edición Quirúrgica (`pdf_surgical_editor.py`)** queda como motor único de exportación a PDF (junto a Canva `.pptx` / `.csv`).
   - Eliminadas ~627 líneas de código muerto de `fpdf2` (`_VersaFPDF`, `_register_single_font`, `_safe_text_for_fpdf`, `_place_image_fit`, `export_reconstructed_pdf`) en `pdf_builder.py`, conservando intactos el motor de humanización por bloques, el triaje del juez y Canva `.pptx`/`.csv`.
2. **Escudo Estructural blindado (`app/core/pdf_extractor.py`, `app/core/pdf_surgical_editor.py`):**
   - **Escudo Matemático:** protege operadores/símbolos (`=`, `≠`, `⇒`, `→`, `Δ`, `±`, `√`, `^`, `≤`, `≥`, `∞`, `∅`, `∑`, `∫`, LaTeX, fracciones) y variables/coordenadas (`a1`, `b1`, `P(3, 1)`, `y1(x)`, `+y`/`-y`, etiquetas `A:`, `x:`, `b:`).
   - **Escudo de Autor, Pie de Página y Fuentes:** protege `Alumno:`, `Nombre impreso:`, `Fuentes:`, `Bibliografía:`, `Referencias:`, `Profesor:`, `Grupo:`, `Infografía \d+`.
   - **Limpieza quirúrgica de prefijos IA:** `SURGICAL_AI_PREFIX_RE` limpia `ZONA \d+` / `REGLA DE ORO:` con regex en el editor quirúrgico sin pasar bloques protegidos por `versa-3b-v2`.
3. **Exportación 100% en segundo plano sin congelamiento + optimización final (`app/ui/pdf_view.py`, `app/core/pdf_surgical_editor.py`):**
   - Carga `.ttf` **una sola vez** por documento en memoria (`fontbuffer`), muestreo de fondo únicamente en bloques modificados, cierre explícito de `doc`, liberación de `pix`/buffers y `gc.collect()`.
   - Feedback continuo con limitación de refresco (`~6 Hz`) en hilo daemon: `"Aplicando edición quirúrgica (página X de Y)..."` → `"Limpiando metadatos finales (Info + XMP)..."` → `"Guardando archivo final..."` → banner verde `"¡PDF listo!"` con botones directos para abrir archivo/carpeta.

### Validación
- `py_compile`: OK en los 4 archivos modificados.
- `Infografia_1_Sistemas_Ecuaciones_Lineales...pdf`: `58/64` bloques protegidos (`0` fórmulas y `0` pies/fuentes alterados por el LLM), `3` prefijos `ZONA` limpiados quirúrgicamente, exportación **`0.275s`** (`< 1.5s`), 0 Info + 0 XMP.
- `5 CALIDAD PERSONAL.pdf` (11 páginas): exportación quirúrgica **`0.336s`** (`< 1.5s`), `5/5` imágenes intactas, 0 Info + 0 XMP.
- Arranque Flet (`app/main.py`): `FLET_APP_RUNNING_CLEANLY`.


---

---

## Entrada `2026-12-07 (v10.24)` — Corrección del Pipeline de Humanización de Texto: Retención $\ge 75\%$, Extractor Técnico, Veto Copia $\le 0.72$, Aislamiento Inter-Párrafo y Puntuación Limpia

### 1. Cambios Implementados (`app/core/text_humanizer.py`, `app/core/ai_detector.py`, `app/core/post_processor.py`)
- **Preservación estricta de hechos y términos técnicos (`extraer_terminos_tecnicos`):** Extracción ligera sin dependencias nuevas de cifras con unidades (`93.75 MHz`, `4 KB`, `64 MB`), nombres técnicos compuestos en inglés (`NEC VR4300`, `Reality Coprocessor`, `Reality Signal Processor`, `Expansion Pak`, `Sega Saturn`), términos con guion/CamelCase (`Z-buffering`, `anti-aliasing`, `mip-mapping`, `CD-ROM`, `PlayStation`) y compuestos en español (`filtrado bilineal`, `control analógico`, `cuatro puertos`, `microcódigos`), inyectados con prohibición explícita de omitirlos o traducirlos.
- **Piso de retención $[75\%, 125\%]$, retención de términos $\ge 85\%$ y veto contra copias literales ($\le 0.72$):** Añadidos `compute_paragraph_lexical_similarity()` y `check_key_term_retention()` en `StrictAdversarialAuditor`; reintento dirigido sobre viñetas destiladas cuando un candidato incumple retención, términos o similitud $> 0.72$.
- **Aislamiento inter-párrafo sin sangrado de hechos:** En `narracion_A` y `narracion_B` se inyecta únicamente la apertura prohibida del párrafo $i-1$ (evitando que `versa-3b-v2` arrastre datos del párrafo previo) y el Juez detecta aperturas de 2 palabras repetidas y redundancia inter-párrafo.
- **Puntuación limpia y reparación quirúrgica sin amputación:** `TextPostProcessor.repair_broken_period_fragments()` une fragmentos subordinados rotos tras punto (`. Basado en`, `. Aunque`, `. Sino`, `. Donde`, `. Lo que` en la misma línea) y `surgical_repair_coherence_and_leaks()` bloquea cualquier reparación que recorte $> 10\%$ de las palabras válidas (también se corrigió un `NameError` en `humanize_text`: `per_para_veto_thr` $\rightarrow$ `realistic_target_ai`).

### 2. Resultados Reales — Prueba Completa Nintendo 64 (4 párrafos en `versa-3b-v2`, `136.24 s`)
- **Retención de longitud (4/4 $\ge 75\%$ y $\le 125\%$):** P1 `86.5%` (`64/74`), P2 `87.7%` (`64/73`), P3 `123.1%` (`80/65`), P4 `108.2%` (`66/61`).
- **Similitud léxica vs. original (4/4 $\le 0.72$, cero copias literales):** P1 `0.44`, P2 `0.34`, P3 `0.63`, P4 `0.29`.
- **Aislamiento inter-párrafo y puntuación:** `0` aperturas repetidas entre párrafos consecutivos (`la nintendo` / `la arquitectura` / `a diferencia` / `la nintendo`), `0` sangrado de hechos entre P2–P4, **`0` fragmentos rotos tras punto**.
- **Conceptos clave:** `13/16` (`81.3%`) presentes intactos (`NEC VR4300`, `Z-buffering`, `anti-aliasing`, `mip-mapping`, `filtrado bilineal`, `PlayStation`, `Sega Saturn`, `Expansion Pak`, `4 KB`, `64 MB`, `CD-ROM`, `cuatro puertos`, `control analógico`; `Reality Coprocessor`/`Reality Signal Processor` aparecieron abreviados como `RCP`/`RSP` y `microcódigos` quedó pendiente de refuerzo en `versa-3b-v2`).
- **Compilación y arranque:** `CLEAN_AND_COMPILED_OK`, script temporal eliminado, `FLET_APP_RUNNING_CLEANLY`.

---

---

## v10.24 — Optimización Extrema de Carga (< 1s), Limpieza de Residuos IA e Imports Perezosos (2026-12-07)

### Cambios aplicados
1. **Eliminación total de restos de rediseño desde cero (`app/ui/pdf_view.py`):**
   - Eliminado `canvas_format_dropdown` y toda referencia al modo "Rediseño Editorial / Desde cero". Queda únicamente el **Motor de Edición Quirúrgica** para PDF (+ Canva `.pptx`/`.csv` bajo demanda).
2. **Carga instantánea (< 2s) sin `garbage=4` ni copias en `%TEMP%` (`app/ui/pdf_view.py`):**
   - `_load_pdf_worker()` abre el PDF directamente en modo lectura con `fitz.open(pdf_path)` (0 copias temporales, 0 `sanitize_input_pdf`, 0 Pillow, 0 spaCy), extrae la estructura, renderiza solo la Página 1 y pospone la limpieza de metadatos (`Info` + `XMP`) exclusivamente al momento de **Exportar**.
3. **Limpieza de clichés IA sin residuos (`app/core/pdf_surgical_editor.py`, `app/core/pdf_builder.py`):**
   - `_strip_ai_prefix_and_capitalize()` y `_sanitize_output_block_text()` eliminan `ZONA \d+`, `REGLA DE ORO`, `PARTE \d+`, `PÁGINA \d+`, `BLOQUE \d+`, limpian cualquier separador residual al inicio (`:`, `-`, `,`, `.`, `•`, espacios) y capitalizan automáticamente la primera letra (`", resolver..."` → `"Resolver..."`).
4. **Imports perezosos (`app/core/pdf_surgical_editor.py`, `app/core/pdf_sanitizer.py`, `app/core/color_engine.py`):**
   - `numpy` y `PIL.Image` movidos dentro de las funciones que realmente los consumen para acelerar el arranque y reducir RAM base.

### Benchmark final
- Arranque Flet (`app/main.py`): `FLET_APP_RUNNING_CLEANLY`.
- `Infografia_1_Sistemas_Ecuaciones_Lineales...pdf`: carga **`0.183s`**, Modo 1 **`21.53s`** (`7` llamadas), Modo 2 **`13.32s`** (`3` llamadas), exportación quirúrgica + limpieza **`0.709s`**, `, resolver...` → `Resolver...` verificado, 0 fórmulas alteradas, 0 Info + 0 XMP.
- `5 CALIDAD PERSONAL.pdf` (11 páginas): carga **`0.788s`**, Modo 1 **`28.14s`** (`18` llamadas), Modo 2 **`11.73s`** (`5` llamadas), exportación quirúrgica + limpieza **`0.986s`**, 0 Info + 0 XMP.


---

---

## Entrada `2026-12-07 (v10.25)` — Fix Urgente de Crash en UI (`'str' object has no attribute 'get'`) al Finalizar Humanización de Texto

### 1. Causa Raíz Identificada
- En `app/core/text_humanizer.py` (`humanize_text`), cuando se activaba el Veto de Coherencia (`coherence_res["veto_triggered"]`), se agregaba un `str` plano a `judge_decisions_log: list[dict]`.
- Al renderizar el cierre en `app/ui/text_view.py` (`_render_final_audit_card`), la iteración `for dec in decisions:` llamaba a `dec.get("action", "info")` sobre ese `str`, disparando `AttributeError: 'str' object has no attribute 'get'`.

### 2. Corrección de Contrato y Blindaje Defensivo
- **`app/core/text_humanizer.py`:** El registro del Veto de Coherencia ahora agrega un `dict` estructurado conforme al contrato de `judge_decisions_log` (`paragraph`, `attempt`, `action`, `ai_before`, `ai_after`, `reason`, `summary`).
- **`app/ui/text_view.py`:** Blindaje defensivo `isinstance(..., dict)` en `_render_final_audit_card` (`card_data`, `m_aft`, cada elemento `dec` de `decisions`) y en `_apply_results_to_ui` (`last_pass_1_snapshot`), impidiendo cualquier crash por tipo inesperado.

### 3. Validación
- `py_compile` `OK` en `app/core/text_humanizer.py` y `app/ui/text_view.py`.
- Regresión real (`humanize_text()` → `TextHumanizerView._apply_results_to_ui()` + prueba con elemento `str` anómalo): `REGRESSION_UI_APPLY_OK | decisions: 4 | out_len: 208` (`0` excepciones, `0` scripts temporales creados).
- Arranque real de escritorio: `FLET_APP_RUNNING_CLEANLY`.

---

---

## v10.25 — Streaming Ollama (`stream=True`), `num_ctx` Dinámico, Carga `zoom=1.0` y Cero Puntos Falsos (2026-12-07)

### Cambios aplicados
- `app/core/pdf_builder.py`:
  - `_call_ollama_strict()`: migrado a `stream=True` con lectura NDJSON incremental, cancelación inmediata por chunk, `num_ctx` dinámico (`_compute_dynamic_num_ctx`: múltiplo de 128 en `[512, 1536]`), `num_predict` preciso (`max(40, int(palabras * 1.35) + 15)`), `stop` sequences limpias y heartbeat throttled cada `~0.6s` reportando tokens generados y segundos transcurridos.
  - Prompt de sistema compacto manteniendo naturalidad, candado de persona y placeholders `[[CITA_N]]`.
  - `_clean_fast_block()` y `_sanitize_output_block_text()`: eliminan `,.` / `;.` / `:.` y nunca agregan punto final ni mayúscula falsa a fragmentos que continúan en la siguiente línea/bloque (`en casa,`, `en que decidimos`, `establecer`).
- `app/ui/pdf_view.py`:
  - Eliminado `_ui_lock` compartido entre hilo de UI y worker; `_on_load_sample_pdf()` y `_on_pick_pdf_file()` 100% en `threading.Thread(daemon=True)` con `"Cargando PDF..."` inmediato.
  - Render de Página 1 reducido a `zoom=1.0` (carga bajo demanda para demás páginas) y throttle de progreso (`0.50s`) para mostrar el heartbeat en vivo sin congelar Flet.

### Benchmark real (`5 CALIDAD PERSONAL.pdf`, 11 páginas)
- **Carga total:** **`0.215s`** (**`0.0196 s/pág`**, meta `<= 1 s/pág`).
- **Humanización (`versa-3b-v2`):** **`72.04s`** total (**`6.55 s/pág`** global / **`10.29 s/pág`** en las 7 pág. con LLM; meta `10–20 s/pág`), **`10.5 tokens/seg`** (`738` tokens), **`33` heartbeats** en vivo.
- **Exportación quirúrgica:** **`0.346s`** (meta `< 2 s`), `0` puntos falsos (`en casa,.`), `0` metadatos Info + `0` XMP.
- **Flet (`app/main.py`):** `FLET_APP_RUNNING_CLEANLY`.


---

---

## Entrada `2026-12-07 (v10.26)` — Opción A: Reescritura Directa Anclada por Defecto, Veto Duro de Alucinaciones, Tope de 2 Intentos y Puntuación Limpia

### 1. Cambios Implementados
- **Reescritura directa anclada por defecto (`app/core/text_humanizer.py`, `app/core/learning_manager.py`, `app/ui/text_view.py`):**
  - Se eliminó `destilacion()` del flujo por defecto y se reemplazó por **2 llamadas paralelas ancladas** (`narracion_A` y `narracion_B`) recibiendo el párrafo original completo como referencia (`anchored_mode=True`), con prohibición explícita de cambiar/traducir nombres propios, siglas, productos o cifras y sin sangrado inter-párrafo.
  - `destilacion()` se conserva únicamente como switch opt-in desactivado por defecto (`use_distillation_mode = False`) en `Laboratorio > Motor & Debug`.
- **Veto duro de entidades inventadas (`app/core/post_processor.py`, `app/core/text_humanizer.py`):**
  - Nuevo método `TextPostProcessor.detect_hallucinated_entities(original_text, candidate_text)` integrado en `validate_candidate_integrity()` ANTES del Juez interno: extrae tokens capitalizados no iniciales, siglas alfanuméricas (`PSX`, `3DS`, `RCP`), cifras (con normalización decimal `93,75` ↔ `93.75`) y nombres propios compuestos de $\ge 3$ palabras.
  - Si detecta $\ge 1$ entidad inventada aplica `hard_discard = True` (`entidad_inventada`), descarta esa candidata frente a cualquier alternativa limpia, registra telemetría si está activa y mantiene un guardián final en `surgical_repair_coherence_and_leaks()`.
- **Tope estricto de 2 intentos + `zona_de_mejora` (`app/core/text_humanizer.py`, `app/ui/text_view.py`):**
  - Tope absoluto de `2` intentos por párrafo (`effective_max_attempts = 2`: 1 pasada principal + máximo 1 reintento alternando encuadre `narracion_a` ↔ `narracion_b` con presupuesto de latencia real).
  - Fallback controlado: si tras 2 intentos un párrafo queda $> 45\%$ IA con `0` entidades inventadas y `0` hits de Capa 3, se aprueba y marca como `zona_de_mejora` mediante un `dict` válido en `judge_decisions_log`.
- **Puntuación limpia en Texto y PDF (`app/core/post_processor.py`, `app/core/pdf_builder.py`):**
  - Ampliado `repair_broken_period_fragments()` para `. Al [infinitivo]`, `. Mientras que`, `. Aunque`, `. Sino`, `. Donde`, `. Lo que`, gerundios tras punto (`. Incluyendo`, `. Ofreciendo`), punto seguido de minúscula y `A diferencia de / Gracias a / Aunque ... . [Sujeto]`, además de conectarlo en `_sanitize_output_block_text()` de `pdf_builder.py`.

### 2. Resultados Reales — Prueba Nintendo 64 (4 párrafos en `versa-3b-v2`, Opción A)
- **Tiempo total:** `38.69 s` (`< 45 s`, reducción de `-71.6%` frente a los `136.24 s` con destilación).
- **Entidades inventadas:** **`0`** (desaparecieron `PSX`, `Super Mario Galaxy II`, `Nintendo 3DS`, `RCP Retro Computing Platform`).
- **Puntos rotos donde debían ir comas:** **`0`**.
- **Contrato `judge_decisions_log`:** `100%` `dict` válidos (`all_decisions_dicts = True`), con `P3` en `32.8%` IA (`<= 45%`) y `P1`, `P2`, `P4` aprobados como `zona_de_mejora` (`0` alucinaciones, `0` Capa 3) para retoque manual opcional en texto técnico denso.
- **Compilación y arranque:** `PY_COMPILE_ALL_OK`, script temporal eliminado y `FLET_APP_RUNNING_CLEANLY`.

---

---

## v10.26 — Optimización Real sobre Callbacks de `pdf_view.py`, Guía de Diversidad en Laboratorio y Sincronización Total de Documentación `02`/`03`/`04` (2026-12-07)

### Bloque 1 — Optimización real del flujo de `pdf_view.py` + `pdf_builder.py`
- `app/core/pdf_builder.py`:
  - `_compute_optimal_num_thread()` + `keep_alive: "15m"` + `num_ctx` dinámico + `stream=True` + `requests.Session()` persistente.
  - `prewarm_pdf_ollama_model()`: ping ligero (`keep_alive: "15m"`, `num_predict: 1`) lanzado en segundo plano al cargar el PDF.
  - Caché de sesión de bloques (`block_cache`) en `humanize_pdf_pages_batched()` para reutilizar bloques ya humanizados en 0 ms al re-ejecutar sin cambiar modo/nivel.
- `app/ui/pdf_view.py`:
  - `_update_progress_granular()`: actualiza únicamente `progress_status_text.update()` y `progress_bar.update()` durante los heartbeats de streaming y exportación, reduciendo repintados completos `page.update()` de `38` → `2` en humanización y de `5` → `2` en exportación.
  - `_humanize_block_cache` por sesión (se limpia al cargar un nuevo PDF) y pre-calentamiento silencioso al terminar `_load_pdf_worker()`.

### Bloque 2 — Guía de salud del Banco de Ejemplos Humanos en Laboratorio
- `app/core/learning_manager.py`: `LearningManager.analyze_human_bank_diversity()` (`min_recommended = 3` por modalidad, similitud Jaccard por pares con alerta si `>= 28%` y descripción exacta del fallback con 0 ejemplos).
- `app/ui/text_view.py`: tarjeta `human_bank_guide_col` integrada en el 1.er acordeón de Laboratorio con indicadores vivos por modalidad (`Estándar`, `Académico`, `Fluido`), diversidad temática y aviso de comportamiento en 0 ejemplos.

### Bloque 3 — Sincronización de Documentación (`02`, `03`, `04`)
- `03_SANDBOX_CURADURIA_Y_TELEMETRIA.md`: `scale_version: 10`, `ollama_model`/`modelo_destilacion: versa-3b-v2` (sin fallback obsoleto a `3b`), `humanization_quality_points`, `realistic_ai_target_threshold: 45.0` y documentación de `per_paragraph_veto_threshold: 45.0` en `learned_parameters`.
- `02_JUEZ_INTERNO_Y_CALIBRACION.md`: nuevas secciones 4.2 (**Doble Puntaje Separado: Precisión vs. Calidad** con fórmulas exactas) y 4.3 (**Comparador Diff Visual e Interacción con el Mapa de Calor**).
- `04_INTERFAZ_Y_ROADMAP_MULTIMODAL.md`: retirado el estado pausado falso de `pdf_view.py`, documentada la producción completa del módulo **PDF / Canva**, el cambio arquitectónico de Laboratorio de 4 a 5 acordeones, diversidad temática, mínimo de 3 ejemplos por modalidad y comportamiento con 0 ejemplos.

### Validación
- `py_compile`: OK en `pdf_builder.py`, `pdf_view.py`, `learning_manager.py` y `text_view.py`.
- Benchmark real sobre callbacks de `PDFHumanizerView` (`5 CALIDAD PERSONAL.pdf`, 11 pág.):
  - Carga (`_load_pdf_worker`): `0.088s` → **`0.100s`** (`upd=1`, + pre-warm silencioso en hilo daemon).
  - Humanización corrida 1 (`_humanize_pdf_worker`): `63.50s` (`38` `page.update()`) → **`66.21s`** (**`2` `page.update()`**, `-95%` repintados de página).
  - Re-humanización en sesión (`_humanize_pdf_worker` con caché): `48.25s` (`35` `page.update()`) → **`3.52s`** (**`13.7×` más rápido**, `2` `page.update()`).
  - Exportación quirúrgica (`_export_worker`): `0.291s` (`5` `page.update()`) → **`0.374s`** (**`2` `page.update()`**).
- `DIVERSITY_GUIDE_OK`: `estandar=16 (diverso)`, `academico=19 (diverso)`, `fluido=15 (diverso)`.
- Flet (`app/main.py`): `FLET_APP_RUNNING_CLEANLY`.


---

---

## Entrada `2026-12-07 (v10.27)` — Rollback Limpio de `v10.24` y `v10.26` en Módulo Texto (Conservando Únicamente el Fix de Crash `v10.25`)

### 1. Motivo
- En pruebas manuales reales en Windows con `versa-3b-v2`, las iteraciones acumuladas en `v10.24` y `v10.26` degradaron la coherencia del texto (listas de términos escupidas, repeticiones y cortes destructivos). Se realizó un rollback limpio al estado estable previo a `v10.24`, conservando únicamente el fix de crash de UI `v10.25`.

### 2. Archivos Revertidos
- **`app/core/text_humanizer.py`:** Restaurado el flujo original previo a `v10.24` (`destilacion()` + `narracion_A` / `narracion_B` sobre viñetas, `extraer_terminos_tecnicos` original, `safe_split_long_sentences(max_words=30)` sin cortes en `pero`/`junto a`/`, que`, tope configurable `max_paragraph_attempts` hasta `3` intentos y `surgical_repair_coherence_and_leaks` de `v10.23`). Conservado intacto el `dict` estructurado en `judge_decisions_log` (`v10.25`) y `realistic_target_ai`.
- **`app/core/post_processor.py`:** Eliminados `detect_hallucinated_entities()`, `repair_broken_period_fragments()`, sus regex asociados y `hard_discard`/`hallucinated_entities` de `validate_candidate_integrity()`, conservando `sanitize_final_ai_micro_marks()`.
- **`app/core/ai_detector.py`:** Eliminados `compute_paragraph_lexical_similarity()`, `check_key_term_retention()` y `_COMPILED_BROKEN_PERIOD_FRAG`, restaurando `audit_coherence_and_leaks()` a `v10.23`.
- **`app/core/pdf_builder.py`:** Revertida la llamada a `repair_broken_period_fragments()` en `_sanitize_output_block_text()`.
- **`app/core/learning_manager.py` y `app/ui/text_view.py`:** Eliminados `use_distillation_mode`, `use_distillation_switch`, `_on_toggle_use_distillation` y el estado visual `zona_de_mejora`, conservando intactas todas las guardias defensivas `isinstance(..., dict)` de `v10.25`.
- **`documentacion de humanizacion/01_ARQUITECTURA_MOTOR_TEXTO.md`:** Restaurada la Sección 1 al flujo de Olvido Sintáctico (`destilacion` → `narracion_A` / `narracion_B`).

### 3. Validación Ejecutada
- **Cero referencias colgantes:** `ZERO_DEAD_REFS_OK` en `app/core/*.py` y `app/ui/*.py`.
- **Compilación limpia:** `PY_COMPILE_6_FILES_OK` en `text_humanizer.py`, `post_processor.py`, `ai_detector.py`, `pdf_builder.py`, `learning_manager.py` y `text_view.py`.
- **Prueba real (`humanize_text()` en `versa-3b-v2` + `TextHumanizerView._apply_results_to_ui()`):** `ROLLBACK_REAL_TEST_OK | elapsed=31.38s | ai=39.0% | all_dicts=True | decs=1` (`0` excepciones, sin scripts temporales).
- **Arranque real de escritorio:** `FLET_APP_RUNNING_CLEANLY`.

---

---

## v10.27 — Correcciones Quirúrgicas Fallos 1–4 del Módulo PDF (2026-12-07)

### Cambios aplicados
1. **Fallo 1 — Carga `< 2s` 100% desacoplada (`app/core/pdf_builder.py`, `app/ui/pdf_view.py`):**
   - `prewarm_pdf_ollama_model()` usa `requests.post` independiente con timeout corto `(2.0, 12.0)` y bandera `_WARMUP_IN_PROGRESS` (sin bloquear nunca el pool principal ni la carga del PDF). Si el usuario presiona *Humanizar* durante el warmup, se muestra `"Iniciando motor local..."`.
2. **Fallo 2 — Escudo de Citas Textuales, Atribuciones de Autor y Padding `+1.5 pt` (`app/core/pdf_extractor.py`, `app/core/pdf_surgical_editor.py`):**
   - `_is_delimited_quote()` clasifica citas entre `“...”`, `«...»`, `"..."` (con o sin guión inicial) como `role="cita_textual"` y `protected=True`.
   - `_is_author_attribution()` protege atribuciones tipo `-Carlos Llano` / `— Autor` sin verbo conjugado.
   - `apply_surgical_edits_to_pdf()` aplica padding `+1.5 pt` a `add_redact_annot` evitando invadir bloques vecinos (`0.5 pt` de margen) para eliminar residuos de caracteres.
3. **Fallo 3 — Fusión de frases cortadas con unión de `bbox` (`app/core/pdf_extractor.py`):**
   - `_merge_split_sentence_blocks()` fusiona bloques consecutivos de la misma columna/escala cuando el anterior no termina en puntuación terminal y el siguiente empieza con minúscula o preposición (excluyendo viñetas/numeración), uniendo los rectángulos con `fitz.Rect(b1) | fitz.Rect(b2)`.
4. **Fallo 4 — Resumen de Pre-Análisis + Confirmación `< 40%` + `max_workers` adaptativo (`app/core/pdf_builder.py`, `app/ui/pdf_view.py`):**
   - `preanalyze_pdf_pages()` reporta páginas a humanizar, conservadas (ya humanas), protegidas por Escudo y tiempo estimado; si `< 40%` se muestra `preanalysis_banner` con **Continuar / Cancelar**.
   - Benchmark en 3 páginas (`< 4`): `max_workers=2` (`6.47s`) superó en `1.79×` a `max_workers=1` (`11.57s`), activado automáticamente cuando hay `< 4` páginas a procesar.

### Verificación (`5 CALIDAD PERSONAL.pdf`, 11 páginas)
- `py_compile`: OK en los 4 archivos modificados.
- **Carga doble consecutiva:** `load1=0.136s`, `load2=0.142s` (`< 2.0s`).
- **Página 3:** `p3_b1 [cita_textual] prot=True (Cita textual)` + `p3_b2 prot=True (Atribución de autor)` (`-Carlos Llano`).
- **Páginas 9 y 11:** frases fusionadas en párrafos completos (Página 9: `3 → 2` bloques; Página 11: `5 → 2` bloques) con `bbox` unido.
- **Flet (`app/main.py`):** `FLET_APP_RUNNING_CLEANLY`.


---

---

## Entrada `2026-12-07 (v10.28)` — Reparación del Botón "Copiar" (Flet 1.1.2 + Fallback Windows) y Anti-Repetición Inter-Párrafo

### 1. Cambios Quirúrgicos Implementados
- **Botón "Copiar texto" reparado (`app/ui/text_view.py`):**
  - Causa raíz detectada: `flet==1.1.2` no expone `page.clipboard` (`hasattr(ft.Page, "clipboard") == False`), por lo que `await self.app_page.clipboard.set(...)` fallaba silenciosamente en el bloque `except Exception: pass` y mostraba confirmación falsa.
  - Solución: `_copy_result()` ahora limpia y pasa el texto final obligatoriamente por `DocxExporter.clean_text_for_export_or_copy()` y `TextPostProcessor.sanitize_final_ai_micro_marks()`, usa el servicio oficial `ft.Clipboard().set(...)` registrado en `page.services`, añade respaldo nativo en Windows vía `clip.exe` (`UTF-16` con `CREATE_NO_WINDOW`) y muestra la confirmación `"Texto copiado"` únicamente si la copia tuvo éxito.
- **Anti-repetición de aperturas y frases entre párrafos (`app/core/text_humanizer.py`):**
  - Se mantiene en memoria de corrida `doc_recent_openings` (primeras 3 palabras normalizadas con dígitos, ej. `"lanzada en 1996"`) y `doc_approved_paragraphs` (textos de párrafos previos ya generados/aprobados).
  - Para `para_idx > 0`, `narracion_A()` y `narracion_B()` inyectan una sola línea limpia en el prompt: `No empieces este párrafo con ninguna de estas aperturas ya usadas: {used_openings}.`
  - Al elegir entre candidatas `A` vs `B`, `variants.sort()` prioriza la candidata que no repite las 2–3 palabras iniciales ni tiene superposición de oraciones/tokens $\ge 0.55$ con párrafos previos.

### 2. Validación
- **Compilación limpia:** `PY_COMPILE_OK` en `app/ui/text_view.py` y `app/core/text_humanizer.py`.
- **Verificación puntual de portapapeles:** `COPY_HANDLER_OK` con sanitización verificada (`\u200b` y `—` eliminados, `ñ` y tildes preservadas) y lectura real desde el portapapeles de Windows (`Get-Clipboard`).
- **Arranque real de escritorio:** `FLET_APP_RUNNING_CLEANLY`.

---

---

## v10.28 — Corrección de Carga Real en Flet 1.1.2 (`asyncio.to_thread`) y Auditoría General de Estabilidad (2026-12-07)

### Cambios aplicados
- `app/ui/components.py`: eliminada la asignación duplicada `img.src_base64 = b64_str` en Flet 1.x (donde `ft.Image(src=b64_str)` ya acepta base64 directamente), reduciendo a la mitad el payload enviado por el puente msgpack de Flet en cada carga/cambio de página.
- `app/ui/pdf_view.py`:
  - `_on_pick_pdf_file()` ahora ejecuta lectura pura (`_read_pdf_off_main_thread`) mediante `await asyncio.to_thread(...)` y aplica mutaciones de controles Flet (`_apply_loaded_pdf_data`) exclusivamente sobre el event loop principal de Flet (evitando colisiones con `FilePicker` y `threading.Thread`).
  - Pre-calentamiento de Ollama (`prewarm_pdf_ollama_model`) diferido `0.8s` vía `threading.Timer` **después** de terminar `_set_busy(False)` para eliminar contención CPU/RAM durante el pintado inicial.
  - Logging ligero `[PDF Load]` con desglose `open`, `extract`, `p1`, `ui_apply` y `total`.

### Validación real dentro de Flet 1.1.2 (`test_real_flet_load.py` + `app/main.py`)
- Arranque real `AppShell` + `page.add`: `0.299s`.
- Carga #1 (`5 CALIDAD PERSONAL.pdf`, 11 pág.): **`0.232s`** | Carga #2: **`0.253s`** (`< 3s`).
- Compatibilidad PyMuPDF 2.1 verificada: `add_redact_annot(rect, fill=None)` + `apply_redactions(images=PDF_REDACT_IMAGE_NONE, graphics=PDF_REDACT_LINE_ART_NONE)` → `OK` (`remaining_text=''`).
- `py_compile` y `FLET_APP_RUNNING_CLEANLY`: OK.


---

---

## Entrada `2026-12-07 (v10.29)` — Bloqueo de Mapa de Calor Durante Generación y Renderizado Progresivo Seguro en UI (`app/ui/text_view.py`)

### 1. Cambios Exclusivos de Interfaz (`app/ui/text_view.py`)
- **Bloqueo del Mapa de Calor durante `is_processing = True`:**
  - Se añadió `_set_heatmap_processing_lock(locked)` para deshabilitar `heatmap_switch` al iniciar `_run_humanization_async()` y `_on_rehumanize_single_paragraph()`, volver automáticamente a la vista de texto normal si estaba activo (`output_field.visible = True`, `heatmap_box.visible = False`), ignorar toggles durante procesamiento y re-habilitarlo únicamente al finalizar o cancelar (`finally`).
- **Renderizado progresivo real en el hilo de UI de Flet:**
  - Se captura `self._ui_loop = asyncio.get_running_loop()` al iniciar la generación y `_on_paragraph_ready_live()` despacha las actualizaciones vía `call_soon_threadsafe()` en el hilo principal de UI de Flet, sanitizando cada párrafo liberado con `TextPostProcessor.sanitize_final_ai_micro_marks()` y ejecutando `output_field.update()` + `app_page.update()` en tiempo real.
  - Al finalizar en `_apply_results_to_ui()`, el texto final se sanitiza con `sanitize_final_ai_micro_marks()` y se sincroniza automáticamente con `_render_heatmap_view()` para que alternar entre vista normal y Mapa de Calor muestre siempre el texto completo actualizado.

### 2. Validación
- **Compilación limpia:** `PY_COMPILE_OK` en `app/ui/text_view.py`.
- **Arranque real de escritorio:** `FLET_APP_RUNNING_CLEANLY`.

---

---

## Entrada `2026-12-08 (v10.30)` — 1A + 2A + 3A en `text_humanizer.py` (Reescritura Directa Anclada, Aislamiento y Máximo 2 Intentos)

### 1. Cambios Implementados Únicamente en `app/core/text_humanizer.py`
- **1A — Eliminación de `destilacion()` del flujo principal:** En `_generate_paragraph_variants_by_micro_blocks()`, se eliminó la llamada a `destilacion()` y `validate_and_repair_bullet_coverage()`, pasando directamente el párrafo original (`parrafo_base`) a `narracion_A()` y `narracion_B()` (`distillation_used: False`).
- **2A — Prompts exactos de `narracion_A` y `narracion_B` con aislamiento:** Se reemplazaron ambos prompts con las plantillas exactas solicitadas (con `{parrafo_original}`, `{terminos_tecnicos}`, `{used_openings}` y `{longitud_objetivo}` integrados en una sola sección de reglas estrictas) y se eliminó la inyección de `ref_block_a`/`ref_block_b` (ejemplos few-shot ajenos) y de `inicio_anterior`/`cierre_anterior` para evitar contaminación entre párrafos.
- **3A — Máximo 2 intentos por párrafo:** Se fijó `effective_max_attempts = min(2, max_paragraph_attempts)` en `humanize_text()` y se eliminó el reintento silencioso extra al 95% dentro de `_run_narration_task()`.
- **Archivos intactos (no tocados):** `post_processor.py`, `evaluator_service.py`, `ai_detector.py`, `learning_manager.py`.

### 2. Validación
- **Compilación limpia:** `PY_COMPILE_OK` en `app/core/text_humanizer.py`.
- **Arranque real de escritorio:** `FLET_APP_RUNNING_CLEANLY`.

---

---

## Entrada `2026-12-08 (v10.31)` — Reversión Limpia de `v10.30` en `text_humanizer.py` (Retorno Exacto a `v10.29`)

### 1. Cambios Revertidos Únicamente en `app/core/text_humanizer.py`
- Restaurado el flujo previo a `v10.30` en `_generate_paragraph_variants_by_micro_blocks()` (`destilacion()` + `validate_and_repair_bullet_coverage()` y `distillation_used: True`).
- Eliminadas las plantillas de 8 reglas negativas de `narracion_A()` y `narracion_B()` introducidas en `v10.30`, restaurando sus prompts previos con `used_openings` (`v10.28`).
- Restaurados `effective_max_attempts = max_paragraph_attempts` y el reintento al 95% dentro de `_run_narration_task()`.
- **Conservados intactos:** fix de crash `v10.25` (`judge_decisions_log` con `dict` y `realistic_target_ai`), botón copiar `v10.28` y bloqueo de Mapa de Calor + renderizado progresivo `v10.29`. Ningún archivo prohibido fue modificado.

### 2. Validación
- **Compilación limpia:** `PY_COMPILE_OK` en `app/core/text_humanizer.py`.
- **Arranque real de escritorio:** `FLET_APP_RUNNING_CLEANLY`.

---

---

## Entrada `2026-12-08 (v10.32)` — Plan A: Prompts Minimalistas en Positivo y Reescritura Directa en `text_humanizer.py`

### 1. Cambios Implementados Únicamente en `app/core/text_humanizer.py`
- **Reescritura directa sin destilación:** En `_generate_paragraph_variants_by_micro_blocks()`, se omitió la llamada a `destilacion()` y `validate_and_repair_bullet_coverage()` (`distillation_used: False`), pasando el párrafo original (`parrafo_base`) directamente a `narracion_A()` y `narracion_B()` sin reintento extra al 95%.
- **Prompts minimalistas en positivo (`narracion_A` temp `0.70`, `narracion_B` temp `0.78`):** Se eliminaron bloques de `{terminos_tecnicos}`, listas largas de prohibiciones, topes rígidos de palabras, ejemplos few-shot ajenos (`ref_block_a`/`ref_block_b`) y texto del párrafo previo (`inicio_anterior`/`cierre_anterior`), usando exactamente los dos prompts minimalistas en positivo con `used_openings`.
- **Archivos intactos (no tocados):** `text_view.py`, `post_processor.py`, `ai_detector.py`, `evaluator_service.py`, `learning_manager.py`.

### 2. Validación
- **Compilación limpia:** `PY_COMPILE_OK` en `app/core/text_humanizer.py`.
- **Arranque real de escritorio:** `FLET_APP_RUNNING_CLEANLY`.

---

---

## Entrada `2026-12-08 (v10.33)` — Recalibración Quirúrgica del Juez Interno y Limpieza de `learning_data.json` (Opción A)

### 1. Cambios Implementados (Solo Juez y Configuración)
- **`app/config/learning_data.json`:**
  - `banned_custom_phrases` limpiado de `35` a `3` muletillas reales de IA (`"se considera una base sólida para"`, `"contextos específicos"`, `"A esto se suman"`), eliminando `32` palabras comunes/conectores neutros/expresiones cotidianas y fragmentos de pruebas previas (`"cuando"`, `"Donde"`, `"éxito"`, `"a todos"`, `"desde entonces"`, `"En videojuegos"`, `"Sin embargo"`, `"Mientras tanto"`, etc.).
  - `ZeroGPT.detector_calibration_bias` recalibrado de `30.0` a `10.0` (piso del rango acotado `[10.0, 18.0]` tras comprobar que `14.0` dejaba el Caso 1 en `38.2%` y `10.0` lo acerca al máximo posible a `< 35%` manteniendo el Caso 5 en `99.6%`).
- **`app/core/post_processor.py` y `app/core/ai_detector.py`:**
  - `check_burstiness_and_lengths()` exige oración corta (`<= 10` pal.) solo en párrafos de `>= 45` palabras (antes `>= 16`).
  - Penalizaciones de ritmo reducidas exactamente a la mitad en `audit_text()`: `rhythm_penalty` `+17.0 / n_paras` (antes `+34.0`) y `burstiness < 0.28` `+11.0` (antes `+22.0`).
  - Añadido `r"\bsumado a esto\b"` a `HIGH_SEVERITY_PATTERNS` (Capa 2).
  - En `audit_coherence_and_leaks()`: conectada la detección de oraciones sin verbo conjugado vía `SpacyNLPGuard.detect_tail_gerunds_and_verbless_sentences()` y dejado el hook documentado `extra_lexicon_check=None` para futura validación léxica contra palabras inventadas.
- **`app/core/text_humanizer.py` (único cambio):** `variants.sort()` ahora evalúa `audit_coherence_and_leaks()` sobre cada candidata y prioriza `(coherence_vetoed, coherence_issues_count)` antes de desempatar por `ai_probability`.

### 2. Comparativa ANTES vs. DESPUÉS (Batería de 5 Casos — Solo Juez, Sin Ollama)
| Caso | Global IA ANTES | Global IA DESPUÉS | Capa 2 / Coherencia DESPUÉS | Tiempo DESPUÉS |
| :--- | :---: | :---: | :--- | :---: |
| 1. Humano casual real (57 pal.) | 98.3% | **36.0%** | `L2: 0`, `Coherencia: OK` | 75.6 ms |
| 2. Humano técnico real (62 pal.) | 99.6% | **46.9%** | `L2: 0`, `Coherencia: OK` | 53.2 ms |
| 3. N64 Original (4 párr.) | 97.0% | **66.9%** | `L2: H=1, M=1, CT=1`, `Coherencia: OK` | **216.3 ms** (`< 0.25 s`) |
| 4. N64 Generado (fallos) | 92.7% | **71.5%** | **`H=1 («sumado a esto»)` + `Coherencia VETO (P3 sin verbo)`** | 285.5 ms *(incl. 4x `audit_coherence`)* |
| 5. IA clichés clásica | 99.6% | **99.6%** | `L2: H=4, M=7, CT=2`, `L3: -29 pts` | 88.9 ms |

- **Prueba puntual `"cuando"`:** `AI = 1.8%`, `0` hits de Capa 2, `0` patrones detectados.
- **Compilación y arranque:** `PY_COMPILE_OK` (`ai_detector.py`, `post_processor.py`, `text_humanizer.py`), script temporal eliminado, `FLET_APP_RUNNING_CLEANLY`.

---

---

## Entrada `2026-12-08 (v10.34)` — Opción 1A: Promedio Ponderado por Palabras, `MAD * 0.15` y Aviso de Párrafos a Retocar

### 1. Cambios Implementados (`app/core/ai_detector.py` y `app/ui/text_view.py`)
- **`app/core/ai_detector.py` (`audit_paragraphs_with_veto`):**
  - Reemplazado el promedio simple por **promedio ponderado por cantidad de palabras** (`weighted_average_ai`) y reducido el peso de `MAD` de `0.6` a **`0.15`**: `ai_global_realista = min(99.6, promedio_ponderado + 0.15 * mad)`.
  - Mantenido intacto `score_individual_paragraphs()` para el Mapa de Calor y añadidos los campos `paragraphs_needing_review`, `total_paragraphs` y `review_notice` (`"X de Y párrafos requiere(n) retoque"`).
- **`app/ui/text_view.py` (`_render_final_audit_card`):**
  - Muestra `review_notice` en el resumen colapsado y como aviso discreto (`WARN_AMBER`) cuando `paragraphs_needing_review > 0`, incluso si el puntaje global es `<= 45%`, preservando intactas todas las guardias `isinstance(..., dict)` de `v10.25`.
- **Archivos intactos (no tocados):** `text_humanizer.py`, `post_processor.py`, `learning_manager.py`, `learning_data.json`.

### 2. Comparativa ANTES (`v10.33`) vs. DESPUÉS (`v10.34`) — Solo Juez, Sin Ollama
| Caso | Global IA `v10.33` | Global IA `v10.34` | `WAvg / MAD` | `review_notice` | Tiempo |
| :--- | :---: | :---: | :---: | :--- | :---: |
| 1. Humano casual real | 36.0% | **36.0%** | 36.0% / 0.0% | `""` (`0/1`) | 93.9 ms |
| 2. Humano técnico real | 46.9% | **46.9%** | 46.9% / 0.0% | `"1 de 1 párrafos requiere retoque"` | 70.6 ms |
| 3. N64 Original (4 párr.) | 66.9% | **58.6%** *(−8.3)* | 56.3% / 15.1% | `"4 de 4 párrafos requieren retoque"` | **241.3 ms** (`< 0.25 s`) |
| 4. N64 Generado (fallos) | 71.5% | **60.2%** *(−11.3)* | 57.4% / 19.1% | `"3 de 4 párrafos requieren retoque"` | **242.7 ms** (`< 0.25 s`) |
| 5. IA clichés clásica | 99.6% | **99.6%** | 99.6% / 0.0% | `"1 de 1 párrafos requiere retoque"` | 77.0 ms |

- **Prueba determinista de texto mixto (3 bajos `[2.1%, 21.6%, 2.1%]` + 1 alto `[99.6%]`):** `AI = 42.0%` (`WAvg = 28.1%`, `MAD = 32.5%`), `review_notice = "1 de 4 párrafos requiere retoque"`, `171.0 ms` (`< 0.25 s`), `MIXED_ASSERTIONS_OK`.
- **Compilación y arranque:** `PY_COMPILE_OK`, script temporal eliminado y `FLET_APP_RUNNING_CLEANLY`.

---

---

## Entrada `2026-12-08 (v10.35)` — Opción A (Base de E): Desacoplar `copy_penalty` del `% IA` y Reportar Riesgo de Calco Aparte

### 1. Cambios Implementados (`app/core/ai_detector.py` y `app/ui/text_view.py`)
- **`app/core/ai_detector.py` (`audit_text`, `score_individual_paragraphs`, `audit_paragraphs_with_veto`):**
  - Se desacopló por completo `copy_penalty` de `combined_score` y de `hard_validation_failures`, de modo que `ai_probability` y `ai_global_realista` miden únicamente señales detectables por un detector externo (como ZeroGPT) sin contaminar `Precisión del Medidor`.
  - Se añadieron y propagaron los campos explícitos `copy_similarity_pct` (`0.0–100.0`), `copy_risk_alert` (`True` si similitud `> 65%` en párrafos de `>= 14` palabras) y `copy_notice` (ej. `"Alta similitud al original en P1, P4"`).
- **`app/ui/text_view.py` (`_render_final_audit_card`):**
  - Muestra `copy_notice` como aviso discreto separado del `% IA` (junto a `review_notice`) cuando existen párrafos con alerta de calco, conservando intactas todas las guardias `isinstance(..., dict)` de `v10.25`.
- **Archivos intactos (no tocados):** `text_humanizer.py`, `post_processor.py`, `learning_manager.py`, `learning_data.json`.

### 2. Benchmark Determinista N64 (4 Párrafos — Solo Juez, Sin Ollama)
| Párrafo | `% IA` ANTES (`v10.34` manual) | `% IA` DESPUÉS (`v10.35` sin `copy_penalty`) | ZeroGPT Real | `copy_similarity_pct` | `copy_risk_alert` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **P1** | 61.8% | **36.0%** *(evitó +37.7 `copy_penalty`)* | 43% | 77.9% | `True` |
| **P2** | 43.3% | **52.0%** | 40% | 62.3% | `False` |
| **P3** | 35.9% | **19.1%** | 31% | 49.1% | `False` |
| **P4** | 79.2% | **49.2%** *(evitó +61.2 `copy_penalty`)* | 46% | 95.3% | `True` |
| **Global** | — | **41.5%** *(WAvg 39.7%, MAD 11.5%)* | **40.0%** *(prom.)* | **71.2%** | **`copy_notice`: `"Alta similitud al original en P1, P4"`** |

- **Compilación y arranque:** `PY_COMPILE_OK` (`ai_detector.py`, `text_view.py`), script temporal eliminado y `FLET_APP_RUNNING_CLEANLY`.

---

---

## Entrada `2026-12-08 (v10.36)` — Checkpoint de Emergencia `v10.34` y Rechazo de Copia Literal Extrema (`>= 85%`) Sin Contaminar `% IA`

### 1. Paso 0 — Checkpoint de Emergencia `v10.34`
- Se revirtió temporalmente `v10.35`, se respaldó el estado limpio `v10.34` en **`backups/checkpoint_v10_34_estable/`** (`ai_detector.py`, `text_humanizer.py`, `text_view.py`) y se verificó su compilación (`CHECKPOINT_V10_34_COMPILED_OK`).

### 2. Paso 1 — Fix `v10.36` (`app/core/ai_detector.py`, `app/core/text_humanizer.py`, `app/ui/text_view.py`)
- **Diagnóstico:** Sin excepciones en `engine_errors.log`; al retirar `copy_penalty` de `combined_score` y de `hard_validation_failures` en `v10.35`, una candidata que devolvía el texto casi idéntico al original podía ganar el ordenamiento en `variants.sort()`.
- **Corrección manteniendo `copy_penalty` fuera de `% IA`:**
  - En `app/core/ai_detector.py`: se mantiene `copy_penalty` **fuera** de `combined_score` y de `has_any_issue` (conservando `copy_similarity_pct`, `copy_risk_alert` y `copy_notice`), y cuando `lexical_similarity_pct >= 85.0%` (`>= 14` pal.) se marca `extreme_copy_literal = True` y se añade a `hard_validation_failures` sin sumar puntos al `% IA`.
  - En `app/core/text_humanizer.py`: `variants.sort()` prioriza `extreme_copy_literal == False` justo después de `fallback_failed`, garantizando que una copia literal extrema nunca gane frente a una candidata reescrita.
  - En `app/ui/text_view.py`: reaplicado el aviso discreto `copy_notice` junto a `review_notice` en `_render_final_audit_card()`.

### 3. Validación
- **Checkpoint `v10.34`:** `CHECKPOINT_V10_34_COMPILED_OK` en `backups/checkpoint_v10_34_estable/`.
- **Compilación `v10.36`:** `PY_COMPILE_V10_36_OK` en `ai_detector.py`, `text_humanizer.py`, `text_view.py`.
- **Verificación puntual (1 párrafo):** `V10_36_SINGLE_PARA_OK | dt=11.70s | diff_from_orig=True | ai=36.0% | copy_sim=43.5% | copy_notice=''` (`0` excepciones).
- **Arranque real de escritorio:** `FLET_APP_RUNNING_CLEANLY`.

---

---

## v10.37 — 1B ("Rehacer Real" con Corte en 2 Mitades > 85 Palabras) y 2C (Jerarquía Visual en Auditoría)
- **Archivos modificados:** `app/core/text_humanizer.py`, `app/ui/text_view.py`.
- **Archivos intactos (prohibidos):** `app/core/ai_detector.py`, `app/core/post_processor.py`, `app/core/learning_manager.py`, `app/config/learning_data.json`.
- **1B — "Rehacer Real" (`app/core/text_humanizer.py` + `app/ui/text_view.py`):**
  - Se agregó `TextHumanizerEngine.split_long_paragraph_in_two(paragraph, max_words=85)`: divide párrafos `> 85` palabras en 2 mitades naturales en el punto seguido (`. `) más cercano al centro, protegiendo decimales (`93.75`, `62.5`), iniciales/siglas y abreviaturas comunes (`ej.`, `et al.`, etc.). Párrafos `<= 85` palabras o sin punto seguido válido se mantienen intactos.
  - Se agregó `TextHumanizerEngine.regenerate_single_paragraph_real(...)` y se conectó desde `rehumanize_single_paragraph(...)`: siempre parte del párrafo **original**, ejecuta `narracion_A` + `narracion_B` + Juez con máximo 2 intentos por bloque; cuando divide en 2 mitades, agrega las primeras 2 palabras del resultado de Mitad 1 a `used_openings` antes de regenerar Mitad 2, une ambas mitades en un solo párrafo limpio, aplica `TextPostProcessor.sanitize_final_ai_micro_marks(..., preserve_quotes=False)` y audita el párrafo unido con `StrictAdversarialAuditor.audit_text()`.
  - En `app/ui/text_view.py`, el botón **"Rehacer párrafo"** deshabilita los botones de rehacer mientras procesa (evitando doble clic), regenera desde el original, recalcula el estado global con `audit_paragraphs_with_veto()` y refresca texto, tarjeta de auditoría y mapa de calor; re-habilita siempre en `finally`.
- **2C — Jerarquía Visual en Tarjeta de Auditoría (`app/ui/text_view.py`):**
  - En `_render_final_audit_card()` se elevó **`"X de Y párrafos humanos"`** como titular principal (tanto en el resumen colapsado como en el bloque superior de la tarjeta desplegable), mostrando el **`% IA` promedio ponderado** y **`MAD`** como dato secundario a su lado/debajo, conservando intactos `review_notice`, `copy_notice`, las guardias `isinstance(..., dict)` y todos los párrafos rojos del desglose y Mapa de Calor.
- **Validación (sin Ollama):**
  - `python -m py_compile app/core/text_humanizer.py app/ui/text_view.py`: OK.
  - Prueba unitaria del divisor `split_long_paragraph_in_two`: `words=107 -> h1=73w, h2=34w` (decimales `93.75 MHz`, `62.5 MHz` y abreviatura `ej.` intactos; 0 palabras perdidas; párrafos `<= 85` palabras y sin punto conservados íntegros): OK.
  - Arranque de escritorio Flet: `FLET_APP_RUNNING_CLEANLY`.


---

---

## v10.38 — Opción A: Bloquear el Inicio del Párrafo Original en `{used_openings}`
- **Archivo modificado:** `app/core/text_humanizer.py`.
- **Archivos intactos (prohibidos):** `app/core/ai_detector.py`, `app/core/post_processor.py`, `app/core/learning_manager.py`, `app/config/learning_data.json`, `app/ui/text_view.py`.
- **Cambios realizados:**
  - Se agregó `TextHumanizerEngine._extract_opening_phrase(text, n_words=3)` para extraer limpiamente las primeras 3 palabras de un párrafo sin puntuación sobrante en los extremos (ej. `"Lanzada en 1996"`).
  - Se agregó `TextHumanizerEngine._build_effective_used_openings(used_openings, original_paragraph, n_words=3)` para devolver una copia local de `used_openings` combinada con el inicio del párrafo/mitad original, sin duplicados y sin mutar el historial acumulado entre párrafos.
  - Se conectó en `narracion_A()`, `narracion_B()`, `_generate_paragraph_variants_by_micro_blocks()` (eliminando la restricción `if para_idx > 0`) y `regenerate_single_paragraph_real()` (incluyendo Mitad 1 y Mitad 2 cuando se divide un párrafo `> 85` palabras), garantizando que `{used_openings}` nunca llegue como `"ninguno"` en el Párrafo 1.
- **Validación (sin Ollama):**
  - `python -m py_compile app/core/text_humanizer.py`: OK.
  - Prueba unitaria sin Ollama (mock de `_call_model_candidate`): confirmado que en P1 (`para_idx=0`, `used_openings` vacío) ambos prompts reciben `"Lanzada en 1996"` y no `"ninguno"`, en P2+ se combinan aperturas previas + inicio original sin duplicados ni mutación del historial, y en `regenerate_single_paragraph_real()` con corte en 2 mitades cada mitad recibe su propio inicio original + aperturas previas: OK.
  - Arranque de escritorio Flet: `FLET_APP_RUNNING_CLEANLY`.


---

---

## v10.38 — Fix Quirúrgico sobre `v10.37`: Ranking Anti-Copia en `variants.sort()` y Rehacer Real sin Corte en Mitades
- **Archivo modificado:** `app/core/text_humanizer.py`.
- **Archivos intactos (prohibidos):** `app/core/ai_detector.py`, `app/core/post_processor.py`, `app/core/learning_manager.py`, `app/config/learning_data.json`, `app/ui/text_view.py`.
- **Reversión de inyección de inicio original en `used_openings`:**
  - Se eliminaron `_extract_opening_phrase()` y `_build_effective_used_openings()`, restaurando `used_openings` en `narracion_A()`, `narracion_B()` y `_generate_paragraph_variants_by_micro_blocks()` para que **nunca** se inyecte el inicio del párrafo original en `{used_openings}` (evitando el efecto rebote en modelos 3B).
- **1. Ranking anti-copia en `variants.sort()` sin alterar el `% IA`:**
  - Se agregaron `_is_lazy_copy_variant(variant, threshold=72.0)` y `_variant_ranking_key(...)` con la bandera `is_lazy_copy = (copy_similarity_pct >= 72.0)` colocada después de `fallback_failed`, `extreme_copy_literal`, `_repeats_previous_paragraph`, `coherence_vetoed`, `coherence_issues_count`, `layer3_matches` e `integrity["is_valid"]`, y **antes** de `ai_probability` (también incorporada en el desempate `same_tier`).
  - Así, entre una candidata válida que copia `>= 72%` del original y otra candidata válida que sí reescribió, siempre gana la reescritura real sin volver a sumar `copy_penalty` al `% IA`.
- **2. Desactivación del corte en 2 mitades en `regenerate_single_paragraph_real()`:**
  - Se eliminó la llamada a `split_long_paragraph_in_two()` dentro de `regenerate_single_paragraph_real()`.
  - Ahora procesa siempre el **párrafo original completo** en una sola pasada (`narracion_A` + `narracion_B` + Juez, máximo 2 intentos), aplicando un incremento controlado de temperatura (`temperature_delta=+0.08`, respetando el tope seguro de `0.90` en `narracion_A` y `narracion_B`).
- **Validación (sin Ollama):**
  - `python -m py_compile app/core/text_humanizer.py`: OK.
  - Pruebas unitarias sin Ollama:
    - En `variants.sort()` (`_variant_ranking_key`), entre candidata válida con `copy_similarity_pct=78.0%` (`AI=35%`) y candidata válida con `copy_similarity_pct=55.0%` (`AI=41%`), gana la de `55.0%` manteniendo intactos los `% IA`: OK.
    - En `regenerate_single_paragraph_real()` con párrafo `> 85` palabras, confirmado que no se invoca `split_long_paragraph_in_two()`, se pasa el párrafo completo con `temperature_delta=0.08` y `was_split=False`: OK.
  - Arranque de escritorio Flet: `FLET_APP_RUNNING_CLEANLY`.


---

---

## v10.39 — Backup `v10.38` + Fixes de UI/UX en Arranque Inicial, Salida Final, Espacio y Animación Typewriter
- **Backup de emergencia creado:** `backups/checkpoint_v10_38_estable/` (`text_humanizer.py`, `ai_detector.py`, `text_view.py`, `app_shell.py`, `main.py`).
- **Archivos modificados (solo UI / sincronización):** `app/main.py`, `app/ui/app_shell.py`, `app/ui/text_view.py`.
- **Archivos intactos (prohibidos):** `app/core/text_humanizer.py`, `app/core/ai_detector.py`, `app/core/post_processor.py`, `app/core/learning_manager.py`, `app/config/learning_data.json`.
- **Cambios realizados:**
  1. **Sincronización de carga inicial del modelo (`app/ui/app_shell.py` + `app/main.py`):**
     - Se reemplazó el `threading.Thread` disparado en `AppShell.__init__` antes de `page.add(shell)` por `did_mount()` + `ensure_lazy_startup()` + `async def _run_lazy_startup_async()` usando `await asyncio.to_thread(self._collect_lazy_startup_data)`.
     - Al terminar la detección de Ollama y carga diferida, se actualiza la UI directamente en el event loop de Flet (`_apply_startup_result_on_ui`), ocultando `_skeleton_overlay`, habilitando `analyze_btn` y llamando a `self.app_page.update()` al instante sin esperar un cambio de pestaña.
  2. **Ocultamiento de borradores intermedios y bloqueo de acciones durante la humanización (`app/ui/text_view.py`):**
     - `_on_paragraph_ready_live()` ya no vuelca borradores parciales en `output_field`; solo actualiza `progress_status_text` con `"Humanizando y auditando texto..."`.
     - Se agregó `_set_output_actions_lock(locked)` para deshabilitar `Copiar`, `Exportar .docx`, `Recalcular`, `Pasada 1` y el switch de `Mapa de calor` mientras corre la humanización (o la regeneración de párrafo) y su animación final, re-habilitándolos siempre en `finally`.
  3. **Optimización estética del espacio en la pestaña Texto (`app/ui/text_view.py`):**
     - Se aplicó `horizontal_alignment=ft.CrossAxisAlignment.STRETCH` en las columnas internas de `input_card` y `output_card`, expandiendo `input_field`, `output_field` y `heatmap_box` al 100% del ancho de sus tarjetas (eliminando el hueco vacío a la derecha).
     - Se aumentó la altura útil (`min_lines=18`, `max_lines=24`; fullscreen `24/32`; `heatmap_box.height=420/520`) y se ajustó el padding interno a `12`.
  4. **Animación fluida "typewriter" para el texto final (`app/ui/text_view.py`):**
     - Se agregó `_animate_output_typewriter(final_text, token)` con cancelación limpia por token (`self._typewriter_token`) para escribir la versión final aprobada por bloques suaves (~6–28 caracteres cada 14–15 ms, ~1.5–2 s en textos de ~400 palabras) sin congelar la UI.
- **Validación (sin Ollama):**
  - Backup `backups/checkpoint_v10_38_estable/`: verificado (5 archivos).
  - `python -m py_compile app/main.py app/ui/app_shell.py app/ui/text_view.py`: OK.
  - Arranque de escritorio Flet: `FLET_APP_RUNNING_CLEANLY`.


---

---

## v10.40 — Backup `v10.39` + Layout Estático sin Scroll Global + Botones Arriba + Overlay 100% con Stickman Procedural
- **Backup de emergencia creado:** `backups/checkpoint_v10_39_estable/` (`text_view.py` 194,446 B, `app_shell.py` 41,843 B, `main.py` 1,143 B).
- **Archivos creados/modificados (solo UI):** `app/ui/stickman_loader.py` (nuevo), `app/ui/text_view.py`.
- **Archivos intactos (prohibidos):** `app/core/text_humanizer.py`, `app/core/ai_detector.py`, `app/core/post_processor.py`, `app/core/learning_manager.py`, `app/config/learning_data.json`.
- **Cambios realizados:**
  1. **Componente procedural `StickmanLoader` (`app/ui/stickman_loader.py`):**
     - Basado en `flet.canvas.Canvas`, dibuja un stickman minimalista de silueta sólida sin rostro (`StrokeCap.ROUND`), parado directamente encima de la barra de progreso como piso, con bucle asíncrono a ~24 FPS (`lerp` + ondas seno) y cancelación por token.
     - **Fase 1 (`0%`):** Manos en la cintura + golpeteo de pie + nubecita con robot rojo (`>= 70%`), robot naranja (`45%–69%`) o check suave (`< 45%`) según `initial_ai_pct`.
     - **Fase 2 (`1%–65%`):** Escribiendo/tachando sobre una hojita + nubecita con pluma.
     - **Fase 3 (`66%–99%`):** Mini-celebración con brazos arriba y rebote suave + nubecita con silueta humana.
     - **Fase 4 (`100%`):** Sostiene en alto la hojita verde `APROBADO` (~0.6 s) y ejecuta un ciclo real de carrera hacia la derecha llevando una copa dorada hasta salir del borde (~0.8 s), seguido de fade-out lento de `400 ms` (`EASE_OUT`).
  2. **Layout 100% estático sin scroll global y botones arriba (`app/ui/text_view.py`):**
     - Se eliminó el scroll raíz de `editor_container` y la barra externa `progress_panel`; ahora `Entrada`, `Salida` y `Mapa de calor` usan `expand=True` con scroll exclusivamente interno.
     - Se añadió margen superior (`top=6`) y `content_padding` a la cabecera y `"Perfil de voz"` para evitar recorte de etiqueta, compactando `"Palabras protegidas"` en la misma zona superior.
     - Se movieron `Pasada 1`, `Recalcular`, `Formato APA 7`, `Exportar .docx`, `Copiar` y `Mapa de calor` a la cabecera de `Salida`, eliminando la fila inferior de botones y dejando la barra de auditoría fija al pie (con contenido expandible acotado y scrollable).
  3. **Overlay bloqueante 100% + Fade-out + Typewriter (`app/ui/text_view.py`):**
     - `output_stack` (`ft.Stack`) superpone `stickman_loader` al 100% del área de `Salida` y activa `output_field.read_only = True` durante el proceso.
     - Secuencia final garantizada: Fase 4 (`APROBADO` → carrera con copa) → fade-out lento `400 ms` → animación `typewriter` del texto final → desbloqueo de `Copiar`, `Exportar .docx`, `Recalcular`, `Mapa de calor` y edición manual.
- **Validación (sin Ollama):**
  - Backup `backups/checkpoint_v10_39_estable/`: verificado (3 archivos).
  - `python -m py_compile app/ui/stickman_loader.py app/ui/text_view.py`: OK.
  - Verificación headless de renderizado de `StickmanLoader` en las 4 fases (`0%` con 3 umbrales IA, `35%`, `85%`, `40/APROBADO`, `41/carrera con copa`): `STICKMAN_ALL_4_PHASES_OK`.
  - Arranque de escritorio Flet: `FLET_APP_RUNNING_CLEANLY`.


---

---

## v10.40b — Animación Cómica y Fluida "Oral A vs. Técnico B + El Juez" con Peleas Rotativas (~30 FPS)
- **Backup de emergencia creado:** `backups/checkpoint_v10_40_stickman_v1/` (`stickman_loader.py` 24,368 B, `text_view.py` 196,863 B).
- **Archivos modificados (solo UI):** `app/ui/stickman_loader.py`, `app/ui/text_view.py`.
- **Archivos intactos (prohibidos):** `app/core/text_humanizer.py`, `app/core/ai_detector.py`, `app/core/post_processor.py`, `app/core/learning_manager.py`, `app/config/learning_data.json`.
- **Cambios realizados:**
  1. **Reescritura de `StickmanLoader` a ~30 FPS (`app/ui/stickman_loader.py`):**
     - 3 stickmans de silueta sólida sin rostro (`StrokeCap.ROUND`, articulaciones de 2 segmentos, inclinación de torso y *squash & stretch*) usando la barra de progreso como piso: **Oral A** (`#E86A33` con pluma), **Técnico B** (`#38BDF8` con regla/escudo) y **El Juez** (`#E6E8EC` + acentos `#F5C542` con paleta/cartel).
     - Cola barajada/rotativa (`_fight_queue`) sin repeticiones consecutivas entre 6 coreografías: **Esgrima rápida**, **Tira y afloja**, **Acrobacia aérea**, **Peloteo de bloques IA**, **Empujón cómico** y **Duelo de tachones**.
     - Máquina de estados dirigida por eventos reales: `INTRO` (cartel `% IA` inicial + caída con rebote) → `FIGHT_ROUND` (pelea activa continua) ↔ `JUDGE_VERDICT` (~1.05 s con paleta verde del Juez, caída con estrellitas girando del perdedor y cambio automático a la siguiente coreografía) → `VICTORY` (3 finales cómicos rotativos sin repetir el último: *Persecución con copa*, *Podio exprés con confeti*, *Salto triunfal*) + fade-out lento de `400 ms`.
  2. **Enlace mínimo de eventos por párrafo (`app/ui/text_view.py`):**
     - En `_on_paragraph_ready_live()`, se llama a `self.stickman_loader.trigger_round_verdict(winner=...)` al completarse cada párrafo, conservando intactos el layout estático sin scroll global, botones arriba, bloqueo de `Salida`, fade-out de `400 ms` y `typewriter`.
- **Validación (sin Ollama):**
  - Backup `backups/checkpoint_v10_40_stickman_v1/`: verificado (2 archivos).
  - `python -m py_compile app/ui/stickman_loader.py app/ui/text_view.py`: OK.
  - Prueba headless de rotación sin repetición y renderizado de todos los estados (`INTRO`, 6 peleas, `JUDGE_VERDICT` A/B y 3 finales `VICTORY`): `ALL_6_FIGHTS_AND_3_VICTORIES_OK`.
  - Arranque de escritorio Flet: `FLET_APP_RUNNING_CLEANLY`.


---

---

## v10.40c — Upgrade Cinemático "Alan Becker" de la Pelea de Stickmans (3 Actos + Física Real)
- **Backup de emergencia creado:** `backups/checkpoint_v10_40b_prev/` (`stickman_loader.py` 37,942 B, `text_view.py` 197,004 B).
- **Archivos modificados (solo UI):** `app/ui/stickman_loader.py`, `app/ui/text_view.py`.
- **Archivos intactos (prohibidos):** `app/core/text_humanizer.py`, `app/core/ai_detector.py`, `app/core/post_processor.py`, `app/core/learning_manager.py`, `app/config/learning_data.json`.
- **Cambios realizados:**
  1. **Anatomía unificada y limpieza visual (`app/ui/stickman_loader.py`):**
     - 3 personajes con proporciones idénticas, silueta sólida sin rostro, `StrokeCap.ROUND`, estrictamente 2 brazos y 2 piernas de 2 segmentos.
     - Se eliminó por completo la corona/punto amarillo del Juez blanco.
     - Oral A (`#E86A33`) con espada-lápiz dorada y Técnico B (`#38BDF8`) con espada-regla celeste.
  2. **Física real, impacto y uso del 100% del escenario (~30 FPS):**
     - Gravedad estricta en saltos parabólicos con aterrizaje amortiguado (*squash & stretch*) sobre la barra naranja.
     - Desplazamientos, deslizamientos, esquives y resistencia activa del Azul a lo largo de toda la barra.
     - Anticipación, líneas de velocidad (*motion smears*), chispas luminosas, *hit-stop* (2 frames) y *screen shake* sutil en choques fuertes.
  3. **Narrativa en 3 Actos:**
     - **Acto 1 (`ROUND_INTRO`):** Pasarela del Juez blanco sosteniendo en alto el cartel de ring **`Ronda N`** (~1.1 s).
     - **Acto 2 (`FIGHT_ROUND`):** Juez analizando a un costado (mano en el mentón siguiendo la acción), hoja de papel con física de vuelo en arco tras choques, intentos de atraparla y 5 coreografías rotativas sin repetición (*Esgrima rápida*, *Contraataque azul*, *Persecución por la hoja*, *Deslizamiento y esquive*, *Duelo aéreo breve*).
     - **Acto 3 (`ROUND_VERDICT` / `FINAL_VICTORY`):** El ganador atrapa la hoja, el perdedor intenta arrebatársela, el ganador lo somete en el piso sujetándolo con la pierna, y entonces entra el Juez levantando su mano y sacando el papelito **`Ganaste Versión A`** / **`Ganaste Versión B`**. Al 100%, el campeón suelta su arma (cae y rebota con gravedad en la barra) y cae de rodillas levantando ambos brazos al cielo, seguido del fade-out lento (`400 ms`) y *typewriter*.
  4. **Enlace mínimo en `app/ui/text_view.py`:**
     - Se pasa `round_number` real en `start()` y `trigger_round_verdict()` y el ganador mayoritario real (`"A"` o `"B"`) en `finish_approved_and_fade_out()`.
- **Validación (sin Ollama):**
  - Backup `backups/checkpoint_v10_40b_prev/`: verificado (2 archivos).
  - `python -m py_compile app/ui/stickman_loader.py app/ui/text_view.py`: OK.
  - Simulación headless de los 3 actos, 5 coreografías rotativas, física de hoja, sometimiento y Gran Final con espada caída: `ALL_3_ACTS_AND_5_CHOREOS_OK`.
  - Arranque de escritorio Flet: `FLET_APP_RUNNING_CLEANLY`.


---

---

## v10.40d — Backup `v10.40c` + Unificación Estética de GIFs y Reproductor con HUD del Juez
- **Backup de emergencia creado:** `backups/checkpoint_v10_40c_canvas/` (`stickman_loader.py` 49,142 B, `text_view.py` 198,029 B).
- **Archivos creados/modificados:** `scripts/unify_animation_gifs.py` (nuevo), `app/ui/stickman_loader.py`, `app/ui/text_view.py`, `app/assets/animations/processed/manifest.json` + 4 GIFs unificados.
- **Archivos intactos (prohibidos):** `app/core/text_humanizer.py`, `app/core/ai_detector.py`, `app/core/post_processor.py`, `app/core/learning_manager.py`, `app/config/learning_data.json`.
- **1. Unificación estética de GIFs (`scripts/unify_animation_gifs.py`):**
  - Se copiaron los 5 GIFs originales a `app/assets/animations/raw/`, se descartó 1 duplicado exacto por MD5 (`Combat Gods Gif...gif` == `...(1).gif`, MD5 `f9e914a674fbacef1b2d315dcf2d5b85`) y se generaron **4 GIFs unificados** a `480x270` (`cover` 16:9, `loop=0`) con viñeta perimetral hacia `#16181D` en `app/assets/animations/processed/`:
    - **`intro`:** `descarga.gif` (`dark_cinematic_grade`, 72f, 2,627.5 KB, `corner_lum: 57.3 -> 24.3`).
    - **`fights` (3 clips rotativos):**
      - `stickman_battle.gif` (`white_bg_to_versa`, 67f, 578.9 KB, **`corner_lum: 255.0 -> 23.9`**, fondo blanco convertido a `#16181D`, peleador izquierdo a `#E86A33` y derecho realzado a `#38BDF8`).
      - `bnha_viendo_de_todo_3.gif` (`dark_cinematic_grade`, 61f, 2,750.2 KB, `corner_lum: 72.9 -> 24.5`).
      - `combat_gods_gif_gif_combat_gods_gif_discover_sha.gif` (`dark_cinematic_grade`, 91f, 7,874.7 KB, `corner_lum: 65.9 -> 24.4`).
- **2. Reproductor cinemático con HUD de VERSA (`app/ui/stickman_loader.py` + `app/ui/text_view.py`):**
  - Se reemplazó el `Canvas` procedural por un reproductor sobre `#16181D` que lee `manifest.json`, reproduce `intro` (~1.2 s) y rota `fights` sin repetir el inmediato anterior entre párrafos ni entre ejecuciones.
  - Encabezado HUD con badge dinámico `RONDA N · Párrafo X de Y`, indicador de `% IA` inicial y leyenda `Oral A VS Técnico B`.
  - Banner animado de veredicto por párrafo (`Veredicto del Juez: Ganaste Versión A/B`, ~0.9 s) sobre la esquina inferior del GIF y sello verde `APROBADO · Versión Final Lista` (~0.9 s) al 100%, seguido del fade-out lento (`400 ms`) hacia el `typewriter`.
  - Fallback limpio con `ProgressRing` si `processed/` está vacío.
- **Validación (sin Ollama):**
  - Backup `backups/checkpoint_v10_40c_canvas/`: verificado (2 archivos).
  - `python scripts/unify_animation_gifs.py`: OK (4 GIFs únicos procesados + `manifest.json`).
  - `python -m py_compile scripts/unify_animation_gifs.py app/ui/stickman_loader.py app/ui/text_view.py`: OK.
  - Prueba headless de carga de `manifest.json`, rotación sin repetición y HUD: `GIF_PLAYER_HUD_AND_ROTATION_OK`.
  - Arranque de escritorio Flet: `FLET_APP_RUNNING_CLEANLY`.


---

---

## v10.40e — Optimización de Fluidez (25–30 FPS), Eliminación Total de Fondos y Recoloreo Naranja/Azul en GIFs
- **Backup de emergencia creado:** `backups/checkpoint_v10_40d_gifs_v1/` (`unify_animation_gifs.py` 12,411 B, `stickman_loader.py` 19,755 B).
- **Archivos modificados:** `scripts/unify_animation_gifs.py`, `app/ui/stickman_loader.py` (ajuste de visor nativo a `400x225`), `app/assets/animations/processed/*`.
- **Archivos intactos (prohibidos):** `app/core/text_humanizer.py`, `app/core/ai_detector.py`, `app/core/post_processor.py`, `app/core/learning_manager.py`, `app/config/learning_data.json`.
- **Cambios realizados:**
  1. **Eliminación total de fondos hacia `#16181D` plano:**
     - En GIFs con fondo blanco (`> 215`): extracción con antialiasing suave y composición directa sobre `#16181D`.
     - En GIFs con fondo oscuro/desierto: cálculo de fondo estático por mediana temporal (`np.median`) + descarte de tonos planos de desierto/cielo + retención por color/luminancia + limpieza morfológica 3×3 y composición sobre `#16181D` plano.
  2. **Recoloreo obligatorio Naranja (`#E86A33`) y Celeste (`#38BDF8`):**
     - Peleador 1 (oscuro en fondo blanco / amarillo-dorado en *Combat Gods* / cuerpo en `intro`) → `#E86A33`.
     - Peleador 2 (azul en fondo blanco / rojo oscuro-negro en *Combat Gods* / ojos brillantes en `intro`) → `#38BDF8` con luminancia elevada.
     - Filos de armas, espadas, estelas y chispas claras preservados en blanco/plateado brillante.
  3. **Fluidez real 25–30 FPS y peso ultraligero (`400x225`, 64 colores, `dither=NONE`, `disposal=2`):**
     - Duraciones normalizadas a `33–40 ms` (nunca `< 30 ms` ni `0 ms` para evitar el freno de 100 ms en Flet/Skia):
       - `descarga.gif` (`intro`): 72f @ `38.1 ms` (~26.2 FPS) | **407.4 KB** | `corner_lum: 57.1 -> 24.0`.
       - `bnha_viendo_de_todo_3.gif`: 61f @ `38.0 ms` (~26.3 FPS) | **192.2 KB** | `corner_lum: 73.9 -> 24.0`.
       - `combat_gods_gif_gif_combat_gods_gif_discover_sha.gif`: 136f @ `33.0 ms` (~30.3 FPS) | **694.6 KB** | `corner_lum: 66.0 -> 24.0`.
       - `stickman_battle.gif`: 133f @ `40.0 ms` (~25.0 FPS) | **304.5 KB** | `corner_lum: 255.0 -> 24.0`.
- **Validación (sin Ollama):**
  - Backup `backups/checkpoint_v10_40d_gifs_v1/`: verificado (2 archivos).
  - `python scripts/unify_animation_gifs.py`: OK (4 GIFs únicos reprocesados, todos con `corner_lum = 24.0` y `< 700 KB`).
  - `python -m py_compile scripts/unify_animation_gifs.py app/ui/stickman_loader.py`: OK.
  - Arranque de escritorio Flet: `FLET_APP_RUNNING_CLEANLY`.


---

---

## v10.40g — Backup `v10.40f` + Generación de GIFs Intermedios de Veredicto por Pelea (Silbatazo y Mano en Alto)
- **Backup de emergencia creado:** `backups/checkpoint_v10_40f_gifs_v3/` (`unify_animation_gifs.py` 14,952 B, `stickman_loader.py` 19,770 B).
- **Archivos modificados:** `scripts/unify_animation_gifs.py`, `app/ui/stickman_loader.py`, `app/assets/animations/processed/manifest.json` + 6 GIFs puente de veredicto.
- **Archivos intactos (prohibidos):** `app/core/text_humanizer.py`, `app/core/ai_detector.py`, `app/core/post_processor.py`, `app/core/learning_manager.py`, `app/config/learning_data.json`.
- **1. Generación de GIFs intermedios de veredicto (`scripts/unify_animation_gifs.py`):**
  - Para cada GIF de pelea procesado, se miden los últimos 5 frames (`y_floor`, `char_h`, `stroke_w`, `head_r`) y se generan dos GIFs puente de 50 frames @ `38 ms` (~1.90 s, `400x225`, `disposal=2`, `loop=0`, 64 colores sin dithering):
    - Tiempo 1 (`0.00–0.55 s`): cross-fade desde el último frame real de la pelea + separación de peleadores + entrada del Juez blanco (sin corona) dando silbatazo con ondas concéntricas expansivas.
    - Tiempo 2 (`0.55–1.55 s`): Juez levanta el brazo del ganador (`A` o `B`) bien en alto + tarjeta `A`/`B` con destellos + perdedor decaído.
    - Tiempo 3 (`1.55–1.90 s`): pausa legible con rebote sutil.
  - **Pares generados y registrados en `manifest.json` (`verdicts`):**
    - `bnha_viendo_de_todo_3.gif` (`y_floor=170`, `char_h=94`): `_verdict_A.gif` (313.6 KB, 50f) y `_verdict_B.gif` (318.1 KB, 50f).
    - `combat_gods_gif_gif_combat_gods_gif_discover_sha.gif` (`y_floor=183`, `char_h=85`): `_verdict_A.gif` (296.6 KB, 50f) y `_verdict_B.gif` (298.7 KB, 50f).
    - `stickman_battle.gif` (`y_floor=210`, `char_h=80`): `_verdict_A.gif` (271.5 KB, 50f) y `_verdict_B.gif` (271.3 KB, 50f).
- **2. Reproducción continua de veredicto (`app/ui/stickman_loader.py`):**
  - Mantiene el límite de máximo 2 peleas por ejecución (`MAX_FIGHTS_PER_RUN = 2`).
  - Al dispararse `trigger_round_verdict(winner="A"|"B")`, empalma al instante `<pelea>_verdict_A/B.gif` durante `1.9 s` junto con el badge discreto en HUD (`Ronda N · Ganó Oral A / Técnico B`, sin tapar personajes), seguido de un fade breve (`200 ms`) hacia la siguiente pelea.
  - Al 100% (`FINAL_VICTORY`), muestra el sello verde `APROBADO · Versión Final Lista` (~1.0 s) sobre el ganador con mano en alto y ejecuta el fade-out lento (`400 ms`) hacia el `typewriter`.
- **Validación (sin Ollama):**
  - Backup `backups/checkpoint_v10_40f_gifs_v3/`: verificado (2 archivos).
  - `python scripts/unify_animation_gifs.py`: OK (3 peleas + 6 GIFs de veredicto + `manifest.json`).
  - `python -m py_compile scripts/unify_animation_gifs.py app/ui/stickman_loader.py`: OK.
  - Verificación headless de resolución de `verdicts` A/B para las 3 peleas: `VERDICT_GIFS_WIRED_OK`.
  - Arranque de escritorio Flet: `FLET_APP_RUNNING_CLEANLY`.


---

---

## v10.40h — Backup `v10.40g` + Limpieza Exhaustiva de 2 Pasadas Anti-Puntos Azules en GIFs
- **Backup de emergencia creado:** `backups/checkpoint_v10_40g_gifs_v4/` (`unify_animation_gifs.py` 30,196 B).
- **Archivos modificados:** `scripts/unify_animation_gifs.py`, `app/assets/animations/processed/*` (4 GIFs base + 6 GIFs puente de veredicto + `manifest.json`).
- **Archivos intactos (prohibidos):** `app/core/text_humanizer.py`, `app/core/ai_detector.py`, `app/core/post_processor.py`, `app/core/learning_manager.py`, `app/config/learning_data.json`, `app/ui/text_view.py`, `app/ui/stickman_loader.py`.
- **Cambios realizados (`scripts/unify_animation_gifs.py`):**
  1. **Pasada 1 (Pre-recoloreo):** Margen perimetral estricto de 8 px forzado a `#16181D`, umbral más estricto en zona superior de cielo/horizonte (`diff > 58`) y para silueta oscura (`lum < 26` y `diff > 24`) descartando sombras semitransparentes del suelo.
  2. **Pasada 2 (Post-recoloreo sobre paleta fija VERSA 64 colores sin dither):**
     - Paleta fija determinista (`_build_versa_palette_image`) con `#16181D` exacto en índice 0 para evitar reintroducción de píxeles azulados al comprimir.
     - Apertura morfológica 3×3 (`_morph_open_3x3`) + etiquetado de componentes conectados RLE (`_connected_components_rle`) sobre la máscara azul eliminando cualquier isla `< 140 px`, sombras planas horizontales al ras del suelo (`< 260 px`) e islas aisladas (`< 260 px`), además de granos naranjas `< 35 px`.
  3. **Regeneración sincronizada de los 6 GIFs de veredicto** (`_verdict_A.gif` y `_verdict_B.gif`) usando la misma paleta fija VERSA sobre los GIFs de pelea ya limpios.
- **Auditoría automática post-guardado (sin Ollama):**
  - `bnha_viendo_de_todo_3.gif` (124.3 KB, 61f @ 38 ms): `blue_removed=2200`, **`residual_blue<140=0`**, `BG=95.8%`, `Orange=1.1%`, `Blue=1.8%`.
  - `combat_gods_gif_gif_combat_gods_gif_discover_sha.gif` (478.3 KB, 136f @ 33 ms): `blue_removed=1909`, **`residual_blue<140=0`**, `BG=88.8%`, `Orange=2.7%`, `Blue=8.5%`.
  - `stickman_battle.gif` (266.1 KB, 133f @ 40 ms): `blue_removed=39`, **`residual_blue<140=0`**, `BG=91.7%`, `Orange=4.0%`, `Blue=0.7%`.
  - `descarga.gif` (`intro`, 229.5 KB, 72f @ 38.1 ms): `BG=76.4%`, `Orange=19.7%`, `Blue=2.0%` (ojos brillantes preservados).
  - `python -m py_compile scripts/unify_animation_gifs.py app/ui/stickman_loader.py`: OK.
  - Arranque de escritorio Flet: `FLET_APP_RUNNING_CLEANLY`.


---

---

## v10.40i — Backup `v10.40h` + Limpieza Quirúrgica "Solo Stickmans" (4 Colores Exactos) y Carrusel Persistente Shuffle-Bag
- **Backup de emergencia creado:** `backups/checkpoint_v10_40h_gifs_v5/` (`unify_animation_gifs.py` 41,100 B, `stickman_loader.py` 25,501 B).
- **Archivos modificados:** `scripts/unify_animation_gifs.py`, `app/ui/stickman_loader.py`, `app/assets/animations/processed/*` (`manifest.json`, `.carousel_state.json`, 4 GIFs base y 6 GIFs de veredicto).
- **Archivos intactos (prohibidos):** `app/core/text_humanizer.py`, `app/core/ai_detector.py`, `app/core/post_processor.py`, `app/core/learning_manager.py`, `app/config/learning_data.json`.
- **1. Limpieza Quirúrgica "Solo Stickmans" (`scripts/unify_animation_gifs.py`):**
  - Aislamiento estricto por color + contraste local (HSV/luminancia): protagonista en `#E86A33`, rivales en `#38BDF8`, armas/destellos en `#F1F5F9` solo cuando `Y > 235`, `S < 20` y a `<= 12 px` de un stickman válido.
  - Filtro geométrico anti-sombras planas (`altura/ancho < 0.30` o `altura < 18 px`), anti-cielo (`18%` superior), anti-bordes (`10 px`) y anti-escombros (`< 160 px`).
  - Cuantización dura sin dither a paleta exacta de **4 colores** (`[#16181D, #E86A33, #38BDF8, #F1F5F9]`) y regeneración de los 6 GIFs de veredicto (`77–86 KB` c/u).
  - **Auditoría post-guardado:**
    - `bnha_viendo_de_todo_3.gif` (61.8 KB, 61f @ 38 ms): `colors=4/4`, `removed_shadows_debris=187`, **`residual_outside=0`**, `BG=97.7%`, `Orange=0.9%`, `Blue=1.2%`.
    - `combat_gods_gif_gif_combat_gods_gif_discover_sha.gif` (166.6 KB, 136f @ 33 ms): `colors=4/4`, `removed_shadows_debris=2827`, **`residual_outside=0`**, `BG=93.0%`, `Orange=2.6%`, `Blue=4.4%`.
    - `stickman_battle.gif` (121.9 KB, 133f @ 40 ms): `colors=3/4`, `removed_shadows_debris=781`, **`residual_outside=0`**, `BG=95.3%`, `Orange=4.0%`, `Blue=0.6%`.
    - `descarga.gif` (`intro`, 70.5 KB, 72f @ 38.1 ms): `colors=4/4`, `removed_shadows_debris=100`, **`residual_outside=0`**, `BG=87.3%`, `Orange=10.8%`, `Blue=1.4%`.
- **2. Carrusel Rotativo Persistente sin caché (`app/ui/stickman_loader.py`):**
  - Mazo barajado persistente (*Shuffle-Bag*) guardado en `app/assets/animations/processed/.carousel_state.json` (`remaining_fights` + `last_fight`), eliminando el tope artificial de 2 peleas.
  - Precarga de `bytes` en RAM + instancia fresca `ft.Image(src=bytes, key=unique)` para evitar caché de Flutter/Flet, y rotación automática cada `4.5 s` en párrafos largos.
- **Validación (sin Ollama):**
  - Prueba unitaria del carrusel (`2 * len(fights) = 6` llamadas incluyendo simulación de reinicio): recorre los 3 GIFs sin repeticiones consecutivas y persiste `.carousel_state.json` (`CAROUSEL_SHUFFLE_BAG_OK`).
  - `python -m py_compile scripts/unify_animation_gifs.py app/ui/stickman_loader.py`: OK.
  - Arranque de escritorio Flet: `FLET_APP_RUNNING_CLEANLY`.


---

---

## v10.41 — Backup PDF + Escáner Forense de Micro-Marcas de IA del Juez y Medidor de Ajuste de Caja en PDF
- **Backup de emergencia creado:** `backups/checkpoint_v10_40_pdf_base/` (`pdf_extractor.py` 40,389 B, `pdf_builder.py` 72,704 B, `pdf_surgical_editor.py` 20,300 B, `pdf_view.py` 82,635 B).
- **Archivos modificados (solo módulo PDF):** `app/core/pdf_extractor.py`, `app/core/pdf_builder.py`, `app/core/pdf_surgical_editor.py`, `app/ui/pdf_view.py`.
- **Archivos intactos (prohibidos):** `app/core/text_humanizer.py`, `app/core/ai_detector.py`, `app/core/post_processor.py`, `app/core/learning_manager.py`, `app/config/learning_data.json`, `app/ui/text_view.py`, `app/ui/stickman_loader.py`.
- **Cambios realizados:**
  1. **Escáner Forense de Micro-Marcas + Geometría de Bloque (`app/core/pdf_extractor.py` + `app/core/pdf_builder.py`):**
     - `extract_structured_pdf()` guarda ahora `line_height_ratio` (desde la separación real de líneas, fallback `1.15`) y `original_line_count` en cada bloque.
     - Se agregó `scan_pdf_ai_micro_marks(pages_data)` (y `apply_pdf_micro_marks_cleanup(pages_data)`) con 4 categorías exactas (`invisible_unicode`, `structural_prompt_leak`, `ai_cliche_lexical`, `broken_punctuation`), desbloqueo selectivo (`has_fixable_micro_marks` + `suggested_micro_clean`) para fugas estructurales/Unicode/puntuación rota sin tocar jamás fórmulas matemáticas puras ni el nombre del alumno.
  2. **Medidor Real de Ajuste de Caja (`app/core/pdf_surgical_editor.py`):**
     - Se expuso `evaluate_block_fit(block_dict, candidate_text, font_family=None)` reutilizando `_find_fitting_textbox_layout()` en memoria (sin escribir en disco), devolviendo `fits`, `status` (`exact` / `shrink` / `overflow`), `fitted_fontsize`, `delta_pt`, `occupancy_pct` y `label`.
  3. **Inspector, Limpieza en 1 Clic y Semáforo en Vivo (`app/ui/pdf_view.py`):**
     - Al cargar un PDF, se ejecuta `scan_pdf_ai_micro_marks()` y se muestra el badge `Micro-marcas detectadas: N` + botón `Limpiar micro-marcas (Juez)` (conservando siempre el original intacto para el toggle `Original vs. Humanizado`).
     - Chips discretos por bloque afectado, botón `Editar igualmente` para desbloqueo manual en sesión de bloques protegidos (con aviso en fórmulas) y semáforo de ajuste en vivo (verde `#10B981`, ámbar `#F59E0B`, rojo `#EF4444`) con debounce de 250 ms al editar manualmente.
- **Validación (sin Ollama):**
  - Backup `backups/checkpoint_v10_40_pdf_base/`: verificado (4 archivos).
  - Prueba determinista sobre `Infografia_1_Sistemas_Ecuaciones_Lineales_Arroyo_Gonzalez_Jose_Samuel.pdf`:
    - `5` micro-marcas estructurales detectadas y corregibles: `ZONA 2` (`p1_b4`), `ZONA 3` (`p1_b19`), `ZONA 4` (`p1_b49`), `REGLA DE ORO` (`p1_b56`) y `Ecuaciones en LaTeX` (`p1_b57`).
    - Nombre del alumno (`p1_b1`) y 30 bloques de fórmulas matemáticas confirmados `protected=True` y `has_fixable_micro_marks=False`.
    - `evaluate_block_fit()` sobre bloque real: texto igual → `exact` (`92% caja · Cabe exacto`), texto más largo → `shrink` (`150% · Ajustará -2.5 pt`), texto 4× → `overflow` (`425% · Desborde: acorta el texto`).
  - `python -m py_compile app/core/pdf_extractor.py app/core/pdf_builder.py app/core/pdf_surgical_editor.py app/ui/pdf_view.py`: OK.
  - Arranque de escritorio Flet: `FLET_APP_RUNNING_CLEANLY`.


---

---

## v10.41b — Hotfix Quirúrgico: Corrección de `_sync_editor_for_active_page` en `PDFHumanizerView`
- **Archivo modificado:** `app/ui/pdf_view.py`.
- **Cambio realizado:**
  - Se reemplazaron las 2 llamadas rotas a `self._render_blocks_for_active_page(...)` (en `_on_clean_micro_marks_click` y `_on_unlock_protected_block`) por el método real `self._sync_editor_for_active_page(...)`.
- **Validación (sin Ollama):**
  - `python -m py_compile app/ui/pdf_view.py`: OK.
  - Auditoría AST de todas las llamadas `self._...()` en `PDFHumanizerView`: `AST_AUDIT_OK (defined=51, missing=0)`.
  - Prueba headless real de `PDFHumanizerView` cargando `Infografia_1_Sistemas_Ecuaciones_Lineales_Arroyo_Gonzalez_Jose_Samuel.pdf` y ejecutando `_on_clean_micro_marks_click`, `_on_unlock_protected_block` y `_on_block_field_change` (`evaluate_block_fit`): `HEADLESS_CALLBACKS_OK` (`0` excepciones, `fit_lbl='139% · Ajustará -2.5 pt'`).
  - Arranque de escritorio Flet: `FLET_APP_RUNNING_CLEANLY`.


---

---

## v10.42 — Upgrade Integral del Editor Quirúrgico de PDFs (Anti-Huecos + Vista Previa en Vivo + Presupuesto Espacial + Blindaje)
- **Backup de emergencia creado:** `backups/checkpoint_v10_41b_pdf/` (`pdf_extractor.py` 41,795 B, `pdf_builder.py` 84,598 B, `pdf_surgical_editor.py` 25,021 B, `pdf_view.py` 91,956 B).
- **Archivos modificados (solo módulo PDF):** `app/core/pdf_extractor.py`, `app/core/pdf_builder.py`, `app/core/pdf_surgical_editor.py`, `app/ui/pdf_view.py`.
- **Archivos intactos (prohibidos):** `app/core/text_humanizer.py`, `app/core/ai_detector.py`, `app/core/post_processor.py`, `app/core/learning_manager.py`, `app/config/learning_data.json`, `app/ui/text_view.py`, `app/ui/stickman_loader.py`.
- **Cambios realizados:**
  1. **Extracción geométrica enriquecida y blindaje (`app/core/pdf_extractor.py`):**
     - Metadatos tipográficos reales por bloque: `is_bold`, `is_italic`, `font_style_class` (`sans`/`serif`/`mono`), `align` (`left`/`center`/`right`/`justify`), `line_height_ratio`, `has_mixed_lead_bold` + `lead_bold_prefix`.
     - Protección automática de texto rotado (`dir != (1, 0)` → `is_rotated=True`, `protected=True`, `protection_reason="Texto rotado / etiqueta de gráfica"`).
     - Detección de PDF escaneado / texto en curvas (`is_scanned_or_outlined`).
  2. **Motor tipográfico anti-huecos, vista previa en memoria y proporción de imágenes (`app/core/pdf_surgical_editor.py`):**
     - `_resolve_metric_font()` + `_FONT_BUFFER_CACHE` (mapeo automático `sans`→Segoe UI/Calibri, `serif`→Georgia/Constantia, `mono`→Consolas).
     - Centrado vertical anti-huecos en `_find_fitting_textbox_layout()` cuando `spare_h > 3.0 pt` en bloques de 1–4 líneas + respeto a `align` (`JUSTIFY` incluido) y `lineheight`.
     - `render_single_page_surgical_preview_b64()`: renderiza solo la página activa en memoria (cero escrituras en disco) con marco naranja `#E86A33` en `active_block_bbox`.
     - `replace_page_image_preserve_aspect()`: ajusta imágenes de reemplazo con Pillow (sin EXIF) a la relación de aspecto del destino sin deformarlas.
  3. **Presupuesto espacial y respeto a ediciones manuales (`app/core/pdf_builder.py`):**
     - Inyección de presupuesto espacial (`[88%, 110%]` caracteres y `original_line_count`) en prompts de `humanize_single_pdf_block()` y `humanize_pdf_pages_batched()`.
     - Exclusión estricta de bloques `user_edited=True` en `_is_block_eligible_for_humanization()` (Modo 1 y Modo 2).
  4. **Experiencia visual en vivo y layout estático (`app/ui/pdf_view.py`):**
     - Banner ámbar `scanned_pdf_banner` para PDFs escaneados/curvas.
     - Scroll independiente (`blocks_editor_container.height=540`) manteniendo fijo el visor izquierdo (`height=500`).
     - Vista previa quirúrgica en vivo en memoria (`self._raw_pdf_bytes`, debounce `350 ms` al editar, inmediato al enfocar tarjeta, limpiar micro-marcas, restaurar bloque o reemplazar imagen) con resaltado naranja de la caja activa.
     - Botón `Restaurar` por bloque modificado y badge `"Editado manualmente (protegido del Juez)"` (`user_edited=True`).
- **Validación (sin Ollama):**
  - Backup `backups/checkpoint_v10_41b_pdf/`: verificado (4 archivos).
  - Suite determinista sobre `Infografia_1_Sistemas_Ecuaciones_Lineales_Arroyo_Gonzalez_Jose_Samuel.pdf`:
    - `META_OK | blocks=57 | rotated=0 | font_classes=['sans', 'serif']`.
    - `PREVIEW_OK | elapsed=0.387s | png_kb=170.6` (`< 0.5 s`, cero escrituras en disco).
    - `ANTI_HUECOS_OK | orig_y0=100.0 -> centered_y0=120.0`.
    - `USER_EDITED_PROTECTION_OK` y `SCANNED_DETECTION_OK`.
    - Auditoría AST de `PDFHumanizerView`: `AST_AUDIT_OK (defined=55, missing=0)`.
  - `python -m py_compile app/core/pdf_extractor.py app/core/pdf_builder.py app/core/pdf_surgical_editor.py app/ui/pdf_view.py`: OK.
  - Arranque de escritorio Flet: `FLET_APP_RUNNING_CLEANLY`.


---

---

## v10.43 — Optimización de Velocidad PDF, Vista Previa Instantánea en 2 Capas y Layout Compacto "Cero Scroll Global"
- **Backup de emergencia creado:** `backups/checkpoint_v10_42_pdf/` (`pdf_builder.py` 86,200 B, `pdf_surgical_editor.py` 41,019 B, `pdf_view.py` 98,599 B).
- **Archivos modificados (solo módulo PDF):** `app/core/pdf_builder.py`, `app/core/pdf_surgical_editor.py`, `app/ui/pdf_view.py`.
- **Archivos intactos (prohibidos):** `app/core/text_humanizer.py`, `app/core/ai_detector.py`, `app/core/post_processor.py`, `app/core/learning_manager.py`, `app/config/learning_data.json`, `app/ui/text_view.py`, `app/ui/stickman_loader.py`.
- **Cambios realizados:**
  1. **Velocidad sin pérdida de calidad (`app/core/pdf_builder.py`):**
     - Pre-limpieza determinista gratuita antes de Ollama en `Modo 2 (judge_surgical)`: aplica `suggested_micro_clean` + `sanitize_final_ai_micro_marks()` + puntuación; si queda `< 45% IA` y `0` clichés, guarda directamente y omite Ollama.
     - Prioridad "Página Activa Primero" (`priority_page_idx` + callback `on_page_done`) para actualizar la página visible al instante mientras el resto continúa.
     - `_compute_dynamic_num_ctx()` ajustado a `[512, 1024]` (`1280` solo `> 220` pal.), `num_predict = max(28, int(palabras * 1.25) + 10)` y batching inteligente solo para 2–3 bloques cortos (`<= 140` pal. totales).
  2. **Vista previa quirúrgica instantánea en 2 capas (`app/core/pdf_surgical_editor.py` + `app/ui/pdf_view.py`):**
     - Capa 1 (`render_single_page_surgical_image`): render base cacheable por página en `self._page_preview_cache`.
     - Capa 2 (`draw_active_bbox_overlay_b64`): dibuja el marco naranja `#E86A33` con Pillow sobre el RGB decodificado en caché sin volver a abrir PyMuPDF (`~24 ms`).
     - Invalidación por página al editar (debounce `400 ms`), limpiar micro-marcas, restaurar bloque, reemplazar imagen o terminar página.
  3. **Layout compacto "Cero Scroll Global" (`app/ui/pdf_view.py`):**
     - Unificación de Pasos 1–3 en barra superior compacta de 2 filas (`Solo Juez (Rápido)` por defecto + contador en `Limpiar micro-marcas (N)` + exportación en línea).
     - Workspace estático 50%/50% (`expand=True`): visor izquierdo fijo expandido y lista derecha de bloques con scroll estrictamente interno.
- **Validación (sin Ollama):**
  - Backup `backups/checkpoint_v10_42_pdf/`: verificado (3 archivos).
  - Benchmark determinista sobre `Infografia_1_Sistemas_Ecuaciones_Lineales_Arroyo_Gonzalez_Jose_Samuel.pdf`:
    - `PRECLEAN_M2_OK | local_resolved=1 | skipped_blocks=55 | llm_flagged_calls=3`.
    - `BENCHMARK_OK | cold_render=353.1ms | focus_1=23.8ms | focus_2=24.6ms` (`< 50 ms`).
    - Auditoría AST de `PDFHumanizerView`: `AST_AUDIT_OK (defined=55, missing=0)`.
  - `python -m py_compile app/core/pdf_builder.py app/core/pdf_surgical_editor.py app/ui/pdf_view.py`: OK.
  - Arranque de escritorio Flet: `FLET_APP_RUNNING_CLEANLY`.


---

---

## v10.44 — Bloque 1 (4 Fixes de Velocidad y Calidad PDF) + Bloque 2 (Clasificador Inteligente de Tipo de PDF A/B/C/D)
- **Backup de emergencia creado:** `backups/checkpoint_v10_43_pdf/` (`pdf_builder.py` 87,952 B, `pdf_extractor.py` 46,456 B, `pdf_surgical_editor.py` 42,704 B, `pdf_view.py` 99,405 B).
- **Archivos modificados (solo módulo PDF):** `app/core/pdf_extractor.py`, `app/core/pdf_builder.py`, `app/core/pdf_surgical_editor.py`, `app/ui/pdf_view.py`.
- **Archivos intactos (prohibidos):** `app/core/text_humanizer.py`, `app/core/ai_detector.py`, `app/core/post_processor.py`, `app/core/learning_manager.py`, `app/config/learning_data.json`, `app/ui/text_view.py`, `app/ui/stickman_loader.py`.
- **Cambios realizados:**
  1. **Bloque 1 — 4 Fixes del motor PDF:**
     - **Fix 1 (`app/core/pdf_builder.py`):** Eliminado el bucle `for retry_idx in range(2):` en `humanize_pdf_pages_batched()` y fijado `max_retries=0` en `_call_ollama_strict()` (máximo 1 intento estricto por bloque; si no mejora, conserva el original limpio).
     - **Fix 2 (`app/core/pdf_builder.py` + `app/core/pdf_surgical_editor.py`):** Ampliado `_MICRO_STRUCTURAL_PATTERNS` y `scan_pdf_ai_micro_marks()` con etiquetas robóticas de pie/autoría impresa (`Nombre Impreso:`, `Nombre del alumno:`, `Elaborado por:`, `Autor:`, `Presentado por:`) y reforzado `ZONA \d+` (`•`/`·`). Si el nombre al pie duplica el `Alumno:` de cabecera, se elimina por completo (`remove_block=True` soportado también en `apply_surgical_edits_to_pdf()`), manteniendo `Alumno:` de cabecera protegido.
     - **Fix 3 (`app/core/pdf_extractor.py`):** Añadido `_split_wide_blocks_by_horizontal_gap(gap_pt=35.0)` antes de `_sort_blocks_by_columns()` para dividir bloques anchos que comparten banda vertical `y` con un hueco horizontal `> 35.0 pt`, separando encabezados paralelos y pies independientes con sus `bbox` recortados.
     - **Fix 4 (`app/core/pdf_builder.py`):** Elevado el piso de `num_predict` a `max(64, int(palabras * 1.8) + 20)` y flexibilizada la validación en `_validate_pdf_cand()` y `_has_hallucinated_numbers_or_coords()` para bloques cortos (`<= 22` pal.), permitiendo expansiones naturales (ej. `"1ª ec."` → `"primera ecuación"`) siempre que `evaluate_block_fit()` no reporte `overflow`.
  2. **Bloque 2 — Clasificador inteligente de tipo de PDF (`app/core/pdf_extractor.py` + `app/ui/pdf_view.py`):**
     - Implementada `classify_pdf_document(doc, pages_data) -> dict` reutilizando `doc` abierto (5 señales: fuentes limpias sin prefijo `+`, densidad de `drawings`, proporción editables/protegidos, imágenes raster y relación de aspecto `h/w`) para clasificar en `Tipo A` (`academico_texto`), `Tipo B` (`presentacion_diseno`), `Tipo C` (`infografia_latex`) o `Tipo D` (`infografia_canva`).
     - Integrada en `_read_pdf_off_main_thread()` y mostrada en un chip discreto (`pdf_classification_chip`, cero emojis) en la barra superior de `PDF / Canva`.
- **Validación (sin Ollama):**
  - Backup `backups/checkpoint_v10_43_pdf/`: verificado (4 archivos).
  - Suite determinista sobre `Infografia_1_Sistemas_Ecuaciones_Lineales_Arroyo_Gonzalez_Jose_Samuel.pdf`:
    - `EXTRACT_MS=43.0 | TOTAL_BLOCKS=61 | EDITABLE=2 | PROTECTED=59`.
    - `FIX3_SPLIT_OK`: `p1_b19 [61.2, 611.0, 379.9, 632.6]` (`INTERPRETACIÓN GEOMÉTRICA / GRÁFICA`) separado de `p1_b20 [464.4, 611.0, 717.4, 632.6]` (`CLASIFICACIÓN Y MÉTODOS DE SOLUCIÓN`); `p1_b61` (`Fuentes:...`) separado de `p1_b60` (`Nombre Impreso:...`).
    - `FIX2_MICRO_OK`: `total_marks=6 | cleaned=6 | nombre_imp_suggested='' | remove_block=True` (con `Alumno:` de cabecera intacto).
    - `CLASSIFIER`: `infografia_latex` (`Tipo C · Infografía LaTeX/TikZ`), `conf=0.98`, **`elapsed_ms=4.7 ms`** (`< 100 ms`), `drawings=91.0 (alta)`, `aspect=1.733`, `latex_fonts=['Cmb10', 'Cmex10', 'Cmmi10', 'Cmr10', 'Cmsy10']`.
    - `FIX1_FIX4_MOCK_OK`: `calls=1`, `max_retries=[0]`, `num_predict=64`, expansión ordinal `"1ª ec."` → `"primera ecuación"` aprobada.
    - Auditoría AST de `PDFHumanizerView`: `AST_AUDIT_OK (0 missing self._* methods, checked 55 methods)`.
  - `python -m py_compile app/core/pdf_extractor.py app/core/pdf_builder.py app/core/pdf_surgical_editor.py app/ui/pdf_view.py`: `PY_COMPILE_OK`.
  - Arranque de escritorio Flet: `FLET_APP_RUNNING_CLEANLY`.


---

---

## v10.45 — Bloque 3 (Extractor de Regiones Preservables con `clip=rect` + Humanizador por Lotes Chicos Tipo C)
- **Backup de emergencia creado:** `backups/checkpoint_v10_44_pdf/` (`pdf_builder.py` 90,059 B, `pdf_extractor.py` 63,207 B, `pdf_surgical_editor.py` 43,369 B, `pdf_view.py` 102,094 B).
- **Archivos modificados (solo módulo PDF):** `app/core/pdf_extractor.py`, `app/core/pdf_builder.py`, `app/ui/pdf_view.py`.
- **Archivos intactos (prohibidos):** `app/core/text_humanizer.py`, `app/core/ai_detector.py`, `app/core/post_processor.py`, `app/core/learning_manager.py`, `app/config/learning_data.json`, `app/ui/text_view.py`, `app/ui/stickman_loader.py`.
- **Cambios realizados:**
  1. **Extractor de regiones preservables (`app/core/pdf_extractor.py`):**
     - Implementada `extract_preservable_regions(doc, pages_data) -> dict` reutilizando `doc` abierto (clustering espacial `~24 pt` de `page.get_drawings()`, exclusión de micro-recuadros Bento `items == 8`, divisores horizontales y fondos, expansión segura `+6 pt` sin invadir prosa vecina) devolviendo `id`, `kind` (`chart` | `formula_zone` | `image`), `rect`, `width` y `height`.
     - Implementado `render_clipped_region_png_b64(doc, page_num, rect, zoom=2.0) -> str` usando `page.get_pixmap(clip=fitz.Rect(rect), matrix=fitz.Matrix(zoom, zoom))` con liberación garantizada de `pix` en `finally`.
  2. **Humanizador por lotes chicos para Tipo C (`app/core/pdf_builder.py`):**
     - Implementados `build_type_c_small_batches()` y `humanize_type_c_in_small_batches()` (máximo `3–4` bloques y `<= 150` palabras por lote, pre-limpieza determinista de micro-marcas, `max_retries=0`, 1 intento por lote, presupuesto espacial aproximado y conservación segura del texto limpio ante fallos/vacíos del LLM).
  3. **Acción visible Tipo C en UI (`app/ui/pdf_view.py`):**
     - Cuando el clasificador detecta `Tipo C` (`infografia_latex`), el chip muestra el conteo de regiones preservables (gráficas y zonas de fórmulas) y lotes listos, junto con el botón `Preparar lotes Tipo C` (ejecución en segundo plano con progreso y `Cancelar`, sin romper el layout sin scroll global).
- **Validación (sin Ollama):**
  - Backup `backups/checkpoint_v10_44_pdf/`: verificado (4 archivos).
  - Prueba determinista sobre `Infografia_1_Sistemas_Ecuaciones_Lineales_Arroyo_Gonzalez_Jose_Samuel.pdf`:
    - `REGIONS_SUMMARY`: `20` regiones (`1` `chart`: `p1_reg1 (55.2, 605.0, 405.6, 862.8)` `350.4x257.8`, `19` `formula_zone`, `0` `image`) en **`13.61 ms`**.
    - `CLIP_PNG_OK`: `p1_reg1` renderizado a `2.0x` (`40.4 KB` PNG válido).
    - `TYPE_C_REAL_MOCK_OK`: `1` lote (`4` bloques, `48` pal.), `6` micro-marcas limpiadas, `1` llamada mock (0 reintentos).
    - `TYPE_C_SYNTH_MULTIBATCH_OK`: `11` bloques divididos en `3` lotes chicos (`4+4+3` bloques, `<= 64` pal./lote), `3` llamadas mock, pre-limpieza preservada ante fallo vacío.
    - Auditoría AST de `PDFHumanizerView`: `AST_AUDIT_OK (0 missing self._* methods, checked 57 methods)`.
  - `python -m py_compile app/core/pdf_extractor.py app/core/pdf_builder.py app/core/pdf_surgical_editor.py app/ui/pdf_view.py`: `PY_COMPILE_OK`.
  - Arranque de escritorio Flet: `FLET_APP_RUNNING_CLEANLY`.


---

---

## v10.45b — Simplificación de UI en `pdf_view.py` y Flujo Unificado `Preparar infografía` (`Tipo C` / `Tipo D`)
- **Backup de emergencia creado:** `backups/checkpoint_v10_45_pdf/` (`pdf_builder.py` 103,423 B, `pdf_extractor.py` 73,816 B, `pdf_surgical_editor.py` 43,369 B, `pdf_view.py` 109,334 B).
- **Archivos modificados:** `app/core/pdf_builder.py`, `app/ui/pdf_view.py`.
- **Archivos intactos (no tocados):** `app/core/pdf_extractor.py`, `app/core/pdf_surgical_editor.py`, `app/core/text_humanizer.py`, `app/core/ai_detector.py`, `app/core/post_processor.py`, `app/core/learning_manager.py`, `app/config/learning_data.json`, `app/ui/text_view.py`, `app/ui/stickman_loader.py`.
- **Cambios realizados:**
  1. **Flujo unificado para infografías (`Tipo C` / `Tipo D`):**
     - `build_type_c_small_batches()` y `humanize_type_c_in_small_batches()` (`app/core/pdf_builder.py`) ahora aceptan `processing_mode` (`judge_surgical` / `humanize_all`) para respetar la selección de `Solo Juez` vs `Humanizar Todo`.
     - En `app/ui/pdf_view.py`: botón principal **`Preparar infografía`** (activo en `Tipo C` y `Tipo D`) que encadena en orden en segundo plano (`_run_unified_infographic_pipeline`) con un solo progreso y `Cancelar`: Paso 1 limpieza de micro-marcas → Paso 2 extracción de regiones preservables → Paso 3 humanización por lotes chicos.
     - Eliminadas referencias internas de versión en textos visibles al usuario (`"Listo: N región(es) preservada(s) y M bloque(s) humanizados."`), conservando **`Limpiar micro-marcas (N)`** como acción rápida independiente sin Ollama.
  2. **Cabecera superior más compacta (`app/ui/pdf_view.py`):**
     - Reducido padding/espaciado vertical de `top_toolbar_card` (`vertical=5`, `spacing=4`) para ceder más altura al visor de página y tarjetas de bloques.
     - Una sola fila clara de exportación (`PDF Quirúrgico` / `Canva .pptx` / `Canva .csv` + `Exportar`), manteniendo `Abrir archivo` y `Abrir carpeta` ocultos hasta que exista una exportación reciente y retirando texto redundante de la barra superior.
- **Validación (sin Ollama):**
  - Backup `backups/checkpoint_v10_45_pdf/`: verificado (4 archivos).
  - `python -m py_compile app/core/pdf_builder.py app/ui/pdf_view.py`: `PY_COMPILE_OK`.
  - Prueba determinista sobre `PDFHumanizerView` + `Infografia_1_Sistemas_Ecuaciones_Lineales_Arroyo_Gonzalez_Jose_Samuel.pdf` (mock LLM):
    - `UNIFIED_FLOW_OK: step1_cleaned=6 | regions=20 | batches=1 | llm_calls=1 | chip_text='20 región(es) preservables (1 gráfica(s), 19 zona(s) de fórmulas) · 1 lote(s) listos'` (orden Paso 1/3 → 2/3 → 3/3 verificado, 0 referencias internas `v10.*`).
    - Auditoría AST de `PDFHumanizerView`: `AST_AUDIT_OK (0 missing self._* methods, checked 58 methods)`.
  - Arranque de escritorio Flet: `FLET_APP_RUNNING_CLEANLY`.


---

---

## v10.45c — Progresión Secuencial de Botón Principal (`main_action_btn`) y Limpieza de Controles en `pdf_view.py`
- **Backup de emergencia creado:** `backups/checkpoint_v10_45b_pdf/` (`pdf_view.py` 110,867 B, `pdf_builder.py` 104,318 B).
- **Archivos modificados:** `app/ui/pdf_view.py`.
- **Archivos intactos (no tocados):** `app/core/pdf_builder.py`, `app/core/pdf_extractor.py`, `app/core/pdf_surgical_editor.py`, `app/core/text_humanizer.py`, `app/core/ai_detector.py`, `app/core/post_processor.py`, `app/core/learning_manager.py`, `app/config/learning_data.json`, `app/ui/text_view.py`, `app/ui/stickman_loader.py`.
- **Cambios realizados:**
  1. **Botón principal secuencial (`main_action_btn`) + botón secundario `Repetir`:**
     - Reemplazados los 3 botones principales competidores (`Humanizar PDF ahora`, `Limpiar micro-marcas (N)` y `Preparar infografía`) por un único botón progresivo (`main_action_btn`) sincronizado por `_workflow_state` y `_sync_main_action_button()`:
       - `CLEAN_MARKS` (`N > 0` marcas pendientes): **`Limpiar marcas (N)`** → limpia sin Ollama y avanza a `HUMANIZE`.
       - `HUMANIZE`: **`Preparar y humanizar`** (Tipo C / D) o **`Humanizar PDF`** (Tipo A / B) → avanza al siguiente estado al finalizar.
       - `REBUILD_READY` (Tipo C / D tras humanizar): **`Preparar reconstrucción`** → empaqueta regiones preservables + bloques limpios en `_rebuild_package` y avanza a `READY_TO_EXPORT`.
       - `READY_TO_EXPORT`: destaca **`Exportar`** en verde y muestra **`Repetir`** para volver a `HUMANIZE` si se desea reintentar.
  2. **Interfaz más limpia:** Eliminado el botón duplicado dentro del chip de clasificación; conservados todos los selectores compactos (`Solo Juez` / `Humanizar Todo`, `Modo`, `Nivel`, `Metadatos`, `Escudo`, `APA 7`) y el layout 50%/50% sin scroll global.
- **Validación (sin Ollama):**
  - Backup `backups/checkpoint_v10_45b_pdf/`: verificado (2 archivos).
  - `python -m py_compile app/ui/pdf_view.py`: `PY_COMPILE_OK`.
  - Prueba determinista de progresión secuencial sobre `PDFHumanizerView` (`Infografia_1_Sistemas_Ecuaciones_Lineales_Arroyo_Gonzalez_Jose_Samuel.pdf`):
    - `STATE_PROGRESSION_OK`: `'Limpiar marcas (6)'` → `'Preparar y humanizar'` → `'Preparar reconstrucción'` → `READY_TO_EXPORT` → `Repetir OK` | `Tipo A='Humanizar PDF'`.
    - Auditoría AST de `PDFHumanizerView`: `AST_AUDIT_OK (0 missing self._* methods, checked 63 methods)`.
  - Arranque de escritorio Flet: `FLET_APP_RUNNING_CLEANLY`.


---

---

## v10.46 — Ensamblador Editorial con Plantillas `C1`/`D1` (PyMuPDF) y Comparador `Original vs. Reconstruido`
- **Backup de emergencia creado:** `backups/checkpoint_v10_45c_pdf/` (`pdf_builder.py` 104,318 B, `pdf_extractor.py` 73,816 B, `pdf_surgical_editor.py` 43,369 B, `pdf_view.py` 117,652 B).
- **Archivos modificados (solo módulo PDF, cero `fpdf2`):** `app/core/pdf_builder.py`, `app/ui/pdf_view.py`.
- **Archivos intactos (prohibidos):** `app/core/text_humanizer.py`, `app/core/ai_detector.py`, `app/core/post_processor.py`, `app/core/learning_manager.py`, `app/config/learning_data.json`, `app/ui/text_view.py`, `app/ui/stickman_loader.py`.
- **Cambios realizados:**
  1. **Eliminador final de estética IA (`app/core/pdf_builder.py`):**
     - Implementada `strip_ai_aesthetic_artifacts(text, is_title=False) -> str` para purga residual pre-ensamblado de etiquetas estructurales (`ZONA \d+`, `REGLA DE ORO:`, `PARTE \d+`, `PÁGINA \d+`, `BLOQUE \d+`, `Ecuaciones en LaTeX`), pies robóticos (`Nombre Impreso:`, `Nombre del alumno:`, `Elaborado por:`, `Autor:`, `Presentado por:`), Unicode invisible, guiones largos sueltos y puntuación huérfana, preservando intactas las fórmulas matemáticas puras.
  2. **Ensamblador puro PyMuPDF con Plantillas `C1` y `D1` (`app/core/pdf_builder.py`):**
     - Implementada `rebuild_infographic_with_template(source_pdf_bytes, pages_data, preserved_regions, template_id="C1", output_pdf_path=None, clean_metadata=True) -> dict` con resolución tipográfica segura en Windows (`app/assets/fonts/cmunrm.ttf` si existe → `Constantia`/`Georgia`/`Segoe UI`/`Calibri` TTF nativos → `helv`/`hebo`).
     - **Plantilla `C1`:** Lienzo editorial limpio con márgenes de `48 pt`, cero micro-recuadros Bento, regiones vectoriales (`chart` y `formula_zone`) colocadas con `dest_page.show_pdf_page(target_rect, src_doc, page_idx, clip=fitz.Rect(rect))` con escalado proporcional y paginación automática + texto en orden de lectura con auto-ajuste sin encimados.
     - **Plantilla `D1`:** Diseño editorial abierto en 2 columnas limpias omitiendo `drawings` de micro-recuadros Bento y conservando imágenes/gráficas con proporción intacta.
     - Limpieza obligatoria de metadatos (`0 Info + 0 XMP`) al generar el documento final.
  3. **Selector `C1`/`D1` y Comparador `Original vs. Reconstruido` (`app/ui/pdf_view.py`):**
     - Añadido `template_selector` (`Plantilla C1 (Técnica con gráficas)` / `Plantilla D1 (Editorial limpia)`) para documentos `Tipo C` / `Tipo D`.
     - Añadido `preview_compare_selector` (`Original` / `Reconstruido`) sobre el visor izquierdo con navegación por páginas reconstruidas, actualización instantánea al cambiar `C1` ↔ `D1`, y exportación directa del PDF reconstruido limpio (`0 Info + 0 XMP`).
- **Validación (sin Ollama):**
  - Backup `backups/checkpoint_v10_45c_pdf/`: verificado (4 archivos).
  - Prueba determinista sobre `Infografia_1_Sistemas_Ecuaciones_Lineales_Arroyo_Gonzalez_Jose_Samuel.pdf`:
    - `C1_REBUILD_OK`: `4` páginas, `20` regiones vectoriales colocadas vía `show_pdf_page`, `19` bloques de texto limpios (`0` apariciones de `ZONA 2`, `REGLA DE ORO:`, `Ecuaciones en LaTeX` o `Nombre Impreso:`), `537.1 KB`, `320.4 ms`, `0 Info + 0 XMP`.
    - `D1_REBUILD_OK`: `3` páginas en 2 columnas limpias, `1` región gráfica, `60` bloques de texto limpios, `213.6 ms`.
    - `UI_COMPARATOR_OK`: flujo completo en `PDFHumanizerView` (`Limpiar marcas` → `Preparar reconstrucción` → comparador `Reconstruido` ↔ `Original` → cambio `C1` → `D1` sin excepciones).
    - Auditoría AST de `PDFHumanizerView`: `AST_AUDIT_OK (0 missing self._* methods, checked 66 methods)`.
  - `python -m py_compile app/core/pdf_extractor.py app/core/pdf_builder.py app/core/pdf_surgical_editor.py app/ui/pdf_view.py`: `PY_COMPILE_OK`.
  - Arranque de escritorio Flet: `FLET_APP_RUNNING_CLEANLY`.


---

---

## Grupo A (`v10.46a`) — Reconstrucción Limpia de Párrafos y Blindaje de Fuentes en `pdf_extractor.py`
- **Backup de emergencia creado:** `backups/checkpoint_grupo_a_pdf/` (`pdf_extractor.py` 73,816 B).
- **Archivo modificado:** `app/core/pdf_extractor.py`.
- **Archivos intactos (prohibidos):** `app/core/text_humanizer.py`, `app/core/ai_detector.py`, `app/core/post_processor.py`, `app/core/learning_manager.py`, `app/config/learning_data.json`, `app/ui/text_view.py`, `app/ui/stickman_loader.py`.
- **Cambios realizados:**
  1. **Reconstrucción de párrafos sin romper estructura (`_starts_as_sentence_continuation`, `_join_continuation_text`, `_merge_split_sentence_blocks`, `_merge_cross_page_paragraphs`):**
     - Unión intra-página e inter-página (`página N` → `página N+1`) de fragmentos que continúan una misma oración o párrafo, conservando intactos títulos, encabezados cortos (`_is_heading_like_pre_block`), índices con puntillado, numeraciones y viñetas.
     - Reconocimiento de continuaciones antes de siglas, acrónimos y nombres propios en mayúscula (`OMS`, `Humanos`, `Cyril`) sin añadir puntos finales a fragmentos abiertos (`ends_mid_sentence`) y conservando `0` bloques perdidos (el bloque continuado en página siguiente queda vinculado con `merged_into_prev_page=True`).
  2. **Blindaje de fuentes Computer Modern y caracteres de sustitución:**
     - Detección por span de fuentes Computer Modern (`cmr`, `cmmi`, `cmsy`, `cmex`, `cmb`, limpiando prefijo `ABCDE+`): bloques predominantes marcados con `is_cm_math_font=True`, `protected=True`, `protection_reason="Fuente matemática Computer Modern"`.
     - Detección de caracteres de sustitución anómalos en español (`_ANOMALOUS_SUBST_CHAR_RE`, ej. `¶` dentro de palabras o `\ufffd`): marcados con `has_anomalous_subst_chars=True`, `protected=True`, `protection_reason="Caracteres de sustitución anómalos"`.
  3. **Reglas previas intactas:** Se mantiene intacto `_split_wide_blocks_by_horizontal_gap(gap_pt=35.0)` y las reglas de micro-marcas operativas.
- **Validación (sin Ollama):**
  - Backup `backups/checkpoint_grupo_a_pdf/`: verificado.
  - Pruebas unitarias (`UNIT_MERGE_AND_SUBST_OK`): fusión ante `OMS`, `Humanos`, `Cyril` preservando títulos, sin añadir puntos a media frase, y detección de `¶` anómalo.
  - Prueba en prosa larga (`ensayo TICS.pdf`, `37` páginas): `total_blocks=191`, `editable=168`, `protected=23`, `13` uniones limpias entre páginas, `0` bloques perdidos y `0` términos inventados.
  - Prueba Computer Modern + split horizontal (`Infografia_1_Sistemas_Ecuaciones_Lineales_Arroyo_Gonzalez_Jose_Samuel.pdf`): `21/64` bloques Computer Modern protegidos y split `gap > 35 pt` preservado (`CM_SHIELD_AND_GAP_OK`).
  - `python -m py_compile app/core/pdf_extractor.py`: `PY_COMPILE_OK`.
  - Arranque de escritorio Flet: `FLET_APP_RUNNING_CLEANLY`.


---

---

## Grupo C (`v10.46c`) — Delegación a `TextHumanizerEngine`, Rango de Páginas, Estimación/Cancelación e Interruptor `Beta (C1/D1)`
- **Backup de emergencia creado:** `backups/checkpoint_grupo_c_pdf/` (`pdf_builder.py` 126,994 B, `pdf_view.py` 124,969 B).
- **Archivos modificados:** `app/core/pdf_builder.py`, `app/ui/pdf_view.py`.
- **Archivos intactos (prohibidos):** `app/core/text_humanizer.py`, `app/core/ai_detector.py`, `app/core/post_processor.py`, `app/core/learning_manager.py`, `app/config/learning_data.json`, `app/ui/text_view.py`, `app/ui/stickman_loader.py`.
- **Cambios realizados:**
  1. **Delegación a `TextHumanizerEngine`, rango de páginas y ETA (`app/core/pdf_builder.py`):**
     - Añadida instancia compartida `_get_shared_text_humanizer_engine()` usada en `humanize_pdf_pages_batched(use_shared_engine=True)` para delegar bloques de prosa validados a `TextHumanizerEngine` (respetando modalidad, intensidad, términos protegidos, APA 7, citas inline y presupuesto espacial, sin duplicar prompts ni reintentos `range(2)`).
     - Añadido filtrado por rango `start_page` / `end_page` (base 1 inclusivo) y cancelación cooperativa con conservación de progreso parcial (`partial_results_preserved`).
     - Añadida `estimate_pdf_humanize_seconds()` con estimación realista conservadora basada en bloques/palabras elegibles dentro del rango.
  2. **Controles compactos de rango, ETA e interruptor `Beta (C1/D1)` (`app/ui/pdf_view.py`):**
     - Añadidos `Desde pág.` (`range_start_field`), `Hasta pág.` (`range_end_field`) y etiqueta `eta_estimate_text` actualizada al cargar y al cambiar el rango, además de mostrar el estimado al iniciar el proceso.
     - Añadido interruptor `Beta (C1/D1)` (`beta_templates_switch`) **apagado por defecto**: mantiene ocultas/desactivadas las plantillas `C1`/`D1` priorizando la edición quirúrgica y exportación estándar en el flujo normal, y las habilita únicamente si el usuario activa el interruptor.
- **Validación (sin Ollama):**
  - Backup `backups/checkpoint_grupo_c_pdf/`: verificado (2 archivos).
  - Prueba determinista (`ETA_OK`, `RANGE_AND_PARTIAL_CANCEL_OK`, `BETA_SWITCH_OK`):
    - `estimate_pdf_humanize_seconds`: `full=~11 s (4 bloq)` vs `range_2_3=~5 s (2 bloq)`.
    - Rango `[2, 3]` + cancelación tras bloque 1: `calls=1`, `modified=1`, `partial_preserved=True`, páginas `1` y `4` intactas y página `2` conservada.
    - Interruptor `Beta (C1/D1)`: `default=False` (`template_selector.visible=False`), al activarlo `template_selector.visible=True`.
    - Auditoría AST de `PDFHumanizerView`: `AST_AUDIT_OK (0 missing self._* methods, checked 71 methods)`.
  - `python -m py_compile app/core/pdf_builder.py app/ui/pdf_view.py`: `PY_COMPILE_OK`.
  - Arranque de escritorio Flet: `FLET_APP_RUNNING_CLEANLY`.

---

## Grupo D (`v1.0-candidate` — 2026-12-12) — Limpieza de Fábrica, Exclusiones de Build, Build Candidato y Prueba Limpia
- **Respaldo de seguridad creado:** `backups/checkpoint_grupo_d_pre/` (`19` archivos: configs, logs, motores y vistas previas a la limpieza).
- **Estado de fábrica y privacidad:**
  - `app/config/learning_data.json` reiniciado a estado limpio (`ollama_model: "qwen2.5:3b"`, `modelo_destilacion: "qwen2.5:3b"`, `debug_telemetry_enabled: false`, `total_tests_recorded: 0`, `feedback_history: []`, `paragraph_feedback_history: []`, `ejemplos_humanos_reales: []`, `ZeroGPT.detector_calibration_bias: 10.0`).
  - Eliminado `app/config/learning_data.backup.json` y limpiados `history.json` (`[]`), `draft_autosave.json`, `human_reference_examples.json`, `user_presets.json` y `app/logs/`.
  - Creada carpeta `app/assets/fonts/` (con `README.txt`) y verificado `0` PDFs personales/de terceros en los assets empaquetados.
- **Exclusiones de build y modelo base público (`qwen2.5:3b`):**
  - Actualizados valores por defecto a `qwen2.5:3b` con mensaje claro en español cuando Ollama no está instalado o activo (`app/core/learning_manager.py`, `app/core/text_humanizer.py`, `app/core/pdf_builder.py`, `app/ui/app_shell.py`).
  - Creados `versa.spec` y `scripts/build_release.py` excluyendo explícitamente `backups/`, `__pycache__/`, `*.pyc`, `*.pyo`, `logs/`, `lora_training/`, `Proyecto_Humanizacion_IA/`, `app/assets/animations/raw/` y PDFs de terceros, e incluyendo `app/assets/brand/` y `app/assets/fonts/` con rutas relativas seguras.
- **Build candidato y prueba limpia:**
  - `python scripts/build_release.py` → `BUILD_CANDIDATE_OK`: `dist/VERSA_v1.0_candidate/` (`73` archivos, `44.19 MB`, `0` fugas, `0` datos personales).
  - Arranque limpio verificado directamente desde `dist/VERSA_v1.0_candidate/app/main.py` con Ollama inaccesible (`OLLAMA_HOST=http://127.0.0.1:19999`) → `CANDIDATE_CLEAN_BOOT_OK`.
  - Nota de distribución: `PyInstaller` no estaba instalado en esta máquina (`pyinstaller_available: false`), por lo que el ejecutable `.exe` se compilará con `pyinstaller versa.spec` y en equipos Windows nuevos sin firma digital comercial activará la advertencia estándar de Windows SmartScreen (*"Más información"* → *"Ejecutar de todas formas"*).
- **Documentación sincronizada:** `01_ARQUITECTURA_MOTOR_TEXTO.md`, `03_SANDBOX_CURADURIA_Y_TELEMETRIA.md`, `04_INTERFAZ_Y_ROADMAP_MULTIMODAL.md` y `05_BITACORA_CAMBIOS_Y_PRUEBAS.md` ordenada cronológicamente.


---

## Reconstrucción Real de PDFs (`v10.47` — 2026-12-12) — Capa Limpia, Anti-Bento, Estructura por Secciones `ZONA`, `keep_with_next` y Compacidad
- **Respaldo creado:** `backups/checkpoint_pdf_rebuild_real/` (`pdf_builder.py` 135,678 B, `pdf_extractor.py` 82,413 B, `pdf_surgical_editor.py` 43,369 B).
- **Archivos modificados:** `app/core/pdf_extractor.py`, `app/core/pdf_builder.py`.
- **Archivos intactos (prohibidos):** `app/core/text_humanizer.py`, `app/core/ai_detector.py`, `app/core/post_processor.py`, `app/core/learning_manager.py`, `app/config/learning_data.json`, `app/ui/text_view.py`.
- **Cambios realizados:**
  1. **Capa de texto limpia antes de `show_pdf_page(clip=...)` (`_show_clean_clipped_region` en `app/core/pdf_builder.py`):**
     - Copia cada página fuente a un documento temporal en memoria y aplica `add_redact_annot(..., fill=None)` + `apply_redactions(images=PDF_REDACT_IMAGE_NONE, graphics=PDF_REDACT_LINE_ART_NONE)` sobre las 4 franjas exteriores a `clip_rect` y sobre cualquier etiqueta prohibida (`ZONA \d+`, `REGLA DE ORO:`, `Nombre Impreso:`, `Ecuaciones en LaTeX`) dentro del recorte.
  2. **Regiones preservables reales Anti-Bento y anti-cortes (`app/core/pdf_extractor.py`):**
     - Añadidos `_is_standalone_equation_block()` y `_trim_region_against_external_blocks()` en `extract_preservable_regions()`, descartando tarjetas Bento con prosa normal y garantizando que ningún bloque de texto exterior quede cortado a medias.
     - Añadido flag explícito `is_math_encoding=True` junto a `protected=True` para fuentes Computer Modern (`cmr`, `cmmi`, `cmsy`, `cmex`, `cmb`) y caracteres de sustitución anómalos (`¶`, `¢`, `\ufffd`).
  3. **Segmentación por `ZONA` + `keep_with_next` + Compacidad (`rebuild_infographic_with_template` en `app/core/pdf_builder.py`):**
     - Detección de delimitadores `ZONA \d+` previa a la limpieza de prefijos para agrupar bloques y regiones por sección en orden natural.
     - Regla `keep_with_next` para impedir títulos/subtítulos huérfanos al final de página y flujo compacto en 2 columnas (`margin=36 pt`, `col_w=262 pt`) logrando `<= 2` páginas para infografías de 1 página.
- **Validación sobre el PDF real exportado en disco (`tmp_pdf_inspection/Infografia_1_reconstruida_C1.pdf`):**
  - `REGIONS_ANTI_BENTO`: `9` regiones reales (`1` `chart` `(57.2, 644.0, 403.6, 860.8)` + `8` `formula_zone`, bajando de `20` a `9` al eliminar tarjetas Bento), `21` bloques `is_math_encoding=True` protegidos.
  - `DISK_PDF_AUDIT_OK`: **`2` páginas** (`<= 2`), `9` regiones vectoriales, `43` bloques limpios, `1` encabezado huérfano prevenido, **`0` apariciones** de `ZONA 2`, `ZONA 3`, `ZONA 4`, `REGLA DE ORO:`, `Nombre Impreso:` y `Ecuaciones en LaTeX`, **`0` bloques con `¶`/`¢` reinsertados como texto plano**, **`0 Info + 0 XMP`**.
  - Render visual de inspección generado en `tmp_pdf_inspection/page_1.png` y `tmp_pdf_inspection/page_2.png` (carpeta excluida del build).
  - `python -m py_compile app/core/pdf_extractor.py app/core/pdf_builder.py app/core/pdf_surgical_editor.py`: `PY_COMPILE_OK`.
  - Arranque de escritorio Flet: `FLET_APP_RUNNING_CLEANLY`.


---

## Pulido Final de Reconstrucción PDF (`v10.48` — 2026-12-12) — Spans Matemáticos, Barrera de Sección y Cero Bloques Perdidos
- **Respaldo creado:** `backups/checkpoint_v10_47_pdf/` (`pdf_builder.py` 141,879 B, `pdf_extractor.py` 86,958 B).
- **Archivos modificados:** `app/core/pdf_extractor.py`, `app/core/pdf_builder.py`.
- **Archivos intactos (prohibidos):** `app/core/text_humanizer.py`, `app/core/ai_detector.py`, `app/core/post_processor.py`, `app/core/learning_manager.py`, `app/config/learning_data.json`, `app/ui/text_view.py`.
- **Cambios realizados:**
  1. **Protección por *span* matemático (`app/core/pdf_extractor.py` + `app/core/pdf_builder.py`):**
     - `extract_structured_pdf()` marca `has_math_spans=True` e `is_math_encoding=True` si **al menos un span** usa fuente Computer Modern (`cmr`, `cmmi`, `cmsy`, `cmex`, `cmb`), caracteres de sustitución (`¶`, `¢`, `\ufffd`) o símbolos matemáticos (`≠`, `⇒`, `∞`, `∅`, `Δ`, `±`, `≤`, `≥`, `∑`, `∫`, `√`).
     - `rebuild_infographic_with_template()` preserva todo bloque `has_math_spans`/`is_math_encoding` como recorte limpio `math_block` mediante `_show_clean_clipped_region()` (con redacción exterior + blindaje ToUnicode 2.5x cuando hay mapeo corrupto de CM), eliminando `(m=ja=b)`, `(;)` y `M1 ≠m2 ) 1 sol.` y conservando intacta `4. Regla de Cramer`.
  2. **Barrera estricta por sección y orden real (`app/core/pdf_builder.py`):**
     - Separación de secciones `ZONA \d+` y subsecciones paralelas (ej. *Interpretación Geométrica* vs. *Clasificación y Métodos*), sincronizando `y_col_0 = y_col_1 = max(...) + gap` al cierre de cada sección y ordenando por `(y0, x0)` real (*Sumamos* antes que *Sustituimos*).
  3. **Auditoría automática de cero bloques perdidos (`app/core/pdf_builder.py`):**
     - `rebuild_infographic_with_template()` calcula y devuelve `missing_blocks_count` y `missing_block_ids` comparando todos los bloques útiles del origen contra texto + recortes renderizados.
- **Validación sobre el PDF real en disco (`tmp_pdf_inspection/Infografia_1_reconstruida_C1_v2.pdf`):**
  - `V10_48_AUDIT_OK`: **`2` páginas** (`<= 2`), `27` recortes limpios, `28` bloques de texto, **`missing_blocks_count = 0`**, `32` bloques `has_math_spans` protegidos, `4. Regla de Cramer` presente, **`order_sum_before_sus = True`**, **`0` apariciones** de `ZONA 2`, `ZONA 3`, `ZONA 4`, `REGLA DE ORO:`, `Nombre Impreso:`, `Ecuaciones en LaTeX`, `(m=ja=b)`, `(;)` y `¶`, **`0 Info + 0 XMP`**.
  - Renders visuales verificados en `tmp_pdf_inspection/page_1.png` y `tmp_pdf_inspection/page_2.png`.
  - `python -m py_compile app/core/pdf_extractor.py app/core/pdf_builder.py`: `PY_COMPILE_OK`.
  - Arranque de escritorio Flet: `FLET_APP_RUNNING_CLEANLY`.


---

## Pulido Milimétrico + Escudo Científico Multidisciplinario (`v10.49` — 2026-12-12)
- **Respaldo creado:** `backups/checkpoint_v10_48_pdf/` (`pdf_builder.py` 147,322 B, `pdf_extractor.py` 87,443 B).
- **Archivos modificados:** `app/core/pdf_extractor.py`, `app/core/pdf_builder.py`.
- **Archivos intactos (prohibidos):** `app/core/text_humanizer.py`, `app/core/ai_detector.py`, `app/core/post_processor.py`, `app/core/learning_manager.py`, `app/config/learning_data.json`, `app/ui/text_view.py`.
- **Cambios realizados:**
  1. **Escudo Científico Multidisciplinario (`detect_scientific_notation` en `app/core/pdf_extractor.py`):**
     - Protección automática (`is_scientific_notation=True`, `scientific_domain`, `protected=True`) para Química (`H2O`, `H2SO4`, `⇌`, `pH`, `mol/L`), Física (`m/s²`, `kg·m/s`, `Ω`, `α..ω`, `λ`), Biología/Medicina (*Escherichia coli* en cursiva, `ADN`, `ATP`, `5'→3'`, `mg/dL`) y Computación/Ingeniería (`O(n log n)`, `0x...`, operadores en bloques monoespaciados), sin falsos positivos en prosa normal.
     - Clustering más fino (`margin=10.0 pt`) en `extract_preservable_regions()` para no fusionar ítems distintos.
  2. **Unidades atómicas `card_group`, deduplicación `>= 70%` y secuencia estricta (`app/core/pdf_builder.py`):**
     - `_build_atomic_card_groups()` agrupa cada encabezado corto o ítem numerado con su definición/fórmula hija como unidad indivisible en la misma columna y página.
     - Deduplicación estricta `>= 70%` (`consumed_by_region=True`) + supresión de micro-fracciones aisladas redundantes cuando existe su bloque descriptivo completo (`Cumple ...`), eliminando fracciones duplicadas en *Clasificación*.
     - Renderizado secuencial estricto en filas ordenadas de arriba a abajo para *Ejemplo Paso a Paso* (*Sumamos* siempre antes que *Sustituimos*).
- **Validación sobre el PDF real en disco (`tmp_pdf_inspection/Infografia_1_reconstruida_C1_v3.pdf`):**
  - `SCI_SHIELD_UNIT_OK`: Química, Física, Biología/Medicina y Computación protegidos; `0` falsos positivos en prosa normal.
  - `V10_49_AUDIT_OK`: **`2` páginas** (`<= 2`), `23` recortes limpios, `28` bloques de texto, **`missing_blocks_count = 0`**, **`dup_fracs = 0`**, presencia de `2. Explícita (Pendiente)` y de `SECANTES`/`COINCIDENTES`/`PARALELAS`, **`sum_before_sus = True`**, **`0` marcas prohibidas**, **`0 Info + 0 XMP`**.
  - Renders visuales verificados en `tmp_pdf_inspection/page_1.png` y `tmp_pdf_inspection/page_2.png`.
  - `python -m py_compile app/core/pdf_extractor.py app/core/pdf_builder.py`: `PY_COMPILE_OK`.
  - Arranque de escritorio Flet: `FLET_APP_RUNNING_CLEANLY`.


---

## Acabado Editorial Limpio en Reconstrucción PDF (`v10.50` — 2026-12-12)
- **Respaldo creado:** `backups/checkpoint_v10_49_pdf/` (`pdf_builder.py` 152,824 B, `pdf_extractor.py` 90,618 B).
- **Archivos modificados:** `app/core/pdf_builder.py`.
- **Archivos intactos (prohibidos):** `app/core/text_humanizer.py`, `app/core/ai_detector.py`, `app/core/post_processor.py`, `app/core/learning_manager.py`, `app/config/learning_data.json`, `app/ui/text_view.py`.
- **Cambios realizados:**
  1. **Cero parches de fondo en fórmulas y bloques mixtos (`_whiten_formula_clip_png` + `_show_clean_clipped_region` en `app/core/pdf_builder.py`):**
     - Separación estricta entre `chart` (conservado vectorial con ejes, cuadrícula y colores intactos vía `show_pdf_page` + redacción exterior) y `formula_zone` / `math_block` (renderizados a `zoom=3.0` con Pillow + NumPy `int32`, llevando a blanco puro `#FFFFFF` fondos tintados/grisáceos/pastel y bordes sólidos de tarjetas Bento).
     - Escala tipográfica acotada a `[0.85, 1.02]` respecto a su tamaño real en puntos y alineación al margen izquierdo de columna.
  2. **Acabado visual editorial limpio (`rebuild_infographic_with_template` en `app/core/pdf_builder.py`):**
     - Página en blanco puro `#FFFFFF`, márgenes de `40 pt`, reglas horizontales finas (`0.6 pt`, `#CBD5E1`) bajo cada encabezado de sección y pie discreto de `Fuentes:` con separador superior.
  3. **Corrección de 3 desajustes puntuales de orden (`app/core/pdf_builder.py`):**
     - Detección de `MÉTODOS ANALÍTICOS DE SOLUCIÓN` como sub-sección independiente (siempre antes de `1. Sustitución`, `2. Igualación`, `3. Reducción` y `4. Regla de Cramer`, ordenados por banda vertical de `12 pt` y `x0` de izquierda a derecha).
     - Reconocimiento de encabezados matemáticos (`Incógnitas (x, y):`, `Notación Matricial:`, `Coeficientes`, `Constantes`) y emparejamiento por columna estricta (`dx <= 65 pt`), corrigiendo el cruce entre `Incógnitas (x, y):` + `Coordenadas del punto común de intersección.` y `Notación Matricial:` + `A: matriz de coeficientes...`, así como `SECANTES` / `COINCIDENTES` / `PARALELAS`.
     - Tolerancia de `-12 pt` en fronteras de sección para incluir `2x + y = 7 ; x - y = 2` dentro de *Ejemplo Paso a Paso* y emparejamiento secuencial ecuación–explicación por banda horizontal.
- **Validación sobre el PDF real en disco (`tmp_pdf_inspection/Infografia_1_reconstruida_C1_v4.pdf`):**
  - **`2` páginas** (`<= 2`), `23` recortes limpios, `28` bloques de texto, **`missing_blocks_count = 0`**, **`0` marcas prohibidas**, **`0 Info + 0 XMP`**, `elapsed_ms = 720.08 ms`.
  - Orden verificado: `MÉTODOS ANALÍTICOS < 1. Sustitución < 2. Igualación < 3. Reducción < 4. Regla de Cramer` y `Sumamos ambas ecuaciones < Sustituimos el valor hallado`.
  - Inspección visual directa de `tmp_pdf_inspection/page_1.png` y `tmp_pdf_inspection/page_2.png`: **0** parches grises/rosas de tarjeta, **0** recortes amputados, gráfica vectorial intacta y emparejamiento exacto en todas las secciones.
  - `python -m py_compile app/core/pdf_extractor.py app/core/pdf_builder.py`: OK (exit code 0).
  - Arranque de escritorio Flet: `FLET_APP_RUNNING_CLEANLY`.


---

## Micro-pasada Final de Reconstrucción PDF (`v10.50b` — 2026-12-13)
- **Respaldo creado:** `backups/checkpoint_v10_50_pdf/` (`pdf_builder.py` 159,006 B).
- **Archivo modificado:** `app/core/pdf_builder.py` (sin tocar motor de texto ni llamar a Ollama).
- **Cambios realizados:**
  1. **Barrera estricta en sub-encabezados en MAYÚSCULAS (`_is_uppercase_sub_barrier`):** Cualquier subtítulo en mayúsculas (`>= 3` palabras y `>= 14` letras, excluyendo etiquetas cortas `(SCD)/(SCI)/(SI)`) genera una barrera de sub-sección que sincroniza `y_col_0 = y_col_1` antes de imprimirse, garantizando que `FORMATOS DE ESCRITURA DEL SISTEMA LINEAL` quede siempre arriba de `1. General / Estándar` → `2. Explícita (Pendiente)` → `3. Matricial` y `MÉTODOS ANALÍTICOS DE SOLUCIÓN` arriba de `1.` → `2.` → `3.` → `4.`.
  2. **Emparejamiento 1 a 1 en 1 sola columna para *Ejemplo Paso a Paso*:** Agrupación por banda horizontal (`y0` ascendente, tolerancia `45 pt`) imprimiendo cada explicación seguida inmediatamente de su(s) ecuación(es) (`Sumamos...` + `(2x+y)+(x-y)=7+2`, `Sustituimos...` + `2(3)+y=7 / y=7-6⇒y=1`, `Verificación geométrica` + `Solución (SCD)`).
  3. **Preservación de trazos finos (`∅`) en `_whiten_formula_clip_png()`:** Umbral suavizado (`lum > 235` y `sat <= 32`, pastel `min_c >= 222` y `lum >= 232`) para limpiar fondos claros sin erosionar ni borrar símbolos delgados como `∅`.
- **Validación sobre el PDF real en disco (`tmp_pdf_inspection/Infografia_1_reconstruida_C1_v5.pdf`):**
  - **`2` páginas** (`<= 2`), `23` recortes limpios, `28` bloques de texto, **`missing_blocks_count = 0`**, **`0` marcas prohibidas**, **`0 Info + 0 XMP`**, `elapsed_ms = 696.09 ms`.
  - Inspección visual de `tmp_pdf_inspection/page_1.png` y `tmp_pdf_inspection/page_2.png`: `FORMATOS DE ESCRITURA DEL SISTEMA LINEAL` arriba de `1. → 2. → 3.`; *Ejemplo Paso a Paso* en 1 columna pareado paso a paso; `∅` nítido en `No tiene solución (∅)`; cero parches de fondo.
  - `python -m py_compile app/core/pdf_extractor.py app/core/pdf_builder.py`: OK (exit code 0).
  - Arranque de escritorio Flet: `FLET_APP_RUNNING_CLEANLY`.


---

## Micro-pasada de Cierre PDF (`v10.50c` — 2026-12-13)
- **Respaldo creado:** `backups/checkpoint_v10_50b_pdf/` (`pdf_builder.py` 159,413 B).
- **Archivo modificado:** `app/core/pdf_builder.py` (sin tocar motor de texto ni llamar a Ollama).
- **Cambios realizados:**
  1. **Separación limpia del encabezado principal:** `strip_ai_aesthetic_artifacts()` purga etiquetas de serie `INFOGRAFÍA \d+`, y el bloque de cabecera de `rebuild_infographic_with_template()` separa en líneas distintas el cintillo de materia (`ÁLGEBRA LINEAL Y GEOMETRÍA ANALÍTICA`, `8.2 pt` gris) del título principal (`Sistemas de Ecuaciones Lineales`, `16.5 pt` negrita), manteniendo subtítulo y `Alumno:` en tipografía discreta.
  2. **Anclaje de `Ax = b` bajo `Notación Matricial:`:** Se puebla el texto extraído de cada `region` y se ancla la ecuación suelta `⇔ Ax = b` al final del grupo atómico `Notación Matricial:` (siempre debajo de su descripción).
  3. **Preservación garantizada de `∅` y recuperación de fórmulas omitidas:** `_whiten_formula_clip_png()` blinda estrictamente cualquier píxel con `lum < 220` para que símbolos delgados como `∅` jamás desaparezcan; además `rebuild_infographic_with_template()` recupera de `src_doc` bloques matemáticos no cubiertos (`m1 = m2, b1 ≠ b2 ⇒ ∅` bajo `PARALELAS (SI)` y `3x = 9 ⇒ x = 3` en *Ejemplo Paso a Paso*).
- **Validación sobre el PDF real en disco (`tmp_pdf_inspection/Infografia_1_reconstruida_C1_v6.pdf`):**
  - **`2` páginas** (`<= 2`), `25` recortes limpios, `28` bloques de texto, **`missing_blocks_count = 0`**, **`0` marcas prohibidas** (sin `INFOGRAFÍA 01`), **`0 Info + 0 XMP`**, `elapsed_ms = 760.03 ms`.
  - Inspección visual directa de `tmp_pdf_inspection/page_1.png` y `tmp_pdf_inspection/page_2.png`: cintillo y título principal separados, `⇔ Ax = b` debajo de `Notación Matricial:`, `∅` nítido tanto en `No tiene solución (∅)` como en `PARALELAS (SI)` (`m1 = m2, b1 ≠ b2 ⇒ ∅`), `3x = 9 ⇒ x = 3` presente en *Ejemplo Paso a Paso*, y pie de `Fuentes:` en página 2.
  - `python -m py_compile app/core/pdf_extractor.py app/core/pdf_builder.py`: OK (exit code 0).
  - Arranque de escritorio Flet: `FLET_APP_RUNNING_CLEANLY`.


---

## Reemplazo de Loader por Video Silencioso de Pelea de Stickmans (`v10.51` — 2026-12-13)
- **Respaldo creado:** `backups/checkpoint_v10_50c_loader/` (`stickman_loader.py` 27,913 B, `text_view.py` 198,152 B).
- **Archivos creados/modificados:** `scripts/prepare_loader_video.py`, `app/ui/stickman_loader.py`, `app/assets/animations/stickman_loader_silent.mp4`, `app/assets/animations/stickman_loader_silent.webp`.
- **Archivos intactos (prohibidos):** `app/core/text_humanizer.py`, `app/core/ai_detector.py`, `app/core/post_processor.py`, `app/core/learning_manager.py`, `app/config/learning_data.json`, `app/core/pdf_extractor.py`, `app/core/pdf_builder.py`, `app/core/pdf_surgical_editor.py`, `app/ui/pdf_view.py`.
- **Cambios realizados:**
  1. **Preparación del video silencioso (`scripts/prepare_loader_video.py`):**
     - Usando `imageio-ffmpeg` (no había `ffmpeg` en `PATH`), se eliminó por completo la pista de audio (`-an`) y se exportó `app/assets/animations/stickman_loader_silent.mp4` (`640x360`, H.264 `yuv420p`, `5,036.5 KB`, `206.47 s`, **`0` pistas de audio**).
     - Dado que **Flet `1.1.2` en Windows no incluye `ft.Video` ni `flet-video` de forma nativa**, se generó además `app/assets/animations/stickman_loader_silent.webp` (`480x270` @ `16 fps`, `loop=0`, `6,890.4 KB`, **`0` pistas de audio**) como método activo nativo vía `ft.Image` sin plugins adicionales.
  2. **Simplificación de `app/ui/stickman_loader.py`:**
     - Eliminado todo el carrusel de GIFs antiguos (`manifest.json`, `.carousel_state.json`, GIFs puente de veredicto y rotador de párrafos largos).
     - Reemplazado por el bucle silencioso continuo (`webp_native` activo en Flet `1.1.2`; soporte automático para `ft.Video` con `autoplay=True, muted=True, volume=0` si existe; fallback limpio a `ft.ProgressRing` si faltara el asset).
     - Conservada intacta la interfaz pública consumida por `app/ui/text_view.py` (`start()`, `update_progress()`, `trigger_round_verdict()`, `finish_approved_and_fade_out()`, `stop()`) junto al HUD de ronda, barra de progreso y fade-out `400 ms`.
  3. **Limpieza de assets obsoletos:** Eliminada la carpeta `app/assets/animations/processed/` (`12` archivos obsoletos).
- **Validación:**
  - `PREPARE_LOADER_VIDEO_OK`: `0` pistas de audio verificadas por sonda `ffmpeg -i`.
  - `python -m py_compile app/ui/stickman_loader.py app/ui/text_view.py scripts/prepare_loader_video.py`: OK (exit code 0).
  - `STICKMAN_LOADER_V1051_UNIT_OK`: backend `webp_native` cargado (`7,055,782 B`) y todos los callbacks (`start`, `update_progress`, `trigger_round_verdict`, `finish_approved_and_fade_out`, `stop`) verificados sin errores.
  - Arranque de escritorio Flet: `FLET_APP_RUNNING_CLEANLY`.


---

## Módulo Imagen — Bloque 1: Clasificador, Auditor Visual y Motor de Revelado Orgánico (`v10.52` — 2026-12-13)
- **Respaldo creado:** `backups/checkpoint_v10_51_image/` (`image_humanizer.py` 20,376 B).
- **Archivo modificado:** `app/core/image_humanizer.py` (solo `Pillow` + `numpy`, reutilizando `strip_image_metadata_pillow()` de `app/core/pdf_sanitizer.py`, sin Ollama ni dependencias pesadas).
- **Archivos intactos (prohibidos):** `app/core/text_humanizer.py`, `app/core/ai_detector.py`, `app/core/post_processor.py`, `app/core/learning_manager.py`, `app/config/learning_data.json`, `app/ui/text_view.py`, `app/core/pdf_extractor.py`, `app/core/pdf_builder.py`, `app/core/pdf_surgical_editor.py`, `app/ui/pdf_view.py`.
- **Cambios realizados:**
  1. **Clasificador de tipo de imagen (`classify_image_type`):** Métricas ligeras en NumPy (distribución de colores 5-bit, planicie local, bordes rectos UI, densidad de gradientes, micro-textura y extensión `.svg`/`.eps`) clasificando en `fotografia`, `ilustracion`, `captura` (`should_process=False`) o `vector` (`should_process=False`).
  2. **Auditor forense y rasgos visibles (`audit_image`):** Reporta etiquetas EXIF, XMP, PNG `info`, `Software`, `Prompt` y `C2PA`, calcula `oversaturation_score`, `plastic_smoothing_score`, `uniform_sharpness_score` y `neon_palette_pct`, e incluye siempre el aviso honesto (`HONEST_LIMITATIONS_NOTICE`) de que los filtros no corrigen texto deformado, anatomía/manos ni geometría imposible.
  3. **Motor de revelado orgánico y lotes (`humanize_image`, `humanize_image_batch`):**
     - Intensidades `suave`, `medio` y `fuerte` (retrocompatibles con `Baja`/`Media`/`Alta`): LUT S-curve de película, control de saturación/paleta neón, microcontraste local, grano dependiente de la luminancia (más en sombras/medios, mínimo en altas luces), viñeta sutil, suavizado leve de bordes, aberración cromática mínima y micro-perturbación de frecuencia.
     - Regiones selectivas: `protected_rects` (preservación con máscara suavizada) y `watermark_remove_rects` (limpieza por interpolación de contorno + difusión suave).
     - Limpieza total de metadatos mediante `strip_image_metadata_pillow()` (preservando `RGBA` en PNG) y EXIF de cámara opcional (`inject_camera_exif=False` por defecto).
     - Procesamiento por lotes `humanize_image_batch()` con callback `on_progress` y cancelación cooperativa `cancel_event`.
- **Validación:**
  - `IMAGE_HUMANIZER_V1052_ALL_TESTS_OK`: clasificación (`fotografia=True`, `ilustracion=True`, `captura=False`, `vector=False`), auditoría (`3` etiquetas IA detectadas + aviso honesto), `0` metadatos tras limpiar (EXIF presente solo con `inject_camera_exif=True`), `RGBA` preservado en PNG, deltas progresivos (`suave 17.05 < medio 20.96 < fuerte 26.60`), grano dependiente de luminancia (`mid=6.727` vs `hi=1.110`), `protected_rects` (`delta=0.0`), `watermark_remove_rects` (`245.0 -> 31.1`) y cancelación cooperativa en lote (`2/4 cancelled=True`).
  - `python -m py_compile app/core/image_humanizer.py`: OK (exit code 0).
  - Arranque de escritorio Flet: `FLET_APP_RUNNING_CLEANLY`.


---

## Módulo Imagen — Bloque 2: Interfaz de Estudio 50/50 y Activación en AppShell (`v10.53` — 2026-12-13)
- **Respaldo creado:** `backups/checkpoint_v10_52_image_ui/` (`image_view.py` 25,791 B, `app_shell.py` 41,971 B).
- **Archivos modificados:** `app/ui/image_view.py`, `app/ui/app_shell.py`.
- **Archivos intactos (prohibidos):** `app/core/text_humanizer.py`, `app/core/ai_detector.py`, `app/core/post_processor.py`, `app/core/learning_manager.py`, `app/config/learning_data.json`, `app/ui/text_view.py`, `app/core/pdf_extractor.py`, `app/core/pdf_builder.py`, `app/core/pdf_surgical_editor.py`, `app/ui/pdf_view.py`.
- **Cambios realizados:**
  1. **Activación en `app/ui/app_shell.py`:** Retirado `_wrap_paused_module(..., "Imagen")` (sin etiqueta `"Próximamente"`) en `_get_paused_view()`, manteniendo la carga diferida y la transición `animate_opacity` en `ft.Stack` igual que `PDF / Canva`.
  2. **Interfaz de Estudio 50% / 50% sin scroll global (`app/ui/image_view.py`):**
     - **Barra superior compacta:** `Cargar imagen`, `Cargar lote`, chip de clasificación automática (`Fotografía` / `Ilustración` / `Captura (sin procesar)` / `Vector (sin procesar)`), intensidad (`Suave` | `Medio` | `Fuerte`), botón principal coral `#E86A33` (`Procesar imagen` / `Procesar lote (N)`) y `Cancelar` cooperativo.
     - **Columna Izquierda (50% — Visor Interactivo):** toggle `Original` / `Procesada`, `Zoom 100%` / `Ajustar` (scroll bidireccional interno en 100%), navegación `< i / N >` en lote y renderizado 100% en memoria (`ft.Image(src=bytes)`).
     - **Columna Derecha (50% con scroll interno):** Tarjeta de Auditoría Forense (metadatos EXIF/XMP/PNG info/C2PA + rasgos visibles + aviso honesto de límites), Presets rápidos (`Solo Metadatos`, `Natural / Sutil`, `Cámara Real`), formato (`PNG`/`JPG`/`WebP`), switch EXIF de cámara (apagado por defecto, solo JPG), regiones selectivas (`protected_rects` y `watermark_remove_rects` con presets y coordenadas manuales) y Exportación (`save_file` / carpeta en lote + `Abrir archivo` y `Abrir carpeta` visibles solo tras exportar).
- **Validación:**
  - Auditoría AST de `ImageHumanizerView`: `AST_MISSING_SELF_METHODS: []` (`0` llamadas rotas).
  - Prueba headless `IMAGE_VIEW_V1053_HEADLESS_OK`: carga, clasificación, auditoría, `Zoom 100%`/`Ajustar`, adición de región protegida y marca de agua, presets, procesamiento y toggle `Original`/`Procesada` sin excepciones.
  - `python -m py_compile app/ui/image_view.py app/ui/app_shell.py`: OK (exit code 0).
  - Arranque de escritorio Flet: `FLET_APP_RUNNING_CLEANLY`.


---

## Módulo Imagen — Bloque 3: Foto de Referencia, Puente PDF (`xref`) y Buscador Wikimedia Commons (`v10.54` — 2026-12-13)
- **Respaldo creado:** `backups/checkpoint_v10_53_pdf_img_bridge/` (`image_humanizer.py`, `real_image_fetcher.py`, `image_view.py`, `pdf_view.py`).
- **Archivos modificados:** `app/core/image_humanizer.py`, `app/core/real_image_fetcher.py`, `app/ui/image_view.py`, `app/ui/pdf_view.py`.
- **Archivos intactos (prohibidos):** `app/core/text_humanizer.py`, `app/core/ai_detector.py`, `app/core/post_processor.py`, `app/core/learning_manager.py`, `app/config/learning_data.json`, `app/ui/text_view.py`.
- **Cambios realizados:**
  1. **Restauración fiel con Foto de Referencia (`blend_reference_region` en `app/core/image_humanizer.py` + `app/ui/image_view.py`):**
     - Recorta `ref_rect` (o `target_rect`), reescala con `LANCZOS`, aplica transferencia ligera de media y desviación estándar de luminancia/color cuando `match_tone=True`, y funde sin costuras con máscara alfa suavizada (`feather_px`).
     - Añadidos en `ImageHumanizerView` el botón `Subir foto de referencia (restaurar zona)`, switch `Igualar tono/luz` (activado por defecto) y `Aplicar restauración` con limpieza de metadatos.
  2. **Buscador Wikimedia Commons normalizado (`app/core/real_image_fetcher.py`):**
     - `search_wikimedia_photos()` devuelve resultados normalizados (`title`, `author`, `license`, `source_url`, `preview_url`, `download_url`), User-Agent VERSA (`VERSA/1.0`), timeout `<= 8s` y manejo seguro offline sin excepciones.
  3. **Puente completo por `xref` en `PDF / Canva` (`app/ui/pdf_view.py`):**
     - Evaluado bajo demanda por página activa: si existen `xref` raster muestra `Humanizar imagen (Orgánico)` (`Suave`/`Medio`/`Fuerte` en segundo plano), `Reemplazar / Foto de referencia` y `Buscar foto real` (diálogo Wikimedia con miniatura, autor y licencia, descarga en memoria, `strip_image_metadata_pillow()` y `replace_page_image_preserve_aspect()`).
     - En páginas exclusivamente vectoriales deshabilita las acciones y muestra `"Esta página contiene ilustraciones vectoriales que no se pueden procesar como imagen raster."`.
- **Validación (`V10_54_ALL_TESTS_OK`):**
  - Auditoría AST: `ImageHumanizerView` (`0` faltantes) y `PDFHumanizerView` (`0` faltantes).
  - `blend_reference_region`: `ext_delta=0.0`, `int_delta=28.0`.
  - `RealImageFetcher`: esquema normalizado verificado (`title`, `author`, `license`, `source_url`, `preview_url`, `download_url`) y resiliencia offline confirmada (`offline=True, results=[]`).
  - PDF vectorial (`Infografia_1_Sistemas_Ecuaciones_Lineales_Arroyo_Gonzalez_Jose_Samuel.pdf`): `0` xrefs, acciones deshabilitadas y aviso vectorial verificado.
  - PDF raster (`5 CALIDAD PERSONAL.pdf`, página 2, `xref=38`): humanización orgánica en memoria verificada (`ok=True`).
  - `python -m py_compile app/core/image_humanizer.py app/core/real_image_fetcher.py app/ui/image_view.py app/ui/pdf_view.py`: OK (exit code 0).
  - Arranque de escritorio Flet: `FLET_APP_RUNNING_CLEANLY`.


---

## Rediseño Visual — Bloque 1: Design System Dark Emerald, Brand, Sidebar Colapsable y Dashboard Central (`v10.55` — 2026-12-13)
- **Respaldo creado:** `backups/checkpoint_v10_54_ui_redesign_1/` (`main.py`, `theme.py`, `app_shell.py` y carpeta `brand/` completa).
- **Archivos creados/modificados:** `app/ui/theme.py`, `app/ui/dashboard_view.py`, `app/ui/app_shell.py`, `app/assets/brand/versa_mark.svg`, `versa_mark.png`, `versa_mark_64.png`, `versa_logo_full.png`, `versa_icon.ico`.
- **Archivos intactos (prohibidos en este bloque):** `app/core/*`, `app/config/learning_data.json`, `app/ui/text_view.py`, `app/ui/pdf_view.py`, `app/ui/image_view.py`, `app/ui/stickman_loader.py`, `app/ui/components.py`.
- **Cambios realizados:**
  1. **Design System Dark Emerald (`app/ui/theme.py`):** Actualizados fondos (`#090D0B`, `#0E1511`, `#131C17`, `#18231C`, `#0C120F`), acento Emerald (`#10B981`, `#34D399`, `#047857`, `#064E3B`), textos (`#F0FDF4`, `#A7B7AC`, `#718278`), bordes (`#26352C`, `#34483B`) y semánticos/heatmap de alto contraste conservando 100% de los helpers y alias.
  2. **Armonización de Marca (`app/assets/brand/`):** Re-tintados `versa_mark.svg`, `versa_mark.png`, `versa_mark_64.png`, `versa_logo_full.png` y regenerado `versa_icon.ico` en gama Emerald (`#10B981` / `#34D399`) preservando transparencia y silueta.
  3. **Sidebar Colapsable y Cabecera Minimalista (`app/ui/app_shell.py`):** Reemplazado `NavigationRail` por sidebar colapsable (`220 px` ↔ `68 px` con `ft.Animation(200, EASE_OUT)`) y 6 destinos limpios (`0: Inicio`, `1: Texto`, `2: PDF`, `3: Imagen`, `4: Auditoría`, `5: Configuración`) con actualización atómica de `_heavy_tabs`, `_view_cache`, `Ctrl+Enter` (`idx=1`) y `NavigationBar` móvil `< 768 px`. Retirada `top_points_pill` de la cabecera global manteniendo el callback `update_points_badge()`.
  4. **Dashboard Central (`app/ui/dashboard_view.py`):** Jerarquía asimétrica con encabezado + badge de estado del motor local, tarjeta protagonista *Humanizador de Textos IA*, fila secundaria *Herramientas PDF* y *Herramientas de Imagen*, y bloque de actividad reciente real desde `app/config/history.json` (con estado vacío minimalista).
- **Validación:**
  - Auditoría AST: `AppShell` (`0` faltantes) y `DashboardView` (`0` faltantes).
  - Prueba headless `BLOQUE1_DARK_EMERALD_HEADLESS_OK`: arranque en `Inicio`, colapso/expansión de sidebar (`220 ↔ 68`), responsive `< 768 px`, navegación por los 6 destinos sin reconstruir vistas en `_view_cache`, y atajo `Ctrl+Enter` verificado en `Texto`.
  - `python -m py_compile app/main.py app/ui/theme.py app/ui/app_shell.py app/ui/dashboard_view.py`: OK (exit code 0).
  - Arranque de escritorio Flet: `FLET_APP_RUNNING_CLEANLY`.


---

## Rediseño Visual — Bloque 2: Texto Dark Emerald, Limpieza de Hex Hardcodeados y `Configuración > Modo Avanzado` (`v10.56` — 2026-12-13)
- **Respaldo creado:** `backups/checkpoint_v10_55_ui_redesign_2/` (`text_view.py` 198,152 B, `stickman_loader.py` 17,077 B, `components.py` 5,727 B).
- **Archivos modificados:** `app/ui/text_view.py`, `app/ui/stickman_loader.py`, `app/ui/components.py`.
- **Archivos intactos (prohibidos en este bloque):** `app/core/*`, `app/config/learning_data.json`, `app/ui/pdf_view.py`, `app/ui/image_view.py`.
- **Cambios realizados:**
  1. **Erradicación total de colores hardcodeados:**
     - `app/ui/text_view.py`: sustituidos `#E86A33` / `#59E86A33`, `#2ECC71` / `#4D2ECC71` y `#E6E8EC` por `ALERT_AI_RED`, `HEATMAP_HIGH_BG`, `SAFE_HUMAN_GREEN`, `HEATMAP_LOW_BG` y `TEXT_PRIMARY`.
     - `app/ui/stickman_loader.py`: sustituidos `#16181D`, `#20242E`, `#E86A33`, `#38BDF8` y `#F016241D` por `BG_PANEL`, `BG_ELEVATED`, `ACCENT_PRIMARY`, `ACCENT_BRIGHT` y `SAFE_HUMAN_BG`, conservando intacto el bucle silencioso (`stickman_loader_silent.*`) y su API pública.
     - `app/ui/components.py`: sustituidos `#1E293B`, `#334155` y `#131822` por `BG_INPUT` y `BORDER_SUBTLE`.
  2. **Reorganización de `Configuración > Modo Avanzado` (`app/ui/text_view.py`):**
     - Sección superior siempre visible: encabezado `Configuración`, tarjeta de estado del motor local + métricas `Precisión | Calidad` (sincronizadas desde `on_lazy_startup_ready`), acordeón *Banco de Ejemplos Humanos por Modalidad* y switch `advanced_mode_switch` (`False` por defecto).
     - Sección oculta `advanced_lab_container` (`visible=False` por defecto): encapsula sin desconectar `Reglas & Sandbox A/B`, `Benchmark & Rollback`, `Sesgos por Detector` y `Motor & Debug`.
- **Validación:**
  - Escaneo de hex prohibidos en `text_view.py`, `stickman_loader.py` y `components.py`: `0` ocurrencias.
  - Auditoría AST: `TextHumanizerView` (`0` faltantes) y `StickmanLoader` (`0` faltantes).
  - Prueba headless `BLOQUE2_DARK_EMERALD_HEADLESS_OK`: `advanced_mode_switch` alterna `advanced_lab_container.visible` (`False -> True -> False`), `editor_wrap`/`auditoria_wrap`/`laboratorio_wrap` renderizan y `StickmanLoader` conserva sus 5 métodos públicos.
  - `python -m py_compile app/ui/text_view.py app/ui/stickman_loader.py app/ui/components.py`: OK (exit code 0).
  - Arranque de escritorio Flet: `FLET_APP_RUNNING_CLEANLY`.


---

## Rediseño Visual — Bloque 3: Estudio PDF / Canva en Dark Emerald (`v10.57` — 2026-12-13)
- **Respaldo creado:** `backups/checkpoint_v10_56_ui_redesign_3/` (`pdf_view.py` 143,366 B).
- **Archivo modificado:** `app/ui/pdf_view.py`.
- **Archivos intactos (prohibidos en este bloque):** `app/core/*`, `app/config/learning_data.json`, `app/ui/text_view.py`, `app/ui/app_shell.py`, `app/ui/dashboard_view.py`, `app/ui/image_view.py`.
- **Cambios realizados:**
  1. **Migración total de colores UI a tokens Dark Emerald (`app/ui/theme.py`):**
     - Reemplazados todos los fondos hardcodeados (`#141B29` → `BG_ELEVATED`, `#2A2111`/`#2A2115`/`#221E18`/`#241D17` → `WARN_BG`, `#1B2838` → `ACCENT_EMERALD_SOFT`) y semánticos literales (`#10B981` → `SAFE_HUMAN_GREEN`, `#F59E0B` → `WARN_AMBER`, `#EF4444` → `ALERT_AI_RED`).
     - Conservados intactos `#FFFFFF` y los 4 colores de tinta de exportación PDF (`#111111`, `#333333`, `#1B365D`, `#7A1C1C`).
  2. **Estado vacío y jerarquía visual Dark Emerald:**
     - `large_page_preview_holder` actualizado con superficie `BG_ELEVATED`, borde `BORDER_STRONG`, emblema `ft.Icons.PICTURE_AS_PDF_OUTLINED` en Emerald y botón directo `Seleccionar PDF` (`self._on_pick_pdf_file`).
- **Validación:**
  - Escaneo de hex en `app/ui/pdf_view.py`: únicamente `#FFFFFF` y las 4 tintas PDF (`UNEXPECTED: []`).
  - Auditoría AST de `PDFHumanizerView`: `0` métodos `self._*` faltantes.
  - Prueba headless `BLOQUE3_PDF_DARK_EMERALD_HEADLESS_OK`: estado vacío, carga real de `Infografia_1_Sistemas_Ecuaciones_Lineales_Arroyo_Gonzalez_Jose_Samuel.pdf` y renderizado de `64` tarjetas de bloques sin excepciones.
  - `python -m py_compile app/ui/pdf_view.py`: OK (exit code 0).
  - Arranque de escritorio Flet: `FLET_APP_RUNNING_CLEANLY`.


---

## Rediseño Visual — Bloque 4: Estudio de Imágenes Dark Emerald y Verificación Responsive Integral (`v10.58` — 2026-12-13)
- **Respaldo creado:** `backups/checkpoint_v10_57_ui_redesign_4/` (`image_view.py` 54,944 B).
- **Archivo modificado:** `app/ui/image_view.py`.
- **Archivos intactos (prohibidos en este bloque):** `app/core/*`, `app/config/learning_data.json`, `app/ui/text_view.py`, `app/ui/pdf_view.py`, `app/ui/app_shell.py`, `app/ui/dashboard_view.py`.
- **Cambios realizados:**
  1. **Migración completa a Dark Emerald (`app/ui/image_view.py`):**
     - Eliminado `#1A1D26` en `honest_notice_box` (reemplazado por `BG_ELEVATED`); único literal restante `#FFFFFF` sobre botones sólidos.
     - Estado vacío del visor izquierdo estilizado con `BG_ELEVATED`, borde `BORDER_STRONG`, emblema `ft.Icons.IMAGE_OUTLINED` en Emerald y botones directos `Cargar imagen` / `Cargar lote`.
  2. **Reducción de densidad visual en la columna derecha (scroll interno):**
     - Mantenida la **Tarjeta de Auditoría Forense** siempre visible arriba en `BG_CARD`.
     - Controles secundarios agrupados en 2 acordeones `ft.ExpansionTile` (`bgcolor=BG_CARD`, `collapsed_bgcolor=BG_CARD`, borde `BORDER_SUBTLE`): *Presets y Formato de Salida* (`expanded=True`) y *Regiones Selectivas y Foto de Referencia* (`expanded=False`), manteniendo `Exportación y Lote` visible abajo.
- **Validación Final del Rediseño:**
  - Escaneo de hex en `app/ui/image_view.py`: `IMAGE_VIEW_HEX_FOUND: ['#FFFFFF'] UNEXPECTED: []`.
  - Auditoría AST de `ImageHumanizerView`: `0` métodos `self._*` faltantes.
  - Verificación responsive integral `BLOQUE4_INTEGRAL_RESPONSIVE_ALL_6_VIEWS_OK`: recorrido completo por `Inicio`, `Texto`, `PDF`, `Imagen`, `Auditoría` y `Configuración` (`Modo Avanzado` apagado por defecto) tanto en Escritorio (`1320×880`, sidebar colapsable `220 ↔ 68 px`) como en Móvil (`420×800`, `< 768 px`, `NavigationBar` inferior) con `0` excepciones.
  - `python -m py_compile app/ui/image_view.py`: OK (exit code 0).
  - Arranque de escritorio Flet: `FLET_APP_RUNNING_CLEANLY`.


---

## Hotfix Urgente (`v10.58b` — 2026-12-13): Reparar Layout de `DashboardView` y Arranque/Reconexión de Ollama
- **Respaldo creado:** `backups/checkpoint_v10_58_hotfix/` (`dashboard_view.py` 19,436 B, `app_shell.py` 47,649 B).
- **Archivos modificados:** `app/ui/dashboard_view.py`, `app/ui/app_shell.py`.
- **Archivos intactos (prohibidos):** `app/core/*`, `app/ui/pdf_view.py`, `app/ui/image_view.py`, `app/ui/text_view.py`.
- **Cambios realizados:**
  1. **Corrección del layout roto / caja gris en `DashboardView` (`app/ui/dashboard_view.py`):**
     - Eliminado `wrap=True` sobre `ft.Row` que contenía `ft.Column(expand=True)` en `hero_card` y retirado `CrossAxisAlignment.STRETCH` de `secondary_row` dentro de la `ft.Column(scroll=ft.ScrollMode.AUTO)` (causas exactas de restricciones no acotadas en Flet `1.1.2`/Flutter que producían la caja gris y el solapamiento entre *Centro de trabajo VERSA* y *Actividad reciente*).
     - Flujo vertical estricto de arriba abajo sin solapamientos: Encabezado → Tarjeta protagonista *Humanizador de Textos IA* → Fila secundaria *Herramientas PDF* / *Herramientas de Imagen* → *Actividad reciente* (`<= 4` entradas).
  2. **Arranque robusto y reconexión clicable de Ollama (`app/ui/app_shell.py`):**
     - Añadido `_probe_and_boot_ollama()`: si `/api/tags` no responde al primer intento, lanza `ollama serve` en segundo plano con `CREATE_NO_WINDOW` (si `ollama` está instalado), espera `1.5 s` y reintenta; si el modelo configurado no está presente pero existe otro modelo instalado (ej. `versa-3b-v2`), lo selecciona automáticamente en lugar de quedar en `Offline`.
     - `engine_status_pill` convertido en botón clicable (`on_click=self._on_reconnect_ollama_click`, tooltip `"Clic para reconectar Ollama"`) que re-evalúa Ollama en vivo y reactiva `Analizar` sin reiniciar la app.
- **Validación:**
  - Auditoría AST: `DashboardView` (`0` faltantes) y `AppShell` (`0` faltantes).
  - `HOTFIX_V10_58B_ALL_CHECKS_OK`: estructura de `DashboardView` validada (cero `Stack`, cero `expand=True` vertical en hijos de scroll, cero `STRETCH` en `Row`), fallback automático de modelo (`versa-3b-v2:latest`) y clic de reconexión verificados sin excepciones.
  - `python -m py_compile app/ui/dashboard_view.py app/ui/app_shell.py`: OK (exit code 0).
  - Arranque de escritorio Flet: `FLET_APP_RUNNING_CLEANLY`.


---

## Pulido Final Pre-Release (`v10.59` — 2026-12-13)
- **Respaldo creado:** `backups/checkpoint_v10_58b_pre_v59/` (`learning_data.json`, `learning_manager.py`, `text_humanizer.py`, `pdf_builder.py`, `app_shell.py`, `pdf_view.py`, `image_view.py`, `text_view.py`).
- **Archivos modificados:** `app/config/learning_data.json`, `app/core/learning_manager.py`, `app/core/text_humanizer.py`, `app/core/pdf_builder.py`, `app/ui/app_shell.py`, `app/ui/pdf_view.py`, `app/ui/image_view.py`, `app/ui/text_view.py`.
- **Archivos intactos (prohibidos):** `app/core/ai_detector.py`, `app/core/post_processor.py`.
- **Cambios realizados:**
  1. **Modelo principal `versa-3b-v2` por defecto:** Configurado `ollama_model = "versa-3b-v2"` y `modelo_destilacion = "versa-3b-v2"` en `learning_data.json`, `LearningManager`, `TextHumanizerEngine`, `pdf_builder.py` y `AppShell`, manteniendo fallback automático a `qwen2.5:3b` (o primer modelo disponible en `/api/tags`) solo si `versa-3b-v2` no está instalado.
  2. **Reconstrucción Editorial PDF unificada (sin Beta ni códigos `C1`/`D1`):** Eliminado `beta_templates_switch` y `_on_beta_templates_toggle` en `pdf_view.py`; el motor selecciona automáticamente el trazado óptimo (`C1`/`D1`) de forma interna manteniendo activo el comparador `Original / Reconstruido`.
  3. **Un solo botón `Cargar PDF` y botón `Exportar` destacado (`pdf_view.py`):** Oculto `load_pdf_btn` en estado vacío (solo visible el botón central `Seleccionar PDF`) y mostrado como `Cambiar PDF` al cargar; `export_btn` elevado a `height=44`, `padding=(22, 10)` y acento `ACCENT_PRIMARY`.
  4. **Limpieza de muestras:** Eliminado `Cargar PDF de muestra` en `pdf_view.py`, desactivada la carga automática de muestra en `image_view.py`, y trasladado `Cargar texto de muestra` de `editor_wrap` a `advanced_lab_container` (`Configuración > Modo Avanzado`, oculto por defecto).
- **Validación:**
  - Auditoría AST de `AppShell`, `PDFHumanizerView`, `ImageHumanizerView` y `TextHumanizerView`: `0` métodos `self._*` faltantes.
  - `V10_59_PRE_RELEASE_ALL_CHECKS_OK`: prioridad `versa-3b-v2` + fallback `qwen2.5:3b`, `0` referencias a `beta_templates_switch`/`sample_pdf_btn`, `export_btn.height == 44`, `ImageHumanizerView` vacío al inicio y `load_sample_advanced_btn` oculto dentro de `Modo Avanzado`.
  - `python -m py_compile` en los 7 módulos `.py`: OK (exit code 0).
  - Arranque de escritorio Flet: `FLET_APP_RUNNING_CLEANLY`.


---

## Rehabilitación de `versa-3b` (v1) en el Selector de VERSA (`v10.59b` — 2026-12-13)
- **Respaldo creado:** `backups/checkpoint_v10_59_pre_v1_model/` (`learning_manager.py`, `text_humanizer.py`, `text_view.py`, `app_shell.py`).
- **Archivos modificados:** `app/core/learning_manager.py`, `app/core/text_humanizer.py`, `app/ui/text_view.py`, `app/ui/app_shell.py`.
- **Archivos intactos (prohibidos):** `app/core/ai_detector.py`, `app/core/post_processor.py`.
- **Cambios realizados:**
  1. **Lista limpia de modelos soportados (`app/core/learning_manager.py`, `app/core/text_humanizer.py`):** Definido `DEFAULT_OLLAMA_MODEL = "versa-3b-v2"` y `SUPPORTED_OLLAMA_MODELS = ["versa-3b-v2", "versa-3b", "qwen2.5:3b"]`; retirado el filtro heredado en `list_installed_ollama_models()` que descartaba `versa-3b` y reportaba `has_versa=False`; normalización de `:latest` (`versa-3b:latest` → `versa-3b`, `versa-3b-v2:latest` → `versa-3b-v2`).
  2. **Selector y píldora limpia (`app/ui/text_view.py`, `app/ui/app_shell.py`):** `_sync_ollama_models_ui()` normaliza `:latest` y muestra los 3 modelos (`versa-3b-v2`, `versa-3b`, `qwen2.5:3b`) en `Configuración > Modo Avanzado`; la píldora superior de `AppShell` muestra el nombre limpio del modelo activo (`versa-3b-v2 activo` o `versa-3b activo`) sin `:latest` redundante.
- **Validación:**
  - `V10_59B_VERSA_V1_REHABILITATED_OK`: simulando `/api/tags` con `versa-3b-v2:latest`, `versa-3b:latest` y `qwen2.5:3b`, ambos modelos `versa` se reconocen y son seleccionables sin fallback forzado (`DROPDOWN_KEYS: ['versa-3b-v2', 'versa-3b', 'qwen2.5:3b']`) y `engine_badge_text` muestra `"versa-3b activo"`.
  - `python -m py_compile app/core/learning_manager.py app/core/text_humanizer.py app/ui/text_view.py app/ui/app_shell.py`: OK (exit code 0).
  - Arranque de escritorio Flet: `FLET_APP_RUNNING_CLEANLY`.


---

## Descongestión Visual de `pdf_view.py` y Eliminación de `Solo Juez (Rápido)` (`v10.60` — 2026-12-13)
- **Respaldo creado:** `backups/checkpoint_v10_59b_pdf_ux/` (`pdf_view.py` 143,978 B).
- **Archivo modificado:** `app/ui/pdf_view.py` (sin tocar `app/core/*` ni `learning_data.json`).
- **Cambios realizados:**
  1. **Eliminación de `Solo Juez (Rápido)`:** Retirado `processing_mode_selector`; todo el flujo de PDF ejecuta directamente la humanización completa (`humanize_all`).
  2. **Cabecera compacta de 2 filas + desplegable `Opciones`:**
     - **Fila 1:** `Cambiar PDF` + estado/chips de archivo + `Humanizar PDF` / `Repetir` + botón destacado `Exportar` (`ACCENT_PRIMARY`, `height=44`) + `Abrir archivo` / `Abrir carpeta`.
     - **Fila 2:** `Modo`, `Nivel`, formato de salida en `Dropdown` compacto (`PDF`, `Canva .pptx`, `Canva .csv`) y botón `Opciones` (cerrado por defecto) que despliega `options_drawer` con rango `Desde/Hasta pág.` y switches (`Limpiar metadatos`, `Escudo estructural`, `Modo APA 7`).
  3. **Sin banners duplicados ni códigos internos:** Retirado `pdf_classification_chip` de la cabecera (una sola línea discreta vía `done_banner`) y reemplazado `"Reconstruido con Plantilla ..."` por `"Reconstrucción editorial lista: ..."`.
- **Validación:**
  - Auditoría AST de `PDFHumanizerView`: `0` métodos `self._*` faltantes.
  - `V10_60_PDF_DECONGESTION_ALL_CHECKS_OK`: `0` referencias visibles a `Solo Juez (Rápido)` o `Reconstruido con Plantilla`, `VISIBLE_HEADER_ROWS_DEFAULT: 2`, `options_drawer` desplegable funcional y `export_format_selector` como `Dropdown` compacto.
  - `python -m py_compile app/ui/pdf_view.py`: OK (exit code 0).
  - Arranque de escritorio Flet: `FLET_APP_RUNNING_CLEANLY`.



---

## Descongestión Visual de `image_view.py` (`v10.60b` — 2026-12-13)
- **Respaldo creado:** `backups/checkpoint_v10_60_image_ux/` (`image_view.py` 58,855 B).
- **Archivo modificado:** `app/ui/image_view.py` (sin tocar `app/core/image_humanizer.py`, `app/core/pdf_*.py`, `app/ui/pdf_view.py` ni `app/ui/text_view.py`).
- **Cambios realizados:**
  1. **Sin botones duplicados ni controles de visor en estado vacío:** `load_single_btn` (`Cambiar imagen`), `load_batch_btn` (`Cambiar lote`) y `viewer_controls_row` (`Original`, `Procesada`, navegación de lote, `Zoom 100%`) permanecen ocultos cuando no hay imagen cargada (solo visibles los botones centrales del estado vacío) y se muestran automáticamente al cargar una imagen o lote.
  2. **Dropdown sin cortes y botón `Exportar` destacado:** `format_dropdown` ensanchado a `width=195` con etiquetas limpias (`PNG (sin pérdida)`, `JPG (calidad alta)`, `WebP`); `export_btn` elevado a `height=44`, `bgcolor=ACCENT_PRIMARY`, `padding=(22, 10)` y `BORDER_RADIUS` igualando la jerarquía visual de PDF.
  3. **Auditoría forense compacta en estado vacío:** `audit_card` muestra únicamente un aviso compacto de 1 línea (`audit_empty_hint`) sin imagen cargada y despliega el desglose completo + aviso honesto (`audit_details_col`) únicamente tras cargar una imagen; acordeones `Presets y Formato de Salida` y `Regiones Selectivas y Foto de Referencia` limpios sin solapamientos.
- **Validación:**
  - `python -m py_compile app/ui/image_view.py`: OK (exit code 0).
  - Auditoría AST de `ImageHumanizerView`: `0` métodos `self._*` faltantes (`AST ImageHumanizerView missing: []`).
  - Prueba headless Flet `1.1.2`: `EMPTY_STATE_OK` y `LOADED_STATE_OK` (verificación real de visibilidad condicional, `format_dropdown.width >= 190` y `export_btn.height >= 42`).
  - Arranque de escritorio Flet: `FLET_APP_RUNNING_CLEANLY`.


---

## Reutilización de `StickmanLoader` en `PDF` e `Imagen` (`v10.61` — 2026-12-13)
- **Respaldo creado:** `backups/checkpoint_v10_60b_stickman_all/` (`stickman_loader.py` 17,175 B, `pdf_view.py` 144,531 B, `image_view.py` 59,877 B).
- **Archivos modificados:** `app/ui/stickman_loader.py`, `app/ui/pdf_view.py`, `app/ui/image_view.py`.
- **Archivos intactos (prohibidos):** `app/core/*`, `app/config/learning_data.json`, `app/ui/text_view.py`.
- **Cambios realizados:**
  1. **`StickmanLoader` reutilizable y thread-safe (`app/ui/stickman_loader.py`):** Conservada intacta toda la API consumida por `text_view.py`; añadidos parámetros opcionales `title`, `subtitle`, `generic_mode` en `start()`, método `update_status(title, subtitle="", progress=None)` para módulos genéricos (ocultando píldoras de duelo de texto), `threading.RLock()` y cierre seguro en `stop()` / `finish_approved_and_fade_out()`.
  2. **Integración en `app/ui/pdf_view.py`:** Visor izquierdo envuelto en `ft.Stack` con `self.stickman_loader`; conectado a `_set_busy()`, `_update_progress_granular()`, `humanize_active_page_image()` (raster `xref`) y `_on_search_real_photo_click()` (descarga de foto real), manteniendo la barra superior y el botón `Cancelar` siempre visibles/clicables y cerrando el loader en `finally:`.
  3. **Integración en `app/ui/image_view.py`:** Visor izquierdo envuelto en `ft.Stack` con `self.stickman_loader`; conectado a `apply_reference_restore_now()`, `_start_processing_worker()` y `_process_worker_thread()` (procesamiento individual y lotes con `update_status("Procesando lote...", f"Imagen {done} de {total} · {lbl}", progress=frac)`), manteniendo `Cancelar` accesible en `top_bar` y cerrando el loader en `finally:`.
- **Validación:**
  - `python -m py_compile app/ui/stickman_loader.py app/ui/pdf_view.py app/ui/image_view.py app/ui/text_view.py`: OK (exit code 0).
  - Auditoría AST: `AST StickmanLoader missing: []`, `AST PDFHumanizerView missing: []`, `AST ImageHumanizerView missing: []`.
  - Prueba headless Flet `1.1.2`: `TEXT_VIEW_STICKMAN_OK`, `PDF_VIEW_STICKMAN_OK`, `IMAGE_VIEW_STICKMAN_OK`.
  - Arranque de escritorio Flet: `FLET_APP_RUNNING_CLEANLY`.


---

## Paquete de Correcciones y Optimización Pre-Release (`v10.62` — 2026-12-13)
- **Respaldo creado:** `backups/checkpoint_v10_61_pre_v1_fixes/` (11 archivos: `app_shell.py`, `color_analyzer.py`, `image_humanizer.py`, `image_view.py`, `pdf_view.py`, `stickman_loader.py`, `text_humanizer.py`, `text_view.py`, `vector_rules_store.py`, `visual_auditor.py`, `visual_audit_view.py`).
- **Archivos intactos (prohibidos):** `app/core/ai_detector.py`, `app/core/post_processor.py`, `app/config/learning_data.json`.
- **Correcciones y optimizaciones aplicadas:**
  1. **Bug Crítico #1 — Humanización raster `xref` en PDF (`app/ui/pdf_view.py`):** Corregido `self.source_pdf_bytes`/`self.loaded_pdf_path` por los atributos reales `self._raw_pdf_bytes` y `self.current_pdf_path` en `humanize_active_page_image()`.
  2. **Bugs Medios #4 y #5 — RAM/Velocidad 6 MP y falso positivo WebP (`app/core/image_humanizer.py`, `app/ui/image_view.py`):**
     - Migrado revelado orgánico a `float32`, LUTs de 256 niveles para S-curve/rolloff/grano, `rfft2` con downsampling `<= 768–1024 px` para auditoría y residual espectral (manteniendo resolución real de salida), grano `float32` nativo con 1 sola generación RNG y eliminación de `rgb_after`/Base64/PNGs redundantes en memoria (con `lightweight_return=True` en lotes y fallback limpio a `image_bytes_out` en `image_view.py`).
     - Añadidas `{"loop", "background", "timestamp", "duration", "icc_profile"}` a `_CONTAINER_TECH_KEYS` en `inspect_metadata_forensics()` eliminando el falso positivo `meta_after=4` en WebP.
  3. **Bugs Medios #6, #7 y Menores #8–#10 (`app/ui/app_shell.py`, `app/core/text_humanizer.py`):**
     - Migrado `http://localhost:11434` → `http://127.0.0.1:11434` en `app_shell.py` y `text_humanizer.py` y deduplicada la consulta `/api/tags` pasando `tags_info` a `detect_active_engine(tags_info=...)`.
     - Añadida guardia anti-reentrancia (`_reconnecting_ollama` + `_reconnect_lock`) en `_on_reconnect_ollama_click()` y corregida la persistencia de fallback a `LearningManager.set_ollama_model()`.
     - Retirado `nav_bar.update()` duplicado, eliminadas escrituras de muestras en `_collect_lazy_startup_data()` (seguro en instalaciones `Program Files`) y eliminado `RuntimeWarning` de `_fade_in_view` usando `loop.create_task()` / fallback síncrono. *(Se conserva la carga estable de `TextHumanizerView` para proteger los callbacks con `AppShell`.)*
  4. **Limpieza de código muerto e imports sin uso:** Retirados `_on_load_sample_pdf`, `load_and_extract_pdf`, controles huérfanos (`humanize_pdf_btn`, `prepare_type_c_btn`, `pdf_classification_chip`, `template_selector`) y comentarios residuales `Solo Juez`/`C1/D1` en `pdf_view.py`; retirado botón `"Cargar PDF de muestra"` en `visual_audit_view.py`; limpiados imports sin uso en `color_analyzer.py`, `vector_rules_store.py`, `visual_auditor.py`, `app_shell.py`, `image_view.py`, `pdf_view.py`, `stickman_loader.py` y `text_view.py`.
- **Validación real (en aislamiento sobre `tempfile.TemporaryDirectory()`):**
  - `python -m py_compile` en los 11 archivos modificados: OK (exit code 0).
  - Auditoría AST de las 6 vistas (`AppShell`, `DashboardView`, `TextHumanizerView`, `PDFHumanizerView`, `ImageHumanizerView`, `StickmanLoader`): `0` métodos `self._*` inexistentes.
  - **Check #1 (PDF raster `xref`):** `ok=True` (`Imagen (xref 7) humanizada (suave, 0 metadatos) en Página 1.`).
  - **Check #2 (WebP limpio):** `meta_after=0`, `tags=[]`.
  - **Check #3 (Imagen 6 MP `3000×2000`):** tiempo **`3.18 s`** (`< 4.0 s`, antes `19.73 s`, `-83.9%`), pico RAM **`319.2 MB`** (`< 400 MB`, antes `2,578.2 MB`, `-87.6%`), `meta_after=0`.
  - **Check #4 (`_probe_and_boot_ollama` + navegación 6 vistas):** latencia **`32.4 ms`** (`< 150 ms`, antes `3,700.2 ms`, `-99.1%`), `online=True`, `model=versa-3b-v2`, `runtime_warnings=[]`.
  - Arranque de escritorio Flet: `FLET_APP_RUNNING_CLEANLY`.


---

## Cierre Oficial `VERSA v1.0` — Limpieza General, Sincronización de Documentación y Build Final (2026-12-13)
- **Respaldo creado:** `backups/checkpoint_v10_62_pre_release/` (`versa.spec` 2,948 B, `scripts/build_release.py` 6,521 B, `app/config/history.json` 15,802 B).
- **Archivos protegidos conservados intactos:** `app/core/text_humanizer.py`, `app/core/ai_detector.py`, `app/core/post_processor.py`, `app/core/pdf_*.py`, `app/core/image_humanizer.py`, `app/config/learning_data.json`, `lora_training/`, `backups/`, `Proyecto_Humanizacion_IA/`, `app/assets/brand/*`, `app/assets/fonts/`, `app/assets/samples/muestra_texto_ia.txt` y `app/assets/animations/stickman_loader_silent.webp`.
- **1. Limpieza General y Estado de Fábrica:**
  - Eliminados de forma segura `app/assets/animations/raw/` (`41.11 MB`), `app/assets/animations/processed/` (`61.8 KB`), los 5 `.gif` sueltos de `app/assets/animations/` (`41.13 MB`), `tmp_pdf_inspection/` (`4.98 MB`), `scripts/unify_animation_gifs.py`, `app/core/humanizer_engine.py`, el duplicado raíz `Patrones Visuales de la IA.pdf`, `app/config/learning_data.backup.json` y todas las carpetas `__pycache__/`.
  - Estado de fábrica verificado: `app/config/history.json` vaciado a `[]` (UTF-8 sin BOM) y `app/config/draft_autosave.json` vacío, preservando intacta la calibración de `app/config/learning_data.json` (`versa-3b-v2`, `debug_telemetry_enabled: false`).
- **2. Actualización de Empaquetado (`versa.spec` y `scripts/build_release.py`):**
  - `versa.spec`: reemplazada la entrada obsoleta `assets/animations/processed` por `assets/animations/stickman_loader_silent.webp`, añadido `"numpy"` a `hiddenimports` y excluidos `rules_vector_db`, `processed`, `raw`, `tmp_pdf_inspection`, `.gif` y `.mp4`.
  - `scripts/build_release.py`: `audit_factory_state()` valida `ollama_model in {"versa-3b-v2", "qwen2.5:3b"}` con `README_INSTALACION.txt` alineado; `EXCLUDED_DIRS`/`EXCLUDED_EXTS` excluyen `processed`, `tmp_pdf_inspection`, `.gif` y `.mp4`; `audit_candidate_bundle()` exige `stickman_loader_silent.webp` presente y `0` archivos `.gif`.
- **3. Sincronización Total de Documentación (`documentacion de humanizacion/00`–`05`):**
  - Actualizados `00_README_GENERAL.md`, `01_ARQUITECTURA_MOTOR_TEXTO.md`, `02_JUEZ_INTERNO_Y_CALIBRACION.md`, `03_SANDBOX_CURADURIA_Y_TELEMETRIA.md`, `04_INTERFAZ_Y_ROADMAP_MULTIMODAL.md` y `05_BITACORA_CAMBIOS_Y_PRUEBAS.md` al estado real de **`VERSA v1.0`** (Dark Emerald, 6 vistas, Plan A, Juez recalibrado, `StickmanLoader` unificado y 3 módulos activos).
- **4. Validación del Build Final (`dist/VERSA_v1.0_candidate/`):**
  - `python -m py_compile scripts/build_release.py`: OK (exit code 0).
  - `python scripts/build_release.py`: **`BUILD_CANDIDATE_OK`** (`58` archivos, **`9.03 MB`** vs. `45.82 MB` previos — **`-80.3%`** de peso).
  - Auditoría directa del bundle: `BUNDLE_VERIFIED_OK | total_mb=9.03MB | webp=6.73MB | gifs=0 | mp4s=0 | bad_dirs=0 | model=versa-3b-v2 | history_len=0`.
  - Arranque de escritorio Flet (`app/main.py`): **`FLET_APP_RUNNING_CLEANLY`**.
