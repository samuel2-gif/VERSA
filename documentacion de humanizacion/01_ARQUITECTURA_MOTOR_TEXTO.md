# 01 — Arquitectura del Motor de Texto (`core/text_humanizer.py` y `core/post_processor.py`)

> **Módulos Principales:** `app/core/text_humanizer.py`, `app/core/post_processor.py`, `app/core/unicode_sanitizer.py`  
> **Funciones Independientes Exportadas:** `extraer_terminos_tecnicos()`, `destilacion()`, `narracion_A()`, `narracion_B()`

---

## 1. Filosofía Vigente (`VERSA v1.0` — Plan A: Reescritura Directa Anclada)

Tras las auditorías reales sobre modelos 3B (`versa-3b-v2`, `versa-3b` y `qwen2.5:3b`), `VERSA v1.0` adopta el **Plan A (Reescritura Directa Anclada sin `destilacion()` por defecto)**:
1. **Entrada directa del párrafo original:** En `_generate_paragraph_variants_by_micro_blocks()`, se omite la destilación intermedia en viñetas por defecto (`use_distillation_mode = False`; conservada únicamente como opción opt-in en `Configuración > Modo Avanzado > Motor & Debug`) y se pasa directamente el párrafo original a **`narracion_A`** (`temp = 0.70`) y **`narracion_B`** (`temp = 0.78`) en paralelo.
2. **Prompts minimalistas en positivo:** Se eliminaron listas extensas de reglas negativas y bloques crudos de `{terminos_tecnicos}` que inducían errores o amputaciones en modelos 3B; los prompts instruyen en positivo reescribir en español natural y directo cambiando el orden de las ideas sin omitir cifras ni términos técnicos.
3. **Ranking Anti-Copia sin contaminar el `% IA`:** En `variants.sort()`, la bandera booleana **`is_lazy_copy = (copy_similarity_pct >= 72.0)`** prioriza siempre una reescritura real coherente sobre una copia perezosa, manteniendo intacto el cálculo estadístico de `% IA`.
4. **Tope estricto de 2 intentos (`effective_max_attempts = 2`) y Rehacer Real:** Cada párrafo ejecuta como máximo 1 pasada principal + 1 reintento alternando encuadre. Para retoque manual, **`regenerate_single_paragraph_real()`** parte siempre del párrafo original completo (sin corte interno en mitades) aplicando la misma validación de integridad y coherencia.

---

## 2. Flujo Paso a Paso por Párrafo (`\n\n`)

### 2.1 Preservación Estricta de Párrafos y Unión de Saltos Huérfanos (`split_paragraphs_strict`)
El método `TextHumanizerEngine.split_paragraphs_strict(text)` ejecuta primero `_merge_orphan_line_breaks(raw_text)` antes de dividir por `\n\n`:
- Cuando un texto pegado desde PDF o Word contiene un salto simple o doble huérfano a mitad de oración —es decir, una línea termina **sin puntuación terminal** (`. ! ? : ; … » " ”`) y la siguiente línea no vacía comienza con **minúscula** o signo de continuación (`,`, `;`, `)`) (ejemplo: `"el manejo del\n\nestrés, la administración..."`)—, ambos fragmentos se unen automáticamente con un solo espacio.
- Los párrafos reales separados por puntuación final y doble salto de línea (`\n\n`) se conservan estrictamente independientes y nunca se fusionan entre sí.

### 2.1.1 Modelo Único, Cancelación en Vivo, Renderizado Progresivo y Tope de 2 Intentos
- **Modelo único (`versa-3b-v2` por defecto, con `versa-3b` y fallback automático a `qwen2.5:3b`):** `resolve_distillation_model()` devuelve siempre el modelo principal activo para eliminar *thrashing* de pesos en Ollama (`http://127.0.0.1:11434`).
- **Doble filtro de clichés (`clean_ai_cliches_and_banned`) y saneamiento final (`sanitize_final_ai_micro_marks`):** Elimina caracteres invisibles, espacios no estándar y clichés IA tanto antes como después de la inferencia.
- **Tope estricto de 2 intentos (`effective_max_attempts = 2`) + *Early Stopping*:** 1 pasada principal + máximo 1 reintento alternando encuadre; si un párrafo técnico denso queda $> 45\%$ IA con `0` entidades inventadas y `0` hits de Capa 3, se aprueba marcándolo en `judge_decisions_log` como `zona_de_mejora` (aviso `review_notice`) para retoque opcional con `regenerate_single_paragraph_real()`.
- **Cancelación inmediata y renderizado progresivo:** `humanize_text()` acepta `cancel_event: threading.Event` para detener de inmediato el `ThreadPoolExecutor` y el bucle correctivo, y `on_paragraph_ready(idx, total, text, partial_list)` para mostrar en vivo cada párrafo en el editor apenas concluye.
- **Banco de Ejemplos Humanos por Modalidad (Few-Shot rotativo + anti-contaminación):** `narracion_A()` y `narracion_B()` consultan `config/human_reference_examples.json` (caché RAM en `LearningManager`) filtrando por la modalidad activa (`estandar`, `fluido`, `academico`, etc.) y priorizando coincidencia con el encuadre (`narracion_a`/`narracion_b`), rotando 1 ejemplo por párrafo con la regla explícita `REFERENCIA DE ESTILO HUMANO (...) PROHIBIDO copiar el tema, nombres o datos`. `TextPostProcessor.check_reference_example_contamination()` detecta si alguna palabra distintiva, nombre propio o trigrama del ejemplo se filtró al párrafo generado y reintenta automáticamente sin referencia.
- **Arquitectura Híbrida (Determinista + spaCy `es_core_news_sm` + Neural):**
  - `core/nlp_guard.py` (`SpacyNLPGuard`, Singleton cargado en *Lazy Startup* con `disable=["ner"]` y fallback silencioso a Regex): blindaje alfanumérico sin guiones bajos (`XCITA1X`, `XTERM1X`), corte seguro de oraciones `>30` palabras (`>= 6` pal. y `VerbForm=Fin` en ambas mitades), Guardián `DET + NOUN` (con lista blanca de 'a' tónica inicial: *el agua, el área, el alma, el aula*), detector real de gerundios de cola (`VerbForm=Ger`) y oraciones sin verbo conjugado, y diversidad sintáctica de aperturas (`pos_`).
  - Pre-procesador (`preprocess_hybrid_deterministic`) y Post-procesador (`postprocess_hybrid_deterministic`) en `core/post_processor.py`: rotación semántica de conectores Capa 2 / patrones Capa 3 y palabras comodín de IA (`crucial`, `fundamental`, `robusto`, `panorama`, `ámbito`, `optimizar`, `implementar`, `multifacético`, `significativo`), detector Anti-Resumen de cierres de moraleja vacíos, semáforo `patch_count > 4`, y memoria anti-repetición a nivel documento.
  - Muestreo diferenciado en Ollama: `narracion_A` (`temperature=0.65, min_p=0.06, repeat_penalty=1.15`) vs. `narracion_B` (`temperature=0.85, min_p=0.08, repeat_penalty=1.20`), con prompts sin etiquetas técnicas numeradas y filtro `JUDGE_META_LEAK_REGEX` ampliado.

### 2.2 Pre-Limpieza y Post-Limpieza de Símbolos por Código (Regex)
Para garantizar que nunca pasen símbolos Markdown ni residuos de chat al texto final, el sistema aplica dos limpiadores deterministas en código:

1. **Saneamiento Unicode Previo (`UnicodeSanitizer.sanitize` en `core/unicode_sanitizer.py`):**
   - Elimina caracteres invisibles y marcas de agua de LLMs: espacios de ancho cero (`\u200b`, `\u200c`, `\u200d`), BOM (`\ufeff`) y guiones suaves (`\u00ad`).
   - Convierte espacios duros (`\u00a0`) en espacios estándar ASCII.
   - Normaliza comillas tipográficas (`“ ” ‘ ’`) a comillas rectas (`" '`) y reemplaza guiones largos de IA (`—`) por pausas naturales.

2. **Limpiador Regex de Markdown y Prefijos de Chat (`TextPostProcessor.strip_markdown_clean` en `core/post_processor.py`):**
   - **Se ejecuta obligatoriamente ANTES y DESPUÉS de llamar a Ollama** en `destilacion()`, `narracion_A()` y `narracion_B()`.
   - Elimina bloques de código (`` ``` ``), negritas (`**texto**`), cursivas (`*texto*`, `_texto_`), encabezados (`#`, `##`, `###`), viñetas residuales (`-`, `*`, `•`, `1.`) y prefijos conversacionales (`"Claro, aquí tienes:"`, `"Aquí está el párrafo:"`, `"Nota:"`, `"Explicación:"`).
   - Cuando `keep_bullets=True` (salida de `destilacion`), elimina todos los `*`, `**`, `#` y prefijos de chat pero conserva la estructura limpia de líneas `- hecho`.
   - Cuando `keep_bullets=False` (entrada a `destilacion` y salidas de `narracion_A` y `narracion_B`), aplana cualquier salto de línea o viñeta convirtiéndolo en texto corrido puro.

---

## 3. Extracción Automática de Variables por Párrafo

Antes de invocar a `destilacion()`, el motor calcula dos variables críticas a partir del párrafo original limpio:

### 3.1 Variable `{terminos_tecnicos}` (`extraer_terminos_tecnicos`)
La función `TextHumanizerEngine.extraer_terminos_tecnicos(parrafo_original, glosario_usuario)` construye automáticamente la lista de términos inalterables bajo **dos criterios exactos en Python**:

1. **Sustantivos de más de tres sílabas ($> 3$ sílabas) que aparecen más de una vez ($\ge 2$ veces) en el párrafo:**
   - Utiliza el contador silábico `TextHumanizerEngine.contar_silabas_es(palabra)`, que agrupa núcleos vocálicos en español, descarta la `u` muda en `que/qui/gue/gui` y separa hiatos (dos vocales fuertes `a, e, o` o vocal débil acentuada `í, ú`).
   - Filtra adverbios terminados en `-mente`, gerundios (`-ando`, `-iendo`) y conectores/palabras funcionales (`NON_NOUN_POLYSYLLABIC_EXCLUDE` y `STOPWORDS_ES`).
   - Ejemplo: Si `"fotosíntesis"` (5 sílabas) o `"cloroplastos"` (4 sílabas) aparecen 2 o más veces en el párrafo, se blindan automáticamente.
2. **Palabras con números o símbolos químicos/científicos:**
   - Detecta mediante expresiones regulares cualquier fórmula o token alfanumérico con dígitos (`CO2`, `H2O`, `CH4`, `H2SO4`, `98.5%`, `5G`) y siglas científicas en mayúsculas o símbolos químicos (`ATP`, `ADN`, `ARN`, `NADH`, `pH`, `NaCl`, `GPU`, `CPU`), además de compuestos técnicos (`"electrones de valencia"`, `"dióxido de carbono"`) y las palabras protegidas manualmente por el usuario.

> **Reparación Post-Narración (`_repair_deformed_technical_terms`):** Si a pesar del prompt el modelo 3B deforma un término compuesto (por ejemplo, si convierte *"electrones de valencia"* en *"electrones valiosos"*), esta función detecta la palabra cabeza seguida de la deformación y restaura automáticamente el término científico exacto.

### 3.2 Variable `{longitud_objetivo}` (Regla del 90% / Reintento al 95% / Rango 85%–115%)
- **Cálculo inicial al 90%:** Antes de llamar a `narracion_A` y `narracion_B`, se calcula:
  ```python
  palabras_original = max(1, len(parrafo_limpio.split()))
  longitud_objetivo_90 = max(5, int(palabras_original * 0.90))
  ```
  Este límite del 90% obliga a `qwen2.5:3b` a priorizar datos duros y eliminar adjetivos decorativos o conectores de relleno.
- **Reintento automático al 95%:** Si el texto devuelto por `narracion_A` o `narracion_B` queda por debajo del **85%** de las palabras del original (`len(cand_txt.split()) < int(palabras_original * 0.85)`) perdiendo información relevante, el motor ajusta automáticamente la variable a `int(palabras_original * 0.95)` y reintenta la llamada.
- **Rango aceptable del Validador de Integridad:** El texto final debe situarse entre el **85% y el 115%** de la longitud original (`min_word_ratio=0.85`, `max_word_ratio=1.15` en `TextPostProcessor.validate_candidate_integrity`).

---

## 4. Las 3 Funciones Independientes sin Estado Compartido

En `app/core/text_humanizer.py`, la generación está separada en tres funciones autónomas. Lo único que fluye de la primera hacia las otras dos son las `{viñetas}` y las variables precalculadas `{terminos_tecnicos}` y `{longitud_objetivo}`:

### 4.1 Función 1: `destilacion(parrafo_original)`
- **Ejecución:** Secuencial y solitaria al inicio del procesamiento del párrafo.
- **Prompt literal utilizado:**
  ```text
  Lee este texto y extrae solo los datos importantes.
  Escríbelos como lista de viñetas muy cortas y simples.
  Sin conectores, sin adornos, sin opiniones.
  Solo los hechos en el orden que quieras.

  Texto:
  {parrafo_original}
  ```
- **Validación intermedia de cobertura (`validate_and_repair_bullet_coverage`):** Antes de lanzar las narraciones, Python verifica que todos los `{terminos_tecnicos}` estén presentes en las viñetas. Si el extractor omitió alguno, lo inyecta de forma telegráfica sin arrastrar la sintaxis original.

### 4.2 Función 2: `narracion_A(vinetas, terminos_tecnicos, longitud_objetivo)`
- **Encuadre:** Oral / Conversacional (explicación natural a un compañero).
- **Prompt literal utilizado:**
  ```text
  Acabas de leer estos puntos sobre el tema:

  {viñetas}

  Explícaselos a un compañero que no sabe nada del tema. 
  Habla con naturalidad, como si fuera una conversación. 
  Puedes empezar por cualquier punto, no tienes que seguir el orden.
  No hace falta que sea perfecto ni que tenga conclusión.
  No uses: "no solo... sino que", "asimismo", "a través de", "cabe destacar", "en conclusión", "abrió nuevas puertas".
  Conserva exactamente estos términos técnicos sin cambiarlos: {terminos_tecnicos}
  Redacta en español gramaticalmente correcto usando todos sus artículos (el, la, los, un, una), sin estilo telegrama.
  Devuelve únicamente el párrafo en texto corrido, sin asteriscos ni viñetas.
  Máximo {longitud_objetivo} palabras.
  ```

### 4.3 Función 3: `narracion_B(vinetas, terminos_tecnicos, longitud_objetivo)`
- **Encuadre:** Nota técnica corta y directa (una idea por oración, sin introducción ni cierre).
- **Prompt literal utilizado:**
  ```text
  Tienes estos datos:

  {viñetas}

  Escribe una nota corta y directa para alguien que necesita entender esto rápido. Sin introducción, sin cierre, sin adornos.
  Una idea por oración. Si algo no es importante, no lo pongas.
  Prohibido: "revolucionario", "eficaz", "único", "mediante", "a través de", "no solo... sino", "tanto... como", "enfrentar los retos", "creando un impacto".
  Estos términos van exactamente como están: {terminos_tecnicos}
  Redacta oraciones completas en español fluido con todos sus artículos, sin cortar palabras ni invertir causas y efectos.
  Devuelve únicamente el párrafo en texto corrido, sin asteriscos ni viñetas.
  Máximo {longitud_objetivo} palabras.
  ```

> **Inyección Dinámica de Prohibiciones (Paso 8):** Si el archivo `logs/debug_candidatas.json` existe y contiene rechazos previos, ambas funciones (`narracion_A` y `narracion_B`) agregan automáticamente debajo de su línea de prohibiciones los **3 patrones más frecuentes** convertidos en ejemplos concretos contrastados (`No escribas: «...» → Escribe así sin esa estructura: «...»`).

---

## 5. Orden de Ejecución, Paralelismo y Tolerancia a Fallos

```text
                       [ Párrafo Original (> 45% IA) ]
                                      |
                                      v
              +-----------------------------------------------+
              | 1. extraer_terminos_tecnicos() + long_90      |
              | 2. destilacion(parrafo_original) [SECUENCIAL] |
              +-----------------------+-----------------------+
                                      |
                                  {viñetas}
                                      |
             +------------------------+------------------------+
             | ThreadPoolExecutor(max_workers=2) [EN PARALELO] |
             v                                                 v
+-----------------------------+               +-----------------------------+
|         narracion_A         |               |         narracion_B         |
|  (Encuadre Oral / Natural)  |               |   (Encuadre Nota Técnica)   |
+--------------+--------------+               +--------------+--------------+
               |                                             |
               +----------------------+----------------------+
                                      |
                    [ Tolerancia a Fallos / Timeouts ]
          (Si A o B falla, el sistema continúa con la que terminó)
                                      |
                                      v
                    [ Juez Interno de 3 Capas elige Ganadora ]
```

### Mecanismo de Tolerancia a Fallos
En `_generate_paragraph_variants_by_micro_blocks`, cada tarea paralela se ejecuta dentro de un bloque seguro `_run_narration_task`:
- Si `narracion_A` o `narracion_B` sufre un `TimeoutError` (límite de 22 segundos por petición HTTP a Ollama) o devuelve una respuesta vacía, `_run_narration_task` captura la excepción y retorna `None`.
- El recolector `as_completed([fut_a, fut_b])` conserva automáticamente la candidata que sí finalizó y continúa el flujo hacia el Juez Interno **sin mostrar errores ni interrumpir la experiencia del usuario**.
- En el caso extremo de que el servidor local de Ollama se apague a mitad de ejecución y ambas fallen, el motor construye un párrafo de respaldo limpio a partir de las viñetas validadas.

---

## 6. Selector de Intensidad (`REWRITE_LEVELS`)

El selector de intensidad de la interfaz (`ui/text_view.py` $\rightarrow$ `TextHumanizerEngine.REWRITE_LEVELS`) controla exactamente cómo se orquestan las tres llamadas y el número de pasadas:

| Modo en UI | Pasadas Máx. | Llamadas por Párrafo Alto ($\ge 45\%$ IA) | Comportamiento Técnico Exacto | Caso de Uso Ideal |
| :--- | :---: | :---: | :--- | :--- |
| **Suave** | `1` | `destilacion` $\rightarrow$ `narracion_A` | Ejecuta `destilacion` en secuencia seguida **únicamente de `narracion_A`**, sin lanzar `narracion_B` y sin segunda pasada. | Textos cortos, dispositivos móviles o cuando la velocidad es prioridad absoluta. |
| **Medio** | `1` | `destilacion` $\rightarrow$ (`narracion_A` $\parallel$ `narracion_B`) | Ejecuta `destilacion` seguida de **`narracion_A` y `narracion_B` en paralelo**. El Juez Interno evalúa ambas y elige la ganadora en **una sola pasada completa**. | Modo estándar por defecto para la gran mayoría de textos académicos, narrativos o descriptivos. |
| **Fuerte** | `2` | `destilacion` $\rightarrow$ (`narracion_A` $\parallel$ `narracion_B`) + **2ª Pasada Selectiva** |Igual que *Medio* en la 1ª pasada, pero después verifica qué párrafos individuales siguen por encima del umbral configurado (`realistic_ai_target_threshold = 52.0%` o con coincidencias en Capa 3) y ejecuta una **segunda pasada completa únicamente sobre esos párrafos**, con un tope absoluto de **2 pasadas totales**. | Textos complejos o muy densos en Escritorio (PC) que requieren máxima reducción de patrones IA. |

---

## 7. Secciones Vivas para Mantenimiento Futuro

- **[ACTUALIZAR AQUÍ — Ajustes en Prompts de Destilación / Narración]:** Si en futuras pruebas se modifica alguna línea de `destilacion()`, `narracion_A()` o `narracion_B()`, actualizar los bloques literales de la Sección 4.
- **[ACTUALIZAR AQUÍ — Nuevas Reglas de Extracción de Términos Técnicos]:** Documentar aquí cualquier nuevo sufijo científico o regla morfológica que se agregue a `extraer_terminos_tecnicos()`.


---

## 8. Configuración de Release Limpio (`VERSA v1.0`)
- **Modelo principal por defecto:** **`versa-3b-v2`** vía Ollama (`http://127.0.0.1:11434`), con soporte seleccionable para `versa-3b` y **fallback automático al modelo base público `qwen2.5:3b`** (o al primer modelo instalado en `/api/tags`) si `versa-3b-v2` no está presente.
- **Resiliencia sin Ollama:** Si Ollama no está instalado o el servicio local `http://127.0.0.1:11434` está inactivo, la aplicación arranca en modo offline sin bloquear la interfaz, ofrece reconexión en 1 clic desde la píldora superior (con intento automático de `ollama serve`) y permite usar auditoría local, PDF e Imagen sin bloqueos.
