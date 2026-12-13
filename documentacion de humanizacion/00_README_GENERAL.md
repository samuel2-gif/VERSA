# 00 — README General: VERSA (Versa Prose Processor)

> **Estado del Documento:** Release Oficial **`VERSA v1.0`** (`scale_version: 10`, Design System **Dark Emerald**)  
> **Ruta raíz del código ejecutable:** `app/`  
> **Punto de entrada:** `app/main.py`  
> **Identidad de marca y assets:** `app/assets/brand/` (`versa_mark.png`, `versa_mark_64.png`, `versa_logo_full.png`, `versa_icon.ico`, `versa_mark.svg`) y `app/assets/animations/stickman_loader_silent.webp`

---

## 1. Visión General del Proyecto

**VERSA (Versa Prose Processor)** —evolución directa de *Humanizador Multimodal de IA*— es una aplicación de escritorio multiplataforma desarrollada en **Python + Flet** diseñada para eliminar las marcas de agua estadísticas, sintácticas y léxicas generadas por modelos de lenguaje (LLMs como ChatGPT, GPT-4, Claude y Gemini), manteniendo fidelidad semántica, citas académicas APA/IEEE y fluidez natural.

### 1.1 Problema que Resuelve
Los detectores modernos de contenido generado por inteligencia artificial (**GPTZero**, **Turnitin**, **ZeroGPT**) no solo evalúan palabras aisladas; detectan tres huellas profundas:
1. **Uniformidad rítmica y baja varianza (*Low Burstiness*):** Oraciones consecutivas con longitudes casi idénticas (16–22 palabras) y baja entropía léxica.
2. **Inercia de paráfrasis (*Syntactic Watermarking*):** Cuando un modelo local pequeño (`qwen2.5:3b`) intenta reescribir viendo el párrafo original de ChatGPT, conserva inconscientemente el esqueleto sintáctico del original (construcciones correlativas como *"no solo X sino que también Y"*, cierres de impacto genérico como *"abrió nuevas puertas"* o enumeraciones tripartitas con preposición variada).
3. **Marcas invisibles Unicode y residuos Markdown:** Espacios de ancho cero (`\u200b`, `\u200c`, `\u200d`), espacios duros (`\u00a0`), guiones largos tipográficos (`—`), asteriscos (`*`, `**`) y prefijos conversacionales de asistente.

### 1.2 Objetivos Técnicos y Módulos Activos (`VERSA v1.0`)
- **Centro de Trabajo Unificado (`DashboardView` + `AppShell`):** 6 vistas en tema **Dark Emerald** (`Inicio`, `Texto`, `PDF`, `Imagen`, `Auditoría`, `Configuración`) con sidebar colapsable (`220 px` ↔ `68 px`), navegación móvil responsive (`< 768 px`) y `StickmanLoader` silencioso unificado en los 3 módulos.
- **Módulo Texto (Plan A — Reescritura Directa Anclada):** Dos variantes paralelas en positivo (`narracion_A` y `narracion_B`) directamente desde el párrafo original (sin `destilacion()` por defecto), ranking anti-copia (`is_lazy_copy >= 72%`), tope de 2 intentos, preservación de términos técnicos y exportación `.docx` (con formato APA 7 opcional).
- **Módulo PDF / Canva:** Carga `< 1 s/pág`, Escudo Científico Multidisciplinario (Matemáticas/Computer Modern, Química, Física, Biología, Computación), Edición Quirúrgica transparente (`0 Info + 0 XMP`), Reconstrucción Editorial unificada con comparador `Original / Reconstruido`, Canva `.pptx`/`.csv` y puente raster `xref` (humanización orgánica + Wikimedia Commons).
- **Módulo Imagen:** Clasificador (`fotografia`/`ilustracion`/`captura`/`vector`), auditor forense de metadatos y rasgos visibles, revelado orgánico `float32` (`Suave`/`Medio`/`Fuerte`), purga total de metadatos (`0` etiquetas en PNG/JPG/WebP) + EXIF opcional en JPG, regiones selectivas (`protected_rects`/`watermark_remove_rects`), foto de referencia (`blend_reference_region`) y lotes con cancelación cooperativa.
- **Evaluación Local Adversaria de 3 Capas y Aprendizaje Blindado:** `StrictAdversarialAuditor` (sesgo ZeroGPT `14.0`, promedio ponderado + `MAD * 0.15`, `copy_similarity_pct` desacoplado del `% IA`) y Laboratorio/Sandbox A/B encapsulado bajo `Configuración > Modo Avanzado` (apagado por defecto).

---

## 2. Arquitectura General del Sistema (Diagrama ASCII)

```text
+-----------------------------------------------------------------------------------+
|                        ENTRADA DEL USUARIO (Texto / Archivo)                      |
+-----------------------------------------+-----------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
| PASO 0: SANEAMIENTO UNICODE Y REGEX PRE-OLLAMA                                    |
| - core/unicode_sanitizer.py: Purga \u200b, \u00a0, comillas curvas y guiones (—)  |
| - core/post_processor.py: strip_markdown_clean() elimina *, **, #, viñetas y chat |
| - División estricta e independiente por párrafos (\n\n)                           |
+-----------------------------------------+-----------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
| PASO 1: TRIAJE RÁPIDO LOCAL POR PÁRRAFO (StrictAdversarialAuditor.audit_text)     |
| - ¿El párrafo ya marca < 45.0% IA (triage_skip_threshold)?                        |
|   ├── SÍ --> Se conserva 100% intacto (ahorro de cómputo y preservación humana)   |
|   └── NO --> Pasa al Flujo de 3 Llamadas Independientes (Destilación + Narración) |
+-----------------------------------------+-----------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
| PASO 2: EXTRACCIÓN PREVIA DE VARIABLES POR PÁRRAFO (core/text_humanizer.py)       |
| - {terminos_tecnicos}: Sustantivos > 3 sílabas repetidos (>1 vez) + químicos/num  |
|   (ej. CO2, H2O, ATP) + compuestos técnicos ("electrones de valencia")            |
| - {longitud_objetivo}: int(palabras_original * 0.90) (reintento al 95% si < 85%)  |
+-----------------------------------------+-----------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
| PASO 3: FLUJO DE 3 LLAMADAS INDEPENDIENTES SIN ESTADO COMPARTIDO                  |
|                                                                                   |
|   [1] destilacion(parrafo_original)  --> (Secuencial, 1 sola vez por párrafo)     |
|                 |                        Produce únicamente {viñetas} limpias     |
|                 +------------------------+------------------------+               |
|                 | (ThreadPoolExecutor en paralelo: Modo Medio/Fuerte)             |
|                 v                                                 v               |
|   [2] narracion_A(vinetas, terminos, 90%)       [3] narracion_B(vinetas, terminos, 90%)
|       (Encuadre Oral / Conversacional)              (Encuadre Nota Técnica Directa)
+-----------------+-------------------------------------------------+---------------+
                  |                                                 |
                  +------------------------+------------------------+
                                           | (Tolerancia a fallos + Limpieza Regex Post-Ollama)
                                           v
+-----------------------------------------------------------------------------------+
| PASO 4: JUEZ INTERNO DE 3 CAPAS Y ENSAMBLADO (core/ai_detector.py)                |
| - Capa 1: Puntaje Estadístico Base (0-100: Burstiness, Perplejidad, Sesgo)        |
| - Capa 2: Conectores Simples + Validador Eliminatorio (85%-115% pal., glosario)   |
| - Capa 3: Patrones Sintácticos Compuestos (Familias A, B y C: -10 a -15 pts duros)|
| - Regla de desempate por longitud si diferencia entre A y B es <= 3.0 puntos      |
| - Pasada Final de Burstiness Post-Elección (rompe ternas con diferencia < 4 pal.) |
+-----------------------------------------+-----------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
|                      TEXTO FINAL HUMANIZADO + TELEMETRÍA                          |
| - Historial limpio en config/learning_data.json (solo textos aprobados)           |
| - Rechazos opcionales en logs/debug_candidatas.json (alimenta Top-3 Paso 8)       |
+-----------------------------------------------------------------------------------+
```

---

## 3. Requisitos del Sistema y Variables de Entorno

### 3.1 Software Base
- **Sistema Operativo:** Windows 10/11 (64-bit), Linux o macOS (soporte futuro de empaquetado para Android vía Flet).
- **Python:** `3.11+` (compatible con `3.12` y `3.13`).
- **Framework UI:** `flet >= 0.25.0` / `1.1.2`.
- **Librerías Científicas y Documentales:** `numpy`, `requests`, `Pillow`, `PyMuPDF` (`fitz`), `python-docx`.
- **Motor LLM Local:** [Ollama](https://ollama.com/) ejecutándose en `http://127.0.0.1:11434` (evita doble latencia IPv6 de `localhost` en Windows).

### 3.2 Modelo Único de Ollama (Sin Thrashing de RAM/VRAM)
VERSA `v1.0` utiliza **un solo modelo principal** con normalización automática de `:latest` y fallback inmediato:

| Rol en el Pipeline | Variable en Código | Modelo por Defecto | Modelos Soportados / Fallback |
| :--- | :--- | :--- | :--- |
| **Motor Principal (Texto y PDF)** | `DEFAULT_OLLAMA_MODEL` / `OLLAMA_PRIMARY_MODEL` | **`versa-3b-v2`** | `versa-3b-v2`, `versa-3b`, fallback automático a **`qwen2.5:3b`** (o primer modelo en `/api/tags`) |

### 3.3 Optimizaciones de Rendimiento Integradas
- **Arranque Diferido (*Lazy Startup*) y Sondeo Rápido (`127.0.0.1`):** La ventana de Flet se dibuja de inmediato mientras un hilo `daemon=True` hidrata la caché de reglas, verifica Ollama (`/api/tags` en una sola petición `< 40 ms` vía `127.0.0.1`) y sincroniza la base vectorial.
- **Caché en RAM (`LearningManager._STATE_CACHE` y `_PATTERNS_CACHE`):** Evita lecturas repetitivas de `learning_data.json` y `patrones_ia.json` desde disco durante el ciclo de evaluación.
- **Base Vectorial NumPy con `rules_hash` persistente (`config/rules_vector_db/index_meta.json`):** Omite la reindexación de vectores al arrancar cuando las reglas no cambiaron.
- **Precompilación única de Regex (`re.compile`):** Todas las expresiones regulares de `TextPostProcessor` y `StrictAdversarialAuditor` se compilan una sola vez al cargar el módulo.
- **Tope de 2 intentos por párrafo (Plan A):** `effective_max_attempts = 2` (pasada inicial + máximo 1 reintento alternando encuadre) con *Early Stopping* y ranking anti-copia `is_lazy_copy >= 72%`.
- **Motor de Imagen optimizado (`float32` + LUT + `rfft2`):** Procesamiento de fotos 6 MP (`3000×2000`) en `~3.2 s` y pico de RAM `~319 MB` (`-87%` vs. `float64`).
- **Perplejidad cruzada (Binoculars) opcional:** Desactivada por defecto (`binoculars_enabled: False`); activable en `Configuración > Modo Avanzado > Motor & Debug`.

### 3.4 Variables de Configuración de Ollama y del Motor
Para que el paralelismo de `narracion_A` y `narracion_B` mediante `ThreadPoolExecutor(max_workers=2)` funcione a máxima velocidad en Ollama local sin encolamiento bloqueante, se recomienda configurar en el entorno del sistema:

```powershell
# Permitir que Ollama atienda 2 peticiones concurrentes (narracion_A || narracion_B)
$env:OLLAMA_NUM_PARALLEL = "2"

# Mantener un solo modelo cargado en VRAM si la GPU tiene <= 6 GB
$env:OLLAMA_MAX_LOADED_MODELS = "1"

# Variables opcionales del motor (valores por defecto integrados en core/text_humanizer.py)
$env:OLLAMA_URL = "http://127.0.0.1:11434"
$env:OLLAMA_MODEL = "versa-3b-v2"
$env:HUMANIZER_EVALUATOR_ENDPOINT = "" # Vacío = evaluador local desacoplado
```

> **Nota sobre `keep_alive`:** Todas las peticiones JSON a `POST /api/generate` envían explícitamente `"keep_alive": "15m"` para mantener los pesos residentes en RAM/VRAM entre párrafos y evitar penalizaciones de arranque en frío (*cold-start latency*).

---

## 4. Guía Rápida de Instalación y Ejecución

### 4.1 Preparar Modelos en Ollama
```powershell
# 1. Verificar que el servidor de Ollama esté activo
ollama list

# 2. Modelo base público (usado automáticamente como fallback si no tienes versa-3b-v2)
ollama pull qwen2.5:3b
```

### 4.2 Instalar Dependencias de Python
```powershell
pip install flet numpy requests pillow pymupdf python-docx
```

### 4.3 Ejecutar la Aplicación
```powershell
python "app/main.py"
```

---

## 5. Estructura Completa de Carpetas del Repositorio

```text
humanizar textos/
│
├── documentacion de humanizacion/           # Documentación técnica modular del proyecto
│   ├── 00_README_GENERAL.md                 # Visión general, requisitos, instalación y árbol del repo
│   ├── 01_ARQUITECTURA_MOTOR_TEXTO.md       # Pipeline de texto: Regex, 3 llamadas, paralelismo y modos
│   ├── 02_JUEZ_INTERNO_Y_CALIBRACION.md     # Juez de 3 Capas, desempate <=3 pts y calibración externa
│   ├── 03_SANDBOX_CURADURIA_Y_TELEMETRIA.md # Esquema learning_data.json, Curador, Sandbox y debug JSON
│   ├── 04_INTERFAZ_Y_ROADMAP_MULTIMODAL.md  # UI en Flet, arquitectura híbrida móvil y módulos visuales
│   └── 05_BITACORA_CAMBIOS_Y_PRUEBAS.md     # Historial cronológico de pruebas (100% -> 32% IA) y plantilla
│
├── lora_training/                           # Tubería de entrenamiento LoRA para modelo propio (versa-3b)
│   ├── build_dataset.py                     # Generador inverso Humano -> IA formal (JSONL + checkpointing)
│   ├── train_versa_lora.ipynb               # Notebook Google Colab (T4) + Unsloth + exportación GGUF Q4_K_M
│   ├── Modelfile                            # Receta Ollama para versa-3b (ChatML Qwen2.5 + parámetros VERSA)
│   ├── README_LORA.md                       # Guía rápida paso a paso (1 a 4)
│   └── raw_human_texts/                     # Carpeta opcional para textos humanos adicionales (.txt)
│
├── app/                                     # Código fuente principal de la aplicación
│   ├── main.py                              # Punto de entrada Flet (ventana 1280x860, tema oscuro)
│   │
│   ├── config/                              # Persistencia JSON de aprendizaje y reglas sintácticas
│   │   ├── learning_data.json               # Estado evolutivo, puntos, sesgos, reglas 3+3 y Sandbox
│   │   ├── learning_data.backup.json        # Respaldo espejo automático contra corrupción de escritura
│   │   ├── patrones_ia.json                 # Familias A, B y C de Capa 3 y ejemplos contrastados
│   │   └── history.json                     # Historial local de textos finales aprobados
│   │
│   ├── core/                                # Lógica de negocio, NLP, Juez Interno y conectores LLM
│   │   ├── __init__.py                      # Exportación pública de motores y funciones independientes
│   │   ├── text_humanizer.py                # Motor de 3 llamadas (destilacion, narracion_A, narracion_B)
│   │   ├── ai_detector.py                   # Juez Interno de 3 Capas (StrictAdversarialAuditor)
│   │   ├── post_processor.py                # Limpiador Regex pre/post Ollama y validador 85%-115%
│   │   ├── evaluator_service.py             # Servicio desacoplado de ensamblado y evaluación (Híbrido)
│   │   ├── learning_manager.py              # Calibración, Curador 2 etapas, Sandbox, Rollback y Debug
│   │   ├── unicode_sanitizer.py             # Purga de marcas invisibles (\u200b, \u00a0) y guiones (—)
│   │   ├── style_profiler.py                # Clonación estadística del estilo personal del usuario
│   │   ├── history_manager.py               # Gestión de historial de ejecuciones exitosas
│   │   ├── docx_exporter.py                 # Exportación limpia a Microsoft Word (.docx + APA 7)
│   │   ├── image_humanizer.py               # [PRODUCCIÓN] Clasificador, auditor forense y revelado orgánico float32
│   │   ├── pdf_extractor.py                 # [PRODUCCIÓN] Extracción estructural + Escudo Científico Multidisciplinario
│   │   ├── pdf_builder.py                   # [PRODUCCIÓN] Humanización PDF, Reconstrucción Editorial y Canva .pptx/.csv
│   │   ├── pdf_surgical_editor.py           # [PRODUCCIÓN] Edición quirúrgica transparente (0 Info + 0 XMP) y xref raster
│   │   ├── pdf_sanitizer.py                 # [PRODUCCIÓN] Purga de metadatos PDF e imágenes
│   │   ├── real_image_fetcher.py            # [PRODUCCIÓN] Buscador Wikimedia Commons sin API key + resiliencia offline
│   │   ├── color_analyzer.py                # Análisis cromático auxiliar
│   │   └── presentation_stylist.py          # Reglas editoriales auxiliares
│   │
│   ├── ui/                                  # Componentes visuales modulares en Flet 1.1.2 (Dark Emerald)
│   │   ├── __init__.py                      # Exporta AppShell
│   │   ├── app_shell.py                     # Sidebar colapsable (6 vistas), barra superior, reconexión Ollama y F11
│   │   ├── dashboard_view.py                # [PRODUCCIÓN] Centro de trabajo VERSA (Inicio + actividad reciente)
│   │   ├── text_view.py                     # [PRODUCCIÓN] Texto, Auditoría (Diff/Feedback) y Configuración (> Modo Avanzado)
│   │   ├── pdf_view.py                      # [PRODUCCIÓN] Estudio PDF / Canva 50/50 + Reconstrucción Editorial + xref
│   │   ├── image_view.py                    # [PRODUCCIÓN] Estudio de Imágenes 50/50 + foto de referencia + lotes
│   │   ├── stickman_loader.py               # [PRODUCCIÓN] Loader silencioso unificado (WebP) para Texto, PDF e Imagen
│   │   └── theme.py                         # Design System Dark Emerald (`#090D0B` / `#10B981`)
│   │
│   ├── assets/                              # Recursos estáticos de producción
│   │   ├── animations/stickman_loader_silent.webp  # Bucle silencioso nativo de StickmanLoader
│   │   ├── brand/                           # Identidad Dark Emerald (versa_icon.ico, versa_logo_full.png, versa_mark*.png)
│   │   ├── fonts/                           # Fuentes de soporte
│   │   └── samples/muestra_texto_ia.txt     # Muestra de texto accesible desde Configuración > Modo Avanzado
│   │
│   └── config/                              # Estado de fábrica y reglas sintácticas
│       ├── learning_data.json               # Calibración base (`scale_version: 10`, `versa-3b-v2`, telemetría OFF)
│       ├── patrones_ia.json                 # Familias A, B y C de Capa 3
│       └── history.json                     # Vacío (`[]`) en estado de fábrica
│
├── scripts/
│   ├── build_release.py                     # Ensamblador y auditor de privacidad del bundle final VERSA v1.0
│   └── prepare_loader_video.py              # Utilidad de regeneración del WebP silencioso del loader
└── versa.spec                               # Especificación PyInstaller limpia (incluye WebP + numpy, sin basura)
```

---

## 6. Secciones Vivas para Mantenimiento Futuro

- **[ACTUALIZAR AQUÍ — Nuevos Requisitos o Dependencias]:** Registrar cualquier librería adicional o nuevo modelo ligero de Ollama (ej. `qwen2.5:7b` o `gemma2:2b`) cuando se incorpore al pipeline.
- **[ACTUALIZAR AQUÍ — Instrucciones de Despliegue en GitHub / APK]:** Documentar comandos de `flet build apk` o contenedor Docker para el servidor evaluador híbrido cuando se publique la versión móvil.
