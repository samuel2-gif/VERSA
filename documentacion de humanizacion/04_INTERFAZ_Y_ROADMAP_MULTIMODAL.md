# 04 — Interfaz Gráfica VERSA v1.0 en Flet (`ui/` y `core/`)

> **Identidad Oficial:** **VERSA (Versa Prose Processor) — `v1.0` (Design System Dark Emerald)**  
> **Framework:** Flet `1.1.2` (cero emojis, 100% `ft.Icons.*`, layout estático sin scroll global)  
> **Módulos de UI en Producción (6 Vistas Activas):** `app/main.py`, `app/ui/app_shell.py`, `app/ui/dashboard_view.py`, `app/ui/text_view.py`, `app/ui/pdf_view.py`, `app/ui/image_view.py`, `app/ui/stickman_loader.py`, `app/ui/theme.py`  
> **Assets de Producción:** `app/assets/brand/` (`versa_mark.png`, `versa_mark_64.png`, `versa_logo_full.png`, `versa_icon.ico`, `versa_mark.svg`) y `app/assets/animations/stickman_loader_silent.webp`

---

## 1. Sistema Visual Dark Emerald (`app/ui/theme.py`)

VERSA `v1.0` utiliza un sistema visual **Dark Emerald** unificado con `0` colores hexadecimales hardcodeados fuera de `theme.py` (salvo las 4 tintas de exportación PDF en `pdf_view.py`):

| Token | Valor Hex | Uso Estricto |
| :--- | :---: | :--- |
| `BG_MAIN` | `#090D0B` | Fondo base principal de la aplicación |
| `BG_PANEL` | `#0E1511` | Barra superior, sidebar colapsable y paneles contenedores |
| `BG_CARD` | `#131C17` | Tarjetas elevadas (`border_radius = 12px`) |
| `BG_ELEVATED` | `#18231C` | Estados vacíos, hover de navegación y chips activos |
| `BG_INPUT` | `#0C120F` | Cajas de texto `Entrada` / `Salida` y campos de control |
| `BORDER_SUBTLE` / `BORDER_STRONG` | `#26352C` / `#34483B` | Bordes uniformes y zonas de carga |
| `TEXT_PRIMARY` / `TEXT_SECONDARY` | `#ECF2EE` / `#9AB0A3` | Tipografía limpia de alto contraste |
| `ACCENT_PRIMARY` / `ACCENT_BRIGHT` | `#10B981` / `#34D399` | Verde Emerald para acciones primarias (`Analizar`, `Humanizar PDF`, `Exportar`, módulo activo) |

---

## 2. Arquitectura de 6 Vistas con Sidebar Colapsable (`app/ui/app_shell.py`)

La navegación se centraliza en una **sidebar colapsable** (`220 px` ↔ `68 px`) en escritorio y una `NavigationBar` inferior automática en pantallas `< 768 px`, usando caché persistente `_view_cache` en `ft.Stack` y transición suave de opacidad (`180 ms EASE_OUT`):

```text
+-----------------------------------------------------------------------------------+
| BARRA SUPERIOR VERSA (ui/app_shell.py)                                            |
| [Logo Emerald] VERSA              [● versa-3b-v2 activo (clic=reconectar)] [Hist] [F11] |
+-------------------+---------------------------------------------------------------+
| SIDEBAR (6 VISTAS)| CONTENIDO ACTIVO (ft.Stack con caché persistente)             |
|                   |                                                               |
| 0. Inicio         | DashboardView (dashboard_view.py):                            |
|                   |  - Tarjeta protagonista "Humanizador de Textos IA"            |
|                   |  - Accesos directos a "Herramientas PDF" e "Imagen"           |
|                   |  - Actividad reciente real desde config/history.json          |
|                   |                                                               |
| 1. Texto          | TextHumanizerView (text_view.py — layout 50/50 sin scroll):   |
|                   |  - Intensidad Suave | Medio | Fuerte, Perfil de voz, Palabras |
|                   |    protegidas, [Analizar] / [Cancelar], Mapa de Calor,        |
|                   |    Pasada 1, APA 7, Exportar .docx, Copiar y Rehacer párrafo  |
|                   |  - Overlay StickmanLoader silencioso durante generación       |
|                   |                                                               |
| 2. PDF            | PDFHumanizerView (pdf_view.py — layout 50/50 sin scroll):     |
|                   |  - Cabecera compacta de 2 filas + desplegable Opciones        |
|                   |    (rango de páginas, metadatos, Escudo, APA 7)               |
|                   |  - Visor izquierdo + StickmanLoader + Comparador Original /   |
|                   |    Reconstruido + Puente raster xref (Humanizar/Reemplazar/   |
|                   |    Wikimedia Commons)                                         |
|                   |  - Panel derecho de bloques editables + Exportar destacado    |
|                   |    (PDF quirúrgico/editorial, Canva .pptx, Canva .csv)        |
|                   |                                                               |
| 3. Imagen         | ImageHumanizerView (image_view.py — layout 50/50 sin scroll): |
|                   |  - Estado vacío limpio (sin botones duplicados)               |
|                   |  - Visor izquierdo + StickmanLoader + Original/Procesada +    |
|                   |    Zoom 100% + navegación de lotes con Cancelar cooperativo   |
|                   |  - Columna derecha: Auditoría Forense compacta, Presets y     |
|                   |    Formato (PNG/JPG/WebP + EXIF opcional JPG), Regiones       |
|                   |    selectivas + Foto de referencia y Exportar destacado       |
|                   |                                                               |
| 4. Auditoría      | Subvista Auditoría (text_view.py):                            |
|                   |  - Comparador Diff Visual (clichés tachados + lado a lado)    |
|                   |  - Tarjetas por párrafo + Doble puntaje (Precisión | Calidad) |
|                   |                                                               |
| 5. Configuración  | Subvista Configuración (text_view.py):                        |
|                   |  - Estado del motor local, métricas y Banco de Ejemplos       |
|                   |  - Interruptor "Modo Avanzado" (apagado por defecto) que      |
|                   |    encapsula Reglas & Sandbox A/B, Benchmark & Rollback,      |
|                   |    Sesgos por Detector, Selector de modelo (versa-3b-v2,      |
|                   |    versa-3b, qwen2.5:3b), Cargar texto de muestra y Debug     |
+-------------------+---------------------------------------------------------------+
```

---

## 3. Controles UX, Rendimiento y `StickmanLoader` Unificado

1. **Arranque Diferido (*Lazy Startup*) y Sondeo Rápido (`127.0.0.1`):** `main.py` pinta `AppShell` al instante mientras un worker verifica Ollama en una sola consulta HTTP (`< 40 ms` vía `http://127.0.0.1:11434/api/tags`), sincroniza `LocalRulesVectorStore` (con `rules_hash`) y calienta `SpacyNLPGuard` sin escribir archivos de muestra en disco.
2. **Reconexión en 1 Clic (`_on_reconnect_ollama_click`):** Pulsar la píldora superior del motor intenta arrancar `ollama serve` sin ventana si está instalado, verifica modelos con guardia anti-reentrancia y persiste el fallback vía `LearningManager.set_ollama_model()`.
3. **`StickmanLoader` Unificado en Texto, PDF e Imagen (`app/ui/stickman_loader.py`):**
   - Reproduce el bucle silencioso nativo `app/assets/animations/stickman_loader_silent.webp` (`0` pistas de audio, sin plugins externos en Flet `1.1.2`, con fallback automático a `ProgressRing`).
   - En **Texto** usa la API de rondas (`start`, `update_progress`, `trigger_round_verdict`, `finish_approved_and_fade_out`, `stop`).
   - En **PDF** e **Imagen** usa el modo genérico thread-safe (`start(title=..., subtitle=..., generic_mode=True)` + `update_status(title, subtitle, progress)`) sobre el visor izquierdo en `ft.Stack`, dejando el botón `Cancelar` siempre accesible en la barra superior y garantizando cierre seguro en `finally:`.
4. **Atajos y Autoguardado:** `F11` alterna únicamente `page.window.full_screen` sin reiniciar workers activos; `Ctrl+Enter` lanza el análisis en `Texto`; el borrador de `Entrada` se autoguarda con *debounce* de `0.6 s` en `config/draft_autosave.json`.

---

## 4. Módulos Multimodales en Producción (`VERSA v1.0`)

### 4.1 Estudio PDF / Canva (`app/ui/pdf_view.py` + `core/pdf_*.py`)
- **Extracción Limpia y Escudo Científico Multidisciplinario (`pdf_extractor.py`):** Reconstruye párrafos cortados entre líneas y páginas sin romper siglas/nombres propios ni añadir puntos a media frase; protege automáticamente bloques matemáticos/Computer Modern (`cmr`/`cmmi`/`cmsy`/`cmex`/`cmb`, `has_math_spans`), Química (`H2SO4`, `⇌`, `pH`), Física (`m/s²`, `λ`, `Ω`), Biología/Medicina (*Genero especie*, `ATP`, `mg/dL`), Computación (`O(n log n)`, `0x...`), encabezados, pies de autor y tablas.
- **Humanización Completa y Reconstrucción Editorial Unificada (`pdf_builder.py`):** Delega los bloques editables a `TextHumanizerEngine` (rango de páginas, ETA y cancelación cooperativa), purga etiquetas IA residuales (`strip_ai_aesthetic_artifacts`) y ensambla automáticamente el trazado editorial óptimo sobre fondo blanco puro (`_whiten_formula_clip_png` + `clip=rect` con capa exterior redactada, preservando gráficas vectoriales y símbolos finos como `∅`), habilitando el comparador `Original / Reconstruido`.
- **Edición Quirúrgica y Puente Raster `xref` (`pdf_surgical_editor.py`):** Exporta PDFs con `0 Info + 0 XMP` preservando fondos/vectores, exporta Canva `.pptx` y `.csv`, y ofrece en páginas con imágenes raster `Humanizar imagen (Orgánico)`, `Reemplazar` y `Buscar foto real` (Wikimedia Commons sin API key), mostrando aviso claro en páginas puramente vectoriales.

### 4.2 Estudio de Imágenes (`app/ui/image_view.py` + `core/image_humanizer.py` + `core/real_image_fetcher.py`)
- **Clasificador y Auditor Forense:** Clasifica automáticamente en `fotografia`, `ilustracion`, `captura` o `vector` (protegiendo `captura` y `vector` por defecto); audita metadatos EXIF/XMP/PNG `info`/C2PA (filtrando claves técnicas internas de contenedores JFIF/WebP para `0` falsos positivos) y rasgos visibles (sobresaturación, suavizado plástico, nitidez uniforme, paleta neón) con aviso honesto de límites.
- **Motor de Revelado Orgánico `float32`:** Intensidades `Suave`/`Medio`/`Fuerte` con LUTs de curva tonal, `rfft2` con downsampling `<= 768–1024 px` manteniendo resolución real de salida, grano dependiente de luminancia, `protected_rects`, `watermark_remove_rects`, restauración de zona con foto de referencia (`blend_reference_region` con igualación de tono), purga total de metadatos (`0` etiquetas en PNG/JPG/WebP) + EXIF opcional en JPG y lotes con cancelación cooperativa (`~3.2 s` y `~319 MB` pico RAM en imágenes 6 MP).
