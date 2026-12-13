# VERSA v1.0 — Versa Prose Processor

<p align="center">
  <img src="app/assets/brand/versa_logo_full.png" alt="VERSA Logo" width="280">
</p>

<p align="center">
  <strong>Humanizador Multimodal 100% Local para Texto, PDF / Canva e Imágenes</strong><br>
  Estética <em>Dark Emerald</em> · Privacidad Total con Ollama · Licencia GNU GPLv3
</p>

---

## ¿Qué es VERSA?

**VERSA (Versa Prose Processor) v1.0** es una aplicación de escritorio gratuita y de código abierto diseñada en **Python + Flet** que procesa textos, documentos PDF / Canva e imágenes de forma **100% local**, sin enviar tus archivos a servidores externos ni requerir suscripciones de pago.

### Características Principales (`v1.0`)

- **Interfaz Dark Emerald (6 Vistas Unificadas):** `Inicio` (Dashboard central con actividad reciente), `Texto`, `PDF`, `Imagen`, `Auditoría` y `Configuración`, con barra lateral colapsable, diseño responsive (`< 768 px`), pantalla completa (`F11`) y animación silenciosa unificada (`StickmanLoader`).
- **Módulo Texto (Plan A — Reescritura Directa Anclada):**
  - Dos encuadres paralelos en positivo (`narracion_A` y `narracion_B`), ranking anti-copia (`>= 72%`), tope de 2 intentos y preservación de palabras protegidas y términos técnicos.
  - Juez Interno de 3 Capas recalibrado (promedio ponderado + `MAD * 0.15`, riesgo de calco separado del `% IA`), **Mapa de Calor**, **Pasada 1**, **Rehacer párrafo**, **Diff visual** y exportación a **`.docx`** con **formato APA 7** opcional.
  - Laboratorio, Sandbox A/B, Benchmark, Sesgos y selector de modelo encapsulados bajo **`Configuración > Modo Avanzado`** (apagado por defecto).
- **Módulo PDF / Canva:**
  - Carga ultrarrápida (`< 1 s/pág`), **Escudo Científico Multidisciplinario** (Matemáticas/Computer Modern, Química, Física, Biología y Computación), **Edición Quirúrgica transparente** (`0 Info + 0 XMP`) y **Reconstrucción Editorial unificada** con comparador `Original / Reconstruido`.
  - Exportación a **PDF limpio**, **Canva `.pptx`**, **Canva `.csv`** y puente de imágenes raster `xref` (`Humanizar`, `Reemplazar` y buscador **Wikimedia Commons** sin API key).
- **Módulo Imagen:**
  - Clasificador automático (`fotografia`, `ilustracion`, `captura`, `vector`), auditoría forense de metadatos (EXIF/XMP/PNG/C2PA) y rasgos visibles con aviso honesto de límites.
  - Revelado orgánico en `float32` (`Suave` / `Medio` / `Fuerte`), purga total de metadatos (`0` etiquetas en PNG/JPG/WebP) + EXIF de cámara opcional en JPG, regiones protegidas, limpieza ligera de marcas de agua, restauración fiel con **foto de referencia**, `Zoom 100%` y procesamiento por lotes con **Cancelar** cooperativo.

---

## Descarga Rápida (Windows `.exe`)

No necesitas instalar Python para usar VERSA en Windows:

1. Ve a la pestaña **[Releases](../../releases/latest)** y descarga **`VERSA_v1.0_Windows.zip`**.
2. Descomprime la carpeta en tu equipo y ejecuta **`VERSA.exe`**.
   > *Nota de Windows SmartScreen:* Al ser software libre sin firma digital comercial, Windows puede mostrar un aviso preventivo. Haz clic en **"Más información" → "Ejecutar de todas formas"**.
3. *(Opcional para humanización con IA local)* Instala [Ollama](https://ollama.com) y descarga el modelo base público:
   ```powershell
   ollama pull qwen2.5:3b
   ```
   VERSA utiliza **`versa-3b-v2`** por defecto (soportando también **`versa-3b`**) y aplica **fallback automático a `qwen2.5:3b`** si no está instalado. Si Ollama no está activo, VERSA arranca en modo offline y te permite usar auditoría local, PDF e Imagen sin bloqueos.

---

## Instalación desde Código Fuente

### Requisitos
- **Python 3.11+** (probado en Python `3.13` en Windows 10/11)
- **[Ollama](https://ollama.com)** ejecutándose localmente en `http://127.0.0.1:11434`

### Pasos
```powershell
# 1. Clonar el repositorio
git clone https://github.com/samuel2-gif/VERSA.git
cd VERSA

# 2. Instalar dependencias
pip install flet numpy requests pillow pymupdf python-docx python-pptx

# 3. (Opcional) Descargar el modelo base en Ollama
ollama pull qwen2.5:3b

# 4. Iniciar VERSA
python app/main.py
```

---

## Compilar el Ejecutable Localmente

```powershell
pip install pyinstaller
python -m PyInstaller versa.spec --clean --noconfirm
```

La salida lista para distribuir se genera en `dist/VERSA_v1.0/`.

---

## Documentación Técnica

Toda la arquitectura, fórmulas del Juez Interno, calibración y bitácora se encuentran en [`documentacion de humanizacion/`](documentacion%20de%20humanizacion/):

- [`00_README_GENERAL.md`](documentacion%20de%20humanizacion/00_README_GENERAL.md)
- [`01_ARQUITECTURA_MOTOR_TEXTO.md`](documentacion%20de%20humanizacion/01_ARQUITECTURA_MOTOR_TEXTO.md)
- [`02_JUEZ_INTERNO_Y_CALIBRACION.md`](documentacion%20de%20humanizacion/02_JUEZ_INTERNO_Y_CALIBRACION.md)
- [`03_SANDBOX_CURADURIA_Y_TELEMETRIA.md`](documentacion%20de%20humanizacion/03_SANDBOX_CURADURIA_Y_TELEMETRIA.md)
- [`04_INTERFAZ_Y_ROADMAP_MULTIMODAL.md`](documentacion%20de%20humanizacion/04_INTERFAZ_Y_ROADMAP_MULTIMODAL.md)
- [`05_BITACORA_CAMBIOS_Y_PRUEBAS.md`](documentacion%20de%20humanizacion/05_BITACORA_CAMBIOS_Y_PRUEBAS.md)

---

## Licencia

Este proyecto se distribuye bajo la licencia **GNU General Public License v3.0 (GNU GPLv3)**. Consulta el archivo [`LICENSE`](LICENSE) para conocer todos los términos y libertades de uso, modificación y redistribución.

---

## Apoya el Proyecto (Donaciones Voluntarias)

VERSA es 100% gratuito, local y de código abierto. Si te resulta útil en tus estudios o trabajo y deseas apoyar su desarrollo y mantenimiento continuo:

- **GitHub Sponsors:** *(próximamente — enlace configurable)*
- **Ko-fi / Buy Me a Coffee:** *(próximamente — enlace configurable)*
- También puedes ayudar dejando una estrella en el repositorio, reportando bugs o compartiendo el proyecto.
