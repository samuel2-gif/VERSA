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

## Instalación Fácil en Windows (Recomendado — Todo en Uno)

No necesitas instalar Python, configurar consola ni descargar modelos a mano. El instalador oficial configura automáticamente **VERSA v1.0 + Ollama + el modelo `versa-3b-v2`** en tu equipo:

1. Entra a la pestaña **[Releases (`v1.0`)](https://github.com/samuel2-gif/VERSA/releases/tag/v1.0)** y descarga estos **3 archivos en la misma carpeta**:
   - `Instalar_VERSA_v1.0.exe` (~2.2 MB)
   - `Instalar_VERSA_v1.0-1.bin` (~1.40 GB)
   - `Instalar_VERSA_v1.0-2.bin` (~743 MB)
2. Haz doble clic en **`Instalar_VERSA_v1.0.exe`** y sigue el asistente en español (no requiere permisos de administrador).
   - El instalador instala Ollama en silencio si no lo tienes, registra automáticamente `versa-3b-v2` y elimina los archivos temporales al terminar para ahorrar espacio.
   - > *Nota de Windows SmartScreen:* Al ser software libre sin firma digital comercial, Windows puede mostrar un aviso preventivo. Haz clic en **"Más información" → "Ejecutar de todas formas"**.

### Alternativa Portable (`.zip` sin modelo incluido)

Si ya tienes Ollama configurado o prefieres la versión ligera sin instalador:

1. Descarga **`VERSA_v1.0_Windows.zip`** desde **[Releases (`v1.0`)](https://github.com/samuel2-gif/VERSA/releases/tag/v1.0)**.
2. Descomprime la carpeta y ejecuta **`VERSA.exe`**.
3. *(Opcional)* Si no tienes `versa-3b-v2`, instala [Ollama](https://ollama.com) y ejecuta `ollama pull qwen2.5:3b` (fallback automático). Sin Ollama, VERSA arranca en modo offline y permite usar auditoría local, PDF e Imagen sin bloqueos.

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

- **GitHub Sponsors:** *(próximamente)*
- **Ko-fi / Buy Me a Coffee:** *(próximamente)*
- También puedes ayudar dejando una estrella en el repositorio, reportando bugs o compartiendo el proyecto.
