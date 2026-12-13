import base64
import io
import os
import threading
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import ExifTags, Image, ImageFilter, PngImagePlugin

from .pdf_sanitizer import strip_image_metadata_pillow


HONEST_LIMITATIONS_NOTICE = (
    "Aviso honesto: los filtros ópticos y de revelado orgánico eliminan metadatos y suavizan "
    "rasgos sintéticos de color/textura, pero NO corrigen texto deformado dentro de la imagen, "
    "anatomía/manos mal formadas ni geometría imposible (esos errores requieren regenerar o retocar manualmente)."
)

_INTENSITY_CONFIG = {
    "suave": {
        "mult": 0.62,
        "s_curve_k": 3.4,
        "s_curve_blend": 0.22,
        "desat": 0.10,
        "neon_tame": 0.18,
        "micro_sharp_pct": 42,
        "grain_sigma": 3.2,
        "vignette": 0.045,
        "chroma_px": 0.55,
        "edge_soft": 0.10,
        "fft_blend": 0.55,
        "crop_pct": 0.008,
    },
    "medio": {
        "mult": 1.0,
        "s_curve_k": 4.2,
        "s_curve_blend": 0.36,
        "desat": 0.18,
        "neon_tame": 0.32,
        "micro_sharp_pct": 72,
        "grain_sigma": 5.8,
        "vignette": 0.085,
        "chroma_px": 1.0,
        "edge_soft": 0.16,
        "fft_blend": 0.80,
        "crop_pct": 0.013,
    },
    "fuerte": {
        "mult": 1.42,
        "s_curve_k": 5.0,
        "s_curve_blend": 0.50,
        "desat": 0.28,
        "neon_tame": 0.46,
        "micro_sharp_pct": 102,
        "grain_sigma": 8.8,
        "vignette": 0.135,
        "chroma_px": 1.45,
        "edge_soft": 0.22,
        "fft_blend": 0.94,
        "crop_pct": 0.018,
    },
}

_LEGACY_INTENSITY_MAP = {
    "baja": "suave",
    "suave": "suave",
    "low": "suave",
    "media": "medio",
    "medio": "medio",
    "medium": "medio",
    "alta": "fuerte",
    "fuerte": "fuerte",
    "high": "fuerte",
}


def _normalize_intensity(intensity: str | None) -> str:
    key = str(intensity or "medio").strip().lower()
    return _LEGACY_INTENSITY_MAP.get(key, "medio")


def _open_pil_and_raw_bytes(source) -> tuple[Image.Image, bytes | None, str | None, str]:
    """Abre una fuente (ruta, bytes, PIL.Image o ndarray) y devuelve `(img, raw_bytes, path_str, orig_fmt)`."""
    if isinstance(source, (str, Path)):
        p_str = str(source)
        raw = Path(p_str).read_bytes()
        img = Image.open(io.BytesIO(raw))
        img.load()
        return img, raw, p_str, (img.format or Path(p_str).suffix.lstrip(".").upper() or "PNG")
    if isinstance(source, (bytes, bytearray)):
        raw = bytes(source)
        img = Image.open(io.BytesIO(raw))
        img.load()
        return img, raw, None, (img.format or "PNG")
    if isinstance(source, np.ndarray):
        arr = np.clip(np.round(source), 0, 255).astype(np.uint8)
        mode = "RGBA" if (arr.ndim == 3 and arr.shape[2] == 4) else "RGB"
        img = Image.fromarray(arr, mode=mode)
        return img, None, None, "PNG"
    if isinstance(source, Image.Image):
        img = source.copy()
        return img, None, getattr(source, "filename", None) or None, (source.format or "PNG")
    raise TypeError(f"Tipo de fuente de imagen no soportado: {type(source).__name__}")


def _downsample_pil_max_side(pil_img: Image.Image, max_side: int = 1024) -> Image.Image:
    """Reduce proporcionalmente solo para análisis forense/FFT sin alterar la salida final."""
    w, h = pil_img.size
    longest = max(w, h)
    if longest <= max_side:
        return pil_img
    scale = float(max_side) / float(longest)
    return pil_img.resize(
        (max(16, int(round(w * scale))), max(16, int(round(h * scale)))),
        Image.Resampling.BILINEAR,
    )


def _box_blur_3x3(arr2d: np.ndarray) -> np.ndarray:
    pad = np.pad(arr2d, 1, mode="edge")
    return (
        pad[:-2, :-2] + pad[:-2, 1:-1] + pad[:-2, 2:]
        + pad[1:-1, :-2] + pad[1:-1, 1:-1] + pad[1:-1, 2:]
        + pad[2:, :-2] + pad[2:, 1:-1] + pad[2:, 2:]
    ) * np.float32(1.0 / 9.0)


def classify_image_type(img, source_path: str | None = None) -> dict:
    """
    Clasificador ligero basado en NumPy + Pillow:
    Clasifica la imagen en `fotografia`, `ilustracion`, `captura` o `vector`.
    Regla estricta: `vector` y `captura` devuelven `should_process = False` por defecto
    (solo limpieza de metadatos si el usuario lo solicita).
    """
    path_hint = source_path
    if isinstance(img, (str, Path)):
        path_hint = str(img)
    if path_hint:
        ext = Path(path_hint).suffix.lower()
        if ext in (".svg", ".eps", ".ai"):
            return {
                "type": "vector",
                "should_process": False,
                "confidence": 0.99,
                "reason": f"Archivo vectorial ({ext}): no aplicar revelado raster; solo limpieza de metadatos.",
                "metrics": {"extension": ext},
            }

    pil_img, _, inferred_path, _ = _open_pil_and_raw_bytes(img)
    if not path_hint and inferred_path:
        ext = Path(inferred_path).suffix.lower()
        if ext in (".svg", ".eps", ".ai"):
            return {
                "type": "vector",
                "should_process": False,
                "confidence": 0.99,
                "reason": f"Archivo vectorial ({ext}): no aplicar revelado raster; solo limpieza de metadatos.",
                "metrics": {"extension": ext},
            }

    rgb_pil = pil_img.convert("RGB")
    w, h = rgb_pil.size
    longest = max(w, h)
    if longest > 320:
        scale = 320.0 / float(longest)
        rgb_small = rgb_pil.resize((max(16, int(w * scale)), max(16, int(h * scale))), Image.Resampling.BILINEAR)
    else:
        rgb_small = rgb_pil

    arr = np.asarray(rgb_small, dtype=np.int16)
    sh, sw, _ = arr.shape
    total_px = max(1, sh * sw)

    # 1. Distribución de colores cuantizados a 5 bits por canal (32^3 = 32768 cubetas)
    q = ((arr[:, :, 0] >> 3) << 10) | ((arr[:, :, 1] >> 3) << 5) | (arr[:, :, 2] >> 3)
    uniq, counts = np.unique(q, return_counts=True)
    unique_color_ratio = float(len(uniq)) / float(total_px)
    sorted_counts = np.sort(counts)[::-1]
    top8_coverage = float(np.sum(sorted_counts[:8])) / float(total_px)
    top32_coverage = float(np.sum(sorted_counts[:32])) / float(total_px)

    # 2. Planicie local y densidad de gradientes
    dx = np.abs(arr[:, 1:, :] - arr[:, :-1, :]).mean(axis=2)
    dy = np.abs(arr[1:, :, :] - arr[:-1, :, :]).mean(axis=2)
    grad = 0.5 * (dx[:-1, :] + dy[:, :-1])
    flat_ratio = float(np.mean(grad <= 1.8))
    smooth_grad_ratio = float(np.mean((grad > 1.8) & (grad <= 22.0)))

    # 3. Bordes rectos horizontales/verticales de interfaz (típicos de capturas de pantalla)
    horiz_edge = (dy >= 16.0)
    vert_edge = (dx >= 16.0)
    long_h_lines = float(np.mean(np.mean(horiz_edge, axis=1) >= 0.25))
    long_v_lines = float(np.mean(np.mean(vert_edge, axis=0) >= 0.25))
    axis_aligned_ui = max(long_h_lines, long_v_lines)

    # 4. Micro-textura natural (residuo pasa-altas)
    gray = (0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]).astype(np.float64)
    hp = np.abs(gray - _box_blur_3x3(gray))
    micro_texture_std = float(np.std(hp))

    metrics = {
        "unique_color_ratio": round(unique_color_ratio, 4),
        "top8_coverage": round(top8_coverage, 4),
        "top32_coverage": round(top32_coverage, 4),
        "flat_ratio": round(flat_ratio, 4),
        "smooth_grad_ratio": round(smooth_grad_ratio, 4),
        "axis_aligned_ui": round(axis_aligned_ui, 4),
        "micro_texture_std": round(micro_texture_std, 3),
    }

    # Decisión determinista
    if (
        (axis_aligned_ui >= 0.012 and flat_ratio >= 0.58)
        or (flat_ratio >= 0.72 and top8_coverage >= 0.65 and smooth_grad_ratio < 0.22 and axis_aligned_ui >= 0.008)
    ):
        img_type = "captura"
        should_process = False
        conf = 0.86
        reason = "Captura de pantalla o interfaz detectada (bloques planos y líneas UI): se recomienda solo limpiar metadatos."
    elif flat_ratio >= 0.88 and unique_color_ratio <= 0.015 and top8_coverage >= 0.86:
        img_type = "vector"
        should_process = False
        conf = 0.88
        reason = "Gráfico plano de muy pocos colores tipo vector/logo: no aplicar revelado; solo limpiar metadatos."
    elif (
        flat_ratio >= 0.45
        or (top32_coverage >= 0.72 and micro_texture_std < 3.6)
        or (unique_color_ratio <= 0.055 and smooth_grad_ratio >= 0.18 and micro_texture_std < 3.2)
    ):
        img_type = "ilustracion"
        should_process = True
        conf = 0.80
        reason = "Ilustración o arte digital con áreas limpias/gradientes suaves: usar intensidad suave o media."
    else:
        img_type = "fotografia"
        should_process = True
        conf = 0.85
        reason = "Fotografía o escena con riqueza tonal y textura continua: apta para revelado orgánico."

    return {
        "type": img_type,
        "should_process": should_process,
        "confidence": round(conf, 2),
        "reason": reason,
        "metrics": metrics,
    }


def _compute_visual_traits(rgb: np.ndarray) -> dict:
    """Calcula indicadores ligeros de rasgos visibles IA (sobresaturación, plástico, nitidez uniforme, neón)."""
    if max(rgb.shape[0], rgb.shape[1]) > 1024:
        pil_s = _downsample_pil_max_side(Image.fromarray(rgb, mode="RGB"), max_side=1024)
        rgb = np.asarray(pil_s, dtype=np.uint8)
    arr_f = rgb.astype(np.float32) * np.float32(1.0 / 255.0)
    max_c = arr_f.max(axis=2)
    min_c = arr_f.min(axis=2)
    delta = max_c - min_c
    sat = np.where(max_c > 1e-6, delta / np.maximum(max_c, np.float32(1e-6)), np.float32(0.0))
    lum = np.float32(0.2126) * arr_f[:, :, 0] + np.float32(0.7152) * arr_f[:, :, 1] + np.float32(0.0722) * arr_f[:, :, 2]

    # 1. Sobresaturación
    high_sat_ratio = float(np.mean((sat > 0.68) & (max_c > 0.25)))
    oversaturation_score = round(float(np.clip(high_sat_ratio * 155.0, 0.0, 100.0)), 1)

    # 2. Suavizado "de plástico" (baja varianza local en tonos medios)
    local_mean = _box_blur_3x3(lum)
    local_sq_mean = _box_blur_3x3(lum * lum)
    local_std = np.sqrt(np.maximum(0.0, local_sq_mean - local_mean * local_mean))
    midtone_mask = (lum >= 0.20) & (lum <= 0.82)
    if np.any(midtone_mask):
        mid_std_median = float(np.median(local_std[midtone_mask]))
    else:
        mid_std_median = float(np.median(local_std))
    # En fotos reales mid_std_median suele ser >= 0.018; en piel/superficie plástica IA cae < 0.008
    plastic_smoothing_score = round(float(np.clip((0.022 - mid_std_median) / 0.020 * 100.0, 0.0, 100.0)), 1)

    # 3. Nitidez artificial uniforme (baja variación espacial de nitidez entre bloques 4x4)
    lap = np.abs(lum - local_mean)
    h, w = lap.shape
    th, tw = max(1, h // 4), max(1, w // 4)
    tile_energies = []
    for iy in range(4):
        for ix in range(4):
            tile = lap[iy * th:min(h, (iy + 1) * th), ix * tw:min(w, (ix + 1) * tw)]
            if tile.size > 0:
                tile_energies.append(float(np.mean(tile)))
    if len(tile_energies) >= 4 and float(np.mean(tile_energies)) > 1e-5:
        cov_sharp = float(np.std(tile_energies) / (np.mean(tile_energies) + 1e-6))
        # CoV bajo (< 0.25) indica nitidez sospechosamente uniforme en toda la escena
        uniform_sharpness_score = round(float(np.clip((0.55 - cov_sharp) / 0.45 * 100.0, 0.0, 100.0)), 1)
    else:
        uniform_sharpness_score = 0.0

    # 4. Proporción de paleta neón (alta saturación + alto brillo, cian/magenta/naranja eléctrico)
    r, g, b = arr_f[:, :, 0], arr_f[:, :, 1], arr_f[:, :, 2]
    is_neon_hue = (
        ((r > 0.72) & (b > 0.65) & (g < 0.48))        # magenta neón
        | ((g > 0.70) & (b > 0.72) & (r < 0.45))      # cian eléctrico
        | ((r > 0.85) & (g > 0.42) & (b < 0.22))      # naranja hiper-saturado
    )
    neon_mask = ((sat > 0.70) & (max_c > 0.68)) | is_neon_hue
    neon_palette_pct = round(float(np.mean(neon_mask) * 100.0), 1)

    flags = []
    if oversaturation_score >= 42.0:
        flags.append(f"Sobresaturación elevada ({oversaturation_score:.0f}/100)")
    if plastic_smoothing_score >= 55.0:
        flags.append(f"Suavizado tipo 'plástico' en tonos medios ({plastic_smoothing_score:.0f}/100)")
    if uniform_sharpness_score >= 60.0:
        flags.append(f"Nitidez artificialmente uniforme en todo el encuadre ({uniform_sharpness_score:.0f}/100)")
    if neon_palette_pct >= 18.0:
        flags.append(f"Alta proporción de paleta neón ({neon_palette_pct:.1f}%)")

    return {
        "oversaturation_score": oversaturation_score,
        "plastic_smoothing_score": plastic_smoothing_score,
        "uniform_sharpness_score": uniform_sharpness_score,
        "neon_palette_pct": neon_palette_pct,
        "trait_flags": flags,
    }


def _apply_watermark_cleanup(work: np.ndarray, watermark_rects: list[list[float]]) -> np.ndarray:
    """
    Limpia de forma ligera marcas de agua visibles en esquinas/fondos uniformes mediante
    interpolación bilineal desde el contorno de 4 px + difusión gaussiana suave con Pillow/NumPy.
    """
    h, w, _ = work.shape
    out = work.copy()
    for rect in watermark_rects:
        if not rect or len(rect) < 4:
            continue
        x0 = max(1, min(w - 2, int(round(float(rect[0]) * w))))
        y0 = max(1, min(h - 2, int(round(float(rect[1]) * h))))
        x1 = max(x0 + 2, min(w - 1, int(round(float(rect[2]) * w))))
        y1 = max(y0 + 2, min(h - 1, int(round(float(rect[3]) * h))))

        rw, rh = x1 - x0, y1 - y0
        if rw < 2 or rh < 2:
            continue

        # Muestrear tiras exteriores de hasta 4 px alrededor del recuadro
        pad = 4
        top_strip = out[max(0, y0 - pad):y0, x0:x1, :].mean(axis=0, keepdims=True)
        bot_strip = out[y1:min(h, y1 + pad), x0:x1, :].mean(axis=0, keepdims=True)
        left_strip = out[y0:y1, max(0, x0 - pad):x0, :].mean(axis=1, keepdims=True)
        right_strip = out[y0:y1, x1:min(w, x1 + pad), :].mean(axis=1, keepdims=True)

        wy = np.linspace(0.0, 1.0, rh, dtype=np.float32)[:, None, None]
        wx = np.linspace(0.0, 1.0, rw, dtype=np.float32)[None, :, None]
        interp_v = (np.float32(1.0) - wy) * top_strip + wy * bot_strip
        interp_h = (np.float32(1.0) - wx) * left_strip + wx * right_strip
        patch = np.float32(0.5) * (interp_v + interp_h)

        # Difusión suave sobre el parche + borde suavizado de 2 px
        patch_u8 = np.clip(np.round(patch), 0, 255).astype(np.uint8)
        rad = max(1.2, min(4.5, min(rw, rh) * 0.08))
        patch_blur = np.asarray(
            Image.fromarray(patch_u8, mode="RGB").filter(ImageFilter.GaussianBlur(radius=rad)),
            dtype=np.float32,
        )
        out[y0:y1, x0:x1, :] = patch_blur
    return out


def _build_feathered_protection_mask(h: int, w: int, protected_rects: list[list[float]]) -> np.ndarray:
    """Construye máscara suave [0..1] para preservar intactas zonas con texto o logos."""
    mask = np.zeros((h, w), dtype=np.float32)
    for rect in protected_rects:
        if not rect or len(rect) < 4:
            continue
        x0 = max(0, min(w - 1, int(round(float(rect[0]) * w))))
        y0 = max(0, min(h - 1, int(round(float(rect[1]) * h))))
        x1 = max(x0 + 1, min(w, int(round(float(rect[2]) * w))))
        y1 = max(y0 + 1, min(h, int(round(float(rect[3]) * h))))
        mask[y0:y1, x0:x1] = np.float32(1.0)

    # Suavizado ligero solo en el perímetro exterior manteniendo núcleo 100% intacto
    m_pil = Image.fromarray((mask * np.float32(255.0)).astype(np.uint8), mode="L")
    m_soft = np.asarray(m_pil.filter(ImageFilter.GaussianBlur(radius=2.0)), dtype=np.float32) * np.float32(1.0 / 255.0)
    return np.maximum(mask, m_soft)


class ImageHumanizerEngine:
    """
    v10.52 — Motor de Clasificación, Auditoría Forense y Revelado Orgánico para Imágenes.
    Usa únicamente Pillow + NumPy (sin Ollama ni modelos pesados) y reutiliza
    `strip_image_metadata_pillow()` de `app/core/pdf_sanitizer.py`.
    """

    CAMERA_PROFILES = {
        "Sony Alpha 7R V (FE 50mm F1.4 GM)": {
            "Make": "SONY",
            "Model": "ILCE-7RM5",
            "Software": "ILCE-7RM5 v2.01",
            "LensModel": "FE 50mm F1.4 GM",
        },
        "Canon EOS R5 (RF 28-70mm F2 L)": {
            "Make": "Canon",
            "Model": "Canon EOS R5",
            "Software": "Firmware Version 1.9.0",
            "LensModel": "RF28-70mm F2 L USM",
        },
        "Nikon Z8 (NIKKOR Z 50mm f/1.2 S)": {
            "Make": "NIKON CORPORATION",
            "Model": "NIKON Z 8",
            "Software": "Ver. 2.00",
            "LensModel": "NIKKOR Z 50mm f/1.2 S",
        },
        "iPhone 16 Pro (Main 24mm f/1.78)": {
            "Make": "Apple",
            "Model": "iPhone 16 Pro",
            "Software": "18.1",
            "LensModel": "iPhone 16 Pro back triple camera 6.765mm f/1.78",
        },
    }

    AI_METADATA_SIGNATURES = [
        "parameters", "prompt", "negative prompt", "steps:", "sampler:", "cfg scale",
        "comfyui", "automatic1111", "stable diffusion", "midjourney", "dall-e", "dalle",
        "firefly", "c2pa", "jumbf", "synthid", "sdxl", "flux", "canva", "openai", "imagen",
    ]

    @staticmethod
    def bytes_to_base64(img_bytes: bytes) -> str:
        """Convierte bytes de imagen a cadena Base64 pura en memoria para `src_base64` en Flet."""
        return base64.b64encode(img_bytes).decode("ascii")

    @staticmethod
    def inspect_metadata_forensics(source) -> dict:
        """Inspecciona EXIF, XMP, PNG `info`, `Software`, `Prompt` y `C2PA`."""
        flags: list[str] = []
        raw_tags: dict[str, str] = {}
        metadata_tags: list[dict] = []
        raw_bytes: bytes | None = None

        try:
            img, raw_bytes, _, _ = _open_pil_and_raw_bytes(source)

            # 1. PNG info / XMP / chunks auxiliares (ignorando campos técnicos internos de contenedores JFIF/WebP/DPI)
            _CONTAINER_TECH_KEYS = {
                "exif", "jfif", "jfif_version", "jfif_unit", "jfif_density",
                "dpi", "compression", "gamma", "progressive", "transparency",
                "loop", "background", "timestamp", "duration", "icc_profile",
            }
            for k, v in (img.info or {}).items():
                if str(k).lower() in _CONTAINER_TECH_KEYS:
                    continue
                val_str = v.decode("utf-8", errors="ignore") if isinstance(v, (bytes, bytearray)) else str(v)
                k_str = str(k)
                raw_tags[k_str] = val_str[:160]
                combined = f"{k_str} {val_str}".lower()
                is_ai = any(sig in combined for sig in ImageHumanizerEngine.AI_METADATA_SIGNATURES)
                src_cat = (
                    "C2PA" if ("c2pa" in combined or "jumbf" in combined)
                    else ("XMP" if ("xmp" in k_str.lower() or "xml" in k_str.lower()) else "PNG/Info")
                )
                metadata_tags.append({
                    "source": src_cat,
                    "tag": k_str,
                    "value": val_str[:160],
                    "is_ai_signature": is_ai,
                })
                if is_ai:
                    hit = next(s for s in ImageHumanizerEngine.AI_METADATA_SIGNATURES if s in combined)
                    flags.append(f"Metadato IA detectado en bloque [{k_str}]: contiene «{hit}»")

            # 2. EXIF legible
            exif = img.getexif()
            if exif and len(exif) > 0:
                for tag_id, val in exif.items():
                    tag_name = str(ExifTags.TAGS.get(tag_id, f"EXIF_{tag_id}"))
                    val_str = str(val)
                    is_ai = any(s in f"{tag_name} {val_str}".lower() for s in ImageHumanizerEngine.AI_METADATA_SIGNATURES)
                    metadata_tags.append({
                        "source": "EXIF",
                        "tag": tag_name,
                        "value": val_str[:160],
                        "is_ai_signature": is_ai,
                    })
                    raw_tags[f"EXIF:{tag_name}"] = val_str[:160]
                    if is_ai:
                        flags.append(f"Rastro generativo en etiqueta EXIF [{tag_name}]")
            else:
                flags.append("Ausencia de bloque EXIF óptico de cámara física")

            # 3. Escaneo binario ligero de cabeceras C2PA / XMP
            if raw_bytes:
                head_low = raw_bytes[:131072].lower()
                if (b"c2pa" in head_low or b"jumb" in head_low) and not any(t["source"] == "C2PA" for t in metadata_tags):
                    metadata_tags.append({
                        "source": "C2PA",
                        "tag": "C2PA/JUMBF",
                        "value": "Firma binaria C2PA/JUMBF presente en cabecera",
                        "is_ai_signature": True,
                    })
                    flags.append("Firma binaria C2PA/JUMBF detectada en el contenedor")
                if b"<x:xmpmeta" in head_low and not any(t["source"] == "XMP" for t in metadata_tags):
                    metadata_tags.append({
                        "source": "XMP",
                        "tag": "xmpmeta",
                        "value": "Paquete XML XMP embebido",
                        "is_ai_signature": False,
                    })
        except Exception:
            flags.append("Contenedor binario sin firma óptica verificable")

        return {
            "flags": flags,
            "raw_tags": raw_tags,
            "metadata_tags": metadata_tags,
            "metadata_count": len(metadata_tags),
            "ai_metadata_detected": any(t["is_ai_signature"] for t in metadata_tags),
        }

    @classmethod
    def analyze_image_forensics(cls, source, preloaded_pil: Image.Image | None = None, preloaded_raw: bytes | None = None) -> dict:
        """Diagnóstico forense espectral FFT 2D, micro-textura y metadatos (con downsampling <= 1024 px para RAM/velocidad)."""
        meta_info = cls.inspect_metadata_forensics(preloaded_raw if preloaded_raw is not None else source)
        if preloaded_pil is not None:
            pil_img = preloaded_pil
        else:
            pil_img, _, _, _ = _open_pil_and_raw_bytes(source)
        orig_w, orig_h = pil_img.size
        pil_small = _downsample_pil_max_side(pil_img.convert("RGB"), max_side=1024)
        rgb = np.asarray(pil_small, dtype=np.uint8)

        img_f = rgb.astype(np.float32) * np.float32(1.0 / 255.0)
        gray = np.float32(0.2126) * img_f[:, :, 0] + np.float32(0.7152) * img_f[:, :, 1] + np.float32(0.0722) * img_f[:, :, 2]
        del img_f, rgb

        # 1. FFT 2D (picos periódicos 8x8 VAE)
        fft_c = np.fft.fftshift(np.fft.fft2(gray))
        mag = np.abs(fft_c)
        h, w = mag.shape
        cy, cx = h // 2, w // 2
        kx, ky = max(4, w // 8), max(4, h // 8)
        grid_peaks = [
            np.mean(mag[max(0, cy - 1):cy + 2, min(w - 1, cx + kx - 1):min(w, cx + kx + 2)]),
            np.mean(mag[max(0, cy - 1):cy + 2, max(0, cx - kx - 1):max(1, cx - kx + 2)]),
            np.mean(mag[min(h - 1, cy + ky - 1):min(h, cy + ky + 2), max(0, cx - 1):cx + 2]),
            np.mean(mag[max(0, cy - ky - 1):max(1, cy - ky + 2), max(0, cx - 1):cx + 2]),
        ]
        peak_energy = float(np.mean(grid_peaks))
        axis_neighbors = [
            np.mean(mag[max(0, cy - 1):cy + 2, max(0, cx + kx - 12):max(1, cx + kx - 5)]),
            np.mean(mag[max(0, cy - 1):cy + 2, min(w - 1, cx + kx + 6):min(w, cx + kx + 13)]),
            np.mean(mag[max(0, cy + ky - 12):max(1, cy + ky - 5), max(0, cx - 1):cx + 2]),
            np.mean(mag[min(h - 1, cy + ky + 6):min(h, cy + ky + 13), max(0, cx - 1):cx + 2]),
        ]
        axis_ref = float(np.mean(axis_neighbors) + 1e-4)
        fft_spike_ratio = float(np.clip(1.0 + np.log10(max(1.0, peak_energy / axis_ref)) * 0.85, 1.01, 2.95))

        # 2. Micro-textura no periódica
        diff_1 = gray - np.roll(gray, 1, axis=1)
        periodic_corr = np.mean(np.abs(diff_1 - np.roll(diff_1, 8, axis=1)))
        laplacian_var = float(periodic_corr * 100.0)

        alerts = list(meta_info["flags"])
        if fft_spike_ratio > 1.25:
            alerts.append(f"Picos periódicos en espectro FFT 2D (Ratio VAE 8×8: {fft_spike_ratio:.2f}x)")
        if laplacian_var < 0.85:
            alerts.append(f"Micro-textura artificial 'Plastic Skin' (Índice de grano orgánico bajo: {laplacian_var:.2f})")

        meta_penalty = 32.0 if meta_info["ai_metadata_detected"] else 0.0
        no_exif_penalty = 10.0 if any("Ausencia de bloque EXIF" in f for f in meta_info["flags"]) else 0.0
        fft_penalty = max(0.0, (fft_spike_ratio - 1.14) * 65.0)
        texture_penalty = max(0.0, (1.15 - laplacian_var) * 35.0)
        ai_prob = float(np.clip(meta_penalty + no_exif_penalty + fft_penalty + texture_penalty, 1.8, 99.2))

        if ai_prob >= 55.0:
            verdict = "ALTA HUELLA DE GENERACIÓN IA (DIFUSIÓN / VAE)"
        elif ai_prob >= 22.0:
            verdict = "IMAGEN SOSPECHOSA / RASTROS PARCIALES"
        else:
            verdict = "FIRMA ÓPTICA Y ESPECTRAL DE CÁMARA FÍSICA"

        return {
            "ai_probability": round(ai_prob, 1),
            "verdict": verdict,
            "fft_spike_ratio": round(fft_spike_ratio, 3),
            "laplacian_texture_score": round(laplacian_var, 3),
            "metadata_flags_count": len(meta_info["flags"]),
            "alerts": alerts,
            "resolution": f"{orig_w}×{orig_h} px",
        }

    @classmethod
    def audit_image(cls, image_path_or_bytes) -> dict:
        """
        Auditor forense y reporte completo de rasgos visibles:
        - Clasificación de tipo (`fotografia`, `ilustracion`, `captura`, `vector`).
        - Listado de etiquetas de metadatos (EXIF, XMP, PNG info, Software, Prompt, C2PA).
        - Indicadores de sobresaturación, suavizado plástico, nitidez uniforme y paleta neón.
        - Aviso honesto de límites de los filtros.
        """
        pil_img, _, path_hint, orig_fmt = _open_pil_and_raw_bytes(image_path_or_bytes)
        classification = classify_image_type(pil_img, source_path=path_hint)
        meta_info = cls.inspect_metadata_forensics(image_path_or_bytes)
        pil_traits = _downsample_pil_max_side(pil_img.convert("RGB"), max_side=1024)
        visual_traits = _compute_visual_traits(np.asarray(pil_traits, dtype=np.uint8))
        forensics = cls.analyze_image_forensics(image_path_or_bytes)

        return {
            "format": orig_fmt,
            "mode": pil_img.mode,
            "resolution": f"{pil_img.width}×{pil_img.height} px",
            "classification": classification,
            "metadata_tags": meta_info["metadata_tags"],
            "metadata_count": meta_info["metadata_count"],
            "ai_metadata_detected": meta_info["ai_metadata_detected"],
            "visual_traits": visual_traits,
            "forensics": forensics,
            "honest_limitations_notice": HONEST_LIMITATIONS_NOTICE,
        }

    @staticmethod
    def build_clean_exif(camera_profile_name: str = "Sony Alpha 7R V (FE 50mm F1.4 GM)") -> Image.Exif:
        """Construye un bloque EXIF básico y coherente de cámara física (solo cuando se solicita)."""
        prof = ImageHumanizerEngine.CAMERA_PROFILES.get(
            camera_profile_name,
            ImageHumanizerEngine.CAMERA_PROFILES["Sony Alpha 7R V (FE 50mm F1.4 GM)"],
        )
        exif = Image.Exif()
        now_str = datetime.now().strftime("%Y:%m:%d %H:%M:%S")
        exif[0x010F] = prof["Make"]
        exif[0x0110] = prof["Model"]
        exif[0x0112] = 1
        exif[0x0131] = prof["Software"]
        exif[0x0132] = now_str
        exif[0x9003] = now_str
        exif[0xA434] = prof["LensModel"]
        return exif

    @classmethod
    def humanize_image(
        cls,
        source,
        intensity: str | None = None,
        intensity_preset: str = "Media",
        output_format: str | None = None,
        protected_rects: list[list[float]] | None = None,
        watermark_remove_rects: list[list[float]] | None = None,
        inject_camera_exif: bool = False,
        camera_profile: str = "Sony Alpha 7R V (FE 50mm F1.4 GM)",
        metadata_only: bool = False,
        respect_classifier: bool = False,
        noise_level: float | None = None,
        chromatic_shift: float | None = None,
        fft_suppression: float | None = None,
        local_sharpness: float | None = None,
        crop_percent: float | None = None,
        lightweight_return: bool = False,
    ) -> dict:
        """
        Motor de revelado orgánico + limpieza total de metadatos (`strip_image_metadata_pillow`):
        - Intensidades: `suave`, `medio`, `fuerte` (compatibles con `Baja`/`Media`/`Alta`).
        - Curva tonal S-curve tipo película, control de saturación/neón, microcontraste,
          grano dependiente de la luminancia (más en sombras/medios, mínimo en altas luces),
          viñeta sutil, suavizado leve de bordes, aberración cromática mínima y micro-perturbación
          de frecuencia.
        - Regiones selectivas: `protected_rects` y `watermark_remove_rects`.
        - EXIF de cámara opcional (`inject_camera_exif=False` por defecto).
        """
        eff_intensity = _normalize_intensity(intensity if intensity is not None else intensity_preset)
        cfg = dict(_INTENSITY_CONFIG[eff_intensity])

        pil_orig, raw_in, path_hint, orig_fmt = _open_pil_and_raw_bytes(source)
        metrics_before = cls.analyze_image_forensics(source, preloaded_pil=pil_orig, preloaded_raw=raw_in)
        classification = classify_image_type(pil_orig, source_path=path_hint)

        has_alpha = (
            pil_orig.mode in ("RGBA", "LA", "PA")
            or (pil_orig.mode == "P" and "transparency" in (pil_orig.info or {}))
        )
        alpha_band = pil_orig.convert("RGBA").split()[3] if has_alpha else None
        rgb_in = np.asarray(pil_orig.convert("RGB"), dtype=np.uint8)
        orig_h, orig_w, _ = rgb_in.shape

        skip_visual = bool(metadata_only or (respect_classifier and not classification["should_process"]))

        if skip_visual:
            rgb_out = rgb_in.copy()
            dx, dy = 0, 0
        else:
            work = rgb_in.astype(np.float32)

            # PASO 0: Limpieza ligera de marcas de agua visibles en esquinas/fondos uniformes
            if watermark_remove_rects:
                work = _apply_watermark_cleanup(work, watermark_remove_rects)

            # PASO 1: Micro-perturbación de fase espacial (debilita marcas invisibles de frecuencia / rejilla VAE)
            eff_crop = float(crop_percent) if crop_percent is not None else cfg["crop_pct"]
            eff_crop = max(0.004, min(0.030, eff_crop))
            dx = max(1, int(round(orig_w * eff_crop)))
            dy = max(1, int(round(orig_h * eff_crop)))
            if orig_w > 2 * dx + 8 and orig_h > 2 * dy + 8:
                pil_tmp_c = Image.fromarray(np.clip(np.round(work), 0, 255).astype(np.uint8), mode="RGB")
                pil_c = pil_tmp_c.crop((dx, dy, orig_w - dx, orig_h - dy)).resize(
                    (orig_w, orig_h), Image.Resampling.LANCZOS
                )
                work = np.asarray(pil_c, dtype=np.float32).copy()
                del pil_tmp_c, pil_c
            else:
                dx, dy = 0, 0

            h, w, _ = work.shape

            # PASO 2: Supresión suave de picos periódicos FFT 2D (downsampled <= 1024 px para evitar picos de RAM)
            eff_fft = float(fft_suppression) if fft_suppression is not None else cfg["fft_blend"]
            if eff_fft > 0.05 and h >= 32 and w >= 32:
                blend = np.float32(min(0.96, eff_fft))
                if max(h, w) <= 1024:
                    cy, cx = h // 2, w // 2
                    kx, ky = max(4, w // 8), max(4, h // 8)
                    for c in range(3):
                        ch = work[:, :, c]
                        fft_c = np.fft.fftshift(np.fft.fft2(ch))
                        mag = np.abs(fft_c)
                        phase = np.angle(fft_c)
                        for mul in (1, 2):
                            ox, oy = kx * mul, ky * mul
                            if cx + ox + 10 < w and cx - ox - 10 >= 0:
                                ref_x = float(np.median(mag[cy - 2:cy + 3, cx + ox - 10:cx + ox - 3]))
                                mag[cy - 3:cy + 4, cx + ox - 3:cx + ox + 4] = (
                                    (1.0 - float(blend)) * mag[cy - 3:cy + 4, cx + ox - 3:cx + ox + 4] + float(blend) * ref_x
                                )
                                mag[cy - 3:cy + 4, cx - ox - 3:cx - ox + 4] = (
                                    (1.0 - float(blend)) * mag[cy - 3:cy + 4, cx - ox - 3:cx - ox + 4] + float(blend) * ref_x
                                )
                            if cy + oy + 10 < h and cy - oy - 10 >= 0:
                                ref_y = float(np.median(mag[cy + oy - 10:cy + oy - 3, cx - 2:cx + 3]))
                                mag[cy + oy - 3:cy + oy + 4, cx - 3:cx + 4] = (
                                    (1.0 - float(blend)) * mag[cy + oy - 3:cy + oy + 4, cx - 3:cx + 4] + float(blend) * ref_y
                                )
                                mag[cy - oy - 3:cy - oy + 4, cx - 3:cx + 4] = (
                                    (1.0 - float(blend)) * mag[cy - oy - 3:cy - oy + 4, cx - 3:cx + 4] + float(blend) * ref_y
                                )
                        rec = np.fft.ifft2(np.fft.ifftshift(mag * np.exp(1j * phase)))
                        work[:, :, c] = np.clip(np.real(rec), 0.0, 255.0).astype(np.float32)
                        del fft_c, mag, phase, rec
                else:
                    # Imagen grande (> 1024 px): calcular delta espectral con rfft2 en <= 768 px y aplicar residual a resolución completa
                    pil_u8 = Image.fromarray(np.clip(np.round(work), 0, 255).astype(np.uint8), mode="RGB")
                    pil_sm = _downsample_pil_max_side(pil_u8, max_side=768)
                    sm_arr = np.asarray(pil_sm, dtype=np.float32)
                    sh, sw, _ = sm_arr.shape
                    cy = sh // 2
                    kx, ky = max(4, sw // 8), max(4, sh // 8)
                    sm_delta = np.empty_like(sm_arr)
                    for c in range(3):
                        ch = sm_arr[:, :, c]
                        fft_c = np.fft.fftshift(np.fft.rfft2(ch), axes=0)
                        mag = np.abs(fft_c)
                        phase = np.angle(fft_c)
                        rw = mag.shape[1]
                        for mul in (1, 2):
                            ox, oy = kx * mul, ky * mul
                            if ox + 10 < rw and ox >= 10:
                                ref_x = float(np.median(mag[cy - 2:cy + 3, ox - 10:ox - 3]))
                                mag[cy - 3:cy + 4, ox - 3:ox + 4] = (
                                    (1.0 - float(blend)) * mag[cy - 3:cy + 4, ox - 3:ox + 4] + float(blend) * ref_x
                                )
                            if cy + oy + 10 < sh and cy - oy - 10 >= 0:
                                ref_y = float(np.median(mag[cy + oy - 10:cy + oy - 3, 0:min(5, rw)]))
                                mag[cy + oy - 3:cy + oy + 4, 0:min(4, rw)] = (
                                    (1.0 - float(blend)) * mag[cy + oy - 3:cy + oy + 4, 0:min(4, rw)] + float(blend) * ref_y
                                )
                                mag[cy - oy - 3:cy - oy + 4, 0:min(4, rw)] = (
                                    (1.0 - float(blend)) * mag[cy - oy - 3:cy - oy + 4, 0:min(4, rw)] + float(blend) * ref_y
                                )
                        rec = np.fft.irfft2(np.fft.ifftshift(mag * np.exp(1j * phase), axes=0), s=(sh, sw)).astype(np.float32)
                        sm_delta[:, :, c] = np.clip(rec - ch, -24.0, 24.0)
                        del fft_c, mag, phase, rec
                    delta_u8 = np.clip(np.round(sm_delta * np.float32(4.0) + np.float32(128.0)), 0, 255).astype(np.uint8)
                    delta_up = np.asarray(
                        Image.fromarray(delta_u8, mode="RGB").resize((w, h), Image.Resampling.BILINEAR),
                        dtype=np.float32,
                    )
                    work += (delta_up - np.float32(128.0)) * np.float32(0.25)
                    np.clip(work, 0.0, 255.0, out=work)
                    del pil_u8, pil_sm, sm_arr, sm_delta, delta_u8, delta_up

            # PASO 3: Curva tonal tipo película (LUT 256-niveles en float32) y control de saturación/paleta neón
            k_s = float(cfg["s_curve_k"])
            sig_0 = 1.0 / (1.0 + np.exp(0.5 * k_s))
            sig_1 = 1.0 / (1.0 + np.exp(-0.5 * k_s))
            inv_span = 1.0 / max(1e-6, sig_1 - sig_0)
            sc_blend = float(cfg["s_curve_blend"])
            lut_x = np.linspace(0.0, 1.0, 256, dtype=np.float32)
            lut_s = ((1.0 / (1.0 + np.exp(-k_s * (lut_x - 0.5)))) - sig_0) * inv_span
            lut_curve = ((1.0 - sc_blend) * lut_x + sc_blend * lut_s).astype(np.float32)
            idx_lut = np.clip(work, 0.0, 255.0).astype(np.uint8)
            work = lut_curve[idx_lut]
            del idx_lut, lut_x, lut_s, lut_curve

            # Control de saturación y atenuación selectiva de paleta neón en altas luces (LUT de rolloff)
            lum = (
                np.float32(0.2126) * work[:, :, 0]
                + np.float32(0.7152) * work[:, :, 1]
                + np.float32(0.0722) * work[:, :, 2]
            )
            max_c = work.max(axis=2)
            min_c = work.min(axis=2)
            sat = np.where(max_c > 1e-6, (max_c - min_c) / np.maximum(max_c, np.float32(1e-6)), np.float32(0.0))
            del max_c, min_c
            roll_x = np.linspace(0.0, 1.0, 256, dtype=np.float32)
            roll_lut = np.power(np.clip(4.0 * roll_x * (1.0 - roll_x), 0.25, 1.0), 0.30).astype(np.float32)
            highlight_rolloff = roll_lut[np.clip((lum * np.float32(255.0)).astype(np.uint8), 0, 255)]
            neon_damp = np.float32(1.0) - np.float32(cfg["neon_tame"]) * np.clip((sat - np.float32(0.55)) * np.float32(1.0 / 0.45), np.float32(0.0), np.float32(1.0))
            del sat
            chroma_factor = np.float32(1.0 - cfg["desat"]) * highlight_rolloff * neon_damp
            del highlight_rolloff, neon_damp, roll_x, roll_lut
            for c in range(3):
                work[:, :, c] = lum + chroma_factor * (work[:, :, c] - lum)
            del lum, chroma_factor

            # Calidez sutil de película y viñeta óptica natural
            mult = np.float32(cfg["mult"])
            work[:, :, 0] *= np.float32(1.0 + 0.022 * float(mult))
            work[:, :, 2] *= np.float32(1.0 - 0.028 * float(mult))
            yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
            xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
            rad_sq = xx * xx + yy * yy
            vignette = np.float32(1.0) - (np.float32(cfg["vignette"]) * np.clip(rad_sq, np.float32(0.0), np.float32(1.8)))
            work *= vignette[..., None]
            del vignette
            np.clip(work, 0.0, 1.0, out=work)
            work *= np.float32(255.0)

            # PASO 4: Suavizado leve de bordes + aberración cromática mínima en bordes (R/B)
            edge_w = np.clip((np.sqrt(rad_sq) - np.float32(0.35)) * np.float32(1.0 / 0.75), np.float32(0.0), np.float32(1.0))
            del rad_sq, xx, yy
            if cfg["edge_soft"] > 0.01:
                pil_b = Image.fromarray(np.clip(np.round(work), 0, 255).astype(np.uint8), mode="RGB").filter(
                    ImageFilter.GaussianBlur(radius=0.8)
                )
                soft_arr = np.asarray(pil_b, dtype=np.float32)
                ew = edge_w * np.float32(cfg["edge_soft"])
                for c in range(3):
                    work[:, :, c] = (np.float32(1.0) - ew) * work[:, :, c] + ew * soft_arr[:, :, c]
                del pil_b, soft_arr, ew

            eff_chroma = float(chromatic_shift) if chromatic_shift is not None else cfg["chroma_px"]
            if eff_chroma > 0.05:
                shift_px = max(1, int(round(eff_chroma)))
                ca_w = edge_w * np.float32(min(0.55, 0.28 * eff_chroma))
                r_sh = np.roll(work[:, :, 0], shift_px, axis=1)
                b_sh = np.roll(work[:, :, 2], -shift_px, axis=1)
                work[:, :, 0] = (np.float32(1.0) - ca_w) * work[:, :, 0] + ca_w * r_sh
                work[:, :, 2] = (np.float32(1.0) - ca_w) * work[:, :, 2] + ca_w * b_sh
                del ca_w, r_sh, b_sh
            del edge_w

            # PASO 5: Recuperación de microcontraste y nitidez local
            eff_sharp_pct = (
                int(35 + float(local_sharpness) * 90 * float(mult))
                if local_sharpness is not None
                else cfg["micro_sharp_pct"]
            )
            if eff_sharp_pct > 5:
                pil_sh = Image.fromarray(np.clip(np.round(work), 0, 255).astype(np.uint8), mode="RGB").filter(
                    ImageFilter.UnsharpMask(radius=1.1, percent=eff_sharp_pct, threshold=2)
                )
                work = np.asarray(pil_sh, dtype=np.float32).copy()
                del pil_sh

            # PASO 6: Grano orgánico dependiente de la luminancia (LUT 256 + RNG float32 nativo sin copias float64)
            rng = np.random.default_rng(seed=2026 + int(cfg["grain_sigma"] * 100))
            eff_grain = np.float32((float(noise_level) * 9.0 * float(mult)) if noise_level is not None else cfg["grain_sigma"])
            lum_u8 = np.clip(
                np.float32(0.2126) * work[:, :, 0]
                + np.float32(0.7152) * work[:, :, 1]
                + np.float32(0.0722) * work[:, :, 2],
                0.0,
                255.0,
            ).astype(np.uint8)
            gx = np.linspace(0.0, 1.0, 256, dtype=np.float32)
            grain_lut = np.clip(
                (1.0 - np.power(gx, 1.65)) * (0.45 + 0.55 * np.sin(np.pi * gx)),
                0.06,
                1.0,
            ).astype(np.float32)
            lum_grain_weight = grain_lut[lum_u8]
            del lum_u8, gx, grain_lut
            luma_grain = rng.standard_normal(size=(h, w), dtype=np.float32) * (eff_grain * lum_grain_weight)
            del lum_grain_weight
            # Aplicar grano de luminancia + micro-variación cromática por canal con desplazamientos decorrelados (1 sola generación RNG)
            chroma_shifts = ((7, 13), (23, 5), (11, 29))
            for c, (sy, sx) in enumerate(chroma_shifts):
                work[:, :, c] += luma_grain + np.float32(0.28) * np.roll(luma_grain, shift=(sy, sx), axis=(0, 1))
            del luma_grain

            # PASO 7: Preservar regiones protegidas (`protected_rects`) con mezcla suave en bordes
            if protected_rects:
                pmask = _build_feathered_protection_mask(h, w, protected_rects)
                for c in range(3):
                    work[:, :, c] = (np.float32(1.0) - pmask) * work[:, :, c] + pmask * rgb_in[:, :, c].astype(np.float32)
                del pmask

            rgb_out = np.clip(np.round(work), 0, 255).astype(np.uint8)
            del work

        # PASO 8: Codificación limpia sin metadatos (preserva RGBA en PNG y evita doble recodificación en fotos grandes)
        target_fmt = (output_format or ("PNG" if has_alpha else "JPEG")).upper()
        if target_fmt == "JPG":
            target_fmt = "JPEG"
        if has_alpha and target_fmt != "JPEG":
            target_fmt = "PNG"
            out_pil_tmp = Image.fromarray(rgb_out, mode="RGB").convert("RGBA")
            if alpha_band is not None and alpha_band.size == out_pil_tmp.size:
                out_pil_tmp.putalpha(alpha_band)
        else:
            out_pil_tmp = Image.fromarray(rgb_out, mode="RGB")

        tmp_buf = io.BytesIO()
        if target_fmt == "JPEG":
            out_pil_tmp.save(tmp_buf, format="JPEG", quality=95, subsampling=0)
        elif target_fmt == "WEBP":
            out_pil_tmp.save(tmp_buf, format="WEBP", quality=92)
        else:
            out_pil_tmp.save(tmp_buf, format="PNG")

        if skip_visual:
            clean_bytes, strip_report = strip_image_metadata_pillow(
                tmp_buf.getvalue(),
                output_format=target_fmt,
                max_side_px=0,
            )
        else:
            # Image.fromarray construye un lienzo nuevo sin EXIF/XMP/PNGInfo: evita decodificar y recodificar 2 veces
            clean_bytes = tmp_buf.getvalue()
            strip_report = {
                "stripped": True,
                "output_format": target_fmt,
                "original_size": (orig_w, orig_h),
                "output_size": out_pil_tmp.size,
                "metadata_removed": True,
            }
        tmp_buf.close()

        # EXIF de cámara opcional (apagado por defecto; solo si el usuario lo activa explícitamente en JPEG)
        exif_injected = False
        if inject_camera_exif and target_fmt == "JPEG":
            exif_obj = cls.build_clean_exif(camera_profile)
            exif_buf = io.BytesIO()
            out_pil_tmp.convert("RGB").save(exif_buf, format="JPEG", quality=95, subsampling=0, exif=exif_obj)
            clean_bytes = exif_buf.getvalue()
            exif_buf.close()
            exif_injected = True

        metrics_after = cls.analyze_image_forensics(clean_bytes, preloaded_pil=out_pil_tmp, preloaded_raw=clean_bytes)
        del out_pil_tmp

        # Calcular delta medio sin convertir toda la imagen a float64 (muestreo exacto en float32)
        mean_pixel_delta = float(
            np.mean(np.abs(rgb_out.astype(np.int16) - rgb_in.astype(np.int16)))
        )
        del rgb_out, rgb_in, pil_orig

        # Vista previa ligera: Flet renderiza clean_bytes directamente sin duplicar PNG/Base64 en RAM
        preview_after = None if lightweight_return else clean_bytes

        return {
            "image_bytes_out": clean_bytes,
            "jpeg_bytes_out": clean_bytes,  # alias retrocompatible con image_view.py
            "output_format": target_fmt,
            "preview_after_bytes": preview_after,
            "classification": classification,
            "metadata_only_applied": skip_visual,
            "metadata_strip_report": strip_report,
            "exif_injected": exif_injected,
            "metrics_before": metrics_before,
            "metrics_after": metrics_after,
            "applied_camera": camera_profile if exif_injected else None,
            "intensity_used": eff_intensity,
            "preset_used": intensity_preset,
            "crop_applied_px": (dx, dy),
            "mean_pixel_delta": round(mean_pixel_delta, 2),
            "honest_limitations_notice": HONEST_LIMITATIONS_NOTICE,
        }


# ------------------------------------------------------------------------------
# Restauración fiel de región con Foto de Referencia (v10.54)
# ------------------------------------------------------------------------------
def blend_reference_region(
    base_img,
    ref_img,
    target_rect: list[float],
    ref_rect: list[float] | None = None,
    feather_px: int = 12,
    match_tone: bool = True,
) -> Image.Image:
    """
    v10.54: Restaura una región `target_rect` ([x0, y0, x1, y1] normalizado 0..1) de `base_img`
    usando el recorte `ref_rect` (o `target_rect` si no se indica) de `ref_img`:
    - Reescalado Lanczos al tamaño exacto de `target_rect`.
    - Transferencia ligera de media y desviación estándar de luminancia/color si `match_tone=True`.
    - Máscara alfa suavizada (`feather_px`) para fundido sin costuras ni bordes duros.
    """
    base_pil, _, _, _ = _open_pil_and_raw_bytes(base_img)
    ref_pil, _, _, _ = _open_pil_and_raw_bytes(ref_img)

    has_alpha = base_pil.mode in ("RGBA", "LA", "PA")
    alpha_band = base_pil.convert("RGBA").split()[3] if has_alpha else None
    base_rgb = np.asarray(base_pil.convert("RGB"), dtype=np.float32)
    ref_rgb_pil = ref_pil.convert("RGB")

    bh, bw, _ = base_rgb.shape
    rw_full, rh_full = ref_rgb_pil.size

    def _clamp_box(rect: list[float], w_lim: int, h_lim: int) -> tuple[int, int, int, int]:
        x0 = max(0, min(w_lim - 2, int(round(float(rect[0]) * w_lim))))
        y0 = max(0, min(h_lim - 2, int(round(float(rect[1]) * h_lim))))
        x1 = max(x0 + 2, min(w_lim, int(round(float(rect[2]) * w_lim))))
        y1 = max(y0 + 2, min(h_lim, int(round(float(rect[3]) * h_lim))))
        return x0, y0, x1, y1

    tx0, ty0, tx1, ty1 = _clamp_box(target_rect, bw, bh)
    tw, th = tx1 - tx0, ty1 - ty0
    r_rect = ref_rect if (ref_rect and len(ref_rect) >= 4) else target_rect
    rx0, ry0, rx1, ry1 = _clamp_box(r_rect, rw_full, rh_full)

    patch_pil = ref_rgb_pil.crop((rx0, ry0, rx1, ry1)).resize((tw, th), Image.Resampling.LANCZOS)
    patch = np.asarray(patch_pil, dtype=np.float32)

    # Igualar media y desviación estándar de luminancia/color respecto al entorno de target_rect
    if match_tone:
        pad = max(8, min(20, int(feather_px)))
        ey0, ey1 = max(0, ty0 - pad), min(bh, ty1 + pad)
        ex0, ex1 = max(0, tx0 - pad), min(bw, tx1 + pad)
        env_region = base_rgb[ey0:ey1, ex0:ex1, :]
        # Usar anillo exterior si tiene suficientes píxeles; si no, el propio recuadro destino
        env_mask = np.ones((ey1 - ey0, ex1 - ex0), dtype=bool)
        env_mask[(ty0 - ey0):(ty1 - ey0), (tx0 - ex0):(tx1 - ex0)] = False
        if int(np.sum(env_mask)) >= 32:
            env_px = env_region[env_mask]
        else:
            env_px = base_rgb[ty0:ty1, tx0:tx1, :].reshape(-1, 3)

        env_mean = env_px.mean(axis=0)
        env_std = np.maximum(env_px.std(axis=0), 4.0)
        p_mean = patch.reshape(-1, 3).mean(axis=0)
        p_std = np.maximum(patch.reshape(-1, 3).std(axis=0), 4.0)

        std_ratio = np.clip(env_std / p_std, 0.65, 1.55)
        matched = (patch - p_mean) * std_ratio + env_mean
        # Mezcla 75% tono igualado + 25% color original de referencia para fidelidad natural
        patch = np.clip(0.75 * matched + 0.25 * patch, 0.0, 255.0)

    # Máscara alfa suavizada (`feather_px`) con núcleo sólido interior
    eff_feather = max(1, min(int(feather_px), max(1, min(tw, th) // 3)))
    mask = np.zeros((th, tw), dtype=np.float32)
    inner_y0 = eff_feather if th > 2 * eff_feather else 0
    inner_y1 = (th - eff_feather) if th > 2 * eff_feather else th
    inner_x0 = eff_feather if tw > 2 * eff_feather else 0
    inner_x1 = (tw - eff_feather) if tw > 2 * eff_feather else tw
    mask[inner_y0:inner_y1, inner_x0:inner_x1] = np.float32(1.0)
    m_pil = Image.fromarray((mask * np.float32(255.0)).astype(np.uint8), mode="L")
    m_soft = np.asarray(
        m_pil.filter(ImageFilter.GaussianBlur(radius=max(1.0, eff_feather * 0.65))),
        dtype=np.float32,
    ) * np.float32(1.0 / 255.0)
    if m_soft.max() > 1e-6:
        m_soft = np.clip(m_soft / m_soft.max(), 0.0, 1.0)

    out_rgb = base_rgb.copy()
    m3 = m_soft[..., np.newaxis]
    out_rgb[ty0:ty1, tx0:tx1, :] = (1.0 - m3) * out_rgb[ty0:ty1, tx0:tx1, :] + m3 * patch
    out_img = Image.fromarray(np.clip(np.round(out_rgb), 0, 255).astype(np.uint8), mode="RGB")
    if has_alpha and alpha_band is not None:
        out_rgba = out_img.convert("RGBA")
        out_rgba.putalpha(alpha_band)
        return out_rgba
    return out_img


# ------------------------------------------------------------------------------
# Funciones públicas de módulo (v10.52)
# ------------------------------------------------------------------------------
def audit_image(image_path_or_bytes) -> dict:
    return ImageHumanizerEngine.audit_image(image_path_or_bytes)


def humanize_image(
    source,
    intensity: str = "medio",
    output_format: str | None = None,
    protected_rects: list[list[float]] | None = None,
    watermark_remove_rects: list[list[float]] | None = None,
    inject_camera_exif: bool = False,
    camera_profile: str = "Sony Alpha 7R V (FE 50mm F1.4 GM)",
    metadata_only: bool = False,
    respect_classifier: bool = False,
    lightweight_return: bool = False,
) -> dict:
    return ImageHumanizerEngine.humanize_image(
        source=source,
        intensity=intensity,
        output_format=output_format,
        protected_rects=protected_rects,
        watermark_remove_rects=watermark_remove_rects,
        inject_camera_exif=inject_camera_exif,
        camera_profile=camera_profile,
        metadata_only=metadata_only,
        respect_classifier=respect_classifier,
        lightweight_return=lightweight_return,
    )


def humanize_image_batch(
    sources: list,
    intensity: str = "medio",
    output_format: str | None = None,
    protected_rects: list[list[float]] | None = None,
    watermark_remove_rects: list[list[float]] | None = None,
    inject_camera_exif: bool = False,
    camera_profile: str = "Sony Alpha 7R V (FE 50mm F1.4 GM)",
    metadata_only: bool = False,
    respect_classifier: bool = True,
    on_progress: Callable[[int, int, str], None] | None = None,
    cancel_event: threading.Event | Callable[[], bool] | None = None,
) -> dict:
    """Procesamiento por lotes con progreso y cancelación cooperativa (conserva parciales)."""
    total = len(sources or [])
    results: list[dict] = []
    errors: list[dict] = []
    cancelled = False

    def _is_cancelled() -> bool:
        if cancel_event is None:
            return False
        if callable(cancel_event):
            try:
                return bool(cancel_event())
            except Exception:
                return False
        return bool(getattr(cancel_event, "is_set", lambda: False)())

    for idx, src in enumerate(sources or []):
        if _is_cancelled():
            cancelled = True
            break
        label = os.path.basename(str(src)) if isinstance(src, (str, Path)) else f"imagen_{idx + 1}"
        try:
            res = humanize_image(
                source=src,
                intensity=intensity,
                output_format=output_format,
                protected_rects=protected_rects,
                watermark_remove_rects=watermark_remove_rects,
                inject_camera_exif=inject_camera_exif,
                camera_profile=camera_profile,
                metadata_only=metadata_only,
                respect_classifier=respect_classifier,
                lightweight_return=True,
            )
            res["batch_index"] = idx
            res["label"] = label
            results.append(res)
        except Exception as exc:
            errors.append({"batch_index": idx, "label": label, "error": str(exc)})
        if callable(on_progress):
            try:
                on_progress(idx + 1, total, label)
            except Exception:
                pass

    return {
        "results": results,
        "errors": errors,
        "processed_count": len(results),
        "total_count": total,
        "cancelled": cancelled,
    }


def ensure_sample_ai_image(sample_path: str) -> str:
    """Genera una imagen sintética de muestra con huellas reales de IA (metadatos + rejilla VAE)."""
    if os.path.exists(sample_path):
        return sample_path

    os.makedirs(os.path.dirname(sample_path), exist_ok=True)
    h, w = 480, 640
    yy, xx = np.mgrid[:h, :w]

    norm_x = xx / float(w)
    norm_y = yy / float(h)

    r = np.clip((norm_x * 255.0 * 1.25) + 45.0 * np.sin(norm_y * 3.14), 0, 255)
    g = np.clip(((1.0 - norm_y) * 210.0) + 30.0 * np.cos(norm_x * 3.14), 0, 255)
    b = np.clip(((1.0 - norm_x) * 255.0 * 1.25) + 50.0, 0, 255)

    cx, cy = w // 2, h // 2
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    sphere_mask = dist < 145
    glow = np.clip(1.0 - (dist / 145.0) ** 2, 0.0, 1.0)

    r[sphere_mask] = np.clip(225.0 + 30.0 * glow[sphere_mask], 0, 255)
    g[sphere_mask] = np.clip(125.0 + 95.0 * glow[sphere_mask], 0, 255)
    b[sphere_mask] = np.clip(40.0 + 185.0 * (1.0 - glow[sphere_mask]), 0, 255)

    vae_grid = 4.5 * (np.sin(2.0 * np.pi * xx / 8.0) + np.cos(2.0 * np.pi * yy / 8.0))
    rgb = np.stack([
        np.clip(r + vae_grid, 0, 255),
        np.clip(g + vae_grid, 0, 255),
        np.clip(b + vae_grid, 0, 255),
    ], axis=-1).astype(np.uint8)

    img = Image.fromarray(rgb, mode="RGB")
    png_info = PngImagePlugin.PngInfo()
    png_info.add_text(
        "parameters",
        "cyberpunk portrait, hyper-saturated teal and orange, smooth skin\n"
        "Steps: 30, Sampler: DPM++ 2M Karras, CFG scale: 7.5, Seed: 8492014, Model: SDXL_v1.0",
    )
    png_info.add_text("c2pa_manifest", "urn:c2pa:ai-generated:diffusion-vae-synthesized")
    img.save(sample_path, format="PNG", pnginfo=png_info)
    return sample_path
