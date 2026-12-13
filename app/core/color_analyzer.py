import io
import base64
import numpy as np
from PIL import Image


class ColorAnalyzerEngine:
    """
    Motor de Ciencia del Color y Armonización Perceptual (Entregables 4 y 5).
    Extrae paletas dominantes (HEX/RGB), audita sesgos sintéticos (sobre-saturación,
    esquemas Teal & Orange, ausencia de Filmic Roll-off y uniformidad tonal) y aplica
    calibración radiométrica con micro-desviaciones naturales de temperatura.
    """

    @staticmethod
    def load_image_rgb(source) -> np.ndarray:
        """Carga una imagen desde ruta (str), bytes o PIL.Image y la convierte a matriz RGB uint8."""
        if isinstance(source, np.ndarray):
            return source.astype(np.uint8)
        if isinstance(source, (bytes, bytearray)):
            img = Image.open(io.BytesIO(source)).convert("RGB")
        elif isinstance(source, str):
            img = Image.open(source).convert("RGB")
        elif isinstance(source, Image.Image):
            img = source.convert("RGB")
        else:
            raise ValueError("Formato de origen de imagen no soportado.")
        return np.asarray(img, dtype=np.uint8)

    @staticmethod
    def rgb_to_png_bytes(rgb_arr: np.ndarray, max_side: int = 800) -> bytes:
        """Convierte una matriz RGB uint8 a bytes PNG optimizados para previsualización en Flet."""
        img = Image.fromarray(rgb_arr.astype(np.uint8), mode="RGB")
        w, h = img.size
        if max(w, h) > max_side:
            scale = max_side / float(max(w, h))
            img = img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    @classmethod
    def extract_dominant_palette(cls, rgb_arr: np.ndarray, k: int = 6) -> list[dict]:
        """
        Extrae los k colores dominantes mediante cuantización K-Means vectorizada en NumPy.
        Retorna códigos HEX, tuplas RGB, porcentaje de cobertura y saturación.
        """
        img_small = Image.fromarray(rgb_arr).resize((64, 64), Image.Resampling.BILINEAR)
        pixels = np.asarray(img_small, dtype=np.float64).reshape(-1, 3)

        # Inicialización determinista por cuantiles de luminancia para máxima estabilidad
        lum = 0.2126 * pixels[:, 0] + 0.7152 * pixels[:, 1] + 0.0722 * pixels[:, 2]
        sorted_idx = np.argsort(lum)
        quantiles = np.linspace(0, len(pixels) - 1, k + 2, dtype=int)[1:-1]
        centroids = pixels[sorted_idx[quantiles]].copy()

        # 8 iteraciones de K-Means vectorizado en NumPy
        labels = np.zeros(len(pixels), dtype=int)
        for _ in range(8):
            dists = np.sum((pixels[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
            labels = np.argmin(dists, axis=1)
            for idx in range(k):
                mask = labels == idx
                if np.any(mask):
                    centroids[idx] = np.mean(pixels[mask], axis=0)

        total_px = float(len(pixels))
        palette = []
        for idx in range(k):
            mask = labels == idx
            count = int(np.sum(mask))
            if count == 0:
                continue
            r, g, b = [int(np.clip(round(c), 0, 255)) for c in centroids[idx]]
            hex_code = f"#{r:02X}{g:02X}{b:02X}"
            cmax = max(r, g, b) / 255.0
            cmin = min(r, g, b) / 255.0
            sat = 0.0 if cmax == 0 else ((cmax - cmin) / cmax) * 100.0
            palette.append({
                "hex": hex_code,
                "rgb": (r, g, b),
                "percentage": round((count / total_px) * 100.0, 1),
                "saturation": round(sat, 1)
            })

        palette.sort(key=lambda item: item["percentage"], reverse=True)
        return palette

    @classmethod
    def analyze_image_colors(cls, source) -> dict:
        """
        Analiza métricas cromáticas y detecta huellas de IA (Entregable 4):
        - Saturación global y saturación residual en altas luces (Ausencia de Filmic Roll-off).
        - Contraste RMS y uniformidad artificial de brillo en bloques.
        - Índice de sesgo Teal & Orange / Magenta Neón.
        """
        rgb_arr = cls.load_image_rgb(source)
        img_f = rgb_arr.astype(np.float64) / 255.0
        r, g, b = img_f[:, :, 0], img_f[:, :, 1], img_f[:, :, 2]

        cmax = np.maximum(np.maximum(r, g), b)
        cmin = np.minimum(np.minimum(r, g), b)
        delta = cmax - cmin

        # Saturación HSV [0, 1] y Luminancia BT.709 [0, 1]
        saturation = np.where(cmax == 0, 0.0, delta / (cmax + 1e-8))
        luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b

        mean_sat = float(np.mean(saturation) * 100.0)
        p90_sat = float(np.percentile(saturation, 90) * 100.0)

        # Saturación en altas luces (Y > 0.80) y sombras profundas (Y < 0.18)
        hi_mask = luminance > 0.80
        sh_mask = luminance < 0.18
        hi_sat = float(np.mean(saturation[hi_mask]) * 100.0) if np.any(hi_mask) else mean_sat * 0.45
        sh_sat = float(np.mean(saturation[sh_mask]) * 100.0) if np.any(sh_mask) else mean_sat * 0.45

        # Contraste RMS y distribución tonal (Sombras / Tonos Medios / Altas Luces)
        rms_contrast = float(np.std(luminance) * 100.0)
        shadows_pct = float(np.mean(luminance < 0.25) * 100.0)
        midtones_pct = float(np.mean((luminance >= 0.25) & (luminance <= 0.75)) * 100.0)
        highlights_pct = float(np.mean(luminance > 0.75) * 100.0)

        # Cálculo de ángulo de matiz (Hue en grados 0-360) para detectar sesgo Teal & Orange / Neón
        hue = np.zeros_like(cmax)
        mask_d = delta > 0.05
        r_eq = mask_d & (cmax == r)
        g_eq = mask_d & (cmax == g)
        b_eq = mask_d & (cmax == b)
        hue[r_eq] = (60.0 * ((g[r_eq] - b[r_eq]) / (delta[r_eq] + 1e-8)) + 360.0) % 360.0
        hue[g_eq] = (60.0 * ((b[g_eq] - r[g_eq]) / (delta[g_eq] + 1e-8)) + 120.0) % 360.0
        hue[b_eq] = (60.0 * ((r[b_eq] - g[b_eq]) / (delta[b_eq] + 1e-8)) + 240.0) % 360.0

        sat_active = saturation > 0.32
        teal_pixels = sat_active & (hue >= 170.0) & (hue <= 220.0)
        orange_pixels = sat_active & ((hue >= 12.0) & (hue <= 48.0))
        neon_magenta = sat_active & (hue >= 275.0) & (hue <= 335.0)

        teal_orange_ratio = float((np.mean(teal_pixels) + np.mean(orange_pixels) + np.mean(neon_magenta)) * 100.0)

        # Diagnóstico de anomalías cromáticas (Entregable 4)
        anomalies = []
        if mean_sat > 48.0 or p90_sat > 78.0:
            anomalies.append(f"Sobre-saturación sintética detectada (Media: {mean_sat:.1f}%, P90: {p90_sat:.1f}%)")
        if hi_sat > 28.0:
            anomalies.append(f"Ausencia de 'Filmic Chroma Roll-off' en altas luces (Sat. L*>80: {hi_sat:.1f}%)")
        if teal_orange_ratio > 32.0:
            anomalies.append(f"Esquema cromático bimodal Teal-and-Orange / Neón forzado ({teal_orange_ratio:.1f}% del área)")
        if rms_contrast > 27.5 or midtones_pct > 72.0:
            anomalies.append(f"Distribución tonal artificial 'Mid-Tone Glow' (Tonos medios: {midtones_pct:.1f}%)")

        # Score de probabilidad de huella cromática IA
        raw_score = (
            max(0.0, mean_sat - 32.0) * 1.15
            + max(0.0, hi_sat - 16.0) * 1.35
            + max(0.0, teal_orange_ratio - 18.0) * 0.85
            + max(0.0, rms_contrast - 21.0) * 1.4
        )
        ai_color_score = float(np.clip(raw_score, 3.5, 98.5))

        if ai_color_score >= 58.0:
            verdict = "PALETA SINTÉTICA / HIPER-SATURADA (IA)"
        elif ai_color_score >= 25.0:
            verdict = "COLORIMETRÍA MIXTA / PROCESADA"
        else:
            verdict = "RESPUESTA CROMÁTICA ORGÁNICA (ÓPTICA)"

        palette = cls.extract_dominant_palette(rgb_arr, k=6)

        return {
            "mean_saturation": round(mean_sat, 1),
            "p90_saturation": round(p90_sat, 1),
            "highlight_saturation": round(hi_sat, 1),
            "shadow_saturation": round(sh_sat, 1),
            "rms_contrast": round(rms_contrast, 1),
            "teal_orange_index": round(teal_orange_ratio, 1),
            "tonal_distribution": {
                "shadows": round(shadows_pct, 1),
                "midtones": round(midtones_pct, 1),
                "highlights": round(highlights_pct, 1)
            },
            "ai_color_score": round(ai_color_score, 1),
            "verdict": verdict,
            "anomalies": anomalies,
            "palette": palette
        }

    @classmethod
    def humanize_colors(cls, source, intensity: float = 0.75, temp_drift: float = 0.04) -> dict:
        """
        Aplica el pipeline de humanización cromática (Entregable 5):
        1. Decodificación radiométrica sRGB -> Luz Lineal.
        2. Curva parabólica de 'Filmic Chroma Roll-off' en sombras (L*<18) y altas luces (L*>80).
        3. Compresión suave de contraste sintético (Soft-Knee Roll-off).
        4. Micro-desviación espacial orgánica de temperatura de color (Locus Planckiano) y atenuación Teal/Neón.
        """
        rgb_in = cls.load_image_rgb(source)
        metrics_before = cls.analyze_image_colors(rgb_in)

        srgb = rgb_in.astype(np.float64) / 255.0
        # 1. Linealización sRGB IEC 61966-2-1
        linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)

        # 2. Luminancia física relativa Y
        lum_y = (0.2126 * linear[:, :, 0] + 0.7152 * linear[:, :, 1] + 0.0722 * linear[:, :, 2])[..., np.newaxis]

        # 3. Curva Filmic Chroma Roll-off en altas luces y sombras profundas
        rolloff_exp = 0.65 + (0.55 * intensity)
        parabola = np.clip(4.0 * lum_y * (1.0 - lum_y), 0.04, 1.0)
        # Atenuación extra en altas luces (Y > 0.72) y sombras (Y < 0.22) para emular película química
        extreme_mask = np.where((lum_y > 0.72) | (lum_y < 0.22), 0.35 * (1.0 - 0.5 * intensity), 1.0)
        chroma_weight = (parabola ** rolloff_exp) * (1.0 - 0.46 * intensity) * extreme_mask
        graded = lum_y + chroma_weight * (linear - lum_y)

        # 4. Atenuación selectiva de dominantes Teal en sombras y Naranja/Magenta en altas luces
        shadow_zone = np.clip(1.0 - (lum_y * 2.2), 0.0, 1.0)[:, :, 0]
        highlight_zone = np.clip((lum_y[:, :, 0] - 0.50) * 2.0, 0.0, 1.0)
        graded[:, :, 2] *= (1.0 - 0.24 * intensity * shadow_zone)      # Neutraliza dominante Teal en sombras
        graded[:, :, 0] *= (1.0 - 0.16 * intensity * highlight_zone)   # Suaviza clip Naranja/Magenta en luces

        # 5. Micro-desviación espacial orgánica de temperatura de color (Locus Planckiano)
        h, w, _ = graded.shape
        yy, xx = np.ogrid[:h, :w]
        spatial_wave = np.sin(xx / max(1.0, w * 0.35)) * np.cos(yy / max(1.0, h * 0.35))
        warmth_map = 1.0 + (temp_drift * intensity * spatial_wave)
        graded[:, :, 0] *= warmth_map
        graded[:, :, 1] *= (1.0 + 0.03 * intensity)                    # Equilibrio natural en canal verde
        graded[:, :, 2] *= (2.0 - warmth_map)

        # 6. Suavizado de contraste sintético (compresión hacia tonos medios orgánicos)
        graded = 0.5 + (graded - 0.5) * (1.0 - 0.22 * intensity)
        toe_lift = 0.025 * intensity
        graded = toe_lift + graded * (1.0 - 2.0 * toe_lift)
        graded = np.clip(graded, 0.0, 1.0)

        # 7. Recodificación a espacio sRGB estándar
        srgb_out = np.where(
            graded <= 0.0031308,
            12.92 * graded,
            1.055 * (graded ** (1.0 / 2.4)) - 0.055
        )
        rgb_out = np.clip(np.round(srgb_out * 255.0), 0, 255).astype(np.uint8)
        metrics_after = cls.analyze_image_colors(rgb_out)

        png_bef = cls.rgb_to_png_bytes(rgb_in)
        png_aft = cls.rgb_to_png_bytes(rgb_out)

        return {
            "rgb_before": rgb_in,
            "rgb_after": rgb_out,
            "png_before": png_bef,
            "png_after": png_aft,
            "b64_before": base64.b64encode(png_bef).decode("ascii"),
            "b64_after": base64.b64encode(png_aft).decode("ascii"),
            "metrics_before": metrics_before,
            "metrics_after": metrics_after
        }
