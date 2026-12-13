import colorsys
import os
import re
from dataclasses import dataclass, field, asdict

try:
    import pymupdf as fitz
except ImportError:
    import fitz

import numpy as np
from PIL import Image

from .pdf_sanitizer import PDFMetadataSanitizer


PROMPT_LEAK_REGEX = re.compile(
    r"\b(?:"
    r"ZONA\s*\d+|"
    r"REGLA\s+DE\s+ORO|"
    r"PARTE\s*\d+\s*(?:[-–—:]\s*)?EXPOSITOR|"
    r"EXPOSITOR\s*\d+|"
    r"DIAPOSITIVA\s*\d+\s*:|"
    r"SLIDE\s*\d+\s*:|"
    r"INSTRUCCI[OÓ]N\s+(?:VISUAL|DE\s+DISE[ÑN]O)"
    r")\b",
    flags=re.IGNORECASE,
)


@dataclass
class VisualAuditReport:
    pdf_path: str
    page_count: int
    humanity_score: float
    verdict: str
    box_saturation_ratio: float
    box_saturation_alert: bool
    density_burstiness: float
    density_details: dict = field(default_factory=dict)
    palette_profile: str = "Técnico / Sobrio"
    palette_is_ai_cliche: bool = False
    dominant_hex: list[dict] = field(default_factory=list)
    clipping_alerts: list[dict] = field(default_factory=list)
    prompt_leaks: list[dict] = field(default_factory=list)
    metadata_summary: dict = field(default_factory=dict)
    alerts: list[str] = field(default_factory=list)
    structured_pages: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    r, g, b = (max(0, min(255, int(c))) for c in rgb)
    return f"#{r:02X}{g:02X}{b:02X}"


def _extract_dominant_colors_np(rgb_pixels: np.ndarray, k: int = 5) -> list[dict]:
    """
    Extrae los `k` colores dominantes en HEX/RGB/HSV usando K-Means ligero en NumPy
    (sin depender de scikit-learn).
    """
    if rgb_pixels.size == 0:
        return []

    pts = rgb_pixels.reshape(-1, 3).astype(np.float32)
    if len(pts) > 12000:
        step = max(1, len(pts) // 12000)
        pts = pts[::step]

    # Inicialización determinista por percentiles de luminancia para reproducibilidad
    lum = 0.299 * pts[:, 0] + 0.587 * pts[:, 1] + 0.114 * pts[:, 2]
    order = np.argsort(lum)
    n_pts = len(pts)
    k_eff = min(k, max(1, n_pts))
    init_indices = [order[min(n_pts - 1, int((i + 0.5) * n_pts / k_eff))] for i in range(k_eff)]
    centroids = pts[init_indices].copy()

    labels = np.zeros(n_pts, dtype=np.int32)
    for _ in range(10):
        dists = np.linalg.norm(pts[:, None, :] - centroids[None, :, :], axis=2)
        new_labels = np.argmin(dists, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for ci in range(k_eff):
            mask = labels == ci
            if np.any(mask):
                centroids[ci] = pts[mask].mean(axis=0)

    counts = np.bincount(labels, minlength=k_eff)
    total = float(max(1, counts.sum()))
    ranked = np.argsort(-counts)

    results: list[dict] = []
    for ci in ranked:
        if counts[ci] <= 0:
            continue
        r, g, b = (int(round(v)) for v in centroids[ci])
        h, s, v = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
        results.append({
            "hex": _rgb_to_hex((r, g, b)),
            "rgb": [r, g, b],
            "hsv": [round(h * 360.0, 1), round(s * 100.0, 1), round(v * 100.0, 1)],
            "ratio_pct": round((counts[ci] / total) * 100.0, 1),
        })
    return results[:k]


def _classify_palette_profile(dominant_colors: list[dict]) -> tuple[str, bool]:
    """
    Clasifica la paleta extraída:
    - Cliché IA / SaaS: fondos muy oscuros (V < 25%) + acentos hiper-saturados (S > 68% en cian/violeta/neón).
    - Editorial / Cálido: fondos claros/crema + acentos cálidos/salvia de saturación moderada.
    - Técnico / Sobrio: blanco/grises neutros con acentos contenidos.
    """
    if not dominant_colors:
        return "Técnico / Sobrio", False

    # Color principal de fondo suele ser el de mayor área
    bg = dominant_colors[0]
    bg_h, bg_s, bg_v = bg["hsv"]

    dark_bg_ratio = sum(c["ratio_pct"] for c in dominant_colors if c["hsv"][2] < 24.0)
    light_bg_ratio = sum(c["ratio_pct"] for c in dominant_colors if c["hsv"][2] >= 78.0 and c["hsv"][1] <= 22.0)
    hyper_sat_accents = [
        c for c in dominant_colors
        if c["hsv"][1] >= 65.0 and c["hsv"][2] >= 45.0
    ]
    neon_ai_accents = [
        c for c in hyper_sat_accents
        if (170.0 <= c["hsv"][0] <= 315.0) or c["hsv"][1] >= 80.0
    ]

    if dark_bg_ratio >= 38.0 and len(neon_ai_accents) >= 1:
        return "Cliché IA / SaaS (Oscuro + Acentos Hiper-saturados)", True
    if len(neon_ai_accents) >= 2 and sum(c["ratio_pct"] for c in neon_ai_accents) >= 18.0:
        return "Cliché IA / Neón Hiper-saturado", True

    warm_tones = [
        c for c in dominant_colors
        if (10.0 <= c["hsv"][0] <= 55.0 and c["hsv"][1] >= 8.0)
        or (75.0 <= c["hsv"][0] <= 155.0 and 10.0 <= c["hsv"][1] <= 48.0)
    ]
    if light_bg_ratio >= 35.0 and bg_s >= 4.0 and (15.0 <= bg_h <= 55.0) and len(warm_tones) >= 1:
        return "Editorial / Cálido", False
    if len(warm_tones) >= 2 and dark_bg_ratio < 30.0:
        return "Editorial / Cálido", False
    if light_bg_ratio >= 45.0 and len(hyper_sat_accents) == 0:
        return "Técnico / Sobrio", False
    return "Infográfico / Visual Equilibrado", False


class PDFVisualAuditor:
    """
    Auditor Visual de PDFs (PyMuPDF + Pillow + NumPy):
    Evalúa estética Bento/IA, burstiness de densidad entre páginas, paleta dominante en HEX/HSV,
    desbordamiento/clipping de márgenes y fugas de prompt o bloques truncados sin puntuación final.
    """

    @staticmethod
    def _rect_contains_center(box_rect: fitz.Rect, text_rect: fitz.Rect, margin: float = 4.0) -> bool:
        cx = (text_rect.x0 + text_rect.x1) * 0.5
        cy = (text_rect.y0 + text_rect.y1) * 0.5
        return (
            (box_rect.x0 - margin) <= cx <= (box_rect.x1 + margin)
            and (box_rect.y0 - margin) <= cy <= (box_rect.y1 + margin)
        )

    @classmethod
    def audit_pdf(cls, pdf_path: str, max_pages_palette: int = 12) -> VisualAuditReport:
        if not pdf_path or not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF no encontrado: {pdf_path}")

        meta_summary = PDFMetadataSanitizer.inspect_metadata(pdf_path)
        doc = fitz.open(pdf_path)

        total_text_blocks = 0
        boxed_text_blocks = 0
        words_per_page: list[int] = []
        whitespace_ratios: list[float] = []
        clipping_alerts: list[dict] = []
        prompt_leaks: list[dict] = []
        sampled_pixels: list[np.ndarray] = []
        structured_pages: list[dict] = []

        try:
            page_count = len(doc)
            palette_step = max(1, page_count // max(1, max_pages_palette))

            for page_idx in range(page_count):
                page = doc[page_idx]
                p_rect = page.rect
                page_area = max(1.0, float(p_rect.width * p_rect.height))

                # 1. Extraer rectángulos/tarjetas con relleno (excluyendo fondo de página completo >85%)
                filled_boxes: list[fitz.Rect] = []
                try:
                    for d in page.get_drawings():
                        fill = d.get("fill")
                        rect = d.get("rect")
                        if fill is None or rect is None:
                            continue
                        r_obj = fitz.Rect(rect)
                        r_area = max(0.0, float(r_obj.width * r_obj.height))
                        area_ratio = r_area / page_area
                        # Caja/tarjeta: entre 0.8% y 82% del área de la página, con altura suficiente para texto
                        if 0.008 <= area_ratio <= 0.82 and r_obj.width >= 36 and r_obj.height >= 16:
                            filled_boxes.append(r_obj)
                except Exception:
                    pass

                # 2. Extraer bloques de texto
                raw_blocks = page.get_text("blocks") or []
                page_text_area = 0.0
                page_words = 0
                page_paragraphs: list[str] = []

                for b in raw_blocks:
                    if len(b) < 7:
                        continue
                    x0, y0, x1, y1, b_text, _b_no, b_type = b[:7]
                    if b_type != 0:
                        continue
                    clean_txt = re.sub(r"\s+", " ", str(b_text or "")).strip()
                    if not clean_txt:
                        continue

                    t_rect = fitz.Rect(x0, y0, x1, y1)
                    b_words = len(clean_txt.split())
                    page_words += b_words
                    page_text_area += max(0.0, float(t_rect.width * t_rect.height))
                    page_paragraphs.append(clean_txt)

                    # Contar saturación de cajas (solo bloques relevantes >= 3 palabras)
                    if b_words >= 3:
                        total_text_blocks += 1
                        if any(cls._rect_contains_center(box, t_rect) for box in filled_boxes):
                            boxed_text_blocks += 1

                    # 3. Alertas de clipping / recorte en márgenes
                    clip_sides = []
                    if x0 < p_rect.x0 + 2.0:
                        clip_sides.append("izquierdo")
                    if y0 < p_rect.y0 + 2.0:
                        clip_sides.append("superior")
                    if x1 > p_rect.x1 - 2.0:
                        clip_sides.append("derecho")
                    if y1 > p_rect.y1 - 2.0:
                        clip_sides.append("inferior")
                    if clip_sides:
                        clipping_alerts.append({
                            "page": page_idx + 1,
                            "sides": clip_sides,
                            "snippet": clean_txt[:80],
                            "bbox": [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)],
                        })

                    # 4. Fugas de prompt (etiquetas robóticas) y párrafos > 25 palabras sin puntuación final
                    m_leak = PROMPT_LEAK_REGEX.search(clean_txt)
                    if m_leak:
                        prompt_leaks.append({
                            "page": page_idx + 1,
                            "type": "etiqueta_prompt",
                            "match": m_leak.group(0),
                            "snippet": clean_txt[:95],
                        })

                    if b_words > 25 and clean_txt[-1] not in ".!?:…»”\"')":
                        prompt_leaks.append({
                            "page": page_idx + 1,
                            "type": "sin_puntuacion_final",
                            "match": f"{b_words} palabras sin cierre",
                            "snippet": clean_txt[-70:],
                        })

                words_per_page.append(page_words)
                # Ratio aproximado de espacio en blanco usando píxeles de render baja res + área de texto
                approx_ws = max(0.0, min(1.0, 1.0 - (page_text_area / page_area)))

                # 5. Renderizado baja resolución (zoom=0.5) para paleta y espacio en blanco real
                if page_idx % palette_step == 0 or page_count <= max_pages_palette:
                    try:
                        pix = page.get_pixmap(matrix=fitz.Matrix(0.5, 0.5), alpha=False)
                        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                        arr = np.asarray(img, dtype=np.uint8)
                        sampled_pixels.append(arr.reshape(-1, 3))

                        # Medir espacio en blanco visual (píxeles cercanos al color dominante de borde)
                        border_px = np.concatenate([arr[0, :, :], arr[-1, :, :], arr[:, 0, :], arr[:, -1, :]], axis=0)
                        bg_med = np.median(border_px, axis=0)
                        diff_bg = np.abs(arr.astype(np.float32) - bg_med[None, None, :]).mean(axis=2)
                        approx_ws = float((diff_bg < 14.0).mean())
                    except Exception:
                        pass

                whitespace_ratios.append(round(approx_ws, 3))
                structured_pages.append({
                    "page": page_idx + 1,
                    "word_count": page_words,
                    "whitespace_ratio": round(approx_ws, 3),
                    "blocks": page_paragraphs,
                })
        finally:
            doc.close()

        # Métrica 1: box_saturation_ratio
        box_saturation_ratio = round(
            (boxed_text_blocks / float(total_text_blocks)) if total_text_blocks > 0 else 0.0,
            3,
        )
        box_saturation_alert = box_saturation_ratio > 0.70

        # Métrica 2: density_burstiness
        ws_arr = np.array(whitespace_ratios, dtype=np.float64) if whitespace_ratios else np.array([0.5])
        w_arr = np.array(words_per_page, dtype=np.float64) if words_per_page else np.array([0.0])
        ws_std = float(np.std(ws_arr)) if len(ws_arr) >= 2 else 0.0
        w_mean = float(np.mean(w_arr)) if len(w_arr) > 0 else 0.0
        w_std = float(np.std(w_arr)) if len(w_arr) >= 2 else 0.0
        w_cv = (w_std / w_mean) if w_mean > 0 else 0.0
        # Combinación normalizada (0.0 = monótono, >=0.20 = buena variación de pausas visuales)
        density_burstiness = round((ws_std * 1.6) + (min(1.0, w_cv) * 0.5), 3)
        monotonous_density = (page_count >= 2) and (ws_std < 0.035) and (w_cv < 0.14)

        density_details = {
            "words_per_page": words_per_page,
            "words_mean": round(w_mean, 1),
            "words_std": round(w_std, 1),
            "whitespace_ratios": whitespace_ratios,
            "whitespace_mean_pct": round(float(np.mean(ws_arr)) * 100.0, 1),
            "whitespace_std": round(ws_std, 3),
            "monotonous_density_alert": monotonous_density,
        }

        # Métrica 3: palette_profile y dominant_hex (5 colores dominantes)
        if sampled_pixels:
            all_px = np.concatenate(sampled_pixels, axis=0)
            dominant_hex = _extract_dominant_colors_np(all_px, k=5)
        else:
            dominant_hex = []
        palette_profile, palette_is_ai_cliche = _classify_palette_profile(dominant_hex)

        # Cálculo de puntuación de humanidad visual (0–100)
        score = 100.0
        alerts: list[str] = []

        if box_saturation_alert:
            excess = (box_saturation_ratio - 0.70) / 0.30
            pen = round(18.0 + (excess * 14.0), 1)
            score -= pen
            alerts.append(
                f"Alerta Bento/IA: {box_saturation_ratio * 100:.0f}% de los bloques de texto están encerrados en cajas con relleno (>70%)."
            )
        elif box_saturation_ratio > 0.50:
            score -= 6.0

        if monotonous_density:
            score -= 14.0
            alerts.append(
                f"Densidad monótona entre páginas (burstiness={density_burstiness:.2f}, desv. palabras={w_std:.1f}): faltan pausas visuales."
            )

        if palette_is_ai_cliche:
            score -= 22.0
            alerts.append(f"Paleta cliché IA detectada: {palette_profile}.")

        if clipping_alerts:
            pen_clip = min(20.0, 6.0 * len(clipping_alerts))
            score -= pen_clip
            alerts.append(f"{len(clipping_alerts)} bloque(s) de texto tocan o rebasan los márgenes de página.")

        if prompt_leaks:
            pen_leak = min(25.0, 8.0 * len(prompt_leaks))
            score -= pen_leak
            alerts.append(f"{len(prompt_leaks)} huella(s) robótica(s) de prompt o párrafos largos sin cierre detectados.")

        # Aviso informativo si hay firma XMP / Canva / Word en metadatos
        meta_dict = meta_summary.get("metadata") or {}
        producer_creator = f"{meta_dict.get('creator', '')} {meta_dict.get('producer', '')}".strip()
        if meta_summary.get("has_xmp") or producer_creator:
            score -= 4.0
            origin_hint = producer_creator if producer_creator else "XMP embebido"
            alerts.append(f"Metadatos rastreables presentes ({origin_hint}): se recomienda limpiar metadatos.")

        humanity_score = round(max(0.0, min(100.0, score)), 1)
        if humanity_score >= 78.0:
            verdict = "Estética Humana / Editorial"
        elif humanity_score >= 52.0:
            verdict = "Sospecha Moderada de Plantilla IA"
        else:
            verdict = "Alerta Alta: Estética Bento / IA"

        return VisualAuditReport(
            pdf_path=os.path.abspath(pdf_path),
            page_count=page_count,
            humanity_score=humanity_score,
            verdict=verdict,
            box_saturation_ratio=box_saturation_ratio,
            box_saturation_alert=box_saturation_alert,
            density_burstiness=density_burstiness,
            density_details=density_details,
            palette_profile=palette_profile,
            palette_is_ai_cliche=palette_is_ai_cliche,
            dominant_hex=dominant_hex,
            clipping_alerts=clipping_alerts,
            prompt_leaks=prompt_leaks,
            metadata_summary=meta_summary,
            alerts=alerts,
            structured_pages=structured_pages,
        )

    @classmethod
    def extract_structured_text_for_humanizer(cls, pdf_path: str) -> dict:
        """
        Extrae texto estructurado limpio de un PDF (separado por párrafos y páginas)
        listo para pasarlo por el motor de humanización `versa-3b-v2`.
        """
        doc = fitz.open(pdf_path)
        pages_out: list[dict] = []
        all_paragraphs: list[str] = []
        try:
            for idx in range(len(doc)):
                page = doc[idx]
                blocks = sorted(page.get_text("blocks") or [], key=lambda b: (round(b[1], 1), round(b[0], 1)))
                p_paras: list[str] = []
                for b in blocks:
                    if len(b) < 7 or b[6] != 0:
                        continue
                    txt = re.sub(r"-\s*\n\s*", "", str(b[4] or ""))
                    txt = re.sub(r"\s*\n+\s*", " ", txt)
                    txt = re.sub(r"[ \t]{2,}", " ", txt).strip()
                    if len(txt.split()) >= 3:
                        p_paras.append(txt)
                        all_paragraphs.append(txt)
                pages_out.append({
                    "page": idx + 1,
                    "paragraphs": p_paras,
                    "word_count": sum(len(p.split()) for p in p_paras),
                })
        finally:
            doc.close()

        combined_text = "\n\n".join(all_paragraphs)
        return {
            "pdf_path": os.path.abspath(pdf_path),
            "page_count": len(pages_out),
            "paragraph_count": len(all_paragraphs),
            "word_count": len(combined_text.split()),
            "pages": pages_out,
            "combined_text": combined_text,
        }
