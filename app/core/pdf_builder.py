import csv
import io
import json
import logging
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from pathlib import Path

import requests

from .ai_detector import StrictAdversarialAuditor
from .color_engine import ColorEngine, hex_to_rgb
from .typography_manager import TypographyManager
from .pdf_sanitizer import extract_and_clean_pdf_images
from .post_processor import TextPostProcessor
from .nlp_guard import SpacyNLPGuard
from .text_humanizer import TextHumanizerEngine


LIST_ITEM_PREFIX_RE = re.compile(r"^\s*(?:[•▪◦‣–—\-\*]|0?\d{1,2}[.):\s]\s*|[a-zA-Z][.)]\s+)")
BLOCK_SEPARATOR = "<<<BLOQUE>>>"
_logger = logging.getLogger(__name__)
_PDF_AUDITOR_SINGLETON: StrictAdversarialAuditor | None = None
_PDF_AUDITOR_LOCK = threading.Lock()


def _get_pdf_auditor() -> StrictAdversarialAuditor:
    """Instancia única (Singleton) de StrictAdversarialAuditor para triaje y pre-análisis PDF."""
    global _PDF_AUDITOR_SINGLETON
    if _PDF_AUDITOR_SINGLETON is None:
        with _PDF_AUDITOR_LOCK:
            if _PDF_AUDITOR_SINGLETON is None:
                _PDF_AUDITOR_SINGLETON = StrictAdversarialAuditor()
    return _PDF_AUDITOR_SINGLETON

# Fase 1: Regex de citas bibliográficas incrustadas (APA/autor-año y numéricas tipo IEEE)
INLINE_CITATION_RE = re.compile(
    r"(?:\(\s*[A-ZÁÉÍÓÚÜÑ][A-Za-zÁÉÍÓÚÜÑáéíóúüñ\s&.,;\-–]{0,60}?(?:et\s+al\.?,?\s*)?(?:19|20)\d{2}[a-z]?"
    r"(?:\s*,\s*p{1,2}\.?\s*\d+(?:\s*[-–]\s*\d+)?)?(?:\s*;\s*[A-ZÁÉÍÓÚÜÑ][A-Za-zÁÉÍÓÚÜÑáéíóúüñ\s&.,;\-–]{0,40}?(?:19|20)\d{2}[a-z]?)*\s*\)"
    r"|\[\s*\d+(?:\s*[-–,]\s*\d+)*\s*\])"
)


def _protect_inline_citations(text: str) -> tuple[str, dict[str, str]]:
    """
    Reemplaza citas bibliográficas inline por placeholders seguros (`[[CITA_1]]`, `[[CITA_2]]`, ...)
    antes de enviar el texto a `versa-3b-v2`.
    """
    if not text:
        return text, {}
    cite_map: dict[str, str] = {}

    def _repl(match: re.Match) -> str:
        token = f"[[CITA_{len(cite_map) + 1}]]"
        cite_map[token] = match.group(0)
        return token

    masked = INLINE_CITATION_RE.sub(_repl, text)
    return masked, cite_map


def _restore_inline_citations(text: str, cite_map: dict[str, str]) -> tuple[str, bool, list[str]]:
    """
    Restaura los placeholders `[[CITA_N]]` a sus citas originales exactas.
    Si el modelo alteró o borró algún placeholder, devuelve `(text, False, missing_keys)`.
    """
    if not cite_map:
        return text, True, []
    missing_or_altered: list[str] = []
    for token in cite_map:
        if text.count(token) != 1:
            missing_or_altered.append(token)
    if missing_or_altered:
        return text, False, missing_or_altered
    restored = text
    for token, original_cite in cite_map.items():
        restored = restored.replace(token, original_cite, 1)
    return restored, True, []


def _get_block_final_text(blk: dict) -> str:
    """
    Reemplazo atómico por block_id (Paso 2):
    Lee ÚNICAMENTE `humanized` si existe y no es None, o `original` si fue saltado/protegido.
    Nunca concatena ni imprime `original` y `humanized` juntos.
    """
    hum = blk.get("humanized")
    if isinstance(hum, str) and hum.strip():
        return hum.strip()
    orig = blk.get("original")
    if isinstance(orig, str) and orig.strip():
        return orig.strip()
    return str(blk.get("text") or "").strip()


def classify_pdf_document_type(pages_data: list[dict]) -> dict:
    """
    Paso 4 — Detección de tipo de PDF (prosa vs. diapositivas) antes de llamar a Ollama:
    1. Longitud promedio de los bloques en palabras.
    2. Porcentaje de bloques que son viñetas o listas.
    3. Densidad promedio de palabras por página.
    Regla: si longitud promedio < 25 palabras O > 40% son viñetas/listas -> 'diapositivas', si no -> 'prosa'.
    """
    all_blocks: list[dict] = []
    page_words: list[int] = []
    for p in (pages_data or []):
        p_blks = [b for b in (p.get("blocks") or []) if _get_block_final_text(b)]
        all_blocks.extend(p_blks)
        page_words.append(sum(len(_get_block_final_text(b).split()) for b in p_blks))

    n_blocks = len(all_blocks)
    n_pages = max(1, len(pages_data or []))
    total_words = sum(page_words)

    avg_block_words = round(total_words / float(max(1, n_blocks)), 2)
    bullet_blocks = sum(
        1 for b in all_blocks
        if str(b.get("role", "")).lower() == "lista"
        or bool(LIST_ITEM_PREFIX_RE.match(_get_block_final_text(b)))
    )
    bullet_ratio_pct = round((bullet_blocks / float(max(1, n_blocks))) * 100.0, 1)
    avg_words_per_page = round(total_words / float(n_pages), 1)

    pdf_kind = "diapositivas" if (avg_block_words < 25.0 or bullet_ratio_pct > 40.0) else "prosa"
    return {
        "pdf_type": pdf_kind,
        "avg_block_words": avg_block_words,
        "bullet_ratio_pct": bullet_ratio_pct,
        "avg_words_per_page": avg_words_per_page,
        "total_blocks": n_blocks,
        "total_pages": len(pages_data or []),
    }


# Mapeo de tipografías seguras de Windows -> archivos TTF reales en C:\Windows\Fonts
WINDOWS_FONTS_DIR = r"C:\Windows\Fonts"
WINDOWS_TTF_MAP: dict[str, dict[str, str]] = {
    "georgia": {"R": "georgia.ttf", "B": "georgiab.ttf", "I": "georgiai.ttf"},
    "segoe_ui": {"R": "segoeui.ttf", "B": "segoeuib.ttf", "I": "segoeuii.ttf"},
    "constantia": {"R": "constan.ttf", "B": "constanb.ttf", "I": "constani.ttf"},
    "cambria": {"R": "constan.ttf", "B": "constanb.ttf", "I": "constani.ttf"},  # compatibilidad heredada -> Constantia TTF nativa
    "trebuchet_ms": {"R": "trebuc.ttf", "B": "trebucbd.ttf", "I": "trebucit.ttf"},
    "garamond": {"R": "gara.ttf", "B": "garabd.ttf", "I": "garait.ttf"},
    "calibri": {"R": "calibri.ttf", "B": "calibrib.ttf", "I": "calibrii.ttf"},
}


def _norm_compare(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip().lower()


# Fase 2: Filtro anti-clichés sintéticos de IA en el texto de salida
AI_CLICHE_STANDALONE_LINE_RE = re.compile(
    r"^\s*(?:ZONA\s+\d+|REGLA\s+DE\s+ORO|PARTE\s+\d+|P[ÁA]GINA\s+\d+|BLOQUE\s+\d+)\s*[•:\-–—.,;]*\s*$",
    flags=re.IGNORECASE,
)
AI_CLICHE_INLINE_PREFIX_RE = re.compile(
    r"^\s*(?:ZONA\s+\d+|REGLA\s+DE\s+ORO|PARTE\s+\d+|P[ÁA]GINA\s+\d+|BLOQUE\s+\d+)\s*[•:\-–—.,;]+\s*",
    flags=re.IGNORECASE,
)


def _fix_spanish_conjunctions(text: str) -> str:
    """Corrige conjunciones erróneas en español (ej. 'e actitudes' -> 'y actitudes', 'y inteligencia' -> 'e inteligencia')."""
    if not text:
        return text

    def _repl_e(m: re.Match) -> str:
        nxt = m.group(1)
        nxt_l = nxt.lower()
        if nxt_l.startswith(("i", "í", "hi", "hí")) and not nxt_l.startswith(("hie", "hia", "hio", "híu")):
            return m.group(0)
        return f"y {nxt}"

    def _repl_y(m: re.Match) -> str:
        nxt = m.group(1)
        nxt_l = nxt.lower()
        if nxt_l.startswith(("hie", "hia", "hio", "híu")):
            return m.group(0)
        return f"e {nxt}"

    out = re.sub(r"\be\s+([A-Za-zÁÉÍÓÚÜÑáéíóúüñ]{2,})", _repl_e, text)
    out = re.sub(r"\by\s+((?:i|í|hi|hí)[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]*)", _repl_y, out, flags=re.IGNORECASE)
    return out


def _verify_protected_terms_present(orig: str, cand: str, terms: list[str] | None) -> bool:
    """Verifica que todos los términos protegidos presentes en `orig` se conserven literalmente en `cand`."""
    if not terms or not orig or not cand:
        return True
    orig_l = orig.lower()
    cand_l = cand.lower()
    for term in terms:
        tl = str(term or "").strip().lower()
        if tl and (tl in orig_l) and (tl not in cand_l):
            return False
    return True


APA7_INFORMAL_FILLERS_RE = re.compile(
    r"\b(?:o\s+sea|bueno\s*,|la\s+verdad\s*,?|b[aá]sicamente\s*,?|digamos\s*,?|pues\s+bien\s*,?|a\s+fin\s+de\s+cuentas\s*,?)\s*",
    flags=re.IGNORECASE,
)


def _capitalize_first_alpha(s: str) -> str:
    for idx, ch in enumerate(s):
        if ch.isalpha():
            return (s[:idx] + ch.upper() + s[idx + 1:]) if ch.islower() else s
    return s


def _sanitize_output_block_text(
    text: str,
    role: str = "parrafo",
    next_block_text: str | None = None,
) -> str:
    """
    Fase 2: Elimina etiquetas sintéticas de IA (`ZONA X`, `REGLA DE ORO`, `PARTE X`, `PÁGINA X`, `BLOQUE X`),
    limpia cualquier separador residual inicial (`,`, `.`, `:`, `-`, `•`), capitaliza la primera letra
    y asegura puntuación terminal limpia en bloques de prosa/párrafo largos sin romper continuaciones.
    """
    if not text:
        return ""
    cleaned_lines: list[str] = []
    for raw_ln in str(text).splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        if AI_CLICHE_STANDALONE_LINE_RE.match(ln):
            continue
        had_prefix = bool(AI_CLICHE_INLINE_PREFIX_RE.match(ln))
        if had_prefix:
            ln = AI_CLICHE_INLINE_PREFIX_RE.sub("", ln).strip()
        ln_no_lead = re.sub(r"^[\s•:\-–—.,;]+", "", ln).strip()
        if ln_no_lead != ln:
            ln = ln_no_lead
            had_prefix = True
        if had_prefix and ln:
            ln = _capitalize_first_alpha(ln)
        if ln:
            cleaned_lines.append(ln)

    if not cleaned_lines:
        return ""

    role_l = str(role or "parrafo").lower()
    if role_l in ("lista", "tabla"):
        return TextPostProcessor.sanitize_final_ai_micro_marks("\n".join(cleaned_lines), preserve_quotes=False)

    joined = re.sub(r"\s+", " ", " ".join(cleaned_lines)).strip()
    # Limpiar puntos falsos tras coma, punto y coma o dos puntos (ej. 'en casa,.' -> 'en casa,')
    joined = re.sub(r",\s*\.", ",", joined)
    joined = re.sub(r";\s*\.", ";", joined)
    joined = re.sub(r":\s*\.", ":", joined)
    # Corregir conjunciones erróneas en español (ej. 'e actitudes' -> 'y actitudes')
    joined = _fix_spanish_conjunctions(joined)

    is_quote_like = (
        role_l == "cita"
        or (joined and joined[0] in "“«\"'" and joined[-1] in "”»\"'")
    )
    next_s = str(next_block_text or "").lstrip()
    next_starts_lower = bool(next_s) and next_s[0].islower()

    if (
        role_l == "parrafo"
        and not is_quote_like
        and not next_starts_lower
        and len(joined.split()) >= 12
        and joined[-1] not in ".,;:!?»”\"'…)"
    ):
        joined += "."
    return TextPostProcessor.sanitize_final_ai_micro_marks(joined, preserve_quotes=is_quote_like)


def _resolve_block_font_size(
    blk: dict,
    body_ref_pt: float,
    base_body_sz: float,
    scale: float = 1.0,
) -> float:
    """
    Fase 2: Mapea el tamaño real de fuente del bloque original (`font_size` / `max_font_size`)
    a una escala tipográfica coherente con la familia única activa, respetando la jerarquía real.
    """
    role = str(blk.get("role", "parrafo")).lower()
    orig_sz = float(blk.get("max_font_size") or blk.get("font_size") or body_ref_pt or 11.0)
    ref = max(6.0, float(body_ref_pt or 11.0))
    ratio = orig_sz / ref

    if role == "titulo":
        ratio = max(1.42, min(2.35, ratio))
    elif role == "subtitulo":
        ratio = max(1.15, min(1.55, ratio))
    elif role == "tabla":
        ratio = max(0.82, min(0.95, ratio))
    else:
        ratio = max(0.86, min(1.18, ratio))

    return max(7.5, round(base_body_sz * ratio * scale, 1))


class PDFDocumentBuilder:
    """
    Motor de Exportación para Canva (`.pptx` editable y `.csv` lote) de VERSA.
    (La exportación a PDF se realiza exclusivamente vía `core/pdf_surgical_editor.py`.)
    """

    @staticmethod
    def _collect_clean_images_by_page(source_pdf_path: str | None) -> dict[int, list[dict]]:
        if not source_pdf_path or not os.path.exists(source_pdf_path):
            return {}
        res = extract_and_clean_pdf_images(source_pdf_path, in_memory=True)
        by_page: dict[int, list[dict]] = {}
        if res.get("success"):
            for item in res.get("images", []):
                p = int(item.get("page", 1))
                by_page.setdefault(p, []).append(item)
        return by_page

    @classmethod
    def export_canva_pptx(
        cls,
        pages_data: list[dict],
        output_path: str,
        canvas_format: str = "presentacion_16_9",
        color_roles: dict[str, str] | None = None,
        font_info: dict | None = None,
        source_pdf_path: str | None = None,
        images_by_page_override: dict[int, list[dict]] | None = None,
    ) -> dict:
        if not pages_data:
            return {"success": False, "error": "No hay páginas o bloques para exportar a PPTX."}

        from pptx import Presentation  # lazy import (pesado)
        from pptx.util import Inches, Pt  # lazy import
        from pptx.dml.color import RGBColor  # lazy import

        roles = color_roles or ColorEngine.load_state()["roles"]
        resolved_font = font_info or TypographyManager.resolve_font_for_pdf(commit_rotation=True)["font"]
        font_family = str(resolved_font.get("family") or "Georgia")
        images_by_page = (
            images_by_page_override
            if images_by_page_override is not None
            else cls._collect_clean_images_by_page(source_pdf_path)
        )

        prs = Presentation()
        if canvas_format == "vertical_carta_a4":
            slide_w, slide_h = 8.5, 11.0
        elif canvas_format == "infografia_larga":
            slide_w, slide_h = 8.5, 18.0
        else:
            slide_w, slide_h = 13.333, 7.5

        prs.slide_width = Inches(slide_w)
        prs.slide_height = Inches(slide_h)
        blank_layout = prs.slide_layouts[6]

        def _rgb(role_key: str, default_hex: str = "#222222") -> RGBColor:
            r, g, b = hex_to_rgb(roles.get(role_key, default_hex))
            return RGBColor(r, g, b)

        bg_rgb = _rgb("fondo", "#F7F3EB")
        txt_main_rgb = _rgb("texto_principal", "#23211E")
        txt_sec_rgb = _rgb("texto_secundario", "#575148")
        acc1_rgb = _rgb("acento_primario", "#A94A2A")
        acc2_rgb = _rgb("acento_secundario", "#466952")

        for idx_p, p_obj in enumerate(pages_data):
            p_num = int(p_obj.get("page", idx_p + 1))
            blocks = [b for b in (p_obj.get("blocks") or []) if _get_block_final_text(b)]
            page_imgs = [im for im in (images_by_page.get(p_num) or []) if im.get("bytes")]
            side_imgs = [im for im in page_imgs if im.get("size_class") not in ("icon", "wide")]
            body_ref_pt = float(p_obj.get("body_font_size") or 11.0)

            slide = prs.slides.add_slide(blank_layout)
            bg_fill = slide.background.fill
            bg_fill.solid()
            bg_fill.fore_color.rgb = bg_rgb

            margin_x = 0.70
            usable_w = slide_w - (margin_x * 2)

            img_on_left = sum(1 for im in side_imgs if im.get("zone") == "left") > sum(1 for im in side_imgs if im.get("zone") == "right")
            if side_imgs and slide_w >= 11.0:
                max_rel_w = max(float(im.get("rel_w") or 0.34) for im in side_imgs)
                media_ratio = max(0.24, min(0.45, max_rel_w))
                media_w = (usable_w - 0.35) * media_ratio
                text_w = usable_w - 0.35 - media_w
                if img_on_left:
                    img_x = margin_x
                    text_x = margin_x + media_w + 0.35
                else:
                    text_x = margin_x
                    img_x = margin_x + text_w + 0.35
            else:
                text_x = margin_x
                text_w = usable_w
                img_x = margin_x
                media_w = min(3.4, usable_w * 0.40)

            cursor_y = 0.65
            avail_h = max(2.2, slide_h - cursor_y - 0.60)
            tb = slide.shapes.add_textbox(Inches(text_x), Inches(cursor_y), Inches(text_w), Inches(avail_h))
            tf = tb.text_frame
            tf.word_wrap = True

            base_pptx_sz = 14.0 if slide_w >= 11.0 else 12.0
            first_para = True
            for idx_b, blk in enumerate(blocks):
                role = str(blk.get("role", "parrafo")).lower()
                next_txt = _get_block_final_text(blocks[idx_b + 1]) if (idx_b + 1) < len(blocks) else None
                raw_t = _sanitize_output_block_text(
                    _get_block_final_text(blk),
                    role=role,
                    next_block_text=next_txt,
                )
                if not raw_t:
                    continue
                p = tf.paragraphs[0] if first_para else tf.add_paragraph()
                first_para = False
                p.text = raw_t
                p.font.name = font_family
                p.font.size = Pt(_resolve_block_font_size(blk, body_ref_pt, base_pptx_sz))

                if role == "titulo":
                    p.font.bold = True
                    p.font.color.rgb = acc1_rgb
                    p.space_after = Pt(10)
                elif role == "subtitulo":
                    p.font.bold = True
                    p.font.color.rgb = acc2_rgb
                    p.space_before = Pt(6)
                    p.space_after = Pt(6)
                elif role == "tabla":
                    p.font.color.rgb = txt_sec_rgb
                    p.space_after = Pt(8)
                else:
                    p.font.color.rgb = txt_main_rgb
                    p.space_after = Pt(8)

            if page_imgs:
                n_imgs = len(page_imgs)
                cur_im_y = 0.85
                slot_h = max(1.4, (slide_h - 1.7) / float(max(1, n_imgs)))
                for im in page_imgs:
                    try:
                        with io.BytesIO(im["bytes"]) as img_stream:
                            if im.get("size_class") == "icon":
                                slide.shapes.add_picture(img_stream, Inches(margin_x), Inches(0.35), height=Inches(0.65))
                            elif slide_w >= 11.0 and side_imgs:
                                slide.shapes.add_picture(img_stream, Inches(img_x), Inches(cur_im_y), width=Inches(media_w))
                                cur_im_y += slot_h
                            else:
                                slide.shapes.add_picture(img_stream, Inches(margin_x), Inches(slide_h - 2.6), height=Inches(2.0))
                    except Exception:
                        pass

        prs.core_properties.author = ""
        prs.core_properties.comments = ""
        prs.core_properties.title = ""

        out_p = Path(output_path).resolve()
        os.makedirs(str(out_p.parent), exist_ok=True)
        prs.save(str(out_p))
        if images_by_page_override is None:
            images_by_page.clear()

        return {
            "success": True,
            "format": "pptx",
            "output_path": str(out_p),
            "font_used": font_family,
            "slides": len(pages_data),
        }

    @classmethod
    def export_canva_csv(
        cls,
        pages_data: list[dict],
        output_path: str,
    ) -> dict:
        if not pages_data:
            return {"success": False, "error": "No hay páginas o bloques para exportar a CSV."}

        out_p = Path(output_path).resolve()
        os.makedirs(str(out_p.parent), exist_ok=True)

        with open(str(out_p), "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Pagina", "Titulo", "Contenido"])
            for idx_p, p_obj in enumerate(pages_data):
                p_num = int(p_obj.get("page", idx_p + 1))
                blocks = p_obj.get("blocks") or []
                title = ""
                body_parts: list[str] = []
                for blk in blocks:
                    role = str(blk.get("role", "parrafo")).lower()
                    txt = _get_block_final_text(blk)
                    if not txt:
                        continue
                    if not title and role in ("titulo", "subtitulo"):
                        title = txt
                    else:
                        body_parts.append(txt)
                if not title:
                    title = f"Sección {p_num}"
                writer.writerow([p_num, title, "\n\n".join(body_parts)])

        return {
            "success": True,
            "format": "csv",
            "output_path": str(out_p),
            "rows": len(pages_data),
        }


# =============================================================================
# HUMANIZACIÓN POR PÁGINA: TRIAJE RÁPIDO (<35% IA), TIMEOUT 45S, MAX_WORKERS=2
# =============================================================================
def _is_block_eligible_for_humanization(block: dict, min_words: int = 4) -> bool:
    """
    Paso 3: Verifica estrictamente `bloques[block_id]["protected"]` antes de llamar a Ollama.
    Si es True (títulos, encabezados, numeración secuencial, autores/fechas, < 4 palabras,
    portada, índice, bibliografía, tablas), conserva `original` intacto y omite Ollama.
    """
    if bool(block.get("protected")):
        return False
    # v10.42: Respeto estricto a bloques editados manualmente por el usuario (Modo 1 y Modo 2)
    if bool(block.get("user_edited")):
        return False
    role = str(block.get("role", "parrafo")).lower()
    if role in ("tabla", "titulo"):
        return False
    orig = str(block.get("original") or block.get("text") or "").strip()
    return len(orig.split()) >= min_words


def _clean_fast_block(raw_text: str, orig_text: str, is_list: bool = False) -> str:
    if is_list:
        lines = [ln.strip() for ln in str(raw_text or "").splitlines() if ln.strip()]
        cleaned_lines = []
        for ln in lines:
            c_ln = TextPostProcessor.strip_markdown_clean(ln, keep_bullets=True)
            c_ln, _ = SpacyNLPGuard.repair_broken_subordinate_periods(c_ln)
            if c_ln:
                cleaned_lines.append(c_ln)
        return "\n".join(cleaned_lines).strip() or orig_text

    cleaned = TextPostProcessor.strip_markdown_clean(raw_text or "", keep_bullets=False)
    cleaned = TextPostProcessor.clean_format_and_punctuation(
        generated_text=cleaned,
        original_paragraph=orig_text,
    )["cleaned_text"]
    cleaned, _ = SpacyNLPGuard.repair_broken_subordinate_periods(cleaned)
    cleaned = cleaned.strip()

    # Corregir puntos falsos tras coma/punto y coma/dos puntos (ej. 'en casa,.' -> 'en casa,')
    cleaned = re.sub(r",\s*\.", ",", cleaned)
    cleaned = re.sub(r";\s*\.", ";", cleaned)
    cleaned = re.sub(r":\s*\.", ":", cleaned)

    # Si el bloque original no cerraba oración (fragmento o termina en , ; :), quitar punto final falso agregado
    orig_s = str(orig_text or "").strip()
    if orig_s and cleaned:
        orig_ends_open = orig_s[-1] not in ".!?»”\""
        if orig_ends_open and cleaned.endswith(".") and not cleaned.endswith("..."):
            cleaned = cleaned[:-1].rstrip()
        if orig_s[0].islower() and cleaned[0].isupper():
            cleaned = cleaned[0].lower() + cleaned[1:]
    return cleaned or orig_text


def _compute_dynamic_num_ctx(input_words: int) -> int:
    """v10.43: `num_ctx` ajustado al rango estricto [512, 1024] (1280 solo si > 220 palabras)."""
    if input_words > 220:
        return 1280
    raw_ctx = min(1024, max(512, int(input_words * 3.0) + 256))
    rounded = ((raw_ctx + 127) // 128) * 128
    return max(512, min(1024, rounded))


def _compute_optimal_num_thread() -> int:
    """Calcula hilos óptimos para CPU local sin saturar el hilo de UI de Flet."""
    cpu_n = os.cpu_count() or 4
    return max(2, min(12, cpu_n - 1))


_WARMUP_IN_PROGRESS = threading.Event()
_WARMUP_DONE = threading.Event()


def is_pdf_ollama_warming_up() -> bool:
    return _WARMUP_IN_PROGRESS.is_set()


def prewarm_pdf_ollama_model(model_name: str | None = None) -> bool:
    """
    Fallo 1: Pre-calentamiento 100% desacoplado de `versa-3b-v2` (keep_alive: "15m", num_predict: 1)
    con timeout corto y sesión independiente para no bloquear jamás la carga del PDF ni el pool principal.
    """
    if _WARMUP_IN_PROGRESS.is_set():
        return False
    _WARMUP_IN_PROGRESS.set()
    try:
        target_model = model_name or "versa-3b-v2"
        url = f"{TextHumanizerEngine.OLLAMA_URL}/api/generate"
        payload = {
            "model": target_model,
            "prompt": "",
            "stream": False,
            "keep_alive": "15m",
            "options": {
                "num_predict": 1,
                "num_ctx": 512,
                "num_thread": _compute_optimal_num_thread(),
            },
        }
        resp = requests.post(url, json=payload, timeout=(2.0, 12.0))
        ok = resp.status_code == 200
        if ok:
            _WARMUP_DONE.set()
        return ok
    except Exception:
        return False
    finally:
        _WARMUP_IN_PROGRESS.clear()


def preanalyze_pdf_pages(
    pages_data: list[dict],
    skill_mode: str = "Estándar Natural",
    min_words: int = 4,
    processing_mode: str = "humanize_all",
    triage_ai_threshold: float = 35.0,
) -> dict:
    """
    Fallo 4: Pre-análisis rápido antes de humanizar.
    Devuelve 3 conteos exactos (páginas a humanizar, conservadas por ya ser humanas y
    protegidas por el Escudo Estructural), tiempo estimado y bandera `needs_confirmation` (< 40%).
    """
    total_pages = len(pages_data or [])
    eff_mode = str(processing_mode or "humanize_all").strip().lower()
    pages_to_humanize: list[int] = []
    pages_protected_shield: list[int] = []
    pages_kept_human: list[int] = []

    need_auditor = eff_mode in ("judge_surgical", "legacy_triage")
    auditor = None
    if need_auditor and total_pages > 0:
        auditor = _get_pdf_auditor()
        try:
            SpacyNLPGuard.warmup()
        except Exception:
            pass

    for idx_p, p_obj in enumerate(pages_data or []):
        p_num = int(p_obj.get("page", idx_p + 1))
        blocks = p_obj.get("blocks") or []
        el_blocks = [b for b in blocks if _is_block_eligible_for_humanization(b, min_words=min_words)]
        if not el_blocks:
            pages_protected_shield.append(p_num)
            continue

        if eff_mode == "humanize_all":
            pages_to_humanize.append(p_num)
        elif eff_mode == "judge_surgical":
            flagged = False
            for b in el_blocks:
                orig_b = str(b.get("original") or b.get("text") or "").strip()
                if _detect_cliche_or_broken_punct(orig_b):
                    flagged = True
                    break
                if auditor is not None:
                    ai_b = float(auditor.audit_text(orig_b, modality=skill_mode).get("ai_probability", 0.0))
                    if ai_b >= 45.0:
                        flagged = True
                        break
            if flagged:
                pages_to_humanize.append(p_num)
            else:
                pages_kept_human.append(p_num)
        else:
            joined = "\n\n".join(str(b.get("original") or b.get("text") or "").strip() for b in el_blocks)
            ai_est = float(auditor.audit_text(joined, modality=skill_mode).get("ai_probability", 50.0)) if auditor else 50.0
            if ai_est < triage_ai_threshold:
                pages_kept_human.append(p_num)
            else:
                pages_to_humanize.append(p_num)

    n_hum = len(pages_to_humanize)
    n_prot = len(pages_protected_shield)
    n_kept = len(pages_kept_human)
    n_intact = n_prot + n_kept
    pct_hum = round((100.0 * n_hum) / float(max(1, total_pages)), 1)

    est_low_s = max(10, n_hum * 9)
    est_high_s = max(20, n_hum * 16)
    if n_hum == 0:
        est_str = "0 s"
    elif est_high_s < 60:
        est_str = f"~{est_low_s}–{est_high_s} s"
    else:
        lo_m = max(1, int(round(est_low_s / 60.0)))
        hi_m = max(lo_m, int(round(est_high_s / 60.0)))
        est_str = f"{lo_m}–{hi_m} min" if hi_m > lo_m else f"~{lo_m} min"

    summary_msg = (
        f"Se mejorarán {n_hum} página(s) y se conservarán {n_intact} intacta(s) "
        f"({n_prot} protegidas por Escudo, {n_kept} ya humanas). Tiempo estimado: {est_str}."
    )
    return {
        "total_pages": total_pages,
        "pages_to_humanize": pages_to_humanize,
        "pages_protected_shield": pages_protected_shield,
        "pages_kept_human": pages_kept_human,
        "count_to_humanize": n_hum,
        "count_protected_shield": n_prot,
        "count_kept_human": n_kept,
        "pct_to_humanize": pct_hum,
        "needs_confirmation": (0 < n_hum) and (pct_hum < 40.0),
        "estimated_time_str": est_str,
        "summary_message": summary_msg,
    }


def _call_ollama_strict(
    model_name: str,
    system_prompt: str,
    user_prompt: str,
    num_predict: int,
    temperature: float = 0.70,
    timeout_sec: float = 45.0,
    max_retries: int = 1,
    cancel_event: threading.Event | None = None,
    session: requests.Session | None = None,
    num_ctx: int | None = None,
    on_stream_heartbeat=None,
    stats_out: dict | None = None,
) -> tuple[str | None, str, str]:
    """
    Llamada streaming (`stream=True`) a Ollama con `num_ctx` dinámico, `keep_alive: "10m"`,
    reutilización de `requests.Session()`, heartbeat throttled (~0.6s) y cancelación inmediata.
    Devuelve `(texto, error, done_reason)`.
    """
    url = f"{TextHumanizerEngine.OLLAMA_URL}/api/generate"
    in_words = len(str(user_prompt or "").split()) + len(str(system_prompt or "").split())
    eff_ctx = int(num_ctx) if num_ctx is not None else _compute_dynamic_num_ctx(in_words)

    payload = {
        "model": model_name,
        "system": system_prompt,
        "prompt": user_prompt,
        "stream": True,
        "keep_alive": "15m",
        "options": {
            "num_ctx": eff_ctx,
            "num_thread": _compute_optimal_num_thread(),
            "temperature": temperature,
            "top_p": 0.90,
            "repeat_penalty": 1.16,
            "num_predict": max(40, min(650, int(num_predict))),
            "stop": ["\n\nNota:", "\nNota:", "Explicación:", "Comentario:"],
        },
    }
    last_err = ""
    http_session = session if session is not None else TextHumanizerEngine._get_http_session()
    req_timeout = (5.0, max(5.0, float(timeout_sec)))

    for attempt in range(max_retries + 1):
        if cancel_event is not None and cancel_event.is_set():
            return None, "Cancelado por el usuario", ""
        t_start = time.monotonic()
        last_hb = t_start
        pieces: list[str] = []
        tok_count = 0
        done_reason = ""
        try:
            with http_session.post(url, json=payload, timeout=req_timeout, stream=True) as resp:
                if resp.status_code != 200:
                    last_err = f"HTTP {resp.status_code}"
                    continue

                for raw_line in resp.iter_lines(decode_unicode=True):
                    if cancel_event is not None and cancel_event.is_set():
                        return None, "Cancelado por el usuario", ""
                    if not raw_line:
                        continue
                    try:
                        chunk = json.loads(raw_line)
                    except Exception:
                        continue
                    delta = str(chunk.get("response") or "")
                    if delta:
                        pieces.append(delta)
                        tok_count += 1
                    if chunk.get("done"):
                        done_reason = str(chunk.get("done_reason") or "").strip().lower()
                        if chunk.get("eval_count"):
                            tok_count = int(chunk["eval_count"])
                        break
                    now = time.monotonic()
                    if callable(on_stream_heartbeat) and (now - last_hb) >= 0.60:
                        last_hb = now
                        try:
                            on_stream_heartbeat(tok_count, now - t_start)
                        except Exception:
                            pass

            elapsed = max(0.001, time.monotonic() - t_start)
            full_txt = "".join(pieces).strip()
            if stats_out is not None:
                stats_out["tokens"] = int(stats_out.get("tokens", 0)) + tok_count
                stats_out["gen_sec"] = float(stats_out.get("gen_sec", 0.0)) + elapsed
                stats_out["num_ctx"] = eff_ctx
            if full_txt:
                return full_txt, "", done_reason
            last_err = "Respuesta vacía de Ollama"
        except requests.Timeout:
            last_err = f"Timeout ({timeout_sec:.0f}s)"
        except Exception as exc:
            last_err = str(exc)
    return None, last_err, ""


_COORD_OR_NUM_RE = re.compile(r"\(\s*[-+]?\d+(?:[.,]\d+)?\s*[,;]\s*[-+]?\d+(?:[.,]\d+)?\s*\)|\b\d+(?:[.,]\d+)?\b")
_HANGING_END_WORDS = frozenset({
    "a", "al", "con", "contra", "de", "del", "desde", "el", "en", "entre", "hacia",
    "hasta", "la", "las", "lo", "los", "o", "para", "por", "que", "se", "sin",
    "sobre", "su", "sus", "un", "una", "unas", "unos", "y", "e", "u", "ni", "como",
})
_VALID_SHORT_ABBREVS = frozenset({
    "etc", "ej", "pág", "pag", "núm", "num", "art", "cap", "fig", "vol", "ed",
    "dr", "dra", "sr", "sra", "ing", "lic", "ec", "máx", "max", "mín", "min",
    "aprox", "vs", "seg", "tel", "col", "av", "prof",
})
_INVALID_ES_WORD_ENDING_RE = re.compile(
    r"(?:lt|nt|ct|pt|rt|st|bl|pl|pr|tr|cr|gr|fr|dr|br|cl|fl|gl|[bcfgpqtvw])$",
    flags=re.IGNORECASE,
)


_SPANISH_ORDINAL_TO_DIGIT = {
    "primero": "1", "primera": "1", "primer": "1",
    "segundo": "2", "segunda": "2",
    "tercero": "3", "tercera": "3", "tercer": "3",
    "cuarto": "4", "cuarta": "4",
    "quinto": "5", "quinta": "5",
}


def _has_hallucinated_numbers_or_coords(orig: str, cand: str) -> bool:
    """Rechaza cualquier salida que introduzca números o coordenadas (ej. (-1,2)) ausentes en el original."""
    if not cand:
        return False
    orig_nums = set(re.findall(r"\d+(?:[.,]\d+)?", orig or ""))
    # v10.44 Fix 4: Permitir equivalencia entre ordinales en palabras ("primera") y dígitos ("1ª")
    for w_ord, dig in _SPANISH_ORDINAL_TO_DIGIT.items():
        if re.search(rf"\b{w_ord}\b", orig or "", flags=re.IGNORECASE):
            orig_nums.add(dig)
    cand_nums = set(re.findall(r"\d+(?:[.,]\d+)?", cand))
    if cand_nums - orig_nums:
        return True
    orig_coords = set(re.findall(r"\(\s*[-+]?\d+(?:[.,]\d+)?\s*[,;]\s*[-+]?\d+(?:[.,]\d+)?\s*\)", orig or ""))
    cand_coords = set(re.findall(r"\(\s*[-+]?\d+(?:[.,]\d+)?\s*[,;]\s*[-+]?\d+(?:[.,]\d+)?\s*\)", cand))
    if cand_coords - orig_coords:
        return True
    return False


def _looks_cut_off_or_incomplete(orig: str, cand: str, hit_length_limit: bool = False) -> bool:
    """Detecta salidas truncadas por num_predict o palabras cortadas (ej. '...con múlt.')."""
    c = str(cand or "").strip()
    o = str(orig or "").strip()
    if not c:
        return True
    if hit_length_limit and c[-1] not in ".!?»”\"'…":
        return True
    # Detectar palabra truncada justo antes de punto final (ej. 'múlt.', 'sist.') que no existía en original
    m_stub = re.search(r"\b([A-Za-zÁÉÍÓÚÜÑáéíóúüñ]{2,8})\.$", c)
    if m_stub:
        tok_low = m_stub.group(1).lower()
        if tok_low not in _VALID_SHORT_ABBREVS and tok_low not in o.lower():
            if _INVALID_ES_WORD_ENDING_RE.search(tok_low):
                return True
    # Si el original cerraba oración y el candidato termina en preposición/artículo colgado
    if o and o[-1] in ".!?»”\"" and c[-1] not in ".!?»”\"'…":
        last_w = re.sub(r"[^A-Za-zÁÉÍÓÚÜÑáéíóúüñ]", "", c.split()[-1]).lower() if c.split() else ""
        if last_w in _HANGING_END_WORDS:
            return True
    return False


def _passes_pdf_block_quality(orig: str, cand: str) -> bool:
    """Filtro de calidad mínima y coherencia para bloques PDF (rechaza fugas, ecos de prompt, sintaxis rota o desconexión)."""
    if not cand or not orig:
        return False
    orig_low = orig.lower()
    cand_low = cand.lower()
    # Rechazar eco de rol/prompt si no existía en el original
    for role_echo in ("redactor", "eres la redacción", "texto final", "bloques separados", "parafrasea,", "reescribe,"):
        if role_echo in cand_low and role_echo not in orig_low:
            return False
    chk = StrictAdversarialAuditor.audit_coherence_and_leaks(cand, orig)
    if chk.get("vetoed"):
        return False
    orig_words = [
        w for w in re.findall(r"\b[a-záéíóúüñ]{4,}\b", orig_low)
        if w not in StrictAdversarialAuditor._COHERENCE_STOPWORDS
    ]
    if len(orig_words) >= 2:
        orig_roots = {w[:4] for w in orig_words}
        if not any(r in cand_low for r in orig_roots):
            return False
    return True


def _detect_cliche_or_broken_punct(text: str) -> bool:
    """Detecta clichés sintéticos de IA (`ZONA X`, `REGLA DE ORO`, `PÁGINA X`) o puntuación rota."""
    if not text:
        return False
    for raw_ln in str(text).splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        if AI_CLICHE_STANDALONE_LINE_RE.match(ln) or AI_CLICHE_INLINE_PREFIX_RE.match(ln):
            return True
    if re.search(r",\s*\.|\.\s*,|\s+[,.;:]", text):
        return True
    return False


def humanize_single_pdf_block(
    orig_text: str,
    prev_context: str = "",
    skill_mode: str = "Estándar Natural",
    level: str = "Medio",
    apa7_mode: bool = False,
    protected_terms: list[str] | None = None,
    is_list: bool = False,
    temperature_bump: float = 0.08,
    timeout_sec: float = 25.0,
    original_line_count: int = 1,
) -> dict:
    """
    Regenera un único bloque PDF con `versa-3b-v2` (meta 2-4 s) usando el texto original del bloque
    y contexto breve del bloque anterior, respetando candado de términos, APA 7 y tope <= 15%.
    """
    orig_b = str(orig_text or "").strip()
    if not orig_b:
        return {"success": False, "text": orig_b, "error": "Bloque vacío."}

    eng = TextHumanizerEngine.detect_active_engine()
    installed = eng.get("installed_models") or []
    active_model = (
        "versa-3b-v2"
        if any(m.lower().startswith("versa-3b-v2") for m in installed)
        else ("qwen2.5:3b" if "qwen2.5:3b" in installed else str(eng.get("model") or "versa-3b-v2"))
    )

    masked_t, cite_map = _protect_inline_citations(orig_b)
    active_terms = [str(t).strip() for t in (protected_terms or []) if str(t).strip() and str(t).strip().lower() in orig_b.lower()]

    w_i = max(1, len(orig_b.split()))
    num_pred = max(64, int(w_i * 1.8) + 20)
    dyn_ctx = _compute_dynamic_num_ctx(w_i + len(str(prev_context or "").split()))

    mod_low = str(skill_mode or "").lower()
    is_locked_person = apa7_mode or ("estándar" in mod_low or "estandar" in mod_low or "académic" in mod_low or "academic" in mod_low)
    tone_rule = (
        "Tono académico APA 7 en tercera persona o impersonal; prohibido usar primera persona ni muletillas informales."
        if apa7_mode
        else ("Tercera persona o impersonal." if is_locked_person else "")
    )
    ph_rule = ""
    if cite_map:
        ph_rule += " Conserva intactos los placeholders [[CITA_1]], [[CITA_2]], etc."
    if active_terms:
        ph_rule += f" Conserva literalmente estos términos exactos: {', '.join(active_terms)}."

    target_chars = max(12, len(orig_b))
    min_chars_budget = max(8, int(target_chars * 0.88))
    max_chars_budget = max(min_chars_budget + 4, int(target_chars * 1.10))
    line_budget = max(1, int(original_line_count or 1))
    budget_rule = (
        f" Presupuesto espacial estricto: mantén entre {min_chars_budget} y {max_chars_budget} caracteres "
        f"(~{line_budget} línea(s)) para encajar en la caja original sin desbordar ni dejar huecos."
    )

    sys_p = (
        f"Redactor ({skill_mode}). Reescribe el bloque en español natural humano con redacción distinta "
        f"sin exceder la longitud original.{budget_rule} {tone_rule}{ph_rule} Solo devuelve el texto final."
    ).strip()

    ctx_clean = str(prev_context or "").strip()
    req_terms_line = f"Términos obligatorios (mantener literales): {', '.join(active_terms)}\n" if active_terms else ""
    if ctx_clean:
        user_p = f"Contexto previo (NO repetir): {ctx_clean[:220]}\n{req_terms_line}\nBloque a reescribir:\n{masked_t}"
    else:
        user_p = f"{req_terms_line}{masked_t}"

    base_temp = 0.72 if level == "Medio" else 0.80
    temp_val = min(0.92, base_temp + max(0.0, float(temperature_bump)))

    t0 = time.perf_counter()
    last_err = "La variante excedió el límite de longitud (+15%) o resultó incompleta."
    orig_w = max(1, len(orig_b.split()))
    max_words_allowed = max(orig_w + 2, int(orig_w * 1.15))
    max_chars_allowed = int(max(1, len(orig_b)) * 1.15) + 4

    for attempt in range(2):
        eff_sys = (
            sys_p
            if attempt == 0
            else f"{sys_p} IMPORTANTE: usa máximo {orig_w} palabras y no repitas el contexto."
        )
        raw_out, err, done_reason = _call_ollama_strict(
            model_name=active_model,
            system_prompt=eff_sys,
            user_prompt=user_p if attempt == 0 else f"{req_terms_line}{masked_t}",
            num_predict=num_pred,
            temperature=temp_val if attempt == 0 else max(0.55, temp_val - 0.12),
            timeout_sec=timeout_sec,
            max_retries=0,
            num_ctx=dyn_ctx,
        )
        if not raw_out:
            last_err = err or "Sin respuesta de Ollama"
            continue

        cand = _clean_fast_block(raw_out, orig_b, is_list=is_list)
        if apa7_mode:
            cand = APA7_INFORMAL_FILLERS_RE.sub("", cand).strip()
            cand = re.sub(r"\s{2,}", " ", cand)
        if active_terms and not _verify_protected_terms_present(orig_b, cand, active_terms):
            last_err = "Se alteró un término protegido; se conserva la versión previa."
            continue
        if cite_map:
            cand, cite_ok, _ = _restore_inline_citations(cand, cite_map)
            if not cite_ok:
                last_err = "Se alteró una cita APA; se conserva la versión previa."
                continue

        cand = _fix_spanish_conjunctions(cand)
        cand_w = len(cand.split())
        if (
            not _has_hallucinated_numbers_or_coords(orig_b, cand)
            and not _looks_cut_off_or_incomplete(orig_b, cand, hit_length_limit=(done_reason == "length"))
            and cand_w >= max(3, int(orig_w * 0.55))
            and cand_w <= max_words_allowed
            and len(cand) <= max_chars_allowed
        ):
            elapsed = round(time.perf_counter() - t0, 2)
            return {"success": True, "text": cand, "elapsed_sec": elapsed, "model": active_model}

    elapsed = round(time.perf_counter() - t0, 2)
    return {"success": False, "text": orig_b, "elapsed_sec": elapsed, "error": last_err}


_SHARED_PDF_TEXT_ENGINE = None


def _get_shared_text_humanizer_engine():
    """Devuelve la instancia compartida de TextHumanizerEngine para delegar prosa PDF sin duplicar prompts."""
    global _SHARED_PDF_TEXT_ENGINE
    if _SHARED_PDF_TEXT_ENGINE is None:
        try:
            _SHARED_PDF_TEXT_ENGINE = TextHumanizerEngine()
        except Exception:
            _SHARED_PDF_TEXT_ENGINE = TextHumanizerEngine
    return _SHARED_PDF_TEXT_ENGINE


def _format_eta_label(seconds: float) -> str:
    secs = max(0, int(round(float(seconds or 0.0))))
    if secs < 60:
        return f"~{secs} s"
    mins, rem = divmod(secs, 60)
    return f"~{mins} min {rem} s" if rem else f"~{mins} min"


def estimate_pdf_humanize_seconds(
    pages_data: list[dict],
    start_page: int | None = None,
    end_page: int | None = None,
    processing_mode: str = "judge_surgical",
    min_words: int = 4,
) -> dict:
    """
    Grupo C: Estimación realista y conservadora de tiempo local (segundos) según cantidad de bloques
    y palabras elegibles dentro del rango `[start_page, end_page]` (base 1, inclusivo).
    """
    total_pages = len(pages_data or [])
    if total_pages == 0:
        return {
            "estimated_seconds": 0.0,
            "estimated_label": "~0 s",
            "pages_in_range": 0,
            "eligible_blocks": 0,
            "eligible_words": 0,
            "start_page": 1,
            "end_page": 1,
        }
    s_p = max(1, min(total_pages, int(start_page))) if start_page is not None else 1
    e_p = max(s_p, min(total_pages, int(end_page))) if end_page is not None else total_pages

    pages_in_range = 0
    eligible_blocks = 0
    eligible_words = 0
    for p_idx, p_obj in enumerate(pages_data or []):
        p_num = int(p_obj.get("page", p_idx + 1))
        if p_num < s_p or p_num > e_p:
            continue
        pages_in_range += 1
        for blk in (p_obj.get("blocks") or []):
            if _is_block_eligible_for_humanization(blk, min_words=min_words):
                eligible_blocks += 1
                eligible_words += len(str(blk.get("original") or blk.get("text") or "").split())

    if eligible_blocks == 0:
        est_s = 0.5
    else:
        # Ritmo conservador local: ~1.8 s de overhead por bloque + ~18 palabras/s
        raw_s = (eligible_blocks * 1.8) + (eligible_words / 18.0)
        mode_l = str(processing_mode or "judge_surgical").strip().lower()
        factor = 0.60 if mode_l == "judge_surgical" else 1.0
        est_s = max(2.0, raw_s * factor)

    return {
        "estimated_seconds": round(est_s, 1),
        "estimated_label": _format_eta_label(est_s),
        "pages_in_range": pages_in_range,
        "eligible_blocks": eligible_blocks,
        "eligible_words": eligible_words,
        "start_page": s_p,
        "end_page": e_p,
    }


def humanize_pdf_pages_batched(
    pages_data: list[dict],
    skill_mode: str = "Estándar Natural",
    level: str = "Medio",
    fast_mode: bool = True,
    min_words: int = 4,
    triage_ai_threshold: float = 35.0,
    timeout_per_call: float = 45.0,
    max_workers: int = 1,
    processing_mode: str = "humanize_all",
    block_cache: dict | None = None,
    protected_terms: list[str] | None = None,
    apa7_mode: bool = False,
    cancel_event: threading.Event | None = None,
    on_progress=None,
    priority_page_idx: int = 0,
    on_page_done=None,
    start_page: int | None = None,
    end_page: int | None = None,
    use_shared_engine: bool = True,
    engine_runner=None,
) -> dict:
    """
    Pipeline refactorizado de alto rendimiento para PDFs (meta < 3 min para 10-15 páginas):
    1. Triaje rápido sin LLM: omite portada, índice, bibliografía, poco texto o páginas < 35% IA.
    2. Unidades pequeñas por página (<= 380 palabras por llamada).
    3. `ThreadPoolExecutor(max_workers=2)` + timeout estricto de 45s + máximo 1 reintento.
    4. Tolerancia a fallos: una página fallida/timeout conserva su texto original, se marca 'Fallida'
       en `page_audit_report` y el proceso continúa hasta terminar siempre.
    5. Cancelación inmediata vía `cancel_event`.
    """
    out_pages = deepcopy(pages_data or [])
    total_pages = len(out_pages)
    eff_start_page = max(1, min(max(1, total_pages), int(start_page))) if start_page is not None else 1
    eff_end_page = max(eff_start_page, min(max(1, total_pages), int(end_page))) if end_page is not None else max(1, total_pages)
    eta_info = estimate_pdf_humanize_seconds(
        out_pages,
        start_page=eff_start_page,
        end_page=eff_end_page,
        processing_mode=processing_mode,
        min_words=min_words,
    )

    # Construir mapa atómico `bloques[block_id]` apuntando a los mismos dicts de `out_pages` (Paso 2)
    bloques: dict[str, dict] = {}
    for p_idx, p_obj in enumerate(out_pages):
        p_num = int(p_obj.get("page", p_idx + 1))
        for b_idx, blk in enumerate(p_obj.get("blocks") or []):
            bid = str(blk.get("block_id") or blk.get("id") or f"p{p_num}_b{b_idx + 1}")
            blk["block_id"] = bid
            blk["id"] = bid
            if "original" not in blk:
                blk["original"] = str(blk.get("text") or "").strip()
            blk["humanized"] = None  # Inicializar limpio; se escribe solo si cambia realmente
            bloques[bid] = blk

    # Paso 4: Detección de tipo de PDF (prosa vs. diapositivas) ANTES de cualquier llamada a Ollama
    doc_classification = classify_pdf_document_type(out_pages)
    effective_pdf_type = doc_classification["pdf_type"]  # "diapositivas" | "prosa"

    eng = TextHumanizerEngine.detect_active_engine()
    installed = eng.get("installed_models") or []

    # Modelo único activo: versa-3b-v2 (Modo Duelo obsoleto eliminado)
    active_model = (
        "versa-3b-v2"
        if any(m.lower().startswith("versa-3b-v2") for m in installed)
        else ("qwen2.5:3b" if "qwen2.5:3b" in installed else str(eng.get("model") or "versa-3b-v2"))
    )
    model_label = f"{active_model} ({effective_pdf_type})"
    fast_mode = True
    clean_prot_terms = [str(t).strip() for t in (protected_terms or []) if str(t).strip()]
    terms_sig = tuple(sorted(t.lower() for t in clean_prot_terms))

    # Paso A: Selección según modo de procesamiento:
    # - "humanize_all" (Modo 1): omite salto por triaje IA y envía todos los bloques editables a versa-3b-v2.
    # - "judge_surgical" (Modo 2): evalúa cada bloque con el juez + detector de clichés IA y solo reescribe/limpia los marcados (>= 45% IA o clichés/puntuación rota).
    # - "legacy_triage": triaje rápido clásico por página (< triage_ai_threshold).
    eff_proc_mode = str(processing_mode or "humanize_all").strip().lower()
    if eff_proc_mode not in ("humanize_all", "judge_surgical", "legacy_triage"):
        eff_proc_mode = "humanize_all"

    page_eligible_map: list[list[str]] = []
    skipped_blocks_count = 0
    for p_obj in out_pages:
        blocks = p_obj.get("blocks") or []
        el_ids = [
            b["block_id"]
            for b in blocks
            if _is_block_eligible_for_humanization(b, min_words=min_words)
        ]
        page_eligible_map.append(el_ids)
        skipped_blocks_count += (len(blocks) - len(el_ids))

    triage_auditor = None
    if eff_proc_mode in ("judge_surgical", "legacy_triage") and any(page_eligible_map):
        # Singleton compartido del auditor y pre-carga única de spaCy antes del triaje
        triage_auditor = _get_pdf_auditor()
        try:
            SpacyNLPGuard.warmup()
        except Exception:
            pass

    pages_to_process: list[tuple[int, list[str]]] = []
    page_audit_report: list[dict] = [None] * total_pages  # type: ignore
    triage_skipped_count = 0
    local_cleaned_count = 0

    for p_idx, p_obj in enumerate(out_pages):
        p_num = int(p_obj.get("page", p_idx + 1))
        eligible_ids = page_eligible_map[p_idx]

        if p_num < eff_start_page or p_num > eff_end_page:
            triage_skipped_count += 1
            page_audit_report[p_idx] = {
                "page": p_num,
                "status": "Fuera de rango",
                "reason": f"Página fuera del rango seleccionado ({eff_start_page}–{eff_end_page})",
                "ai_before": 0.0,
                "modified_blocks": 0,
            }
            continue

        if not eligible_ids:
            triage_skipped_count += 1
            page_audit_report[p_idx] = {
                "page": p_num,
                "status": "Conservada (ya humana / protegida)",
                "reason": "Todos los bloques protegidos (portada, títulos, numeración, autor o < 4 pal.)",
                "ai_before": 0.0,
                "modified_blocks": 0,
            }
            continue

        if eff_proc_mode == "humanize_all":
            # Modo 1: Humanizar Todo (omite salto por triaje, respeta Escudo Estructural)
            pages_to_process.append((p_idx, eligible_ids))
        elif eff_proc_mode == "judge_surgical":
            # Modo 2 (v10.43): Pre-limpieza determinista gratuita ANTES de llamar a Ollama
            scan_pdf_ai_micro_marks([p_obj])
            flagged_for_llm: list[str] = []
            page_local_clean = 0
            max_ai_p = 0.0
            for bid in eligible_ids:
                blk_ref = bloques[bid]
                orig_b = str(blk_ref["original"]).strip()
                is_list_b = str(blk_ref.get("role", "")).lower() == "lista"
                # 1. Pre-limpieza determinista gratuita (suggested_micro_clean + sanitize + puntuación)
                pre_cleaned = (
                    str(blk_ref.get("suggested_micro_clean") or "").strip()
                    if blk_ref.get("has_fixable_micro_marks")
                    else _build_suggested_micro_clean(orig_b, is_list=is_list_b)
                )
                if not pre_cleaned:
                    pre_cleaned = orig_b
                pre_cleaned = re.sub(r",\s*\.", ",", pre_cleaned)
                pre_cleaned = re.sub(r"\.\s*,", ".", pre_cleaned)
                pre_cleaned = re.sub(r"\s+([,.;:])", r"\1", pre_cleaned)
                pre_cleaned = _sanitize_output_block_text(pre_cleaned, role=str(blk_ref.get("role", "parrafo")))
                eval_txt = pre_cleaned if pre_cleaned else orig_b

                has_cliche = _detect_cliche_or_broken_punct(eval_txt)
                aud_b = triage_auditor.audit_text(eval_txt, modality=skill_mode) if triage_auditor else {"ai_probability": 0.0}
                ai_b = float(aud_b.get("ai_probability", 0.0))
                if ai_b > max_ai_p:
                    max_ai_p = ai_b

                if ai_b < 45.0 and not has_cliche:
                    # Resuelto en 0.01 s sin llamar a Ollama
                    if eval_txt and _norm_compare(eval_txt) != _norm_compare(orig_b):
                        blk_ref["humanized"] = eval_txt
                        blk_ref["texto_final"] = eval_txt
                        blk_ref["text"] = eval_txt
                        page_local_clean += 1
                        local_cleaned_count += 1
                    else:
                        skipped_blocks_count += 1
                else:
                    flagged_for_llm.append(bid)

            if flagged_for_llm:
                pages_to_process.append((p_idx, flagged_for_llm))
            else:
                triage_skipped_count += 1
                page_audit_report[p_idx] = {
                    "page": p_num,
                    "status": "Limpieza local" if page_local_clean else "Conservada (aprobada por juez)",
                    "reason": (
                        f"Juez quirúrgico: {page_local_clean} bloque(s) limpiados localmente (0 llamadas LLM)"
                        if page_local_clean
                        else f"Juez quirúrgico: máx. {max_ai_p:.1f}% IA < 45% (intacta)"
                    ),
                    "ai_before": max_ai_p,
                    "modified_blocks": page_local_clean,
                }
                if callable(on_page_done):
                    try:
                        on_page_done(p_idx, out_pages[p_idx])
                    except Exception:
                        pass
        else:
            joined_for_triage = "\n\n".join(str(bloques[bid]["original"]) for bid in eligible_ids)
            aud = triage_auditor.audit_text(joined_for_triage, modality=skill_mode)
            ai_est = float(aud.get("ai_probability", 50.0))

            if ai_est < triage_ai_threshold:
                triage_skipped_count += 1
                page_audit_report[p_idx] = {
                    "page": p_num,
                    "status": "Conservada (ya humana / protegida)",
                    "reason": f"Triaje rápido: {ai_est:.1f}% IA < {triage_ai_threshold:.0f}%",
                    "ai_before": ai_est,
                    "modified_blocks": 0,
                }
                continue

            pages_to_process.append((p_idx, eligible_ids))

    # Caché de sesión de bloques intactos: reutiliza bloques ya humanizados con mismo modo/nivel en 0 ms
    cache_hits_count = 0
    cache_modified_count = 0
    if isinstance(block_cache, dict) and pages_to_process:
        filtered_pages_to_process: list[tuple[int, list[str]]] = []
        for p_idx, elig_ids in pages_to_process:
            uncached_ids: list[str] = []
            page_cache_mod = 0
            for bid in elig_ids:
                orig_txt = str(bloques[bid]["original"]).strip()
                c_key = (bid, orig_txt, skill_mode, level, eff_proc_mode, bool(apa7_mode), terms_sig)
                if c_key in block_cache:
                    cache_hits_count += 1
                    cached_val = block_cache[c_key]
                    if cached_val and _norm_compare(cached_val) != _norm_compare(orig_txt):
                        bloques[bid]["humanized"] = cached_val
                        bloques[bid]["texto_final"] = cached_val
                        bloques[bid]["text"] = cached_val
                        page_cache_mod += 1
                        cache_modified_count += 1
                else:
                    uncached_ids.append(bid)
            if uncached_ids:
                filtered_pages_to_process.append((p_idx, uncached_ids))
            else:
                triage_skipped_count += 1
                p_num_c = int(out_pages[p_idx].get("page", p_idx + 1))
                page_audit_report[p_idx] = {
                    "page": p_num_c,
                    "status": "Completada (caché sesión)",
                    "reason": f"Reutilizada desde caché ({page_cache_mod}/{len(elig_ids)} bloques)",
                    "modified_blocks": page_cache_mod,
                }
        pages_to_process = filtered_pages_to_process

    completed_pages = triage_skipped_count
    completed_llm_pages = 0
    failed_pages = 0
    humanized_blocks_count = local_cleaned_count + cache_hits_count
    actually_modified_count = local_cleaned_count + cache_modified_count
    llm_calls_made = 0
    was_cancelled = False
    stats_lock = threading.Lock()

    if callable(on_progress):
        on_progress(
            f"Tipo detectado: {effective_pdf_type} • Triaje: {triage_skipped_count}/{total_pages} saltadas; "
            f"procesando {len(pages_to_process)} pág. con {model_label}...",
            completed_pages,
            total_pages,
        )

    mod_low = str(skill_mode or "").lower()
    is_locked_person = bool(apa7_mode) or ("estándar" in mod_low or "estandar" in mod_low or "académic" in mod_low or "academic" in mod_low)
    person_rule = (
        " Mantén tercera persona o forma impersonal; prohibido usar primera persona."
        if is_locked_person
        else ""
    )

    def _split_ids_into_word_chunks(ids_list: list[str], max_words: int = 140) -> list[list[str]]:
        """v10.43: Agrupa en batch solo 2–3 bloques cortos (<= 140 pal. totales); bloques largos van directos."""
        if len(ids_list) <= 1:
            return [list(ids_list)] if ids_list else []
        chunks: list[list[str]] = []
        cur: list[str] = []
        cur_w = 0
        for bid in ids_list:
            wn = len(str(bloques[bid]["original"]).split())
            if wn > 75:
                if cur:
                    chunks.append(cur)
                    cur, cur_w = [], 0
                chunks.append([bid])
                continue
            if cur and ((cur_w + wn) > max_words or len(cur) >= 3):
                chunks.append(cur)
                cur = [bid]
                cur_w = wn
            else:
                cur.append(bid)
                cur_w += wn
        if cur:
            chunks.append(cur)
        return chunks

    # Sesión HTTP persistente compartida por todo el worker PDF (reutiliza keep-alive TCP)
    pdf_http_session = requests.Session()
    token_stats = {"tokens": 0, "gen_sec": 0.0}

    def _process_one_page(p_idx: int, eligible_ids: list[str]) -> dict:
        p_obj = out_pages[p_idx]
        p_num = int(p_obj.get("page", p_idx + 1))

        if cancel_event is not None and cancel_event.is_set():
            return {"p_idx": p_idx, "page": p_num, "status": "Cancelada", "modified": 0, "eligible": len(eligible_ids), "calls": 0}

        # v10.43: Batch inteligente (máx. 2–3 bloques cortos <= 140 pal.); evita fallos con <<<BLOQUE>>>
        chunks = _split_ids_into_word_chunks(eligible_ids, max_words=140)
        page_mod = 0
        page_calls = 0
        page_failed_err = ""

        def _page_hb(toks: int, sec: float):
            if callable(on_progress):
                on_progress(
                    f"Humanizando página {p_num}/{total_pages}... ({toks} tokens generados • {sec:.1f}s)",
                    completed_pages,
                    total_pages,
                )

        for ch_ids in chunks:
            if cancel_event is not None and cancel_event.is_set():
                return {"p_idx": p_idx, "page": p_num, "status": "Cancelada", "modified": page_mod, "eligible": len(eligible_ids), "calls": page_calls}

            ch_texts = [str(bloques[bid]["original"]).strip() for bid in ch_ids]
            ch_is_list = [str(bloques[bid].get("role", "")).lower() == "lista" for bid in ch_ids]
            ch_words = sum(len(t.split()) for t in ch_texts)

            # Fase 1 + Bloque 3: Proteger citas bibliográficas inline ([[CITA_N]]) y términos bloqueados en sesión
            ch_masked_texts: list[str] = []
            ch_cite_maps: list[dict[str, str]] = []
            has_any_citation = False
            ch_active_terms: list[str] = []
            for t_orig in ch_texts:
                masked_t, cmap = _protect_inline_citations(t_orig)
                ch_masked_texts.append(masked_t)
                ch_cite_maps.append(cmap)
                if cmap:
                    has_any_citation = True
                t_low = t_orig.lower()
                for pt in clean_prot_terms:
                    if pt.lower() in t_low and pt not in ch_active_terms:
                        ch_active_terms.append(pt)

            cite_rule = ""
            if has_any_citation:
                cite_rule += " Conserva intactos [[CITA_1]], [[CITA_2]], etc."
            if ch_active_terms:
                cite_rule += f" Conserva literalmente estos términos exactos: {', '.join(ch_active_terms)}."

            if use_shared_engine or callable(engine_runner):
                # Grupo C: Delegar bloques de prosa validados a instancia compartida de TextHumanizerEngine
                # (reutilizando sus reglas activas, saneamiento Unicode/Regex y Juez, sin duplicar prompts ni range(2))
                shared_eng = _get_shared_text_humanizer_engine()
                try:
                    from .pdf_surgical_editor import evaluate_block_fit as _eval_fit_eng
                except Exception:
                    _eval_fit_eng = None

                for loc_i, bid in enumerate(ch_ids):
                    if cancel_event is not None and cancel_event.is_set():
                        return {
                            "p_idx": p_idx,
                            "page": p_num,
                            "status": "Cancelada",
                            "error": "",
                            "modified": page_mod,
                            "eligible": len(eligible_ids),
                            "calls": page_calls,
                        }
                    orig_b = ch_texts[loc_i]
                    masked_b = ch_masked_texts[loc_i]
                    cite_map = ch_cite_maps[loc_i]
                    is_lst = ch_is_list[loc_i]
                    try:
                        if callable(engine_runner):
                            res_eng = engine_runner(
                                masked_b,
                                level=level,
                                skill_mode=skill_mode,
                                cancel_event=cancel_event,
                            )
                        else:
                            res_eng = shared_eng.humanize_text(
                                masked_b,
                                level=level,
                                skill_mode=skill_mode,
                                cancel_event=cancel_event,
                            )
                        page_calls += 1
                    except Exception as exc:
                        page_failed_err = str(exc)
                        continue

                    cand_raw = str((res_eng or {}).get("humanized_text") or "").strip() if isinstance(res_eng, dict) else str(res_eng or "").strip()
                    if not cand_raw:
                        continue
                    cand = _clean_fast_block(cand_raw, orig_b, is_list=is_lst)
                    if apa7_mode:
                        cand = APA7_INFORMAL_FILLERS_RE.sub("", cand).strip()
                        cand = re.sub(r"\s{2,}", " ", cand)
                    if clean_prot_terms and not _verify_protected_terms_present(orig_b, cand, clean_prot_terms):
                        continue
                    if cite_map:
                        restored_c, cite_ok, missing_keys = _restore_inline_citations(cand, cite_map)
                        if not cite_ok:
                            bloques[bid]["citation_warning"] = f"Placeholders alterados: {', '.join(missing_keys)}"
                            continue
                        cand = restored_c
                    cand = _fix_spanish_conjunctions(cand)
                    cand = TextPostProcessor.sanitize_final_ai_micro_marks(cand, preserve_quotes=False)
                    if not cand or _norm_compare(cand) == _norm_compare(orig_b):
                        continue
                    if _has_hallucinated_numbers_or_coords(orig_b, cand):
                        continue

                    orig_ch = max(1, len(orig_b))
                    max_ch_budget = int(orig_ch * 1.35) + (32 if len(orig_b.split()) <= 22 else 18)
                    if len(cand) > max_ch_budget:
                        if callable(_eval_fit_eng):
                            try:
                                fit_chk = _eval_fit_eng(bloques[bid], cand)
                                if isinstance(fit_chk, dict) and fit_chk.get("status") == "overflow":
                                    continue
                            except Exception:
                                continue
                        else:
                            continue

                    bloques[bid]["humanized"] = cand
                    bloques[bid]["texto_final"] = cand
                    bloques[bid]["text"] = cand
                    page_mod += 1
                    if isinstance(block_cache, dict):
                        c_key = (bid, orig_b, skill_mode, level, eff_proc_mode, bool(apa7_mode), terms_sig)
                        block_cache[c_key] = cand
            elif fast_mode:
                # v10.44 Fix 4: Piso de num_predict elevado para bloques cortos (evita truncamiento length)
                strict_num_predict = max(64, int(ch_words * 1.8) + 20) + (len(ch_texts) * 8 if len(ch_texts) > 1 else 0)
                dyn_ctx = _compute_dynamic_num_ctx(ch_words)
                if apa7_mode:
                    style_rules = (
                        "Reescribe con tono académico formal APA 7 sin exceder la longitud original; "
                        "prohibido usar muletillas informales; conserva listas."
                    )
                elif effective_pdf_type == "diapositivas":
                    style_rules = "Parafrasea breve y natural en español sin exceder la longitud original; conserva viñetas."
                else:
                    style_rules = "Reescribe en español natural humano sin exceder la longitud original; conserva listas."

                temp_val = 0.64 if apa7_mode else (0.66 if effective_pdf_type == "diapositivas" else (0.70 if level == "Medio" else 0.78))
                short_person = " Tercera persona o impersonal; prohibido primera persona." if is_locked_person else ""
                if len(ch_masked_texts) == 1:
                    b0_meta = bloques[ch_ids[0]]
                    t_ch = max(12, len(ch_texts[0]))
                    min_ch = max(8, int(t_ch * 0.88))
                    max_ch = max(min_ch + 4, int(t_ch * 1.10))
                    ln_cnt = max(1, int(b0_meta.get("original_line_count") or 1))
                    spatial_rule = f" Mantén entre {min_ch} y {max_ch} caracteres (~{ln_cnt} línea(s))."
                    sys_p = f"{style_rules}{spatial_rule}{short_person}{cite_rule} Devuelve solo el texto final."
                    user_p = ch_masked_texts[0]
                else:
                    budget_hints = []
                    for idx_bi, bid_i in enumerate(ch_ids, start=1):
                        t_ch = max(12, len(ch_texts[idx_bi - 1]))
                        ln_cnt = max(1, int(bloques[bid_i].get("original_line_count") or 1))
                        budget_hints.append(f"B{idx_bi}:{int(t_ch * 0.88)}-{int(t_ch * 1.10)}c/{ln_cnt}L")
                    spatial_rule = f" Presupuesto estricto por bloque (±10% caracteres/líneas): {', '.join(budget_hints)}."
                    joined_batch = f"\n{BLOCK_SEPARATOR}\n".join(ch_masked_texts)
                    sys_p = (
                        f"{style_rules}{spatial_rule}{short_person}{cite_rule} "
                        f"Devuelve {len(ch_masked_texts)} bloques separados por {BLOCK_SEPARATOR}, sin comentarios."
                    )
                    user_p = joined_batch

                raw_out, err, done_reason = _call_ollama_strict(
                    model_name=active_model,
                    system_prompt=sys_p,
                    user_prompt=user_p,
                    num_predict=strict_num_predict,
                    temperature=temp_val,
                    timeout_sec=timeout_per_call,
                    max_retries=0,
                    cancel_event=cancel_event,
                    session=pdf_http_session,
                    num_ctx=dyn_ctx,
                    on_stream_heartbeat=_page_hb,
                    stats_out=token_stats,
                )
                page_calls += 1
                if not raw_out:
                    page_failed_err = err or "Sin respuesta de Ollama"
                    parts = [""] * len(ch_texts)
                else:
                    if done_reason == "length" and raw_out[-1] not in ".!?»”\"":
                        m_last = list(re.finditer(r"[.!?](?:\s|$)", raw_out))
                        raw_out = raw_out[:m_last[-1].end()].strip() if m_last else ""

                    if not raw_out:
                        parts = [""] * len(ch_texts)
                    elif len(ch_texts) == 1:
                        parts = [raw_out.strip()]
                    else:
                        parts = [p.strip() for p in re.split(r"<<<\s*BLOQUE\s*>>>", raw_out, flags=re.IGNORECASE) if p.strip()]
                        if len(parts) != len(ch_texts):
                            alt = [p.strip() for p in re.split(r"\n\s*\n+", raw_out.strip()) if p.strip()]
                            if len(alt) == len(ch_texts):
                                parts = alt
                            else:
                                parts = [""] * len(ch_texts)

                # v10.44 Fix 1 & Fix 4: 1 intento máximo por bloque + validación flexible para bloques cortos
                max_length_factor = 1.15
                try:
                    from .pdf_surgical_editor import evaluate_block_fit as _eval_blk_fit
                except Exception:
                    _eval_blk_fit = None

                def _validate_pdf_cand(
                    raw_part: str,
                    orig_b: str,
                    is_lst: bool,
                    cite_map: dict[str, str],
                    loc_i: int,
                    hit_len: bool,
                    length_factor: float = 1.15,
                    blk_meta: dict | None = None,
                ) -> str | None:
                    if not raw_part:
                        return None
                    cand = _clean_fast_block(raw_part, orig_b, is_list=is_lst)
                    if apa7_mode:
                        cand = APA7_INFORMAL_FILLERS_RE.sub("", cand).strip()
                        cand = re.sub(r"\s{2,}", " ", cand)
                    if clean_prot_terms and not _verify_protected_terms_present(orig_b, cand, clean_prot_terms):
                        return None
                    if cite_map:
                        restored_cand, cite_ok, missing_keys = _restore_inline_citations(cand, cite_map)
                        if not cite_ok:
                            _logger.warning(
                                "[PDF Builder] Bloque %s protegido: el modelo alteró placeholders de cita %s.",
                                ch_ids[loc_i],
                                missing_keys,
                            )
                            bloques[ch_ids[loc_i]]["citation_warning"] = f"Placeholders alterados: {', '.join(missing_keys)}"
                            return None
                        cand = restored_cand
                    cand = _fix_spanish_conjunctions(cand)
                    cand = TextPostProcessor.sanitize_final_ai_micro_marks(cand, preserve_quotes=False)

                    orig_w = max(1, len(orig_b.split()))
                    cand_w = len(cand.split())
                    orig_chars = max(1, len(orig_b))
                    is_short_block = orig_w <= 22

                    if is_short_block:
                        # v10.44 Fix 4: Permitir expansiones naturales (ej. '1ª ec.' -> 'primera ecuación')
                        # siempre que evaluate_block_fit() confirme que no hay overflow
                        max_words_allowed = max(orig_w + 8, int(orig_w * 1.45))
                        max_chars_allowed = int(orig_chars * 1.45) + 32
                    else:
                        char_slack = (24 if length_factor > 1.2 else 14) if orig_w <= 12 else (16 if length_factor > 1.2 else 8)
                        max_words_allowed = max(orig_w + (5 if length_factor > 1.2 else 3), int(orig_w * length_factor))
                        max_chars_allowed = int(orig_chars * length_factor) + char_slack

                    # Anti-fuga entre bloques vecinos
                    for other_i, other_orig in enumerate(ch_texts):
                        if other_i != loc_i and len(other_orig) >= 18:
                            other_head = _norm_compare(other_orig)[:28]
                            if other_head and other_head in _norm_compare(cand) and other_head not in _norm_compare(orig_b):
                                return None

                    if (
                        _norm_compare(cand) == _norm_compare(orig_b)
                        or _has_hallucinated_numbers_or_coords(orig_b, cand)
                        or _looks_cut_off_or_incomplete(orig_b, cand, hit_length_limit=hit_len)
                        or not _passes_pdf_block_quality(orig_b, cand)
                        or cand_w < max(3, int(orig_w * 0.45))
                        or cand_w > max_words_allowed
                        or len(cand) > max_chars_allowed
                    ):
                        return None

                    if is_short_block and len(cand) > int(orig_chars * length_factor) + 14 and callable(_eval_blk_fit) and isinstance(blk_meta, dict):
                        try:
                            fit_res = _eval_blk_fit(blk_meta, cand)
                            if isinstance(fit_res, dict) and fit_res.get("status") == "overflow":
                                return None
                        except Exception:
                            pass

                    return cand

                for loc_i, bid in enumerate(ch_ids):
                    orig_b = ch_texts[loc_i]
                    is_lst = ch_is_list[loc_i]
                    cite_map = ch_cite_maps[loc_i]
                    raw_first = parts[loc_i] if loc_i < len(parts) else ""

                    # v10.44 Fix 1: Regla estricta — máximo 1 intento por bloque (sin bucle range(2)).
                    # Si ese único intento falla o no mejora, conservar el original limpio sin reintentos extra.
                    accepted_cand = _validate_pdf_cand(
                        raw_first,
                        orig_b,
                        is_lst,
                        cite_map,
                        loc_i,
                        hit_len=(done_reason == "length"),
                        length_factor=max_length_factor,
                        blk_meta=bloques[bid],
                    )

                    if accepted_cand is not None:
                        bloques[bid]["humanized"] = accepted_cand
                        bloques[bid]["texto_final"] = accepted_cand
                        bloques[bid]["text"] = accepted_cand
                        page_mod += 1
                    if isinstance(block_cache, dict):
                        c_key = (bid, orig_b, skill_mode, level, eff_proc_mode, bool(apa7_mode), terms_sig)
                        block_cache[c_key] = accepted_cand
            else:
                page_joined = "\n\n".join(ch_masked_texts)
                try:
                    res_full = TextHumanizerEngine.humanize_text(
                        page_joined,
                        level=level,
                        skill_mode=skill_mode,
                        cancel_event=cancel_event,
                    )
                    page_calls += 1
                    hum_txt = str(res_full.get("humanized_text") or "").strip()
                    hum_parts = [p.strip() for p in re.split(r"\n\s*\n+", hum_txt) if p.strip()]
                    for loc_i, bid in enumerate(ch_ids):
                        if loc_i < len(hum_parts):
                            cand_full = hum_parts[loc_i]
                            cite_map = ch_cite_maps[loc_i]
                            if cite_map:
                                restored_full, cite_ok, missing_keys = _restore_inline_citations(cand_full, cite_map)
                                if not cite_ok:
                                    _logger.warning(
                                        "[PDF Builder] Bloque %s protegido: el modelo alteró o eliminó placeholders de cita %s; se conserva texto original.",
                                        bid,
                                        missing_keys,
                                    )
                                    bloques[bid]["citation_warning"] = f"Placeholders alterados: {', '.join(missing_keys)}"
                                    continue
                                cand_full = restored_full
                            if _norm_compare(cand_full) != _norm_compare(ch_texts[loc_i]):
                                bloques[bid]["humanized"] = cand_full
                                bloques[bid]["texto_final"] = cand_full
                                bloques[bid]["text"] = cand_full
                                page_mod += 1
                except Exception as exc:
                    page_failed_err = str(exc)

        status_str = "Completada" if (page_mod > 0 or not page_failed_err) else f"Fallida ({page_failed_err})"
        return {
            "p_idx": p_idx,
            "page": p_num,
            "status": status_str,
            "error": page_failed_err,
            "modified": page_mod,
            "eligible": len(eligible_ids),
            "calls": page_calls,
        }

    try:
        if pages_to_process:
            # v10.43: Ordenar cola para procesar PRIMERO la página que el usuario está viendo
            prio_idx = max(0, min(total_pages - 1, int(priority_page_idx or 0)))
            pages_to_process.sort(key=lambda pair: (0 if pair[0] == prio_idx else 1, pair[0]))
            eff_workers = max(1, min(2, int(max_workers)))

            def _record_page_result(r_p: dict):
                nonlocal completed_pages, llm_calls_made, humanized_blocks_count, actually_modified_count
                nonlocal failed_pages, was_cancelled, completed_llm_pages
                p_idx_done = r_p["p_idx"]
                with stats_lock:
                    completed_pages += 1
                    llm_calls_made += int(r_p["calls"])
                    humanized_blocks_count += int(r_p["eligible"])
                    actually_modified_count += int(r_p["modified"])
                    if r_p["status"].startswith("Fallida"):
                        failed_pages += 1
                    elif r_p["status"] == "Cancelada":
                        was_cancelled = True
                    else:
                        completed_llm_pages += 1

                    page_audit_report[p_idx_done] = {
                        "page": r_p["page"],
                        "status": r_p["status"],
                        "reason": r_p.get("error") or f"{r_p['modified']}/{r_p['eligible']} bloques reescritos",
                        "modified_blocks": r_p["modified"],
                    }

                    if callable(on_progress):
                        on_progress(
                            f"Procesando página {completed_pages} de {total_pages}... "
                            f"({triage_skipped_count} saltadas por triaje, {completed_llm_pages} completadas"
                            + (f", {failed_pages} fallidas)" if failed_pages else ")"),
                            completed_pages,
                            total_pages,
                        )
                if callable(on_page_done):
                    try:
                        on_page_done(p_idx_done, out_pages[p_idx_done])
                    except Exception:
                        pass

            if eff_workers == 1:
                # Ejecución secuencial ordenada: evita contención de GPU/RAM en Ollama local
                for p_idx, elig_ids in pages_to_process:
                    _record_page_result(_process_one_page(p_idx, elig_ids))
            else:
                with ThreadPoolExecutor(max_workers=eff_workers) as pool:
                    fut_map = {
                        pool.submit(_process_one_page, p_idx, elig_ids): p_idx
                        for p_idx, elig_ids in pages_to_process
                    }
                    for fut in as_completed(fut_map):
                        _record_page_result(fut.result())
    finally:
        try:
            pdf_http_session.close()
        except Exception:
            pass

    return {
        "pages": out_pages,
        "bloques": bloques,
        "pdf_classification": doc_classification,
        "pdf_type": effective_pdf_type,
        "total_pages": total_pages,
        "triage_skipped_pages": triage_skipped_count,
        "completed_llm_pages": completed_llm_pages,
        "failed_pages": failed_pages,
        "cancelled": was_cancelled or bool(cancel_event and cancel_event.is_set()),
        "partial_results_preserved": bool((was_cancelled or (cancel_event and cancel_event.is_set())) and actually_modified_count > 0),
        "start_page": eff_start_page,
        "end_page": eff_end_page,
        "estimated_seconds": eta_info["estimated_seconds"],
        "estimated_label": eta_info["estimated_label"],
        "humanized_blocks_count": humanized_blocks_count,
        "actually_modified_count": actually_modified_count,
        "skipped_blocks_count": skipped_blocks_count,
        "llm_calls_made": llm_calls_made,
        "cache_hits_count": cache_hits_count,
        "total_tokens_generated": int(token_stats.get("tokens", 0)),
        "total_gen_sec": round(float(token_stats.get("gen_sec", 0.0)), 2),
        "tokens_per_sec": round(
            float(token_stats.get("tokens", 0)) / max(0.001, float(token_stats.get("gen_sec", 0.0))),
            1,
        ) if token_stats.get("tokens", 0) > 0 else 0.0,
        "model_label": model_label,
        "processing_mode": eff_proc_mode,
        "fast_mode": bool(fast_mode),
        "page_audit_report": [r for r in page_audit_report if r is not None],
    }



# ==============================================================================
# v10.41 — Escáner Forense Determinista de Micro-Marcas de IA en Bloques PDF
# ==============================================================================
_MICRO_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\ufeff\u2060\u00ad]")
_MICRO_EXOTIC_SPACE_RE = re.compile(r"[\u00a0\u2000-\u200a\u202f]")
_MICRO_LONG_DASH_RE = re.compile(r"[—–]")

_MICRO_STRUCTURAL_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("ZONA", re.compile(r"(?i)\bZONA\s+\d+\s*[•·:.\-—–]?\s*")),
    ("REGLA DE ORO", re.compile(r"(?i)\bREGLA\s+DE\s+ORO\s*[:.\-—–]?\s*")),
    ("PARTE", re.compile(r"(?i)\bPARTE\s+\d+\s*[:.\-—–]\s*")),
    ("PÁGINA", re.compile(r"(?i)\bP[ÁA]GINA\s+\d+\s*[:.\-—–]?\s*")),
    ("BLOQUE", re.compile(r"(?i)\bBLOQUE\s+\d+\s*[:.\-—–]?\s*")),
    ("Ecuaciones en LaTeX", re.compile(r"(?i)(?:[|•·\-—–]\s*)?(?:Ecuaciones\s+en\s+LaTeX|Generado\s+con\s+LaTeX|Formato\s+LaTeX)\b")),
    ("Nombre Impreso", re.compile(r"(?i)\bNombre\s+Impreso\s*:\s*")),
    ("Nombre del alumno", re.compile(r"(?i)\bNombre\s+del\s+alumno\s*:\s*")),
    ("Elaborado por", re.compile(r"(?i)\bElaborado\s+por\s*:\s*")),
    ("Autor", re.compile(r"(?i)\bAutor\s*:\s*")),
    ("Presentado por", re.compile(r"(?i)\bPresentado\s+por\s*:\s*")),
]

_ROBOTIC_AUTHOR_TAG_RE = re.compile(
    r"(?i)\b(?:Nombre\s+Impreso|Nombre\s+del\s+alumno|Elaborado\s+por|Autor|Presentado\s+por)\s*:\s*"
)
_HEADER_STUDENT_BADGE_RE = re.compile(r"(?i)^\s*(?:alumno|estudiante)\s*:")

_MICRO_BROKEN_PUNCT_RE = re.compile(r"(?:,\.|;\.|:\.| {2,}|:\s*[\-–—]\s+)")


def _is_math_or_author_shielded(blk: dict) -> bool:
    """Devuelve True si el bloque es fórmula matemática pura o metadato de alumno/autor/bibliografía."""
    reason = str(blk.get("protection_reason") or "").lower()
    role = str(blk.get("role") or "").lower()
    if role in ("cita_textual", "tabla"):
        return True
    for kw in ("fórmula", "formula", "ecuación", "ecuacion", "matemát", "matemat", "autor", "alumno", "metadato", "cita", "bibliograf", "referencia"):
        if kw in reason:
            return True
    # Resguardo adicional sobre el texto si parece ecuación matemática pura
    txt = str(blk.get("original") or blk.get("text") or "").strip()
    if txt and ("=" in txt) and len(txt.split()) <= 10 and re.search(r"[0-9xyzXYZα-ωΑ-Ω∑∫√±≤≥≠]", txt):
        if not re.search(r"(?i)\b(?:ZONA|REGLA\s+DE\s+ORO|LaTeX)\b", txt):
            return True
    return False


def _build_suggested_micro_clean(text: str, is_list: bool = False) -> str:
    """Genera una propuesta quirúrgica limpia eliminando fugas estructurales, Unicode invisibles y puntuación rota."""
    cleaned = str(text or "")
    # 1. Eliminar caracteres invisibles y espacios exóticos
    cleaned = _MICRO_ZERO_WIDTH_RE.sub("", cleaned)
    cleaned = _MICRO_EXOTIC_SPACE_RE.sub(" ", cleaned)
    # 2. Limpiar fugas estructurales de prompt
    for _, rx in _MICRO_STRUCTURAL_PATTERNS:
        cleaned = rx.sub("", cleaned)
    # 3. Normalizar guiones largos de IA en prosa
    cleaned = re.sub(r"\s*[—–]\s*", ": " if len(cleaned) < 60 else ", ", cleaned)
    # 4. Reparar puntuación rota
    cleaned = cleaned.replace(",.", ".").replace(";.", ".").replace(":.", ":")
    cleaned = re.sub(r":\s*[\-–—]\s+", ": ", cleaned)
    if not is_list:
        cleaned = re.sub(r"^[\-–—|:•·\s]+", "", cleaned)
    cleaned = re.sub(r"[|•·\s]+$", "", cleaned)
    cleaned = re.sub(r" {2,}", " ", cleaned).strip()
    # 5. Sanitización final estándar sin alterar significado
    if cleaned:
        cleaned = TextPostProcessor.sanitize_final_ai_micro_marks(cleaned, preserve_quotes=True).strip()
    return cleaned


def scan_pdf_ai_micro_marks(pages_data: list[dict]) -> dict:
    """
    v10.41: Escáner forense determinista y rápido (sin Ollama) sobre todos los bloques de todas las páginas.
    Agrega a cada bloque:
      - `ai_micro_marks`: list[dict] con categorías `invisible_unicode`, `structural_prompt_leak`,
        `ai_cliche_lexical` y `broken_punctuation`.
      - `has_fixable_micro_marks`: bool (True si tiene fugas estructurales / Unicode invisible / puntuación rota
        y NO es fórmula matemática pura ni nombre de alumno/autor).
      - `suggested_micro_clean`: str propuesta limpia lista para aplicar en 1 clic o editar.
    """
    auditor = _get_pdf_auditor()
    by_category: dict[str, int] = {
        "invisible_unicode": 0,
        "structural_prompt_leak": 0,
        "ai_cliche_lexical": 0,
        "broken_punctuation": 0,
    }
    total_marks = 0
    affected_blocks = 0
    fixable_blocks = 0
    examples: list[dict] = []

    for p_obj in (pages_data or []):
        p_num = int(p_obj.get("page", 1) or 1)
        p_height = float(p_obj.get("height", 792.0) or 792.0)

        # v10.44 Fix 2: Recolectar nombres de autor presentes en la cabecera (ej. 'Alumno: ...')
        # para detectar y eliminar por completo etiquetas robóticas duplicadas al pie ('Nombre Impreso: ...')
        header_author_tokens: set[str] = set()
        for hb in (p_obj.get("blocks") or []):
            if not isinstance(hb, dict):
                continue
            htxt = str(hb.get("original") or hb.get("text") or "").strip()
            hbb = hb.get("bbox") or [0, 0, 0, 0]
            hy0 = float(hbb[1]) if isinstance(hbb, (list, tuple)) and len(hbb) >= 2 else 0.0
            if _HEADER_STUDENT_BADGE_RE.match(htxt) and hy0 <= p_height * 0.40:
                name_part = _HEADER_STUDENT_BADGE_RE.sub("", htxt).strip()
                for tok in re.findall(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]{3,}", name_part.lower()):
                    header_author_tokens.add(tok)

        for blk in (p_obj.get("blocks") or []):
            if not isinstance(blk, dict):
                continue
            txt = str(blk.get("humanized") or blk.get("original") or blk.get("text") or "")
            if not txt.strip():
                blk["ai_micro_marks"] = []
                blk["has_fixable_micro_marks"] = False
                blk["suggested_micro_clean"] = ""
                continue

            is_shielded = _is_math_or_author_shielded(blk)
            is_list = str(blk.get("role") or "").lower() == "lista"
            marks: list[dict] = []

            # 1. invisible_unicode
            if _MICRO_ZERO_WIDTH_RE.search(txt):
                marks.append({"category": "invisible_unicode", "label": "Unicode invisible", "match": "zero-width/soft-hyphen"})
            if _MICRO_EXOTIC_SPACE_RE.search(txt):
                marks.append({"category": "invisible_unicode", "label": "Espacio Unicode raro", "match": "nbsp/thin-space"})
            if (not is_shielded) and _MICRO_LONG_DASH_RE.search(txt):
                marks.append({"category": "invisible_unicode", "label": "Guion largo IA (—/–)", "match": _MICRO_LONG_DASH_RE.search(txt).group(0)})

            # 2. structural_prompt_leak (detecta ZONA/REGLA DE ORO/LaTeX y etiquetas robóticas de pie/autoría impresa;
            #    conserva intacto 'Alumno:' / 'Estudiante:' en cabecera y fórmulas matemáticas puras)
            has_robotic_author_tag = bool(_ROBOTIC_AUTHOR_TAG_RE.search(txt))
            is_student_name_only = bool(_HEADER_STUDENT_BADGE_RE.match(txt)) and (not has_robotic_author_tag)
            is_pure_math_only = any(k in str(blk.get("protection_reason") or "").lower() for k in ("fórmula", "formula", "ecuación", "ecuacion", "expresión matem"))
            if (not is_student_name_only) and (not is_pure_math_only):
                for tag_lbl, rx in _MICRO_STRUCTURAL_PATTERNS:
                    m_st = rx.search(txt)
                    if m_st:
                        marks.append({
                            "category": "structural_prompt_leak",
                            "label": f"Fuga: {m_st.group(0).strip(' :.-—–|•·')}",
                            "match": m_st.group(0).strip(),
                        })

            # 3. ai_cliche_lexical (usando patrones existentes de TextPostProcessor / StrictAdversarialAuditor)
            if (not is_shielded) and len(txt.split()) >= 5:
                txt_low = txt.lower()
                found_cliches: set[str] = set()
                for rx_cl, _ in getattr(TextPostProcessor, "_COMPILED_AI_CLICHE_REPLACEMENTS", ()):
                    m_c = rx_cl.search(txt_low)
                    if m_c:
                        phrase = m_c.group(0).strip()
                        if phrase and phrase not in found_cliches:
                            found_cliches.add(phrase)
                            marks.append({"category": "ai_cliche_lexical", "label": f"Cliché IA: {phrase}", "match": phrase})
                            if len(found_cliches) >= 3:
                                break
                if not found_cliches:
                    for rx_op in getattr(TextPostProcessor, "_COMPILED_CLICHE_OPENINGS", ()):
                        m_op = rx_op.search(txt_low)
                        if m_op:
                            phrase = m_op.group(0).strip(" ,.")
                            if phrase and phrase not in found_cliches:
                                found_cliches.add(phrase)
                                marks.append({"category": "ai_cliche_lexical", "label": f"Cliché IA: {phrase}", "match": phrase})
                                break
                if not found_cliches and hasattr(auditor, "detect_layer3_patterns"):
                    try:
                        l3_hits = auditor.detect_layer3_patterns(txt) or []
                        for hit in l3_hits[:2]:
                            if isinstance(hit, dict) and hit.get("matched_text"):
                                mt = str(hit["matched_text"]).strip()
                                marks.append({"category": "ai_cliche_lexical", "label": f"Cliché IA: {mt}", "match": mt})
                    except Exception:
                        pass

            # 4. broken_punctuation
            if not is_shielded:
                m_bp = _MICRO_BROKEN_PUNCT_RE.search(txt)
                if m_bp:
                    marks.append({"category": "broken_punctuation", "label": "Puntuación rota", "match": m_bp.group(0)})
                elif (not is_list) and re.match(r"^[\-–—]\s+\S", txt.strip()):
                    marks.append({"category": "broken_punctuation", "label": "Guion suelto inicial", "match": txt.strip()[:4]})

            blk["ai_micro_marks"] = marks
            has_fixable = False
            suggested = ""
            remove_if_applied = False
            cats = {m["category"] for m in marks}
            allow_fix = (not is_shielded) or (
                "structural_prompt_leak" in cats
                and (not is_student_name_only)
                and (not is_pure_math_only)
            )
            if marks and allow_fix:
                if cats & {"structural_prompt_leak", "invisible_unicode", "broken_punctuation"}:
                    cand_clean = _build_suggested_micro_clean(txt, is_list=is_list)
                    # v10.44 Fix 2: Si el bloque es etiqueta robótica al pie con nombre duplicado en cabecera,
                    # eliminar tanto la etiqueta como el nombre duplicado (sugerencia vacía + remove_block)
                    if has_robotic_author_tag and header_author_tokens:
                        rem_tokens = set(re.findall(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]{3,}", cand_clean.lower()))
                        overlap = rem_tokens & header_author_tokens
                        blk_bb = blk.get("bbox") or [0, 0, 0, 0]
                        blk_y0 = float(blk_bb[1]) if isinstance(blk_bb, (list, tuple)) and len(blk_bb) >= 2 else 0.0
                        if len(overlap) >= 2 and (blk_y0 >= p_height * 0.50 or len(rem_tokens - header_author_tokens) <= 1):
                            cand_clean = ""
                            remove_if_applied = True
                    if cand_clean != txt.strip() or remove_if_applied:
                        has_fixable = True
                        suggested = cand_clean
            blk["has_fixable_micro_marks"] = has_fixable
            blk["suggested_micro_clean"] = suggested
            blk["suggested_remove_block"] = remove_if_applied

            if marks:
                affected_blocks += 1
                if has_fixable:
                    fixable_blocks += 1
                for m in marks:
                    cat = m["category"]
                    if cat in by_category:
                        by_category[cat] += 1
                    total_marks += 1
                if len(examples) < 12:
                    examples.append({
                        "page": p_num,
                        "block_id": blk.get("block_id"),
                        "protected": bool(blk.get("protected")),
                        "labels": [m["label"] for m in marks],
                        "suggested": suggested,
                    })

    return {
        "total_marks": total_marks,
        "affected_blocks": affected_blocks,
        "fixable_blocks": fixable_blocks,
        "by_category": by_category,
        "examples": examples,
    }


def apply_pdf_micro_marks_cleanup(pages_data: list[dict]) -> int:
    """
    Aplica en 1 clic `suggested_micro_clean` + `sanitize_final_ai_micro_marks` sobre todos los bloques
    con `has_fixable_micro_marks=True`, conservando siempre `original` intacto y sin tocar fórmulas/autores.
    Devuelve la cantidad de bloques limpiados.
    """
    cleaned_count = 0
    for p_obj in (pages_data or []):
        for blk in (p_obj.get("blocks") or []):
            if not isinstance(blk, dict):
                continue
            if not blk.get("has_fixable_micro_marks"):
                continue
            txt_chk = str(blk.get("original") or blk.get("text") or "")
            if _HEADER_STUDENT_BADGE_RE.match(txt_chk) and not _ROBOTIC_AUTHOR_TAG_RE.search(txt_chk):
                continue
            if any(k in str(blk.get("protection_reason") or "").lower() for k in ("fórmula", "formula", "ecuación", "ecuacion", "expresión matem")):
                continue
            suggested = str(blk.get("suggested_micro_clean") or "")
            if suggested or blk.get("suggested_remove_block") or any(m.get("category") == "structural_prompt_leak" for m in (blk.get("ai_micro_marks") or [])):
                blk["humanized"] = suggested
                blk["text"] = suggested
                blk["texto_final"] = suggested
                if not suggested and blk.get("suggested_remove_block"):
                    blk["remove_block"] = True
                cleaned_count += 1
    return cleaned_count


# ==============================================================================
# v10.45 Bloque 3 — Humanizador por Lotes Chicos para Documentos Tipo C
# ==============================================================================
def _is_type_c_batch_candidate(blk: dict) -> bool:
    """Determina si un bloque de infografía Tipo C es elegible para humanización por lotes chicos."""
    if not isinstance(blk, dict):
        return False
    if blk.get("user_edited") or blk.get("remove_block"):
        return False
    txt = str(blk.get("humanized") or blk.get("original") or blk.get("text") or "").strip()
    if len(txt.split()) < 4:
        return False
    if _HEADER_STUDENT_BADGE_RE.match(txt):
        return False
    if _is_math_or_author_shielded(blk):
        return False
    if blk.get("protected"):
        # En Tipo C muchos subtítulos/descripciones breves quedan protegidos por brevedad o caja,
        # pero jamás tocamos fórmulas matemáticas, encabezados de autor/fuentes ni texto rotado.
        reason = str(blk.get("protection_reason") or "").lower()
        if any(kw in reason for kw in ("rotado", "gráfica", "grafica", "fórmula", "formula", "ecuación", "ecuacion", "matemát", "matemat", "fuente", "bibliograf", "referencia", "alumno", "autor", "metadato", "cita", "tabla")):
            return False
        return bool(blk.get("has_fixable_micro_marks")) or len(txt.split()) >= 8
    return True


def build_type_c_small_batches(
    pages_data: list[dict],
    max_blocks_per_batch: int = 4,
    max_words_per_batch: int = 150,
    processing_mode: str = "humanize_all",
) -> list[list[dict]]:
    """
    Agrupa los bloques elegibles de una infografía (Tipo C / Tipo D) en lotes pequeños acotados:
    máximo `max_blocks_per_batch` (3-4) bloques y `<= max_words_per_batch` (150) palabras por lote.
    En modo `judge_surgical`, omite bloques ya limpios con `< 45% IA` y sin clichés.
    """
    max_b = max(1, min(4, int(max_blocks_per_batch or 4)))
    max_w = max(30, min(150, int(max_words_per_batch or 150)))
    use_judge_filter = str(processing_mode or "").strip().lower() == "judge_surgical"
    triage_auditor = _get_pdf_auditor() if use_judge_filter else None

    candidates: list[dict] = []
    for p_obj in (pages_data or []):
        for blk in (p_obj.get("blocks") or []):
            if not _is_type_c_batch_candidate(blk):
                continue
            if use_judge_filter and triage_auditor is not None:
                eval_txt = str(blk.get("humanized") or blk.get("original") or blk.get("text") or "").strip()
                has_cliche = _detect_cliche_or_broken_punct(eval_txt)
                aud_b = triage_auditor.audit_text(eval_txt)
                if float(aud_b.get("ai_probability", 0.0)) < 45.0 and not has_cliche:
                    continue
            candidates.append(blk)

    batches: list[list[dict]] = []
    cur_batch: list[dict] = []
    cur_words = 0

    for blk in candidates:
        txt = str(blk.get("humanized") or blk.get("original") or blk.get("text") or "").strip()
        w_cnt = len(txt.split())
        if cur_batch and (len(cur_batch) >= max_b or (cur_words + w_cnt) > max_w):
            batches.append(cur_batch)
            cur_batch = [blk]
            cur_words = w_cnt
        else:
            cur_batch.append(blk)
            cur_words += w_cnt

    if cur_batch:
        batches.append(cur_batch)
    return batches


def humanize_type_c_in_small_batches(
    pages_data: list[dict],
    doc_classification: dict | None = None,
    skill_mode: str = "Estándar Natural",
    level: str = "Medio",
    apa7_mode: bool = False,
    protected_terms: list[str] | None = None,
    processing_mode: str = "judge_surgical",
    max_blocks_per_batch: int = 4,
    max_words_per_batch: int = 150,
    timeout_per_call: float = 40.0,
    on_progress=None,
    cancel_event: threading.Event | None = None,
    llm_caller=None,
) -> dict:
    """
    v10.45 / v10.45b: Humanizador por lotes chicos para infografías (Tipo C / Tipo D).
    1. Aplica pre-limpieza determinista de micro-marcas (`ZONA`, `REGLA DE ORO`, `Ecuaciones en LaTeX`,
       `Nombre Impreso:`, Unicode invisible).
    2. Agrupa bloques elegibles en lotes de máximo 3-4 bloques y <= 150 palabras respetando
       `processing_mode` (`judge_surgical` / `humanize_all`).
    3. Ejecuta 1 sola llamada por lote (max_retries=0, sin bucles de reintento), respetando presupuesto
       espacial y conservando siempre la versión limpia si el LLM falla o devuelve texto vacío.
    """
    out_pages = deepcopy(pages_data or [])
    doc_type = str((doc_classification or {}).get("doc_type") or "infografia_latex")

    # 1. Pre-limpieza determinista obligatoria antes de cualquier llamada LLM
    scan_pdf_ai_micro_marks(out_pages)
    micro_cleaned = apply_pdf_micro_marks_cleanup(out_pages)

    batches = build_type_c_small_batches(
        out_pages,
        max_blocks_per_batch=max_blocks_per_batch,
        max_words_per_batch=max_words_per_batch,
        processing_mode=processing_mode,
    )
    total_batches = len(batches)
    total_eligible = sum(len(b) for b in batches)
    batch_sizes = [
        {
            "blocks": len(b),
            "words": sum(len(str(x.get("humanized") or x.get("original") or x.get("text") or "").split()) for x in b),
        }
        for b in batches
    ]

    if total_batches == 0:
        if callable(on_progress):
            on_progress("Limpieza de infografía completada (sin lotes pendientes).", 1, 1)
        return {
            "pages": out_pages,
            "doc_type": doc_type,
            "batches_total": 0,
            "batches_processed": 0,
            "batches_failed": 0,
            "blocks_eligible": 0,
            "blocks_modified": micro_cleaned,
            "micro_marks_cleaned": micro_cleaned,
            "llm_calls_made": 0,
            "cancelled": False,
            "batch_sizes": [],
        }

    if llm_caller is None:
        eng = TextHumanizerEngine.detect_active_engine()
        installed = eng.get("installed_models") or []
        active_model = (
        "versa-3b-v2"
        if any(m.lower().startswith("versa-3b-v2") for m in installed)
        else ("qwen2.5:3b" if "qwen2.5:3b" in installed else str(eng.get("model") or "versa-3b-v2"))
    )
    else:
        active_model = "mock-llm"

    clean_prot_terms = [str(t).strip() for t in (protected_terms or []) if str(t).strip()]
    pdf_http_session = requests.Session() if llm_caller is None else None
    batches_processed = 0
    batches_failed = 0
    blocks_modified = micro_cleaned
    llm_calls_made = 0
    was_cancelled = False

    mod_low = str(skill_mode or "").lower()
    is_locked_person = apa7_mode or ("estándar" in mod_low or "estandar" in mod_low or "académic" in mod_low or "academic" in mod_low)
    short_person = " Tercera persona o impersonal; prohibido primera persona." if is_locked_person else ""
    temp_val = 0.64 if apa7_mode else (0.68 if level == "Medio" else 0.74)

    try:
        for b_idx, batch_blks in enumerate(batches, start=1):
            if cancel_event is not None and cancel_event.is_set():
                was_cancelled = True
                break

            if callable(on_progress):
                on_progress(
                    f"Procesando lote Tipo C {b_idx}/{total_batches} ({len(batch_blks)} bloque(s))...",
                    b_idx - 1,
                    total_batches,
                )

            base_texts: list[str] = []
            masked_texts: list[str] = []
            cite_maps: list[dict[str, str]] = []
            is_lists: list[bool] = []
            budget_hints: list[str] = []

            for i_b, blk in enumerate(batch_blks, start=1):
                base_t = str(blk.get("humanized") or blk.get("original") or blk.get("text") or "").strip()
                base_t = _sanitize_output_block_text(base_t, role=str(blk.get("role", "parrafo")))
                base_texts.append(base_t)
                m_t, c_map = _protect_inline_citations(base_t)
                masked_texts.append(m_t)
                cite_maps.append(c_map)
                is_lists.append(str(blk.get("role", "")).lower() == "lista")
                t_ch = max(12, len(base_t))
                ln_cnt = max(1, int(blk.get("original_line_count") or 1))
                budget_hints.append(f"B{i_b}:{int(t_ch * 0.85)}-{int(t_ch * 1.15)}c/{ln_cnt}L")

            batch_words = sum(len(t.split()) for t in base_texts)
            num_pred = max(64, int(batch_words * 1.8) + 20) + (len(batch_blks) * 8 if len(batch_blks) > 1 else 0)
            dyn_ctx = _compute_dynamic_num_ctx(batch_words)

            cite_rule = " Conserva intactos [[CITA_1]], [[CITA_2]], etc." if any(cite_maps) else ""
            if clean_prot_terms:
                cite_rule += f" Conserva literalmente: {', '.join(clean_prot_terms[:8])}."

            if len(batch_blks) == 1:
                sys_p = (
                    f"Reescribe en español natural y claro respetando el presupuesto espacial ({budget_hints[0]})."
                    f"{short_person}{cite_rule} Devuelve solo el texto final."
                )
                user_p = masked_texts[0]
            else:
                sys_p = (
                    f"Reescribe en español natural y claro cada bloque respetando su presupuesto espacial ({', '.join(budget_hints)})."
                    f"{short_person}{cite_rule} Devuelve exactamente {len(batch_blks)} bloques separados por {BLOCK_SEPARATOR}, sin comentarios."
                )
                user_p = f"\n{BLOCK_SEPARATOR}\n".join(masked_texts)

            try:
                if callable(llm_caller):
                    raw_out, err, done_reason = llm_caller(
                        model_name=active_model,
                        system_prompt=sys_p,
                        user_prompt=user_p,
                        num_predict=num_pred,
                        temperature=temp_val,
                        timeout_sec=timeout_per_call,
                        max_retries=0,
                        num_ctx=dyn_ctx,
                    )
                else:
                    raw_out, err, done_reason = _call_ollama_strict(
                        model_name=active_model,
                        system_prompt=sys_p,
                        user_prompt=user_p,
                        num_predict=num_pred,
                        temperature=temp_val,
                        timeout_sec=timeout_per_call,
                        max_retries=0,
                        cancel_event=cancel_event,
                        session=pdf_http_session,
                        num_ctx=dyn_ctx,
                    )
                llm_calls_made += 1
            except Exception:
                raw_out, err, done_reason = None, "error_llamada", ""
                llm_calls_made += 1

            if not raw_out or not str(raw_out).strip():
                batches_failed += 1
                batches_processed += 1
                continue

            raw_s = str(raw_out).strip()
            if len(batch_blks) == 1:
                parts = [raw_s]
            else:
                parts = [p.strip() for p in re.split(r"<<<\s*BLOQUE\s*>>>", raw_s, flags=re.IGNORECASE) if p.strip()]
                if len(parts) != len(batch_blks):
                    alt = [p.strip() for p in re.split(r"\n\s*\n+", raw_s) if p.strip()]
                    parts = alt if len(alt) == len(batch_blks) else [""] * len(batch_blks)

            for loc_i, blk in enumerate(batch_blks):
                raw_part = parts[loc_i] if loc_i < len(parts) else ""
                base_t = base_texts[loc_i]
                if not raw_part:
                    continue
                cand = _clean_fast_block(raw_part, base_t, is_list=is_lists[loc_i])
                if apa7_mode:
                    cand = APA7_INFORMAL_FILLERS_RE.sub("", cand).strip()
                    cand = re.sub(r"\s{2,}", " ", cand)
                if clean_prot_terms and not _verify_protected_terms_present(base_t, cand, clean_prot_terms):
                    continue
                if cite_maps[loc_i]:
                    restored, cite_ok, _ = _restore_inline_citations(cand, cite_maps[loc_i])
                    if not cite_ok:
                        continue
                    cand = restored
                cand = _sanitize_output_block_text(cand, role=str(blk.get("role", "parrafo")))
                if not cand or _norm_compare(cand) == _norm_compare(base_t):
                    continue
                if _has_hallucinated_numbers_or_coords(base_t, cand):
                    continue
                if _looks_cut_off_or_incomplete(base_t, cand, hit_length_limit=(done_reason == "length")):
                    continue

                orig_w = max(1, len(base_t.split()))
                cand_w = len(cand.split())
                orig_ch = max(1, len(base_t))
                max_w_ok = max(orig_w + 8, int(orig_w * 1.45)) if orig_w <= 22 else max(orig_w + 4, int(orig_w * 1.20))
                max_ch_ok = (int(orig_ch * 1.45) + 32) if orig_w <= 22 else (int(orig_ch * 1.20) + 16)
                if cand_w < max(3, int(orig_w * 0.45)) or cand_w > max_w_ok or len(cand) > max_ch_ok:
                    continue

                blk["humanized"] = cand
                blk["texto_final"] = cand
                blk["text"] = cand
                blocks_modified += 1

            batches_processed += 1

        if callable(on_progress):
            on_progress(
                f"Lotes Tipo C completados: {batches_processed}/{total_batches} ({blocks_modified} bloque(s) listos).",
                batches_processed,
                total_batches,
            )
    finally:
        if pdf_http_session is not None:
            try:
                pdf_http_session.close()
            except Exception:
                pass

    return {
        "pages": out_pages,
        "doc_type": doc_type,
        "batches_total": total_batches,
        "batches_processed": batches_processed,
        "batches_failed": batches_failed,
        "blocks_eligible": total_eligible,
        "blocks_modified": blocks_modified,
        "micro_marks_cleaned": micro_cleaned,
        "llm_calls_made": llm_calls_made,
        "cancelled": was_cancelled,
        "batch_sizes": batch_sizes,
    }


# ==============================================================================
# v10.46 — Eliminador Final de Estética IA y Ensamblador Editorial C1/D1 (PyMuPDF)
# ==============================================================================
def strip_ai_aesthetic_artifacts(text: str, is_title: bool = False) -> str:
    """
    v10.46: Purga residual pre-ensamblado de etiquetas estructurales/prompt (`ZONA`, `REGLA DE ORO`,
    `PARTE`, `PÁGINA`, `BLOQUE`, `Ecuaciones en LaTeX`), pies robóticos (`Nombre Impreso:`,
    `Nombre del alumno:`, `Elaborado por:`, `Autor:`, `Presentado por:`) y caracteres invisibles/guiones
    largos sueltos, respetando siempre fórmulas matemáticas reales.
    """
    raw = str(text or "")
    if not raw.strip():
        return ""

    # 1. Eliminar caracteres Unicode invisibles y espacios exóticos siempre
    cleaned = _MICRO_ZERO_WIDTH_RE.sub("", raw)
    cleaned = _MICRO_EXOTIC_SPACE_RE.sub(" ", cleaned)

    # Respetar fórmulas matemáticas puras sin fugas estructurales
    is_pure_math = (
        ("=" in cleaned)
        and len(cleaned.split()) <= 12
        and bool(re.search(r"[0-9xyzXYZα-ωΑ-Ω∑∫√±≤≥≠]", cleaned))
        and not any(rx.search(cleaned) for _, rx in _MICRO_STRUCTURAL_PATTERNS)
    )
    if is_pure_math:
        return re.sub(r" {2,}", " ", cleaned).strip()

    # 2. Purgar etiquetas estructurales, pies robóticos y series tipo INFOGRAFÍA 01
    for _, rx in _MICRO_STRUCTURAL_PATTERNS:
        cleaned = rx.sub("", cleaned)
    cleaned = re.sub(r"(?i)(?:[•·|\-–—]\s*)?\bINFOGRAF[ÍI]A\s+\d+\s*[•·|:\-–—]?\s*", " ", cleaned)

    # 3. Normalizar guiones largos sueltos de IA en prosa
    cleaned = re.sub(r"\s*[—–]\s*", ": " if (is_title or len(cleaned) < 55) else ", ", cleaned)

    # 4. Reparar puntuación huérfana y residuos iniciales/finales
    cleaned = re.sub(r",\s*\.", ",", cleaned)
    cleaned = re.sub(r";\s*\.", ";", cleaned)
    cleaned = re.sub(r":\s*\.", ":", cleaned)
    cleaned = re.sub(r":\s*[\-–—]\s+", ": ", cleaned)
    cleaned = re.sub(r"^[\s•·|:\-–—.,;]+", "", cleaned)
    cleaned = re.sub(r"[•·|\s]+$", "", cleaned)
    if is_title:
        cleaned = re.sub(r"[:\-–—•·\s]+$", "", cleaned)

    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    if cleaned:
        cleaned = _capitalize_first_alpha(cleaned)
        cleaned = TextPostProcessor.sanitize_final_ai_micro_marks(cleaned, preserve_quotes=True).strip()
    return cleaned


def _resolve_template_ttf_pair(template_id: str = "C1") -> tuple[tuple[str, bytes | None], tuple[str, bytes | None]]:
    """
    Resuelve tipografía segura en Windows para plantillas C1/D1 sin fallar jamás.
    Prioriza `app/assets/fonts/cmunrm.ttf`/`cmunbx.ttf` para C1 si existen; si no,
    usa TTF nativos de Windows (`Constantia`/`Georgia` o `Segoe UI`/`Calibri`), con fallback `helv`/`hebo`.
    """
    app_fonts_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "assets", "fonts")
    tid = str(template_id or "C1").upper()

    if tid == "C1":
        candidates = [
            (os.path.join(app_fonts_dir, "cmunrm.ttf"), os.path.join(app_fonts_dir, "cmunbx.ttf")),
            (os.path.join(WINDOWS_FONTS_DIR, "constan.ttf"), os.path.join(WINDOWS_FONTS_DIR, "constanb.ttf")),
            (os.path.join(WINDOWS_FONTS_DIR, "georgia.ttf"), os.path.join(WINDOWS_FONTS_DIR, "georgiab.ttf")),
            (os.path.join(WINDOWS_FONTS_DIR, "segoeui.ttf"), os.path.join(WINDOWS_FONTS_DIR, "segoeuib.ttf")),
        ]
    else:
        candidates = [
            (os.path.join(WINDOWS_FONTS_DIR, "segoeui.ttf"), os.path.join(WINDOWS_FONTS_DIR, "segoeuib.ttf")),
            (os.path.join(WINDOWS_FONTS_DIR, "calibri.ttf"), os.path.join(WINDOWS_FONTS_DIR, "calibrib.ttf")),
            (os.path.join(WINDOWS_FONTS_DIR, "georgia.ttf"), os.path.join(WINDOWS_FONTS_DIR, "georgiab.ttf")),
        ]

    for reg_p, bold_p in candidates:
        if os.path.exists(reg_p):
            try:
                with open(reg_p, "rb") as f_r:
                    reg_buf = f_r.read()
                bold_buf = reg_buf
                if os.path.exists(bold_p):
                    with open(bold_p, "rb") as f_b:
                        bold_buf = f_b.read()
                return ("versa_tpl_reg", reg_buf), ("versa_tpl_bold", bold_buf)
            except Exception:
                continue

    return ("helv", None), ("hebo", None)


def _measure_and_fit_editorial_box(
    page,
    text: str,
    width: float,
    fontsize: float,
    fontname: str,
    lineheight: float = 1.24,
    max_height: float = 640.0,
) -> tuple[float, float]:
    """Calcula la altura exacta requerida y el tamaño de fuente seguro para `insert_textbox` sin desborde."""
    try:
        import pymupdf as fitz
    except ImportError:
        import fitz

    cur_sz = float(fontsize)
    min_sz = max(7.5, cur_sz - 2.5)

    while cur_sz >= min_sz:
        # Estimación inicial de líneas para probar alturas crecientes con precisión
        avg_char_w = max(3.5, cur_sz * 0.48)
        chars_per_line = max(12, int(width / avg_char_w))
        est_lines = sum(max(1, (len(ln) + chars_per_line - 1) // chars_per_line) for ln in (text.splitlines() or [text]))
        est_h = max(cur_sz * lineheight * 1.15, est_lines * cur_sz * lineheight + 6.0)

        h_try = min(max_height, est_h)
        while h_try <= max_height:
            tmp_shape = page.new_shape()
            rc = tmp_shape.insert_textbox(
                fitz.Rect(0, 0, width, h_try),
                text,
                fontsize=cur_sz,
                fontname=fontname,
                lineheight=lineheight,
            )
            if rc >= 0:
                used_h = max(cur_sz * lineheight + 2.0, h_try - float(rc) + 4.0)
                return round(min(max_height, used_h), 1), cur_sz
            h_try += max(14.0, cur_sz * lineheight * 1.5)
        cur_sz -= 0.5

    return round(min(max_height, 120.0), 1), min_sz


_FORBIDDEN_CLIP_TAG_RE = re.compile(
    r"(?i)(?:\bZONA\s+\d+\b|\bREGLA\s+DE\s+ORO\s*:?|\bNombre\s+Impreso\s*:?|\bEcuaciones\s+en\s+LaTeX\b)"
)
_ZONA_SECTION_HEADER_RE = re.compile(r"(?i)\bZONA\s+(\d+)\b")
_REBUILD_ANOMALOUS_CHAR_RE = re.compile(r"[¶¢\ufffd]|¡[a-zA-Z]=|\(;\)|\)\s*1\b")


def _whiten_formula_clip_png(png_bytes: bytes) -> bytes:
    """
    v10.50: Elimina fondos tintados/grisáceos de tarjeta y bordes horizontales Bento en recortes
    de fórmulas/bloques mixtos para fundirlos sin costuras sobre el fondo blanco `#FFFFFF`.
    """
    try:
        from PIL import Image
        import io as _io
        img = Image.open(_io.BytesIO(png_bytes)).convert("RGB")
        try:
            import numpy as np
            arr = np.array(img, dtype=np.int32)
            h, w, _ = arr.shape
            if h < 4 or w < 4:
                return png_bytes

            # 1. Muestrear esquinas para detectar fondo tintado de tarjeta (gris/celeste/rosa claro)
            corners = np.array([arr[0, 0], arr[0, w - 1], arr[h - 1, 0], arr[h - 1, w - 1]], dtype=np.int32)
            bg_ref = np.median(corners, axis=0)
            lum = (arr[:, :, 0] * 299 + arr[:, :, 1] * 587 + arr[:, :, 2] * 114) // 1000
            max_c = arr.max(axis=2)
            min_c = arr.min(axis=2)
            sat = max_c - min_c

            # v10.50c: Proteger estrictamente cualquier trazo oscuro/coloreado (lum < 220) para preservar ∅ y glifos finos
            dist_bg = np.abs(arr - bg_ref).sum(axis=2)
            is_bg = (
                (lum >= 220)
                & (
                    ((lum > 235) & (sat <= 30))
                    | ((min_c >= 224) & (lum >= 232))
                    | ((lum >= 226) & (dist_bg <= 28) & (bg_ref.mean() >= 222))
                )
            )
            arr[is_bg] = 255

            # 2. Eliminar líneas/bordes horizontales sólidos de tarjeta Bento pegados al borde superior/inferior
            non_white = (arr < 245).any(axis=2)
            band = min(16, max(4, h // 6))
            for y_row in list(range(0, band)) + list(range(max(band, h - band), h)):
                if non_white[y_row].mean() >= 0.72:
                    arr[y_row, :, :] = 255

            # 3. Eliminar bordes verticales laterales de tarjeta pegados al extremo izquierdo/derecho
            non_white = (arr < 245).any(axis=2)
            vband = min(10, max(3, w // 20))
            for x_col in list(range(0, vband)) + list(range(max(vband, w - vband), w)):
                if non_white[:, x_col].mean() >= 0.62:
                    arr[:, x_col, :] = 255

            # 4. Recorte limpio al contenido real con margen blanco de 3 px
            non_white = (arr < 245).any(axis=2)
            ys, xs = np.where(non_white)
            if len(ys) > 0 and len(xs) > 0:
                y0 = max(0, int(ys.min()) - 3)
                y1 = min(h, int(ys.max()) + 4)
                x0 = max(0, int(xs.min()) - 3)
                x1 = min(w, int(xs.max()) + 4)
                arr = arr[y0:y1, x0:x1, :]

            out_img = Image.fromarray(arr.astype("uint8"), mode="RGB")
        except Exception:
            out_img = img
        buf = _io.BytesIO()
        out_img.save(buf, format="PNG", optimize=True)
        return buf.getvalue()
    except Exception:
        return png_bytes


def _show_clean_clipped_region(dest_page, target_rect, src_doc, src_p_idx: int, clip_rect, kind: str = "chart") -> None:
    """
    v10.50 (Capa Limpia + Cero Parches de Fondo):
    - Para `chart`: conserva ejes, cuadrícula y colores vectoriales intactos con redacción de capa exterior.
    - Para `formula_zone` y `math_block`: renderiza a alta resolución (`zoom=3.0`) y purga fondos
      tintados/grisáceos y bordes de tarjeta Bento para fundir la fórmula sin costuras sobre `#FFFFFF`.
    """
    try:
        import pymupdf as fitz
    except ImportError:
        import fitz

    tmp_doc = fitz.open()
    try:
        tmp_doc.insert_pdf(src_doc, from_page=src_p_idx, to_page=src_p_idx)
        tp = tmp_doc[0]
        pr = tp.rect
        cr = fitz.Rect(clip_rect) & pr
        if cr.is_empty:
            return

        # 1. Redactar las 4 franjas exteriores a clip_rect para eliminar texto oculto en la capa del PDF
        outer_strips = [
            fitz.Rect(pr.x0, pr.y0, pr.x1, cr.y0),  # arriba
            fitz.Rect(pr.x0, cr.y1, pr.x1, pr.y1),  # abajo
            fitz.Rect(pr.x0, cr.y0, cr.x0, cr.y1),  # izquierda
            fitz.Rect(cr.x1, cr.y0, pr.x1, cr.y1),  # derecha
        ]
        added_any = False
        for sr in outer_strips:
            if not sr.is_empty and sr.width >= 0.5 and sr.height >= 0.5:
                tp.add_redact_annot(sr, fill=None)
                added_any = True

        # 2. Redactar etiquetas prohibidas que caigan dentro de clip_rect
        try:
            td = tp.get_text("dict", clip=cr) or {}
            for blk in td.get("blocks", []):
                if blk.get("type", 0) != 0:
                    continue
                for ln in blk.get("lines", []):
                    ln_txt = "".join(str(sp.get("text") or "") for sp in ln.get("spans", []))
                    if _FORBIDDEN_CLIP_TAG_RE.search(ln_txt):
                        lbb = ln.get("bbox")
                        if lbb and len(lbb) == 4:
                            lr = fitz.Rect([float(v) for v in lbb]) & pr
                            if not lr.is_empty:
                                tp.add_redact_annot(lr, fill=None)
                                added_any = True
        except Exception:
            pass

        if added_any:
            tp.apply_redactions(
                images=fitz.PDF_REDACT_IMAGE_NONE,
                graphics=fitz.PDF_REDACT_LINE_ART_NONE,
            )

        # 3. Para `formula_zone` y `math_block`, eliminar fondo tintado/bordes Bento a zoom=3.0 sobre #FFFFFF
        if kind in ("formula_zone", "math_block"):
            pix = None
            try:
                pix = tp.get_pixmap(clip=cr, matrix=fitz.Matrix(3.0, 3.0), alpha=False)
                clean_png = _whiten_formula_clip_png(pix.tobytes("png"))
                dest_page.insert_image(target_rect, stream=clean_png, keep_proportion=True)
            finally:
                if pix is not None:
                    del pix
        else:
            clip_txt = ""
            try:
                clip_txt = tp.get_text("text", clip=cr) or ""
            except Exception:
                clip_txt = ""
            if _REBUILD_ANOMALOUS_CHAR_RE.search(clip_txt):
                pix = None
                try:
                    pix = tp.get_pixmap(clip=cr, matrix=fitz.Matrix(2.5, 2.5), alpha=False)
                    dest_page.insert_image(target_rect, stream=pix.tobytes("png"), keep_proportion=True)
                finally:
                    if pix is not None:
                        del pix
            else:
                dest_page.show_pdf_page(target_rect, tmp_doc, 0, clip=cr)
    finally:
        tmp_doc.close()


def rebuild_infographic_with_template(
    source_pdf_bytes: bytes,
    pages_data: list[dict],
    preserved_regions: dict | None = None,
    template_id: str = "C1",
    output_pdf_path: str | None = None,
    clean_metadata: bool = True,
) -> dict:
    r"""
    v10.48: Ensamblador editorial puro con PyMuPDF (`fitz`, cero `fpdf2`):
      - Capa de texto 100% limpia antes de cada recorte (redacción exterior + etiquetas prohibidas + blindaje ToUnicode).
      - Bloques con `has_math_spans` / `is_math_encoding` preservados como recortes limpios (nunca texto plano deformado).
      - Barrera estricta por sección (`ZONA \d+` y columnas paralelas separadas) sincronizando `y_col_0 = y_col_1` al cierre.
      - Orden natural de lectura (`y0`, `x0`) y regla `keep_with_next` anti-huérfanos.
      - Auditoría automática de cero bloques perdidos (`missing_blocks_count`, `missing_block_ids`).
      - Limpieza obligatoria de metadatos (`0 Info + 0 XMP`) cuando `clean_metadata=True`.
    """
    import time as _time
    try:
        import pymupdf as fitz
    except ImportError:
        import fitz

    t0 = _time.perf_counter()
    tid = str(template_id or "C1").upper()
    if tid not in ("C1", "D1"):
        tid = "C1"

    (reg_alias, reg_buf), (bold_alias, bold_buf) = _resolve_template_ttf_pair(tid)
    page_w, page_h = 612.0, 792.0  # Carta editorial
    margin_x = 40.0
    margin_top = 32.0
    margin_bottom = 32.0
    usable_w = page_w - (2.0 * margin_x)  # 532 pt
    max_y = page_h - margin_bottom        # 752 pt
    col_gap = 16.0
    col_w = (usable_w - col_gap) * 0.5    # 258 pt
    col_x = [margin_x, margin_x + col_w + col_gap]

    bg_rgb = (1.0, 1.0, 1.0)              # Fondo blanco puro #FFFFFF (cero parches)
    rule_rgb = (0.796, 0.835, 0.882)      # #CBD5E1 regla horizontal fina 0.6 pt
    accent_rgb = (0.118, 0.227, 0.373) if tid == "C1" else (0.145, 0.388, 0.569)
    title_rgb = (0.059, 0.090, 0.165)
    body_rgb = (0.118, 0.161, 0.231)
    muted_rgb = (0.310, 0.365, 0.440)

    src_doc = fitz.open(stream=source_pdf_bytes, filetype="pdf")
    dest_doc = fitz.open()
    regions_placed = 0
    text_blocks_placed = 0
    orphan_headers_prevented = 0
    expected_useful_ids: set[str] = set()
    rendered_block_ids: set[str] = set()

    def _new_editorial_page():
        dp = dest_doc.new_page(width=page_w, height=page_h)
        if tid == "C1":
            sh = dp.new_shape()
            sh.draw_rect(fitz.Rect(0, 0, page_w, page_h))
            sh.finish(fill=bg_rgb, color=None)
            sh.commit()
        if reg_buf is not None:
            dp.insert_font(fontname=reg_alias, fontbuffer=reg_buf)
        if bold_buf is not None:
            dp.insert_font(fontname=bold_alias, fontbuffer=bold_buf)
        return dp

    def _estimate_item_box(dp, it: dict, width: float) -> tuple[float, float, float]:
        """v10.50: Escala coherente [0.85, 1.02] para fórmulas/bloques mixtos (solo reduce si excede col_w)."""
        if it["item_type"] == "region":
            reg = it["region"]
            cr = fitz.Rect([float(v) for v in reg["rect"]])
            if cr.is_empty or cr.width < 2.0 or cr.height < 2.0:
                return 0.0, 0.0, 0.0
            kind = str(reg.get("kind") or "chart")
            if kind == "math_block":
                # Escala tipográfica coherente acotada a [0.85, 1.02], reduciendo solo si excede ancho de columna
                base_sc = min(1.0, width / cr.width)
                sc = min(base_sc, 46.0 / cr.height) if cr.height > 46.0 else max(0.85, min(1.02, base_sc)) if width >= cr.width * 0.85 else base_sc
                return round(cr.height * sc + 5.0, 1), 0.0, round(cr.width * sc, 1)
            if kind == "formula_zone":
                base_sc = min(1.0, width / cr.width)
                sc = min(base_sc, 58.0 / cr.height) if cr.height > 58.0 else max(0.85, min(1.02, base_sc)) if width >= cr.width * 0.85 else base_sc
                return round(cr.height * sc + 6.0, 1), 0.0, round(cr.width * sc, 1)
            # chart
            max_rw = min(width, 258.0)
            max_rh = 168.0
            sc = min(max_rw / cr.width, max_rh / cr.height, 0.90)
            return round(cr.height * sc + 6.0, 1), 0.0, round(cr.width * sc, 1)
        txt = it["text"]
        is_sec_h = bool(it.get("is_section_header"))
        is_sub = bool(it.get("is_sub"))
        is_foot = txt.lower().startswith("fuentes:")
        fsz = 10.4 if is_sec_h else (9.1 if is_sub else (7.6 if is_foot else 8.4))
        fnm = bold_alias if (is_sec_h or is_sub) else reg_alias
        lh = 1.15 if (is_sec_h or is_sub) else 1.16
        bh, f_sz = _measure_and_fit_editorial_box(dp, txt, width, fsz, fnm, lineheight=lh)
        return round(bh + (3.0 if is_sec_h else 4.0), 1), f_sz, width

    try:
        reg_by_page = (preserved_regions or {}).get("pages") if isinstance(preserved_regions, dict) else {}
        if not isinstance(reg_by_page, dict):
            reg_by_page = {}

        dest_page = _new_editorial_page()
        cur_y = margin_top

        for p_idx, p_obj in enumerate(pages_data or []):
            p_num = int(p_obj.get("page", p_idx + 1) or (p_idx + 1))
            src_p_idx = max(0, min(len(src_doc) - 1, p_num - 1)) if len(src_doc) > 0 else 0
            p_regs = list(reg_by_page.get(p_num) or [])
            p_blocks = list(p_obj.get("blocks") or [])
            src_pw = float(p_obj.get("width") or (src_doc[src_p_idx].rect.width if len(src_doc) > 0 else 612.0))
            src_ph = float(p_obj.get("height") or (src_doc[src_p_idx].rect.height if len(src_doc) > 0 else 792.0))

            # Recolectar tokens de autor en cabecera para evitar pies duplicados
            header_author_tokens: set[str] = set()
            for b in p_blocks:
                raw_t = str(b.get("original") or b.get("text") or "").strip()
                bb = b.get("bbox") or [0, 0, 0, 0]
                if _HEADER_STUDENT_BADGE_RE.match(raw_t) and float(bb[1]) <= src_ph * 0.40:
                    name_part = _HEADER_STUDENT_BADGE_RE.sub("", raw_t).strip()
                    for tok in re.findall(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]{3,}", name_part.lower()):
                        header_author_tokens.add(tok)

            # 1. Detectar delimitadores de sección `ZONA \d+` y sub-secciones paralelas ANTES de limpiar prefijos
            zone_bands: list[tuple[float, int, float]] = []
            for b in p_blocks:
                orig_t = str(b.get("original") or b.get("text") or "").strip()
                m_z = _ZONA_SECTION_HEADER_RE.search(orig_t)
                if m_z:
                    bb = b.get("bbox") or [0, 0, 0, 0]
                    zone_bands.append((float(bb[1]) - 8.0, int(m_z.group(1)), float(bb[0])))
            zone_bands.sort(key=lambda tup: tup[0])

            # Detectar si alguna banda ZONA tiene un encabezado paralelo en la mitad derecha (ej. ZONA 3: izq vs der)
            parallel_right_zones: set[int] = set()
            for b in p_blocks:
                orig_t = str(b.get("original") or b.get("text") or "").strip()
                bb = b.get("bbox") or [0, 0, 0, 0]
                bx0, by0 = float(bb[0]), float(bb[1])
                if bx0 >= src_pw * 0.48:
                    for zy0, znum, _ in zone_bands:
                        if abs(by0 - (zy0 + 8.0)) <= 12.0 and not _ZONA_SECTION_HEADER_RE.search(orig_t):
                            alpha_only = re.sub(r"[^A-Za-zÁÉÍÓÚÜÑáéíóúüñ]", "", orig_t)
                            if len(alpha_only) >= 6 and orig_t == orig_t.upper():
                                parallel_right_zones.add(znum)

            # v10.50b: Detectar cualquier sub-encabezado en MAYÚSCULAS (>= 3 palabras, >= 14 letras) como barrera de sección
            def _is_uppercase_sub_barrier(txt_raw: str) -> bool:
                t_clean = re.sub(r"[:•·\-–—\s]+$", "", str(txt_raw or "").strip())
                if not t_clean or t_clean != t_clean.upper():
                    return False
                if re.search(r"\((?:SCD|SCI|SI)\)$", t_clean):
                    return False
                alpha_only = re.sub(r"[^A-Za-zÁÉÍÓÚÜÑáéíóúüñ]", "", t_clean)
                return len(alpha_only) >= 14 and len(t_clean.split()) >= 3

            sub_section_y_breaks: list[tuple[int, int, float]] = []
            for b in p_blocks:
                orig_t = str(b.get("original") or b.get("text") or "").strip()
                bb = b.get("bbox") or [0, 0, 0, 0]
                bx0, by0 = float(bb[0]), float(bb[1])
                if by0 <= src_ph * 0.14 or by0 >= src_ph * 0.93 or _ZONA_SECTION_HEADER_RE.search(orig_t):
                    continue
                if any(abs(by0 - (zy0 + 8.0)) <= 12.0 for zy0, _, _ in zone_bands):
                    continue
                if _is_uppercase_sub_barrier(orig_t):
                    sec_base = 0
                    for zy0, znum, _ in zone_bands:
                        if by0 >= zy0 - 12.0:
                            sec_base = znum
                    sub_base = 1 if (sec_base in parallel_right_zones and bx0 >= src_pw * 0.48) else 0
                    sub_section_y_breaks.append((sec_base, sub_base, by0 - 6.0))
            sub_section_y_breaks.sort(key=lambda t: (t[0], t[1], t[2]))

            def _assign_section_key(y_val: float, x_val: float) -> tuple[int, int, int]:
                sec = 0
                for zy0, znum, _ in zone_bands:
                    if y_val >= zy0 - 12.0:
                        sec = znum
                sub = 1 if (sec in parallel_right_zones and x_val >= src_pw * 0.48) else 0
                sub_part = 0
                for sb_sec, sb_sub, sb_y in sub_section_y_breaks:
                    if sec == sb_sec and sub == sb_sub and y_val >= sb_y:
                        sub_part += 1
                return (sec, sub, sub_part)

            active_regs = (
                p_regs
                if tid == "C1"
                else [r for r in p_regs if str(r.get("kind")) in ("image", "chart")]
            )
            reg_rects = [fitz.Rect([float(v) for v in r["rect"]]) for r in active_regs if r.get("rect")]

            header_items: list[dict] = []
            footer_items: list[dict] = []
            section_items: dict[tuple[int, int], list[dict]] = {}

            for reg in active_regs:
                rr = reg.get("rect")
                if not rr or len(rr) != 4:
                    continue
                ry0, rx0 = float(rr[1]), float(rr[0])
                sec_key = _assign_section_key(ry0, rx0)
                reg_clip_txt = ""
                try:
                    reg_clip_txt = src_doc[src_p_idx].get_text("text", clip=fitz.Rect([float(v) for v in rr])).strip()
                except Exception:
                    reg_clip_txt = ""
                section_items.setdefault(sec_key, []).append({
                    "item_type": "region",
                    "y0": ry0,
                    "x0": rx0,
                    "is_section_header": False,
                    "is_sub": False,
                    "text": reg_clip_txt,
                    "region": reg,
                    "src_p_idx": src_p_idx,
                    "covered_block_ids": [],
                })

            for blk in p_blocks:
                if not isinstance(blk, dict) or blk.get("remove_block"):
                    continue
                bid = str(blk.get("block_id") or blk.get("id") or "")
                raw_txt = str(blk.get("humanized") if blk.get("humanized") is not None else (blk.get("texto_final") or blk.get("original") or blk.get("text") or "")).strip()
                if not raw_txt:
                    continue
                orig_raw = str(blk.get("original") or raw_txt).strip()
                bb = blk.get("bbox") or [0.0, 0.0, 0.0, 0.0]
                bx0, by0, bx1, by1 = [float(v) for v in bb[:4]]

                # Omitir pies robóticos duplicados con el autor de cabecera
                if _ROBOTIC_AUTHOR_TAG_RE.search(orig_raw) and header_author_tokens:
                    rem_toks = set(re.findall(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]{3,}", _ROBOTIC_AUTHOR_TAG_RE.sub("", orig_raw).lower()))
                    if len(rem_toks & header_author_tokens) >= 2 and by0 >= src_ph * 0.50:
                        continue

                # Verificar si es una etiqueta prohibida pura (sin contenido útil al limpiar)
                is_zona_hdr = bool(_ZONA_SECTION_HEADER_RE.search(orig_raw))
                role = str(blk.get("role") or "parrafo").lower()
                is_sub = is_zona_hdr or role in ("titulo", "subtitulo") or (bool(blk.get("is_bold")) and len(raw_txt.split()) <= 10)
                clean_txt = strip_ai_aesthetic_artifacts(raw_txt, is_title=is_sub)
                if not clean_txt:
                    continue

                if bid:
                    expected_useful_ids.add(bid)

                # v10.49: Deduplicación estricta bloque vs. región (>= 70% del área contenida -> consumed_by_region)
                if tid == "C1" and reg_rects:
                    blk_r = fitz.Rect(bx0, by0, bx1, by1)
                    blk_area = max(1.0, float(blk_r.width * blk_r.height))
                    cx, cy = (bx0 + bx1) * 0.5, (by0 + by1) * 0.5
                    is_consumed = False
                    for rr in reg_rects:
                        inter = blk_r & rr
                        inter_ratio = (float(inter.width * inter.height) / blk_area) if (not inter.is_empty) else 0.0
                        if inter_ratio >= 0.70 or rr.contains(fitz.Point(cx, cy)):
                            is_consumed = True
                            break
                    if is_consumed:
                        blk["consumed_by_region"] = True
                        if bid:
                            rendered_block_ids.add(bid)
                        continue

                # v10.49: Suprimir micro-fracciones aisladas redundantes (< 45x35 pt) cuando ya existe
                # un bloque descriptivo completo ("Cumple ...") en la misma franja horizontal
                if (bx1 - bx0) < 48.0 and (by1 - by0) < 38.0 and len(orig_raw.split()) <= 4 and re.search(r"[abc][12]", orig_raw.lower()):
                    has_peer_desc = False
                    for other_b in p_blocks:
                        if other_b is blk:
                            continue
                        ob_t = str(other_b.get("original") or "").strip()
                        obb = other_b.get("bbox") or [0, 0, 0, 0]
                        if len(ob_t.split()) >= 5 and "cumple" in ob_t.lower() and abs(float(obb[1]) - by0) <= 28.0:
                            has_peer_desc = True
                            break
                    if has_peer_desc:
                        blk["consumed_by_region"] = True
                        if bid:
                            rendered_block_ids.add(bid)
                        continue

                is_header_band = by0 <= src_ph * 0.14 and (role in ("titulo", "subtitulo") or _HEADER_STUDENT_BADGE_RE.match(orig_raw) or len(clean_txt.split()) <= 16)
                is_footer_band = clean_txt.lower().startswith("fuentes:") or by0 >= src_ph * 0.93
                is_parallel_sec_hdr = (
                    _assign_section_key(by0, bx0)[1] == 1
                    and any(abs(by0 - (zy0 + 8.0)) <= 12.0 for zy0, _, _ in zone_bands)
                    and len(re.sub(r"[^A-Za-zÁÉÍÓÚÜÑáéíóúüñ]", "", orig_raw)) >= 6
                    and orig_raw == orig_raw.upper()
                )
                is_sub_section_hdr = (
                    (not is_header_band)
                    and (not is_footer_band)
                    and (not is_zona_hdr)
                    and (not is_parallel_sec_hdr)
                    and _is_uppercase_sub_barrier(orig_raw)
                )

                # v10.48: Cualquier bloque de cuerpo con `has_math_spans` o `is_math_encoding` (o símbolos corruptos)
                # se preserva limpiamente vía `_show_clean_clipped_region()` en lugar de texto plano deformado
                has_math_or_corrupt = (
                    (not is_header_band)
                    and (not is_footer_band)
                    and (not is_zona_hdr)
                    and (not is_parallel_sec_hdr)
                    and (
                        bool(blk.get("has_math_spans"))
                        or bool(blk.get("is_math_encoding"))
                        or bool(blk.get("has_anomalous_subst_chars"))
                        or bool(_REBUILD_ANOMALOUS_CHAR_RE.search(raw_txt))
                    )
                )

                if has_math_or_corrupt and (bx1 - bx0) >= 6.0 and (by1 - by0) >= 6.0:
                    sec_key = _assign_section_key(by0, bx0)
                    pad_r = (
                        max(0.0, bx0 - 2.0),
                        max(0.0, by0 - 2.0),
                        min(src_pw, bx1 + 2.0),
                        min(src_ph, by1 + 2.0),
                    )
                    is_math_title = bool(
                        (
                            re.match(r"^(?:\d+\.\s+|Coeficientes|Constantes|Inc.?[óo]gnitas|Notaci.?[óo]n|SECANTES|COINCIDENTES|PARALELAS)", orig_raw, flags=re.IGNORECASE)
                            or orig_raw.rstrip().endswith(":")
                        )
                        and len(orig_raw.split()) <= 7
                    )
                    section_items.setdefault(sec_key, []).append({
                        "item_type": "region",
                        "y0": by0,
                        "x0": bx0,
                        "is_section_header": False,
                        "is_sub": is_math_title,
                        "is_atomic_head": is_math_title,
                        "text": clean_txt,
                        "region": {"id": f"mb_{bid}", "kind": "math_block", "rect": pad_r},
                        "src_p_idx": src_p_idx,
                        "covered_block_ids": [bid] if bid else [],
                    })
                    continue

                is_atomic_head = bool(
                    is_sub
                    or re.match(r"^(?:\d+\.\s+|Coeficientes|Constantes|Inc[óo]gnitas|Notaci[óo]n|SECANTES|COINCIDENTES|PARALELAS)", clean_txt, flags=re.IGNORECASE)
                )
                item_d = {
                    "item_type": "text",
                    "block_id": bid,
                    "y0": by0,
                    "x0": bx0,
                    "role": role,
                    "is_bold": bool(blk.get("is_bold")),
                    "is_section_header": is_zona_hdr or is_parallel_sec_hdr or is_sub_section_hdr,
                    "is_sub": is_sub or is_parallel_sec_hdr or is_sub_section_hdr,
                    "is_atomic_head": is_atomic_head,
                    "text": clean_txt,
                }
                if is_header_band:
                    header_items.append(item_d)
                elif is_footer_band:
                    footer_items.append(item_d)
                else:
                    sec_key = _assign_section_key(by0, bx0)
                    section_items.setdefault(sec_key, []).append(item_d)

            # v10.50c: Recuperar bloques de fórmulas omitidos por la extracción (ej. m1 = m2, b1 ≠ b2 ⇒ ∅ bajo PARALELAS)
            try:
                covered_rects = list(reg_rects) + [
                    fitz.Rect([float(v) for v in b["bbox"][:4]])
                    for b in p_blocks
                    if isinstance(b, dict) and b.get("bbox") and len(b["bbox"]) == 4
                ]
                raw_td = src_doc[src_p_idx].get_text("dict") or {}
                for rb_i, rb in enumerate(raw_td.get("blocks", [])):
                    if rb.get("type", 0) != 0:
                        continue
                    rbb = rb.get("bbox")
                    if not rbb or len(rbb) != 4:
                        continue
                    rx0, ry0, rx1, ry1 = [float(v) for v in rbb[:4]]
                    if ry0 <= src_ph * 0.14 or ry0 >= src_ph * 0.93:
                        continue
                    r_rect = fitz.Rect(rx0, ry0, rx1, ry1)
                    r_area = max(1.0, float(r_rect.width * r_rect.height))
                    if r_rect.width < 18.0 or r_rect.height < 8.0:
                        continue
                    overlaps_existing = False
                    for cr_e in covered_rects:
                        inter = r_rect & cr_e
                        if not inter.is_empty and (float(inter.width * inter.height) / r_area) >= 0.25:
                            overlaps_existing = True
                            break
                    if overlaps_existing:
                        continue
                    raw_s_txt = " ".join(
                        "".join(str(sp.get("text") or "") for sp in ln.get("spans", []))
                        for ln in rb.get("lines", [])
                    ).strip()
                    has_cm_sp = any(
                        any(cm_p in str(sp.get("font") or "").lower() for cm_p in ("cmr", "cmmi", "cmsy", "cmex", "cmb"))
                        for ln in rb.get("lines", [])
                        for sp in ln.get("spans", [])
                    )
                    if (has_cm_sp or re.search(r"[=≠⇒∅∞]", raw_s_txt)) and len(raw_s_txt) >= 4:
                        sec_key = _assign_section_key(ry0, rx0)
                        pad_r = (
                            max(0.0, rx0 - 2.0),
                            max(0.0, ry0 - 2.0),
                            min(src_pw, rx1 + 2.0),
                            min(src_ph, ry1 + 2.0),
                        )
                        section_items.setdefault(sec_key, []).append({
                            "item_type": "region",
                            "y0": ry0,
                            "x0": rx0,
                            "is_section_header": False,
                            "is_sub": False,
                            "is_atomic_head": False,
                            "text": raw_s_txt,
                            "region": {"id": f"rec_mb_{src_p_idx}_{rb_i}", "kind": "math_block", "rect": pad_r},
                            "src_p_idx": src_p_idx,
                            "covered_block_ids": [],
                        })
                        covered_rects.append(r_rect)
            except Exception:
                pass

            header_items.sort(key=lambda it: (it["y0"], it["x0"]))
            footer_items.sort(key=lambda it: (it["y0"], it["x0"]))

            if p_idx > 0:
                dest_page = _new_editorial_page()
                cur_y = margin_top

            # 2. Banda de cabecera editorial limpia (cintillo de materia, título principal grande, subtítulo/alumno)
            if header_items:
                # Ordenar: título principal primero, luego subtítulo, y alumno discreto al final o arriba en pequeño
                for h_i, hi in enumerate(header_items):
                    h_txt = hi["text"]
                    is_student = bool(_HEADER_STUDENT_BADGE_RE.match(h_txt))
                    # Separar cintillo de materia en MAYÚSCULAS del título principal en capitalización mixta
                    m_ribbon = (
                        re.match(r"^([A-ZÁÉÍÓÚÜÑ0-9 ,.&/\-]{10,}?)\s+([A-ZÁÉÍÓÚÜÑ][a-záéíóúüñ].*)$", h_txt)
                        if (not is_student)
                        else None
                    )
                    if m_ribbon:
                        ribbon_txt = m_ribbon.group(1).strip(" •·|-–—:")
                        main_title_txt = m_ribbon.group(2).strip()
                        # Cintillo de materia (fuente chica gris)
                        rb_h, rb_sz = _measure_and_fit_editorial_box(dest_page, ribbon_txt, usable_w, 8.2, bold_alias, lineheight=1.12)
                        sh_rb = dest_page.new_shape()
                        sh_rb.insert_textbox(
                            fitz.Rect(margin_x, cur_y, margin_x + usable_w, cur_y + rb_h + 2.0),
                            ribbon_txt,
                            fontsize=rb_sz,
                            fontname=bold_alias,
                            color=muted_rgb,
                            lineheight=1.12,
                        )
                        sh_rb.commit()
                        cur_y += rb_h + 1.5
                        # Título principal (fuente grande negrita)
                        mt_h, mt_sz = _measure_and_fit_editorial_box(dest_page, main_title_txt, usable_w, 16.5, bold_alias, lineheight=1.12)
                        sh_mt = dest_page.new_shape()
                        sh_mt.insert_textbox(
                            fitz.Rect(margin_x, cur_y, margin_x + usable_w, cur_y + mt_h + 2.0),
                            main_title_txt,
                            fontsize=mt_sz,
                            fontname=bold_alias,
                            color=title_rgb,
                            lineheight=1.12,
                        )
                        sh_mt.commit()
                        cur_y += mt_h + 2.5
                    else:
                        is_main_t = (not is_student) and (hi["role"] == "titulo") and len(h_txt.split()) <= 7
                        fsz = 16.0 if is_main_t else (8.4 if is_student else 9.4)
                        fnm = bold_alias if is_main_t else reg_alias
                        clr = title_rgb if is_main_t else muted_rgb
                        box_h, fit_sz = _measure_and_fit_editorial_box(dest_page, h_txt, usable_w, fsz, fnm, lineheight=1.14)
                        sh = dest_page.new_shape()
                        sh.insert_textbox(
                            fitz.Rect(margin_x, cur_y, margin_x + usable_w, cur_y + box_h + 2.0),
                            h_txt,
                            fontsize=fit_sz,
                            fontname=fnm,
                            color=clr,
                            lineheight=1.14,
                        )
                        sh.commit()
                        cur_y += box_h + (2.5 if is_main_t else 1.5)
                    text_blocks_placed += 1
                    if hi.get("block_id"):
                        rendered_block_ids.add(hi["block_id"])

                rule_sh = dest_page.new_shape()
                rule_sh.draw_line(fitz.Point(margin_x, cur_y + 1.5), fitz.Point(margin_x + usable_w, cur_y + 1.5))
                rule_sh.finish(color=accent_rgb, width=1.0)
                rule_sh.commit()
                cur_y += 8.0

            # 3. Renderizado ESTRICTO sección por sección (barrera de sincronización `col_y = [cur_y, cur_y]`)
            for sec_key in sorted(section_items.keys()):
                s_list = section_items[sec_key]
                # Orden real de lectura: encabezado de sección primero, luego banda vertical (12 pt) y x0 (izq->der)
                s_list.sort(key=lambda it: (0 if it.get("is_section_header") else 1, round(it["y0"] / 12.0), round(it["x0"], 1)))

                sec_headers = [it for it in s_list if it.get("is_section_header")]
                sec_body = [it for it in s_list if not it.get("is_section_header")]

                # Regla keep_with_next para encabezado de sección
                if sec_headers:
                    hdr_it = sec_headers[0]
                    hdr_h, hdr_sz, _ = _estimate_item_box(dest_page, hdr_it, usable_w)
                    first_child_h = 24.0
                    if sec_body:
                        first_child_h, _, _ = _estimate_item_box(dest_page, sec_body[0], col_w)
                    if cur_y + hdr_h + min(first_child_h, 175.0) + 6.0 > max_y:
                        dest_page = _new_editorial_page()
                        cur_y = margin_top
                        orphan_headers_prevented += 1

                    sh = dest_page.new_shape()
                    sh.insert_textbox(
                        fitz.Rect(margin_x, cur_y, margin_x + usable_w, cur_y + hdr_h + 2.0),
                        hdr_it["text"],
                        fontsize=hdr_sz,
                        fontname=bold_alias,
                        color=accent_rgb,
                        lineheight=1.13,
                    )
                    sh.commit()
                    cur_y += hdr_h + 1.0
                    r_sh = dest_page.new_shape()
                    r_sh.draw_line(fitz.Point(margin_x, cur_y), fitz.Point(margin_x + usable_w, cur_y))
                    r_sh.finish(color=rule_rgb, width=0.6)
                    r_sh.commit()
                    cur_y += 6.0
                    text_blocks_placed += 1
                    if hdr_it.get("block_id"):
                        rendered_block_ids.add(hdr_it["block_id"])

                    for extra_h in sec_headers[1:]:
                        extra_h["is_section_header"] = False
                        extra_h["is_sub"] = True
                        sec_body.insert(0, extra_h)

                # v10.50: Agrupación atómica (`card_group`) por mínima distancia espacial (dx, dy)
                def _build_atomic_card_groups(items_list: list[dict]) -> list[list[dict]]:
                    used: set[int] = set()
                    groups: list[list[dict]] = []
                    n_it = len(items_list)
                    for i_it, it in enumerate(items_list):
                        if i_it in used:
                            continue
                        used.add(i_it)
                        grp = [it]
                        if it.get("is_atomic_head"):
                            # Buscar hijos espaciales más cercanos debajo (priorizando misma columna dx <= 80 pt)
                            cands: list[tuple[float, int, dict]] = []
                            for j_it in range(i_it + 1, n_it):
                                if j_it in used:
                                    continue
                                cand = items_list[j_it]
                                if cand.get("is_atomic_head"):
                                    continue
                                if cand["item_type"] == "region" and str((cand.get("region") or {}).get("kind")) == "chart":
                                    continue
                                dy = float(cand["y0"]) - float(it["y0"])
                                dx = abs(float(cand["x0"]) - float(it["x0"]))
                                if -4.0 <= dy <= 55.0 and dx <= 65.0:
                                    dist = (dx * 2.0) + max(0.0, dy)
                                    cands.append((dist, j_it, cand))
                            cands.sort(key=lambda t: t[0])
                            for _, j_best, c_best in cands[:1]:
                                used.add(j_best)
                                grp.append(c_best)
                        groups.append(grp)
                    # v10.50c: Anclar ecuación `Ax = b` suelta debajo del grupo `Notación Matricial:`
                    notacion_idx = None
                    axb_idx = None
                    for g_i, g_its in enumerate(groups):
                        g_head_txt = str(g_its[0].get("text") or "").lower().replace("\u00a0", " ")
                        g_compact = re.sub(r"\s+", "", g_head_txt)
                        if re.search(r"notaci.?[óo]n\s+matricial", g_head_txt):
                            notacion_idx = g_i
                        elif len(g_its) == 1 and ("ax=b" in g_compact) and ("matricial" not in g_compact) and len(g_compact) <= 12:
                            axb_idx = g_i
                    if notacion_idx is not None and axb_idx is not None and notacion_idx != axb_idx:
                        axb_item = groups[axb_idx][0]
                        groups[notacion_idx].append(axb_item)
                        groups.pop(axb_idx)
                    return groups

                card_groups = _build_atomic_card_groups(sec_body)
                sec_title_up = str(sec_headers[0]["text"]).upper() if sec_headers else ""
                is_sequential_section = any(kw in sec_title_up for kw in ("EJEMPLO", "PASO A PASO"))

                def _render_single_item(dp, it: dict, x_left: float, y_top: float, avail_w: float) -> float:
                    nonlocal regions_placed, text_blocks_placed
                    if it["item_type"] == "region":
                        reg = it["region"]
                        clip_r = fitz.Rect([float(v) for v in reg["rect"]])
                        if clip_r.is_empty or clip_r.width < 2.0 or clip_r.height < 2.0:
                            return y_top
                        box_h, _, draw_w = _estimate_item_box(dp, it, avail_w)
                        draw_h = max(6.0, box_h - 5.0)
                        kind = str(reg.get("kind") or "chart")
                        # Alinear fórmulas y bloques mixtos al mismo margen izquierdo que los párrafos
                        tx0 = x_left if kind in ("math_block", "formula_zone") else (x_left + max(0.0, (avail_w - draw_w) * 0.5))
                        target_r = fitz.Rect(tx0, y_top, tx0 + draw_w, y_top + draw_h)
                        _show_clean_clipped_region(dp, target_r, src_doc, it["src_p_idx"], clip_r, kind=kind)
                        regions_placed += 1
                        for cbid in (it.get("covered_block_ids") or []):
                            if cbid:
                                rendered_block_ids.add(cbid)
                        return y_top + draw_h + (5.0 if kind in ("math_block", "formula_zone") else 7.0)
                    box_h, fit_sz, _ = _estimate_item_box(dp, it, avail_w)
                    is_sub = bool(it.get("is_sub"))
                    fnm = bold_alias if is_sub else reg_alias
                    clr = accent_rgb if is_sub else body_rgb
                    lh = 1.15 if is_sub else 1.16
                    sh = dp.new_shape()
                    sh.insert_textbox(
                        fitz.Rect(x_left, y_top, x_left + avail_w, y_top + box_h + 2.0),
                        it["text"],
                        fontsize=fit_sz,
                        fontname=fnm,
                        color=clr,
                        lineheight=lh,
                    )
                    sh.commit()
                    text_blocks_placed += 1
                    if it.get("block_id"):
                        rendered_block_ids.add(it["block_id"])
                    return y_top + box_h + (1.5 if is_sub else 3.5)

                if is_sequential_section:
                    # v10.50b: Renderizar en 1 sola columna agrupando por banda horizontal (y0 ascendente)
                    # para que cada explicación salga pegada a su ecuación en orden estricto de paso
                    seq_bands: list[list[dict]] = []
                    flat_seq = [it for grp in card_groups for it in grp]
                    flat_seq.sort(key=lambda x: (round(x["y0"], 1), round(x["x0"], 1)))
                    for it in flat_seq:
                        if (
                            seq_bands
                            and abs(float(it["y0"]) - float(seq_bands[-1][0]["y0"])) <= 45.0
                        ):
                            seq_bands[-1].append(it)
                        else:
                            seq_bands.append([it])
                    for band_its in seq_bands:
                        # Dentro de cada paso: explicación en texto primero, luego su(s) ecuación(es) en orden vertical
                        band_its.sort(key=lambda x: (0 if x["item_type"] == "text" else 1, round(x["y0"], 1), round(x["x0"], 1)))
                        band_total_h = sum(_estimate_item_box(dest_page, bi, usable_w)[0] for bi in band_its) + 4.0
                        if cur_y + band_total_h > max_y:
                            dest_page = _new_editorial_page()
                            cur_y = margin_top
                        for b_idx, bi in enumerate(band_its):
                            cur_y = _render_single_item(dest_page, bi, margin_x, cur_y, usable_w)
                            if b_idx < len(band_its) - 1:
                                cur_y = max(margin_top, cur_y - 2.5)
                        cur_y += 2.0
                    cur_y += 3.0
                else:
                    # Barrera de entrada de sección: 2 columnas equilibradas con `card_group` indivisible
                    col_y = [cur_y, cur_y]
                    for grp in card_groups:
                        grp_h = sum(_estimate_item_box(dest_page, gi, col_w)[0] for gi in grp) + 3.0
                        c_idx = 0 if col_y[0] <= col_y[1] + 2.0 else 1
                        if col_y[c_idx] + grp_h > max_y:
                            other = 1 - c_idx
                            if col_y[other] + grp_h <= max_y:
                                c_idx = other
                            else:
                                dest_page = _new_editorial_page()
                                col_y = [margin_top, margin_top]
                                c_idx = 0
                                if grp[0].get("is_atomic_head"):
                                    orphan_headers_prevented += 1
                        y_cur_g = col_y[c_idx]
                        for gi in grp:
                            y_cur_g = _render_single_item(dest_page, gi, col_x[c_idx], y_cur_g, col_w)
                        col_y[c_idx] = y_cur_g + 4.0

                    # Barrera estricta de cierre de sección: sincronizar ambas columnas antes de la siguiente sección
                    cur_y = max(col_y[0], col_y[1]) + 9.0

            # 4. Pie de fuentes discreto al final con línea superior fina (#CBD5E1)
            if footer_items:
                if cur_y + 18.0 > max_y:
                    dest_page = _new_editorial_page()
                    cur_y = margin_top
                f_rule = dest_page.new_shape()
                f_rule.draw_line(fitz.Point(margin_x, cur_y), fitz.Point(margin_x + usable_w, cur_y))
                f_rule.finish(color=rule_rgb, width=0.6)
                f_rule.commit()
                cur_y += 6.0
            for fi in footer_items:
                fh, fsz, _ = _estimate_item_box(dest_page, fi, usable_w)
                if cur_y + fh > max_y:
                    dest_page = _new_editorial_page()
                    cur_y = margin_top
                sh = dest_page.new_shape()
                sh.insert_textbox(
                    fitz.Rect(margin_x, cur_y, margin_x + usable_w, cur_y + fh + 2.0),
                    fi["text"],
                    fontsize=fsz,
                    fontname=reg_alias,
                    color=muted_rgb,
                    lineheight=1.14,
                )
                sh.commit()
                cur_y += fh + 2.5
                text_blocks_placed += 1
                if fi.get("block_id"):
                    rendered_block_ids.add(fi["block_id"])

        # 5. Limpieza obligatoria de metadatos (0 Info + 0 XMP)
        if clean_metadata:
            dest_doc.set_metadata({
                "title": "",
                "author": "",
                "subject": "",
                "keywords": "",
                "creator": "",
                "producer": "",
                "creationDate": "",
                "modDate": "",
            })
            try:
                dest_doc.del_xml_metadata()
            except Exception:
                pass

        out_bytes = dest_doc.tobytes(garbage=3, deflate=True, clean=True)
        out_p_str = ""
        if output_pdf_path:
            out_p = Path(output_pdf_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_bytes(out_bytes)
            out_p_str = str(out_p)

        missing_ids = sorted(expected_useful_ids - rendered_block_ids)

        return {
            "success": True,
            "template_id": tid,
            "pdf_bytes": out_bytes,
            "output_path": out_p_str,
            "page_count": len(dest_doc),
            "regions_placed": regions_placed,
            "text_blocks_placed": text_blocks_placed,
            "orphan_headers_prevented": orphan_headers_prevented,
            "missing_blocks_count": len(missing_ids),
            "missing_block_ids": missing_ids,
            "metadata_cleaned": bool(clean_metadata),
            "elapsed_ms": round((_time.perf_counter() - t0) * 1000.0, 2),
        }
    finally:
        dest_doc.close()
        src_doc.close()
