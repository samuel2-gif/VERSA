import base64
import gc
import io
import os
import re
from pathlib import Path

from PIL import Image, ImageDraw
try:
    import pymupdf as fitz
except ImportError:
    import fitz

_FONT_BUFFER_CACHE: dict[str, bytes] = {}

_METRIC_TTF_CLASSES: dict[str, dict[str, list[str]]] = {
    "sans": {
        "R": ["segoeui.ttf", "calibri.ttf", "arial.ttf"],
        "B": ["segoeuib.ttf", "calibrib.ttf", "arialbd.ttf"],
        "I": ["segoeuii.ttf", "calibrii.ttf", "ariali.ttf"],
        "BI": ["segoeuiz.ttf", "calibriz.ttf", "arialbi.ttf"],
    },
    "serif": {
        "R": ["georgia.ttf", "constan.ttf", "times.ttf"],
        "B": ["georgiab.ttf", "constanb.ttf", "timesbd.ttf"],
        "I": ["georgiai.ttf", "constani.ttf", "timesi.ttf"],
        "BI": ["georgiaz.ttf", "constanz.ttf", "timesbi.ttf"],
    },
    "mono": {
        "R": ["consola.ttf", "cour.ttf"],
        "B": ["consolab.ttf", "courbd.ttf"],
        "I": ["consolai.ttf", "couri.ttf"],
        "BI": ["consolaz.ttf", "courbi.ttf"],
    },
}


def _get_cached_font_buffer(ttf_path: str | None) -> bytes | None:
    if not ttf_path or not os.path.exists(ttf_path):
        return None
    buf = _FONT_BUFFER_CACHE.get(ttf_path)
    if buf is None:
        try:
            with open(ttf_path, "rb") as f:
                buf = f.read()
            _FONT_BUFFER_CACHE[ttf_path] = buf
        except Exception:
            return None
    return buf


def _resolve_metric_font(
    font_style_class: str | None = "sans",
    is_bold: bool = False,
    is_italic: bool = False,
    font_family_override: str | dict | None = None,
) -> tuple[str | None, str]:
    """
    v10.42: Resuelve el archivo `.ttf` de Windows más cercano a `font_style_class` (sans/serif/mono)
    y peso (`is_bold`/`is_italic`), o respeta `font_family_override` si el usuario eligió una fuente manual.
    Devuelve `(ttf_path, font_alias)`.
    """
    if font_family_override is not None:
        reg_p, bold_p, _ = _resolve_ttf_paths(font_family_override)
        chosen = (bold_p if is_bold else reg_p) or reg_p
        alias = f"VMan_{'B' if is_bold else 'R'}"
        return chosen, alias

    cls_key = str(font_style_class or "sans").strip().lower()
    if cls_key not in _METRIC_TTF_CLASSES:
        cls_key = "sans"
    w_key = "BI" if (is_bold and is_italic) else ("B" if is_bold else ("I" if is_italic else "R"))
    spec = _METRIC_TTF_CLASSES[cls_key]
    for fname in spec.get(w_key, []) + spec.get("R", []) + ["arial.ttf"]:
        cand_p = os.path.join(WINDOWS_FONTS_DIR, fname)
        if os.path.exists(cand_p):
            return cand_p, f"VMet_{cls_key}_{w_key}"
    return None, "helv"

from .pdf_sanitizer import EMPTY_PDF_METADATA
from .pdf_builder import WINDOWS_FONTS_DIR, WINDOWS_TTF_MAP, _sanitize_output_block_text
from .typography_manager import TypographyManager


# Limpieza quirúrgica de prefijos robóticos de IA (sin residuos de separadores)
SURGICAL_AI_PREFIX_RE = re.compile(
    r"^\s*(?:ZONA\s+\d+|REGLA\s+DE\s+ORO|PARTE\s+\d+|P[ÁA]GINA\s+\d+|BLOQUE\s+\d+)\s*(?:[•:\-–—.,;]+\s*)?",
    flags=re.IGNORECASE,
)


def _strip_ai_prefix_and_capitalize(text: str) -> tuple[str, bool]:
    """
    Elimina prefijos robóticos (`ZONA N`, `REGLA DE ORO`, `PARTE N`, etc.),
    limpia cualquier separador sobrante al inicio (`:`, `-`, `,`, `.`, `•`, espacios)
    y capitaliza automáticamente la primera letra del texto restante.
    """
    if not text:
        return "", False
    s = str(text).strip()
    changed = False

    if SURGICAL_AI_PREFIX_RE.match(s):
        s = SURGICAL_AI_PREFIX_RE.sub("", s).strip()
        changed = True

    # Limpiar cualquier residuo de separador inicial (ej. `, resolver...` -> `resolver...`)
    s_clean = re.sub(r"^[\s•:\-–—.,;]+", "", s).strip()
    if s_clean != s:
        s = s_clean
        changed = True

    if not s:
        return "", changed

    # Capitalizar la primera letra alfabética (respetando signos iniciales como ¿ ¡ " «)
    if changed:
        for idx, ch in enumerate(s):
            if ch.isalpha():
                if ch.islower():
                    s = s[:idx] + ch.upper() + s[idx + 1:]
                break
    return s, changed


def _norm_compare(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip().lower()


def _resolve_ttf_paths(font_family: str | dict | None) -> tuple[str | None, str | None, str]:
    """
    Resuelve rutas `.ttf` reales en Windows para fuente normal y negrita.
    Acepta un dict de TypographyManager, un id/nombre de fuente (`"constantia"`, `"Georgia"`) o None.
    """
    if isinstance(font_family, dict):
        fid = str(font_family.get("id") or "constantia").strip().lower()
        label = str(font_family.get("name") or font_family.get("family") or fid)
    elif isinstance(font_family, str) and font_family.strip():
        fid = font_family.strip().lower().replace(" ", "_")
        label = font_family.strip()
    else:
        resolved = TypographyManager.resolve_font_for_pdf(commit_rotation=False)["font"]
        fid = str(resolved.get("id") or "constantia").strip().lower()
        label = str(resolved.get("name") or "Constantia")

    spec = WINDOWS_TTF_MAP.get(fid)
    if spec is None:
        for k, v in WINDOWS_TTF_MAP.items():
            if k in fid or fid in k:
                spec = v
                break
    if spec is None:
        spec = WINDOWS_TTF_MAP.get("constantia", WINDOWS_TTF_MAP["georgia"])

    fallback_chain = [
        spec,
        WINDOWS_TTF_MAP["segoe_ui"],
        {"R": "arial.ttf", "B": "arialbd.ttf", "I": "ariali.ttf"},
    ]
    for cand in fallback_chain:
        reg_p = os.path.join(WINDOWS_FONTS_DIR, cand["R"])
        if os.path.exists(reg_p):
            bold_p = os.path.join(WINDOWS_FONTS_DIR, cand.get("B", cand["R"]))
            return reg_p, (bold_p if os.path.exists(bold_p) else reg_p), label
    return None, None, "Helvetica"


def _extract_block_text_color(blk: dict) -> tuple[float, float, float]:
    col = blk.get("text_color_rgb")
    if isinstance(col, (tuple, list)) and len(col) == 3:
        try:
            r, g, b = float(col[0]), float(col[1]), float(col[2])
            if max(r, g, b) > 1.0:
                r, g, b = r / 255.0, g / 255.0, b / 255.0
            return (max(0.0, min(1.0, r)), max(0.0, min(1.0, g)), max(0.0, min(1.0, b)))
        except Exception:
            pass
    return (0.12, 0.12, 0.12)


def _map_align(align_str: str | None) -> int:
    a = str(align_str or "left").strip().lower()
    if a == "center":
        return fitz.TEXT_ALIGN_CENTER
    if a == "right":
        return fitz.TEXT_ALIGN_RIGHT
    if a == "justify":
        return fitz.TEXT_ALIGN_JUSTIFY
    return fitz.TEXT_ALIGN_LEFT


def _find_fitting_textbox_layout(
    page: fitz.Page,
    orig_rect: fitz.Rect,
    text: str,
    start_sz: float,
    font_name: str,
    color_rgb: tuple[float, float, float],
    align: int,
    page_r: fitz.Rect,
    all_page_rects: list[fitz.Rect],
    min_sz: float = 6.5,
    lineheight: float | None = None,
    original_line_count: int = 1,
) -> tuple[fitz.Rect | None, float, bool]:
    """
    v10.42: Calcula (en seco) el rectángulo y tamaño de fuente que garantizan `rc >= 0` en `insert_textbox`:
    1. Respeta `align` y `lineheight` fiel al original.
    2. Reduce `fontsize` en pasos de 0.5 pt hasta `min_sz` (6.5 pt).
    3. Anti-huecos: si sobra espacio vertical (`spare_h = rc > 3.0 pt`) en bloques de 1–4 líneas,
       centra verticalmente desplazando `y0` hacia abajo en `min(spare_h * 0.45, max_shift)`.
    4. Si aún no cabe, expande ligeramente `y1` solo si hay espacio libre sin invadir vecinos.
    """
    insert_r = fitz.Rect(
        max(page_r.x0, orig_rect.x0 - 1.0),
        max(page_r.y0, orig_rect.y0 - 1.0),
        min(page_r.x1, orig_rect.x1 + 2.5),
        min(page_r.y1, orig_rect.y1 + 3.0),
    )

    lh_kwargs = {}
    if isinstance(lineheight, (int, float)) and 0.90 <= float(lineheight) <= 2.20:
        lh_kwargs["lineheight"] = float(lineheight)

    def _apply_vertical_center(base_r: fitz.Rect, sz: float, spare_h: float) -> fitz.Rect:
        if spare_h <= 3.0 or int(original_line_count or 1) > 4:
            return base_r
        max_shift = max(0.0, (base_r.height - sz) * 0.45)
        shift_y = min(spare_h * 0.45, max_shift)
        if shift_y < 1.5:
            return base_r
        cand_r = fitz.Rect(base_r.x0, base_r.y0 + shift_y, base_r.x1, base_r.y1)
        if cand_r.height < sz:
            return base_r
        p_chk = page.new_shape()
        rc_chk = p_chk.insert_textbox(
            cand_r, text, fontsize=sz, fontname=font_name, color=color_rgb, align=align, **lh_kwargs
        )
        return cand_r if rc_chk >= 0 else base_r

    cur_sz = start_sz
    while cur_sz >= min_sz:
        probe = page.new_shape()
        rc = probe.insert_textbox(
            insert_r,
            text,
            fontsize=cur_sz,
            fontname=font_name,
            color=color_rgb,
            align=align,
            **lh_kwargs,
        )
        if rc >= 0:
            final_r = _apply_vertical_center(insert_r, cur_sz, float(rc))
            return final_r, cur_sz, True
        cur_sz = round(cur_sz - 0.5, 2)

    # Calcular límite inferior libre sin chocar con otro bloque debajo en la misma franja horizontal
    max_free_y1 = min(page_r.y1 - 4.0, insert_r.y1 + 24.0)
    for nr in all_page_rects:
        if nr == orig_rect or nr.is_empty:
            continue
        if nr.x1 > insert_r.x0 + 1.0 and nr.x0 < insert_r.x1 - 1.0 and nr.y0 >= orig_rect.y1 - 1.0:
            max_free_y1 = min(max_free_y1, nr.y0 - 2.0)

    if max_free_y1 > insert_r.y1 + 1.0:
        expanded_r = fitz.Rect(insert_r.x0, insert_r.y0, insert_r.x1, max_free_y1)
        cur_sz = min(start_sz, 9.5)
        while cur_sz >= min_sz:
            probe = page.new_shape()
            rc = probe.insert_textbox(
                expanded_r,
                text,
                fontsize=cur_sz,
                fontname=font_name,
                color=color_rgb,
                align=align,
                **lh_kwargs,
            )
            if rc >= 0:
                return expanded_r, cur_sz, True
            cur_sz = round(cur_sz - 0.5, 2)

    return None, 0.0, False


def replace_page_image_preserve_aspect(
    page: fitz.Page,
    xref: int,
    raw_image_bytes: bytes,
    mode: str = "contain",
) -> bool:
    """
    v10.42: Reemplaza una imagen raster por `xref` ajustando en memoria (con Pillow, sin EXIF)
    a la relación de aspecto del rectángulo destino para evitar estiramientos/deformaciones.
    """
    if not raw_image_bytes:
        return False
    try:
        rects = page.get_image_rects(int(xref))
    except Exception:
        rects = []
    try:
        with Image.open(io.BytesIO(raw_image_bytes)) as im_in:
            src = im_in.convert("RGBA")
        if rects and not rects[0].is_empty and rects[0].width > 4 and rects[0].height > 4:
            target_ratio = float(rects[0].width) / float(rects[0].height)
            sw, sh = src.size
            src_ratio = float(sw) / float(max(1, sh))
            if abs(src_ratio - target_ratio) > 0.03:
                if mode == "cover":
                    if src_ratio > target_ratio:
                        new_w = max(1, int(round(sh * target_ratio)))
                        left = (sw - new_w) // 2
                        src = src.crop((left, 0, left + new_w, sh))
                    else:
                        new_h = max(1, int(round(sw / target_ratio)))
                        top = (sh - new_h) // 2
                        src = src.crop((0, top, sw, top + new_h))
                else:
                    # contain sobre lienzo transparente RGBA con la relación exacta del destino
                    if src_ratio > target_ratio:
                        canvas_w = sw
                        canvas_h = max(1, int(round(sw / target_ratio)))
                    else:
                        canvas_h = sh
                        canvas_w = max(1, int(round(sh * target_ratio)))
                    canvas = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
                    canvas.paste(src, ((canvas_w - sw) // 2, (canvas_h - sh) // 2), src)
                    src = canvas
        out_buf = io.BytesIO()
        src.save(out_buf, format="PNG", optimize=True)
        page.replace_image(int(xref), stream=out_buf.getvalue())
        return True
    except Exception:
        try:
            page.replace_image(int(xref), stream=raw_image_bytes)
            return True
        except Exception:
            return False


def apply_surgical_edits_to_pdf(
    source_pdf_path: str,
    pages_data: list[dict],
    output_pdf_path: str,
    font_family: str | dict | None = None,
    clean_output_metadata: bool = True,
    page_style_overrides: dict[int, dict] | None = None,
    image_xref_replacements: dict[int, dict[int, bytes]] | None = None,
    on_progress=None,
) -> dict:
    """
    Motor Único de Edición Quirúrgica sobre el PDF Original (PyMuPDF / `fitz`):
    - Conserva al 100% los fondos, vectores, ilustraciones y composición del PDF original.
    - Regla de oro: si un bloque NO cambió, NO se toca en absoluto.
    - Redacción transparente (`fill=None` + `PDF_REDACT_IMAGE_NONE` + `PDF_REDACT_LINE_ART_NONE`):
      cero cuadros opacos sobre ilustraciones, degradados o líneas vectoriales.
    - Auto-ajuste estricto `rc >= 0` pre-verificado antes de redactar: si un bloque no cabe ni a
      6.5 pt en el espacio libre sin colisiones, se omite la edición y se conserva intacto el original.
    - Limpia metadatos estándar Info + XMP al guardar y libera todos los buffers al finalizar.
    """
    if not source_pdf_path or not os.path.exists(source_pdf_path):
        return {"success": False, "error": f"PDF original no encontrado: {source_pdf_path}"}
    if not pages_data:
        return {"success": False, "error": "No hay páginas o bloques para exportar."}

    reg_ttf, bold_ttf, font_label = _resolve_ttf_paths(font_family)
    # Cargar buffers TTF UNA sola vez por documento (cero lecturas repetidas en disco por bloque)
    reg_font_buf: bytes | None = None
    bold_font_buf: bytes | None = None
    try:
        if reg_ttf and os.path.exists(reg_ttf):
            reg_font_buf = Path(reg_ttf).read_bytes()
        if bold_ttf and os.path.exists(bold_ttf):
            bold_font_buf = reg_font_buf if bold_ttf == reg_ttf else Path(bold_ttf).read_bytes()
    except Exception:
        reg_font_buf = None
        bold_font_buf = None

    out_p = Path(output_pdf_path).resolve()
    os.makedirs(str(out_p.parent), exist_ok=True)

    pages_by_num: dict[int, dict] = {}
    for idx_p, p_obj in enumerate(pages_data):
        p_num = int(p_obj.get("page", idx_p + 1))
        pages_by_num[p_num] = p_obj

    blocks_touched = 0
    blocks_untouched = 0
    blocks_skipped_overflow = 0
    pages_touched = 0
    prefix_cleaned_count = 0

    src_bytes = Path(source_pdf_path).read_bytes()
    doc = fitz.open(stream=src_bytes, filetype="pdf")
    del src_bytes
    try:
        total_pages = len(doc)
        for p_idx in range(total_pages):
            page_num = p_idx + 1
            if callable(on_progress):
                on_progress(
                    f"Aplicando edición quirúrgica (página {page_num} de {total_pages})...",
                    0.10 + (0.65 * (page_num / float(max(1, total_pages)))),
                )

            p_obj = pages_by_num.get(page_num)
            if not p_obj:
                continue

            blocks = p_obj.get("blocks") or []
            edits_for_page: list[dict] = []
            page = doc[p_idx]
            page_r = page.rect

            # Reemplazo puntual de imágenes raster por xref (solo si el usuario lo solicitó en esa página)
            p_img_repl = (image_xref_replacements or {}).get(page_num) or {}
            if p_img_repl:
                valid_xrefs = {int(im[0]) for im in page.get_images(full=False)}
                for xr_id, img_bytes in p_img_repl.items():
                    if int(xr_id) in valid_xrefs and img_bytes:
                        replace_page_image_preserve_aspect(page, int(xr_id), img_bytes, mode="contain")

            p_style_ov = (page_style_overrides or {}).get(page_num) or {}
            ov_color_rgb = p_style_ov.get("text_color_rgb")
            ov_font_size = p_style_ov.get("font_size")

            for idx_b, blk in enumerate(blocks):
                orig = str(blk.get("original") or "").strip()
                is_remove_blk = bool(blk.get("remove_block"))
                hum = blk.get("humanized")
                if is_remove_blk:
                    candidate_raw = ""
                elif hum is not None and str(hum).strip():
                    candidate_raw = str(hum).strip()
                else:
                    candidate_raw = str(blk.get("texto_final") or blk.get("text") or orig).strip()

                # Limpieza quirúrgica de prefijos IA (`ZONA N`, `REGLA DE ORO`, `PARTE N`) + cero residuos + capitalización
                stripped_ai_prefix = False
                if candidate_raw and not is_remove_blk:
                    cleaned_pref, pref_changed = _strip_ai_prefix_and_capitalize(candidate_raw)
                    if pref_changed and cleaned_pref:
                        candidate_raw = cleaned_pref
                        stripped_ai_prefix = True

                # Regla de oro: si el bloque no cambió realmente, NO tocarlo
                if (not is_remove_blk) and (not candidate_raw or _norm_compare(candidate_raw) == _norm_compare(orig)):
                    blocks_untouched += 1
                    continue

                bbox = blk.get("bbox")
                if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
                    blocks_untouched += 1
                    continue
                rect = fitz.Rect([float(v) for v in bbox]) & page_r
                if rect.is_empty or rect.width < 4.0 or rect.height < 4.0:
                    blocks_untouched += 1
                    continue

                if is_remove_blk:
                    final_txt = ""
                else:
                    next_txt = None
                    if (idx_b + 1) < len(blocks):
                        nb = blocks[idx_b + 1]
                        next_txt = str(nb.get("humanized") or nb.get("texto_final") or nb.get("text") or nb.get("original") or "").strip()

                    role = str(blk.get("role", "parrafo")).lower()
                    final_txt = _sanitize_output_block_text(candidate_raw, role=role, next_block_text=next_txt)
                    if not final_txt or _norm_compare(final_txt) == _norm_compare(orig):
                        blocks_untouched += 1
                        continue

                if stripped_ai_prefix and (hum is None or _norm_compare(hum) == _norm_compare(orig)):
                    prefix_cleaned_count += 1

                # Aplicar overrides de estilo del usuario ÚNICAMENTE a bloques humanizados/editados
                eff_color = (
                    ov_color_rgb
                    if isinstance(ov_color_rgb, (tuple, list)) and len(ov_color_rgb) == 3
                    else _extract_block_text_color(blk)
                )
                eff_fontsize = (
                    float(ov_font_size)
                    if isinstance(ov_font_size, (int, float)) and float(ov_font_size) >= 6.5
                    else float(blk.get("font_size") or blk.get("max_font_size") or 11.0)
                )

                edits_for_page.append({
                    "rect": rect,
                    "text": final_txt,
                    "color_rgb": tuple(float(c) for c in eff_color),
                    "fontsize": eff_fontsize,
                    "is_bold": bool(blk.get("is_bold")),
                    "is_italic": bool(blk.get("is_italic")),
                    "font_style_class": str(blk.get("font_style_class") or "sans"),
                    "line_height_ratio": float(blk.get("line_height_ratio") or 1.15),
                    "original_line_count": int(blk.get("original_line_count") or 1),
                    "has_mixed_lead_bold": bool(blk.get("has_mixed_lead_bold", False)),
                    "align": _map_align(blk.get("align")),
                })

            if not edits_for_page:
                continue

            # Registrar fuentes métricas en caché para medir ajuste exacto antes de redactar
            registered_fonts: dict[str, bytes] = {}
            for ed in edits_for_page:
                ttf_p, alias = _resolve_metric_font(
                    font_style_class=ed["font_style_class"],
                    is_bold=ed["is_bold"],
                    is_italic=ed["is_italic"],
                    font_family_override=font_family,
                )
                fbuf = _get_cached_font_buffer(ttf_p)
                if fbuf is not None:
                    ed["font_alias"] = alias
                    registered_fonts[alias] = fbuf
                else:
                    ed["font_alias"] = "hebo" if ed["is_bold"] else "helv"
            for alias, fbuf in registered_fonts.items():
                page.insert_font(fontname=alias, fontbuffer=fbuf)

            all_page_rects = []
            for blk_other in blocks:
                bb_o = blk_other.get("bbox")
                if isinstance(bb_o, (list, tuple)) and len(bb_o) == 4:
                    all_page_rects.append(fitz.Rect([float(v) for v in bb_o]))

            # 1. Pre-verificación estricta de auto-ajuste (rc >= 0) con lineheight y anti-huecos
            fitting_edits: list[dict] = []
            for ed in edits_for_page:
                font_name = ed["font_alias"]
                start_sz = max(7.0, min(48.0, float(ed["fontsize"])))
                if not ed["text"]:
                    ed["fit_rect"] = ed["rect"]
                    ed["fit_sz"] = start_sz
                    ed["font_name"] = font_name
                    fitting_edits.append(ed)
                    continue
                fit_rect, fit_sz, fits_ok = _find_fitting_textbox_layout(
                    page=page,
                    orig_rect=ed["rect"],
                    text=ed["text"],
                    start_sz=start_sz,
                    font_name=font_name,
                    color_rgb=ed["color_rgb"],
                    align=ed["align"],
                    page_r=page_r,
                    all_page_rects=all_page_rects,
                    min_sz=6.5,
                    lineheight=ed["line_height_ratio"],
                    original_line_count=ed["original_line_count"],
                )
                if not fits_ok or fit_rect is None:
                    blocks_skipped_overflow += 1
                    blocks_untouched += 1
                    continue
                ed["font_name"] = font_name
                ed["fit_rect"] = fit_rect
                ed["fit_sz"] = fit_sz
                fitting_edits.append(ed)

            if not fitting_edits:
                edits_for_page.clear()
                continue

            pages_touched += 1

            # 2. Redacción transparente (fill=None) con padding 0.0 pt (máx. +0.3 pt si no traslapa vecinos)
            #    Garantiza que ningún bloque protegido o adyacente sea recortado.
            for ed in fitting_edits:
                r = ed["rect"]
                cand_pad = fitz.Rect(
                    max(page_r.x0, r.x0 - 0.3),
                    max(page_r.y0, r.y0 - 0.3),
                    min(page_r.x1, r.x1 + 0.3),
                    min(page_r.y1, r.y1 + 0.3),
                )
                has_neighbor_overlap = any(
                    (nr != r and not nr.is_empty and cand_pad.intersects(nr))
                    for nr in all_page_rects
                )
                if has_neighbor_overlap:
                    x0, y0, x1, y1 = r.x0, r.y0, r.x1, r.y1
                    for nr in all_page_rects:
                        if nr == r or nr.is_empty:
                            continue
                        cur_r = fitz.Rect(x0, y0, x1, y1)
                        if not cur_r.intersects(nr):
                            continue
                        if nr.y1 <= r.y0 + 2.0:
                            y0 = max(y0, nr.y1 + 0.5)
                        elif nr.y0 >= r.y1 - 2.0:
                            y1 = min(y1, nr.y0 - 0.5)
                        if nr.x1 <= r.x0 + 2.0:
                            x0 = max(x0, nr.x1 + 0.5)
                        elif nr.x0 >= r.x1 - 2.0:
                            x1 = min(x1, nr.x0 - 0.5)
                    redact_r = fitz.Rect(x0, y0, x1, y1) & page_r
                else:
                    redact_r = cand_pad & page_r

                if not redact_r.is_empty and redact_r.width >= 2.0 and redact_r.height >= 2.0:
                    page.add_redact_annot(redact_r, fill=None)

            page.apply_redactions(
                images=fitz.PDF_REDACT_IMAGE_NONE,
                graphics=fitz.PDF_REDACT_LINE_ART_NONE,
            )

            # Re-asegurar fuentes registradas tras apply_redactions
            for alias, fbuf in registered_fonts.items():
                page.insert_font(fontname=alias, fontbuffer=fbuf)

            # 3. Inserción garantizada con rc >= 0 (cero cortes de palabras + lineheight fiel)
            for ed in fitting_edits:
                if not ed["text"]:
                    blocks_touched += 1
                    continue
                shape = page.new_shape()
                lh_kw = (
                    {"lineheight": float(ed["line_height_ratio"])}
                    if 0.90 <= float(ed.get("line_height_ratio", 1.15)) <= 2.20
                    else {}
                )
                rc = shape.insert_textbox(
                    ed["fit_rect"],
                    ed["text"],
                    fontsize=ed["fit_sz"],
                    fontname=ed["font_name"],
                    color=ed["color_rgb"],
                    align=ed["align"],
                    **lh_kw,
                )
                if rc >= 0:
                    shape.commit()
                    blocks_touched += 1
                else:
                    blocks_skipped_overflow += 1
                    blocks_untouched += 1

            edits_for_page.clear()

        if clean_output_metadata:
            if callable(on_progress):
                on_progress("Limpiando metadatos finales (Info + XMP)...", 0.85)
            doc.set_metadata(dict(EMPTY_PDF_METADATA))
            try:
                doc.del_xml_metadata()
            except Exception:
                pass
            sanitize_msg = "PDF sanitizado (0 metadatos Info + 0 XMP)."
        else:
            sanitize_msg = "Sanitización de salida desactivada."

        if callable(on_progress):
            on_progress("Guardando archivo final...", 0.94)
        doc.save(str(out_p), garbage=3, deflate=True, clean=True)
        page_count_out = len(doc)
    finally:
        doc.close()
        del reg_font_buf
        del bold_font_buf
        pages_by_num.clear()
        gc.collect()

    return {
        "success": True,
        "format": "pdf_surgical",
        "output_path": str(out_p),
        "renderer": "PyMuPDF (Edición Quirúrgica sobre PDF Original)",
        "font_used": font_label,
        "pages": page_count_out,
        "pages_touched": pages_touched,
        "blocks_touched": blocks_touched,
        "blocks_untouched": blocks_untouched,
        "blocks_skipped_overflow": blocks_skipped_overflow,
        "prefix_cleaned_count": prefix_cleaned_count,
        "transparent_redaction": True,
        "sanitize_message": sanitize_msg,
    }



def evaluate_block_fit(
    block_dict: dict,
    candidate_text: str,
    font_family: str | dict | None = None,
) -> dict:
    """
    v10.41: Mide en memoria (sin escribir en disco) si `candidate_text` cabe dentro del `bbox`
    real de `block_dict` reutilizando la misma geometría de `_find_fitting_textbox_layout()`.
    Devuelve:
      - fits: bool
      - status: "exact" | "shrink" | "overflow"
      - original_fontsize / fitted_fontsize / delta_pt
      - occupancy_pct: int
      - label: str legible para la UI
    """
    blk = block_dict if isinstance(block_dict, dict) else {}
    bbox = blk.get("bbox")
    cand = str(candidate_text or "").strip()
    orig = str(blk.get("original") or blk.get("text") or "").strip()
    orig_sz = round(max(6.5, float(blk.get("font_size") or 10.5)), 2)

    if not cand:
        return {
            "fits": True,
            "status": "exact",
            "original_fontsize": orig_sz,
            "fitted_fontsize": orig_sz,
            "delta_pt": 0.0,
            "occupancy_pct": 0,
            "label": "0% caja · Vacío (se omitirá texto)",
        }

    if not bbox or len(bbox) != 4:
        ratio = int(round((len(cand) / float(max(1, len(orig)))) * 95.0)) if orig else 85
        return {
            "fits": True,
            "status": "exact",
            "original_fontsize": orig_sz,
            "fitted_fontsize": orig_sz,
            "delta_pt": 0.0,
            "occupancy_pct": max(10, min(100, ratio)),
            "label": f"{max(10, min(100, ratio))}% caja · Cabe exacto",
        }

    orig_rect = fitz.Rect(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
    if orig_rect.is_empty or orig_rect.width <= 2.0 or orig_rect.height <= 2.0:
        return {
            "fits": False,
            "status": "overflow",
            "original_fontsize": orig_sz,
            "fitted_fontsize": 0.0,
            "delta_pt": -orig_sz,
            "occupancy_pct": 150,
            "label": "150% · Desborde: acorta el texto",
        }

    is_bold = bool(blk.get("is_bold", False))
    color_rgb = _extract_block_text_color(blk)
    align = _map_align(blk.get("align"))
    ttf_info = _resolve_ttf_paths(font_family)
    reg_ttf = ttf_info[0] if len(ttf_info) > 0 else None
    bold_ttf = ttf_info[1] if len(ttf_info) > 1 else None

    doc = fitz.open()
    try:
        pw = max(612.0, orig_rect.x1 + 40.0)
        ph = max(792.0, orig_rect.y1 + 40.0)
        page = doc.new_page(width=pw, height=ph)
        font_name = "helv"
        ttf_to_use = (bold_ttf if is_bold else reg_ttf) or reg_ttf
        if ttf_to_use and os.path.exists(ttf_to_use):
            try:
                page.insert_font(fontname="vfit", fontfile=ttf_to_use)
                font_name = "vfit"
            except Exception:
                font_name = "hebo" if is_bold else "helv"
        elif is_bold:
            font_name = "hebo"

        # Medir estrictamente contra el bbox original (sin expansión arbitraria hacia abajo)
        fit_r, fit_sz, fits_ok = _find_fitting_textbox_layout(
            page=page,
            orig_rect=orig_rect,
            text=cand,
            start_sz=orig_sz,
            font_name=font_name,
            color_rgb=color_rgb,
            align=align,
            page_r=fitz.Rect(0.0, 0.0, pw, orig_rect.y1 + 3.0),
            all_page_rects=[],
            min_sz=6.5,
        )
    finally:
        doc.close()

    len_ratio = (len(cand) / float(max(1, len(orig)))) if orig else 1.0
    if fits_ok:
        delta_pt = round(float(fit_sz) - float(orig_sz), 2)
        if abs(delta_pt) < 0.05:
            occ = max(12, min(99, int(round(len_ratio * 92.0))))
            return {
                "fits": True,
                "status": "exact",
                "original_fontsize": orig_sz,
                "fitted_fontsize": orig_sz,
                "delta_pt": 0.0,
                "occupancy_pct": occ,
                "label": f"{occ}% caja · Cabe exacto",
            }
        occ = max(101, int(round(max(len_ratio * 100.0, 100.0 + abs(delta_pt) * 12.0))))
        return {
            "fits": True,
            "status": "shrink",
            "original_fontsize": orig_sz,
            "fitted_fontsize": float(fit_sz),
            "delta_pt": delta_pt,
            "occupancy_pct": occ,
            "label": f"{occ}% · Ajustará {delta_pt:+.1f} pt",
        }

    occ = max(120, int(round(max(len_ratio * 105.0, 125.0))))
    return {
        "fits": False,
        "status": "overflow",
        "original_fontsize": orig_sz,
        "fitted_fontsize": 0.0,
        "delta_pt": round(6.5 - orig_sz, 2),
        "occupancy_pct": occ,
        "label": f"{occ}% · Desborde: acorta el texto",
    }



def render_single_page_surgical_image(
    source_pdf_bytes: bytes,
    page_dict: dict,
    zoom: float = 1.0,
    font_family: str | dict | None = None,
    page_style_override: dict | None = None,
    image_xref_replacements: dict[int, bytes] | None = None,
) -> tuple[bytes, tuple[float, float]]:
    """
    v10.43 (Capa 1 — Render base cacheable):
    Aplica las ediciones quirúrgicas únicamente a la página activa en memoria (sin escribir en disco)
    y devuelve `(png_bytes, (page_w_pt, page_h_pt))` para cachearse por página.
    """
    if not source_pdf_bytes or not isinstance(page_dict, dict):
        return b"", (0.0, 0.0)
    page_num = max(1, int(page_dict.get("page", 1) or 1))
    p_idx = page_num - 1

    src_doc = None
    tmp_doc = None
    pix = None
    try:
        src_doc = fitz.open(stream=source_pdf_bytes, filetype="pdf")
        if p_idx < 0 or p_idx >= len(src_doc):
            return b"", (0.0, 0.0)
        tmp_doc = fitz.open()
        tmp_doc.insert_pdf(src_doc, from_page=p_idx, to_page=p_idx)
        page = tmp_doc[0]
        page_r = page.rect
        page_dims = (float(page_r.width), float(page_r.height))

        if image_xref_replacements:
            valid_xrefs = {int(im[0]) for im in page.get_images(full=False)}
            for xr_id, img_bytes in image_xref_replacements.items():
                if int(xr_id) in valid_xrefs and img_bytes:
                    replace_page_image_preserve_aspect(page, int(xr_id), img_bytes, mode="contain")

        blocks = page_dict.get("blocks") or []
        p_ov = page_style_override if isinstance(page_style_override, dict) else {}
        ov_color_rgb = p_ov.get("text_color_rgb")
        ov_font_size = p_ov.get("font_size")

        all_page_rects: list[fitz.Rect] = []
        for blk_o in blocks:
            bb_o = blk_o.get("bbox")
            if isinstance(bb_o, (list, tuple)) and len(bb_o) == 4:
                all_page_rects.append(fitz.Rect([float(v) for v in bb_o]))

        edits_for_page: list[dict] = []
        for blk in blocks:
            orig = str(blk.get("original") or "").strip()
            hum = blk.get("humanized")
            if hum is None:
                continue
            cand_raw = str(hum).strip()
            if _norm_compare(cand_raw) == _norm_compare(orig):
                continue

            bbox = blk.get("bbox")
            if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
                continue
            rect = fitz.Rect([float(v) for v in bbox]) & page_r
            if rect.is_empty or rect.width < 4.0 or rect.height < 4.0:
                continue

            eff_color = (
                ov_color_rgb
                if isinstance(ov_color_rgb, (tuple, list)) and len(ov_color_rgb) == 3
                else _extract_block_text_color(blk)
            )
            eff_fontsize = (
                float(ov_font_size)
                if isinstance(ov_font_size, (int, float)) and float(ov_font_size) >= 6.5
                else float(blk.get("font_size") or blk.get("max_font_size") or 11.0)
            )
            edits_for_page.append({
                "rect": rect,
                "text": cand_raw,
                "color_rgb": tuple(float(c) for c in eff_color),
                "fontsize": eff_fontsize,
                "is_bold": bool(blk.get("is_bold")),
                "is_italic": bool(blk.get("is_italic")),
                "font_style_class": str(blk.get("font_style_class") or "sans"),
                "line_height_ratio": float(blk.get("line_height_ratio") or 1.15),
                "original_line_count": int(blk.get("original_line_count") or 1),
                "align": _map_align(blk.get("align")),
            })

        if edits_for_page:
            registered_fonts: dict[str, bytes] = {}
            for ed in edits_for_page:
                ttf_p, alias = _resolve_metric_font(
                    font_style_class=ed["font_style_class"],
                    is_bold=ed["is_bold"],
                    is_italic=ed["is_italic"],
                    font_family_override=font_family,
                )
                fbuf = _get_cached_font_buffer(ttf_p)
                if fbuf is not None:
                    ed["font_alias"] = alias
                    registered_fonts[alias] = fbuf
                else:
                    ed["font_alias"] = "hebo" if ed["is_bold"] else "helv"
            for alias, fbuf in registered_fonts.items():
                page.insert_font(fontname=alias, fontbuffer=fbuf)

            fitting_edits: list[dict] = []
            for ed in edits_for_page:
                if not ed["text"]:
                    ed["fit_rect"] = ed["rect"]
                    ed["fit_sz"] = ed["fontsize"]
                    ed["font_name"] = ed["font_alias"]
                    fitting_edits.append(ed)
                    continue
                fit_rect, fit_sz, fits_ok = _find_fitting_textbox_layout(
                    page=page,
                    orig_rect=ed["rect"],
                    text=ed["text"],
                    start_sz=max(7.0, min(48.0, float(ed["fontsize"]))),
                    font_name=ed["font_alias"],
                    color_rgb=ed["color_rgb"],
                    align=ed["align"],
                    page_r=page_r,
                    all_page_rects=all_page_rects,
                    min_sz=6.5,
                    lineheight=ed["line_height_ratio"],
                    original_line_count=ed["original_line_count"],
                )
                if fits_ok and fit_rect is not None:
                    ed["fit_rect"] = fit_rect
                    ed["fit_sz"] = fit_sz
                    ed["font_name"] = ed["font_alias"]
                    fitting_edits.append(ed)

            if fitting_edits:
                for ed in fitting_edits:
                    r = ed["rect"]
                    cand_pad = fitz.Rect(
                        max(page_r.x0, r.x0 - 0.3),
                        max(page_r.y0, r.y0 - 0.3),
                        min(page_r.x1, r.x1 + 0.3),
                        min(page_r.y1, r.y1 + 0.3),
                    )
                    redact_r = cand_pad & page_r
                    if not redact_r.is_empty and redact_r.width >= 2.0 and redact_r.height >= 2.0:
                        page.add_redact_annot(redact_r, fill=None)
                page.apply_redactions(
                    images=fitz.PDF_REDACT_IMAGE_NONE,
                    graphics=fitz.PDF_REDACT_LINE_ART_NONE,
                )
                for alias, fbuf in registered_fonts.items():
                    page.insert_font(fontname=alias, fontbuffer=fbuf)
                for ed in fitting_edits:
                    if not ed["text"]:
                        continue
                    shape = page.new_shape()
                    lh_kw = (
                        {"lineheight": float(ed["line_height_ratio"])}
                        if 0.90 <= float(ed.get("line_height_ratio", 1.15)) <= 2.20
                        else {}
                    )
                    rc = shape.insert_textbox(
                        ed["fit_rect"],
                        ed["text"],
                        fontsize=ed["fit_sz"],
                        fontname=ed["font_name"],
                        color=ed["color_rgb"],
                        align=ed["align"],
                        **lh_kw,
                    )
                    if rc >= 0:
                        shape.commit()

        mat = fitz.Matrix(float(zoom or 1.0), float(zoom or 1.0))
        pix = page.get_pixmap(matrix=mat, alpha=False)
        return pix.tobytes("png"), page_dims
    except Exception:
        return b"", (0.0, 0.0)
    finally:
        pix = None
        if tmp_doc is not None:
            try:
                tmp_doc.close()
            except Exception:
                pass
        if src_doc is not None:
            try:
                src_doc.close()
            except Exception:
                pass


_DECODED_PREVIEW_CACHE: dict[int, Image.Image] = {}


def draw_active_bbox_overlay_b64(
    base_png_bytes: bytes,
    page_dims_pt: tuple[float, float],
    active_block_bbox: list[float] | tuple[float, ...] | None = None,
) -> str:
    """
    v10.43 (Capa 2 — Overlay instantáneo con Pillow, ~15–25 ms sin abrir PyMuPDF):
    Si `active_block_bbox` es None, devuelve directamente base64 de la imagen cacheada.
    Si hay caja activa, copia el RGB decodificado en caché, dibuja el marco naranja (#E86A33)
    y codifica en JPEG rápido.
    """
    if not base_png_bytes:
        return ""
    if not active_block_bbox or len(active_block_bbox) != 4:
        return base64.b64encode(base_png_bytes).decode("ascii")

    pw_pt, ph_pt = float(page_dims_pt[0] or 0.0), float(page_dims_pt[1] or 0.0)
    if pw_pt <= 1.0 or ph_pt <= 1.0:
        return base64.b64encode(base_png_bytes).decode("ascii")

    try:
        cache_k = id(base_png_bytes)
        base_rgb = _DECODED_PREVIEW_CACHE.get(cache_k)
        if base_rgb is None:
            with Image.open(io.BytesIO(base_png_bytes)) as im_base:
                base_rgb = im_base.convert("RGB")
            if len(_DECODED_PREVIEW_CACHE) >= 4:
                _DECODED_PREVIEW_CACHE.clear()
            _DECODED_PREVIEW_CACHE[cache_k] = base_rgb
        rgb = base_rgb.copy()
        iw, ih = rgb.size
        sx = iw / pw_pt
        sy = ih / ph_pt
        x0 = max(1, int(round(float(active_block_bbox[0]) * sx)) - 3)
        y0 = max(1, int(round(float(active_block_bbox[1]) * sy)) - 2)
        x1 = min(iw - 2, int(round(float(active_block_bbox[2]) * sx)) + 3)
        y1 = min(ih - 2, int(round(float(active_block_bbox[3]) * sy)) + 2)
        if x1 > x0 and y1 > y0:
            dr = ImageDraw.Draw(rgb)
            dr.rectangle([x0, y0, x1, y1], outline=(232, 106, 51), width=3)
        out_buf = io.BytesIO()
        rgb.save(out_buf, format="JPEG", quality=84)
        return base64.b64encode(out_buf.getvalue()).decode("ascii")
    except Exception:
        return base64.b64encode(base_png_bytes).decode("ascii")


def render_single_page_surgical_preview_b64(
    source_pdf_bytes: bytes,
    page_dict: dict,
    active_block_bbox: list[float] | tuple[float, ...] | None = None,
    zoom: float = 1.0,
    font_family: str | dict | None = None,
    page_style_override: dict | None = None,
    image_xref_replacements: dict[int, bytes] | None = None,
) -> str:
    """Wrapper de conveniencia sobre las 2 capas (render base + overlay instantáneo)."""
    png_b, dims = render_single_page_surgical_image(
        source_pdf_bytes=source_pdf_bytes,
        page_dict=page_dict,
        zoom=zoom,
        font_family=font_family,
        page_style_override=page_style_override,
        image_xref_replacements=image_xref_replacements,
    )
    return draw_active_bbox_overlay_b64(png_b, dims, active_block_bbox=active_block_bbox)
