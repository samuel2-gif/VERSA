import io
import os
import tempfile
from pathlib import Path

try:
    import pymupdf as fitz
except ImportError:
    import fitz


EMPTY_PDF_METADATA = {
    "author": "",
    "creator": "",
    "producer": "",
    "subject": "",
    "keywords": "",
    "title": "",
    "creationDate": "",
    "modDate": "",
    "trapped": "",
}


def _hex_to_rgb_tuple(bg_hex: str) -> tuple[int, int, int]:
    h = str(bg_hex or "#FFFFFF").strip().lstrip("#")
    if len(h) != 6:
        return (255, 255, 255)
    try:
        return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
    except Exception:
        return (255, 255, 255)


def strip_image_metadata_pillow(
    image_bytes: bytes,
    output_format: str | None = None,
    bg_hex: str | None = None,
    max_side_px: int = 1400,
) -> tuple[bytes, dict]:
    """
    Elimina metadatos EXIF, C2PA, XMP, IPTC y chunks auxiliares de una imagen
    reconstruyendo los píxeles limpios en un nuevo lienzo Pillow en memoria.
    Preserva SIEMPRE el canal alfa transparente en PNG (nunca aplasta transparencia sobre negro).
    """
    from PIL import Image  # lazy import (pesado, preserva arranque rápido)

    with Image.open(io.BytesIO(image_bytes)) as img:
        orig_format = (img.format or "PNG").upper()
        had_exif = bool(img.getexif())
        raw_info_keys = [
            k for k in (img.info or {}).keys()
            if k.lower() in ("exif", "xmp", "icc_profile", "photoshop", "adobe", "comment", "parameters", "c2pa")
            or "c2pa" in k.lower()
            or "xml" in k.lower()
        ]
        had_c2pa_or_xmp = any(
            "c2pa" in k.lower() or "xmp" in k.lower() or "xml" in k.lower()
            for k in (img.info or {}).keys()
        ) or (b"c2pa" in image_bytes[:65536].lower())

        has_transparency = (
            img.mode in ("RGBA", "LA", "PA")
            or (img.mode == "P" and "transparency" in (img.info or {}))
            or ("transparency" in (img.info or {}))
        )

        target_fmt = (output_format or orig_format).upper()
        if target_fmt not in ("PNG", "JPEG", "JPG", "WEBP"):
            target_fmt = "PNG"
        if target_fmt == "JPG":
            target_fmt = "JPEG"

        # Si tiene transparencia, forzar PNG con canal RGBA (a menos que pidan explícitamente composición sobre bg_hex)
        if has_transparency:
            rgba_work = img.convert("RGBA")
            if target_fmt == "JPEG" and bg_hex:
                bg_rgb = _hex_to_rgb_tuple(bg_hex)
                canvas = Image.new("RGBA", rgba_work.size, (*bg_rgb, 255))
                try:
                    composited = Image.alpha_composite(canvas, rgba_work)
                    try:
                        work = composited.convert("RGB")
                    finally:
                        composited.close()
                finally:
                    canvas.close()
                    rgba_work.close()
            else:
                target_fmt = "PNG"
                work = rgba_work
        else:
            if target_fmt == "JPEG":
                work = img.convert("RGB")
            elif img.mode not in ("RGB", "RGBA", "L"):
                work = img.convert("RGB")
            else:
                work = img.copy()

        # Redimensionar proporcionalmente si excede max_side_px (1400 px) para evitar compresión lenta en fpdf2
        if max_side_px and max_side_px > 0:
            longest = max(work.width, work.height)
            if longest > max_side_px:
                scale_ratio = max_side_px / float(longest)
                new_w = max(1, int(round(work.width * scale_ratio)))
                new_h = max(1, int(round(work.height * scale_ratio)))
                resized = work.resize((new_w, new_h), Image.Resampling.LANCZOS)
                try:
                    work.close()
                except Exception:
                    pass
                work = resized

        # Reconstruir imagen limpia en C-speed desde bytes crudos de píxeles (cero EXIF/C2PA/XMP, ~50x más rápido que putdata)
        clean_img = Image.frombytes(work.mode, work.size, work.tobytes())
        clean_w, clean_h = clean_img.width, clean_img.height
        try:
            work.close()
        except Exception:
            pass

        save_kwargs: dict = {}
        if target_fmt == "JPEG":
            save_kwargs = {"quality": 88, "optimize": False}
        elif target_fmt == "PNG":
            save_kwargs = {"compress_level": 4}
        elif target_fmt == "WEBP":
            save_kwargs = {"quality": 88}

        try:
            with io.BytesIO() as buf:
                clean_img.save(buf, format=target_fmt, **save_kwargs)
                cleaned_bytes = buf.getvalue()
        finally:
            clean_img.close()

    return cleaned_bytes, {
        "format": target_fmt,
        "width": clean_w,
        "height": clean_h,
        "has_alpha": bool(has_transparency),
        "had_exif": had_exif,
        "had_c2pa_or_xmp": had_c2pa_or_xmp,
        "stripped_keys": raw_info_keys,
        "bytes_before": len(image_bytes),
        "bytes_after": len(cleaned_bytes),
    }


def _extract_image_bytes_preserving_alpha(doc: fitz.Document, xref: int) -> tuple[bytes | None, str]:
    """
    Extrae una imagen embebida del PDF preservando su canal alfa (`smask` en Canva/PDFs).
    Si tiene máscara suave (`smask > 0`), recompone el Pixmap RGBA real en PNG para evitar fondos negros.
    """
    extracted = doc.extract_image(xref)
    raw_bytes = extracted.get("image")
    if not raw_bytes:
        return None, "PNG"
    smask = int(extracted.get("smask") or 0)
    if smask > 0:
        pix_rgb = None
        pix_mask = None
        pix_rgba = None
        try:
            pix_rgb = fitz.Pixmap(doc, xref)
            if pix_rgb.n - pix_rgb.alpha > 3:
                pix_rgb = fitz.Pixmap(fitz.csRGB, pix_rgb)
            if pix_rgb.alpha:
                pix_rgb = fitz.Pixmap(pix_rgb, 0)
            pix_mask = fitz.Pixmap(doc, smask)
            pix_rgba = fitz.Pixmap(pix_rgb, pix_mask)
            png_rgba = pix_rgba.tobytes("png")
            return png_rgba, "PNG"
        except Exception:
            pass
        finally:
            if pix_rgba is not None:
                del pix_rgba
            if pix_mask is not None:
                del pix_mask
            if pix_rgb is not None:
                del pix_rgb
    ext = str(extracted.get("ext", "png")).lower()
    fmt = "JPEG" if ext in ("jpg", "jpeg") else "PNG"
    return raw_bytes, fmt


def extract_and_clean_pdf_images(
    pdf_path: str | None = None,
    output_dir: str | None = None,
    in_memory: bool = True,
    doc: fitz.Document | None = None,
) -> dict:
    """
    Extrae todas las imágenes embebidas de un PDF y limpia sus metadatos EXIF/C2PA
    usando Pillow (re-guardando los píxeles limpios en memoria o en carpeta temporal/destino).
    Acepta un `fitz.Document` ya abierto (`doc`) para evitar reaperturas en disco.
    """
    owns_doc = doc is None
    if owns_doc:
        if not pdf_path or not os.path.exists(pdf_path):
            return {
                "success": False,
                "error": f"No se encontró el PDF: {pdf_path}",
                "images": [],
                "count": 0,
                "output_dir": None,
            }

    target_dir = None
    if not in_memory:
        target_dir = output_dir or tempfile.mkdtemp(prefix="versa_clean_imgs_")
        os.makedirs(target_dir, exist_ok=True)
    elif output_dir:
        target_dir = output_dir
        os.makedirs(target_dir, exist_ok=True)

    cleaned_items: list[dict] = []
    # Caché por xref para no re-decodificar con Pillow si la misma imagen aparece en varias páginas;
    # la deduplicación es POR PÁGINA (Fase 2) para conservar todas las imágenes válidas con su bbox real.
    cleaned_cache: dict[int, tuple[bytes, dict, str]] = {}

    if owns_doc:
        doc = fitz.open(pdf_path)
    try:
        for page_idx in range(len(doc)):
            page = doc[page_idx]
            page_w = max(1.0, float(page.rect.width or 612.0))
            page_h = max(1.0, float(page.rect.height or 792.0))
            seen_page_xrefs: set[int] = set()

            for img_idx, img_info in enumerate(page.get_images(full=True)):
                xref = int(img_info[0])
                if xref in seen_page_xrefs:
                    continue
                seen_page_xrefs.add(xref)
                try:
                    if xref in cleaned_cache:
                        clean_bytes, meta, fmt = cleaned_cache[xref]
                    else:
                        raw_bytes, fmt = _extract_image_bytes_preserving_alpha(doc, xref)
                        if not raw_bytes:
                            continue
                        clean_bytes, meta = strip_image_metadata_pillow(raw_bytes, output_format=fmt)
                        del raw_bytes
                        cleaned_cache[xref] = (clean_bytes, meta, fmt)

                    # Posición real (bbox) de la imagen en la página
                    rects = []
                    try:
                        rects = list(page.get_image_rects(xref) or [])
                    except Exception:
                        rects = []
                    if not rects:
                        rects = [fitz.Rect(0.0, 0.0, float(meta.get("width", 100)), float(meta.get("height", 100)))]

                    for r_idx, rect in enumerate(rects):
                        x0, y0, x1, y1 = float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1)
                        rw = max(1.0, x1 - x0)
                        rh = max(1.0, y1 - y0)
                        rel_x = round(max(0.0, min(1.0, x0 / page_w)), 3)
                        rel_y = round(max(0.0, min(1.0, y0 / page_h)), 3)
                        rel_w = round(max(0.0, min(1.0, rw / page_w)), 3)
                        rel_h = round(max(0.0, min(1.0, rh / page_h)), 3)
                        cx = (x0 + x1) * 0.5 / page_w
                        cy = (y0 + y1) * 0.5 / page_h

                        if rel_w < 0.14 and rel_h < 0.14:
                            size_class = "icon"
                        elif rel_w >= 0.55:
                            size_class = "wide"
                        else:
                            size_class = "side"

                        zone = "left" if cx < 0.42 else ("right" if cx > 0.58 else "center")
                        v_zone = "top" if cy < 0.33 else ("bottom" if cy > 0.67 else "middle")

                        saved_path = None
                        if target_dir:
                            out_ext = "jpg" if fmt == "JPEG" else "png"
                            fname = f"p{page_idx + 1}_img{img_idx + 1}_{r_idx + 1}_xref{xref}_clean.{out_ext}"
                            saved_path = os.path.join(target_dir, fname)
                            with open(saved_path, "wb") as f_out:
                                f_out.write(clean_bytes)

                        item = {
                            "page": page_idx + 1,
                            "xref": xref,
                            "saved_path": saved_path,
                            "bbox": [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)],
                            "page_width": round(page_w, 1),
                            "page_height": round(page_h, 1),
                            "rel_x": rel_x,
                            "rel_y": rel_y,
                            "rel_w": rel_w,
                            "rel_h": rel_h,
                            "size_class": size_class,
                            "zone": zone,
                            "v_zone": v_zone,
                            **meta,
                        }
                        if in_memory:
                            item["bytes"] = clean_bytes
                        cleaned_items.append(item)
                except Exception:
                    continue
        cleaned_cache.clear()
    finally:
        if owns_doc and doc is not None:
            doc.close()

    return {
        "success": True,
        "count": len(cleaned_items),
        "output_dir": target_dir,
        "images": cleaned_items,
    }


class PDFMetadataSanitizer:
    """
    Sanitizador profundo de metadatos para PDFs (Entrada + Salida):
    1. Limpia por completo el diccionario estándar (author, creator, producer, subject,
       keywords, title, creationDate, modDate, trapped).
    2. Ejecuta `doc.del_xml_metadata()` para eliminar la firma oculta XMP
       (Canva, Microsoft Word, motores HTML->PDF, etc.).
    3. Opcionalmente limpia metadatos EXIF/C2PA de imágenes embebidas con Pillow.
    """

    @staticmethod
    def inspect_metadata(pdf_path: str | None = None, doc: fitz.Document | None = None) -> dict:
        """Inspecciona metadatos estándar y presencia de firma XMP sin modificar el archivo."""
        owns_doc = doc is None
        if owns_doc:
            if not pdf_path or not os.path.exists(pdf_path):
                return {"exists": False, "metadata": {}, "has_xmp": False, "page_count": 0}
            doc = fitz.open(pdf_path)
        try:
            meta = dict(doc.metadata or {})
            xmp_raw = ""
            try:
                xmp_raw = doc.get_xml_metadata() or ""
            except Exception:
                xmp_raw = ""
            return {
                "exists": True,
                "metadata": meta,
                "has_xmp": bool(str(xmp_raw).strip()),
                "xmp_bytes": len(str(xmp_raw).encode("utf-8", errors="ignore")),
                "page_count": len(doc),
            }
        finally:
            if owns_doc and doc is not None:
                doc.close()

    @classmethod
    def sanitize_pdf(
        cls,
        input_path: str,
        output_path: str | None = None,
        clean_embedded_images: bool = False,
        stage: str = "general",
        doc: fitz.Document | None = None,
        return_open_doc: bool = False,
    ) -> dict:
        """
        Ejecuta limpieza profunda de metadatos estándar + XMP en un PDF.
        Si `output_path` es None, crea `<nombre>_sanitized.pdf` en el mismo directorio.
        Si `output_path == input_path`, realiza guardado atómico mediante archivo temporal.
        Acepta un `fitz.Document` ya abierto (`doc`) y opcionalmente devuelve la instancia abierta
        (`return_open_doc=True`) para compartirla sin reabrir el archivo en disco.
        """
        if doc is None and (not input_path or not os.path.exists(input_path)):
            return {
                "success": False,
                "stage": stage,
                "error": f"Archivo PDF no encontrado: {input_path}",
                "output_path": None,
            }

        in_p = Path(input_path).resolve()
        if output_path is None:
            out_p = in_p.with_name(f"{in_p.stem}_sanitized.pdf")
        else:
            out_p = Path(output_path).resolve()

        os.makedirs(str(out_p.parent), exist_ok=True)
        in_place = (in_p == out_p)

        images_cleaned = 0
        before_meta: dict = {}
        before_had_xmp = False
        after_info: dict = {"metadata": {}, "has_xmp": False, "page_count": 0}
        returned_doc: fitz.Document | None = None

        owns_doc = doc is None
        if owns_doc:
            doc = fitz.open(str(in_p))
        try:
            # Leer metadatos de entrada directamente del handle ya abierto (evita abrir el PDF 2 veces)
            before_meta = dict(doc.metadata or {})
            try:
                before_had_xmp = bool(doc.get_xml_metadata() or "")
            except Exception:
                before_had_xmp = False

            # 1. Opcional: limpiar imágenes embebidas (EXIF/C2PA) preservando canal alpha
            if clean_embedded_images:
                seen_xrefs: set[int] = set()
                for page_idx in range(len(doc)):
                    page = doc[page_idx]
                    for img_info in page.get_images(full=True):
                        xref = int(img_info[0])
                        if xref in seen_xrefs:
                            continue
                        seen_xrefs.add(xref)
                        try:
                            raw_bytes, fmt = _extract_image_bytes_preserving_alpha(doc, xref)
                            if not raw_bytes:
                                continue
                            clean_bytes, _ = strip_image_metadata_pillow(raw_bytes, output_format=fmt)
                            del raw_bytes
                            page.replace_image(xref, stream=clean_bytes)
                            del clean_bytes
                            images_cleaned += 1
                        except Exception:
                            continue

            # 2. Limpiar diccionario estándar de metadatos PDF
            doc.set_metadata(dict(EMPTY_PDF_METADATA))

            # 3. Eliminar firma XML/XMP oculta (Canva, Word, Chrome/WeasyPrint, etc.)
            try:
                doc.del_xml_metadata()
            except Exception:
                pass

            # Inspeccionar metadatos limpios directamente sobre el handle abierto (0 reaperturas en disco)
            after_info = cls.inspect_metadata(doc=doc)

            if in_place:
                fd, tmp_path = tempfile.mkstemp(suffix=".pdf", dir=str(out_p.parent))
                os.close(fd)
                try:
                    doc.save(tmp_path, garbage=4, deflate=True, clean=True)
                except Exception:
                    try:
                        os.remove(tmp_path)
                    except OSError:
                        pass
                    raise
                finally:
                    if owns_doc:
                        doc.close()
                os.replace(tmp_path, str(out_p))
                if return_open_doc:
                    returned_doc = fitz.open(str(out_p))
            else:
                doc.save(str(out_p), garbage=4, deflate=True, clean=True)
                if return_open_doc:
                    returned_doc = doc
                elif owns_doc:
                    doc.close()
        except Exception as exc:
            if owns_doc and doc is not None:
                try:
                    doc.close()
                except Exception:
                    pass
            return {
                "success": False,
                "stage": stage,
                "error": str(exc),
                "output_path": None,
            }

        _readonly_keys = {"format", "encryption"}
        non_empty_before = {
            k: v for k, v in before_meta.items()
            if k not in _readonly_keys and str(v or "").strip()
        }
        non_empty_after = {
            k: v for k, v in (after_info.get("metadata") or {}).items()
            if k not in _readonly_keys and str(v or "").strip()
        }

        result = {
            "success": True,
            "stage": stage,
            "input_path": str(in_p),
            "output_path": str(out_p),
            "page_count": after_info.get("page_count", 0),
            "before_metadata": non_empty_before,
            "after_metadata": non_empty_after,
            "had_xmp": before_had_xmp,
            "has_xmp_after": bool(after_info.get("has_xmp", False)),
            "fields_removed": len(non_empty_before),
            "images_cleaned": images_cleaned,
            "message": (
                f"PDF sanitizado ({stage}): {len(non_empty_before)} campos estándar limpiados, "
                f"XMP {'eliminado' if before_had_xmp else 'ausente'}"
                + (f", {images_cleaned} imágenes sin EXIF/C2PA." if clean_embedded_images else ".")
            ),
        }
        if return_open_doc:
            result["doc"] = returned_doc
        return result

    @classmethod
    def sanitize_input_pdf(
        cls,
        input_path: str,
        output_path: str | None = None,
        clean_embedded_images: bool = True,
        doc: fitz.Document | None = None,
        return_open_doc: bool = False,
    ) -> dict:
        """Limpieza previa (Entrada) antes de analizar o extraer contenido del PDF."""
        if output_path is None:
            tmp_dir = tempfile.mkdtemp(prefix="versa_pdf_in_")
            stem = Path(input_path).stem
            output_path = os.path.join(tmp_dir, f"{stem}_input_clean.pdf")
        return cls.sanitize_pdf(
            input_path=input_path,
            output_path=output_path,
            clean_embedded_images=clean_embedded_images,
            stage="entrada",
            doc=doc,
            return_open_doc=return_open_doc,
        )

    @classmethod
    def sanitize_output_pdf(cls, pdf_path: str, output_path: str | None = None, clean_embedded_images: bool = True) -> dict:
        """Limpieza posterior (Salida) justo después de generar el PDF final."""
        target = output_path or pdf_path
        return cls.sanitize_pdf(
            input_path=pdf_path,
            output_path=target,
            clean_embedded_images=clean_embedded_images,
            stage="salida",
        )
