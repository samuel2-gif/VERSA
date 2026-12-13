import io
import re
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt, RGBColor
from .post_processor import TextPostProcessor

APA7_REFERENCES_HEADER_RE = re.compile(
    r"^\s*(?:referencias(?:\s+bibliogr[aá]ficas)?|bibliograf[ií]a|references)\s*:?\s*$",
    flags=re.IGNORECASE,
)


class DocxExporter:
    """
    Exportador Directo a Word (.docx) y Copiado Inteligente (Bloque 4 — Punto 19):
    Construye un documento .docx 100% limpio, con tipografía estándar (Calibri 11pt),
    espaciado natural, cero formato Markdown residual y sin metadatos generativos,
    y provee limpieza inteligente para el portapapeles (sin espacios dobles ni saltos extra).
    """

    @staticmethod
    def clean_text_for_export_or_copy(text: str) -> str:
        """
        Punto 19 — Copiado inteligente y limpieza pre-exportación:
        1. Elimina cualquier símbolo Markdown residual (*, **, #, `, viñetas) o etiqueta de fallo por párrafo.
        2. Limpia espacios dobles/múltiples y espacios antes de signos de puntuación.
        3. Normaliza los saltos de línea entre párrafos a exactamente `\\n\\n` sin líneas vacías extra.
        """
        if not text or not text.strip():
            return ""
        raw_paras = re.split(r"\n\s*\n+", text.replace("\r\n", "\n").replace("\r", "\n").strip())
        clean_paras = []
        for rp in raw_paras:
            p_clean = TextPostProcessor.strip_markdown_clean(rp, keep_bullets=False)
            p_clean = re.sub(r"[ \t]{2,}", " ", p_clean)
            p_clean = re.sub(r"\s+([.,;:!?])", r"\1", p_clean).strip()
            p_clean = TextPostProcessor.sanitize_final_ai_micro_marks(p_clean, preserve_quotes=False)
            if p_clean:
                clean_paras.append(p_clean)
        return "\n\n".join(clean_paras)

    @classmethod
    def build_docx_bytes(
        cls,
        text: str,
        title: str = "",
        apa7_format: bool = False,
        apa7_font: str = "Times New Roman",
    ) -> bytes:
        doc = Document()

        # Limpiar propiedades y metadatos residuales
        core_props = doc.core_properties
        core_props.author = ""
        core_props.last_modified_by = ""
        core_props.comments = ""
        core_props.keywords = ""
        core_props.subject = ""
        core_props.category = ""

        clean_full = cls.clean_text_for_export_or_copy(text)
        paragraphs = [p.strip() for p in clean_full.split("\n\n") if p.strip()]
        if not paragraphs and clean_full:
            paragraphs = [clean_full.strip()]

        if apa7_format:
            # APA 7: márgenes 2.54 cm en los 4 lados
            for section in doc.sections:
                section.top_margin = Cm(2.54)
                section.bottom_margin = Cm(2.54)
                section.left_margin = Cm(2.54)
                section.right_margin = Cm(2.54)

            is_calibri = str(apa7_font or "").strip().lower() == "calibri"
            font_name = "Calibri" if is_calibri else "Times New Roman"
            font_pt = 11 if is_calibri else 12

            style = doc.styles["Normal"]
            style.font.name = font_name
            style.font.size = Pt(font_pt)
            style.font.color.rgb = RGBColor(0x00, 0x00, 0x00)
            style.paragraph_format.line_spacing = 2.0
            style.paragraph_format.space_before = Pt(0)
            style.paragraph_format.space_after = Pt(0)

            if title and title.strip():
                clean_title = TextPostProcessor.strip_markdown_clean(title.strip(), keep_bullets=False)
                p_title = doc.add_paragraph()
                p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p_title.paragraph_format.line_spacing = 2.0
                p_title.paragraph_format.space_before = Pt(0)
                p_title.paragraph_format.space_after = Pt(0)
                p_title.paragraph_format.first_line_indent = Cm(0)
                r_title = p_title.add_run(clean_title)
                r_title.bold = True
                r_title.font.name = font_name
                r_title.font.size = Pt(font_pt)
                r_title.font.color.rgb = RGBColor(0x00, 0x00, 0x00)

            in_references = False
            for p_txt in paragraphs:
                if APA7_REFERENCES_HEADER_RE.match(p_txt):
                    in_references = True
                    p_hdr = doc.add_paragraph()
                    p_hdr.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    p_hdr.paragraph_format.line_spacing = 2.0
                    p_hdr.paragraph_format.space_before = Pt(0)
                    p_hdr.paragraph_format.space_after = Pt(0)
                    p_hdr.paragraph_format.first_line_indent = Cm(0)
                    r_hdr = p_hdr.add_run(p_txt.rstrip(":").strip())
                    r_hdr.bold = True
                    r_hdr.font.name = font_name
                    r_hdr.font.size = Pt(font_pt)
                    r_hdr.font.color.rgb = RGBColor(0x00, 0x00, 0x00)
                    continue

                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                p.paragraph_format.line_spacing = 2.0
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.space_after = Pt(0)
                if in_references:
                    # Sangría francesa automática de 1.27 cm desde Referencias/Bibliografía hasta el final
                    p.paragraph_format.left_indent = Cm(1.27)
                    p.paragraph_format.first_line_indent = Cm(-1.27)
                else:
                    # Sangría de primera línea de 1.27 cm en párrafos de cuerpo
                    p.paragraph_format.left_indent = Cm(0)
                    p.paragraph_format.first_line_indent = Cm(1.27)
                run = p.add_run(p_txt)
                run.font.name = font_name
                run.font.size = Pt(font_pt)
                run.font.color.rgb = RGBColor(0x00, 0x00, 0x00)
        else:
            # Estilo estándar limpio (Calibri 11 pt)
            style = doc.styles["Normal"]
            font = style.font
            font.name = "Calibri"
            font.size = Pt(11)
            font.color.rgb = RGBColor(0x1E, 0x22, 0x29)

            if title and title.strip():
                clean_title = TextPostProcessor.strip_markdown_clean(title.strip(), keep_bullets=False)
                h = doc.add_heading(clean_title, level=1)
                for run in h.runs:
                    run.font.name = "Calibri"
                    run.font.color.rgb = RGBColor(0x11, 0x18, 0x27)

            for p_txt in paragraphs:
                p = doc.add_paragraph(p_txt)
                p.paragraph_format.space_after = Pt(8)
                p.paragraph_format.line_spacing = 1.15

        buf = io.BytesIO()
        doc.save(buf)
        return buf.getvalue()
