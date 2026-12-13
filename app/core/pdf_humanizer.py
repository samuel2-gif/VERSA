import os
import pymupdf
from .text_humanizer import SAMPLE_AI_TEXT
from .image_humanizer import ensure_sample_ai_image


def ensure_sample_canva_pdf(pdf_path: str, sample_image_path: str) -> str:
    """
    Genera un documento PDF de muestra con sesgos típicos de IA
    (cabecera dark mode morado/cian neón, fuente sans-serif uniforme y texto/imagen de IA)
    para pruebas rápidas en el módulo PDF / Canva.
    """
    if os.path.exists(pdf_path):
        return pdf_path

    os.makedirs(os.path.dirname(pdf_path), exist_ok=True)
    ensure_sample_ai_image(sample_image_path)

    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)  # A4

    page.draw_rect(page.rect, color=(0.95, 0.96, 0.99), fill=(0.95, 0.96, 0.99))

    header_rect = pymupdf.Rect(36, 32, 559, 96)
    page.draw_rect(header_rect, color=(0.12, 0.11, 0.29), fill=(0.12, 0.11, 0.29))
    page.insert_text(
        pymupdf.Point(52, 60),
        "INFORME ESTRATÉGICO DE TRANSFORMACIÓN DIGITAL",
        fontsize=15,
        fontname="helv",
        color=(0.0, 0.94, 1.0),
    )
    page.insert_text(
        pymupdf.Point(52, 82),
        "Plantilla Exportada de Canva • Borrador Generado con IA",
        fontsize=9.5,
        fontname="helv",
        color=(0.78, 0.72, 0.98),
    )

    rect_t1 = pymupdf.Rect(42, 118, 553, 255)
    page.insert_textbox(
        rect_t1,
        SAMPLE_AI_TEXT.replace("\n\n", " "),
        fontsize=10.5,
        fontname="helv",
        color=(0.12, 0.14, 0.18),
    )

    img_rect = pymupdf.Rect(95, 275, 500, 560)
    page.insert_image(img_rect, filename=sample_image_path)

    second_ai_para = (
        "Asimismo, cabe destacar que la adopción de soluciones integrales en la era digital actual "
        "permite optimizar los recursos disponibles dentro de las empresas modernas, destacando la "
        "importancia de fomentar una sinergia fundamental entre la tecnología y el talento humano. "
        "En conclusión, este paradigma multifacético resulta crucial para garantizar resultados sin precedentes."
    )
    rect_t2 = pymupdf.Rect(42, 585, 553, 735)
    page.insert_textbox(
        rect_t2,
        second_ai_para,
        fontsize=10.5,
        fontname="helv",
        color=(0.12, 0.14, 0.18),
    )

    doc.save(pdf_path)
    doc.close()
    return pdf_path
