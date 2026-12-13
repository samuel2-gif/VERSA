from .ai_detector import StrictAdversarialAuditor
from .nlp_guard import SpacyNLPGuard
from .unicode_sanitizer import UnicodeSanitizer
from .history_manager import HistoryManager
from .docx_exporter import DocxExporter
from .learning_manager import LearningManager
from .post_processor import TextPostProcessor
from .evaluator_service import HybridEvaluatorAssemblerService
from .presentation_stylist import PresentationStylistEngine
from .real_image_fetcher import RealImageFetcher
from .text_humanizer import (
    TextHumanizerEngine,
    HumanizerEngine,
    EmbeddedGGUFConnector,
    SAMPLE_AI_TEXT,
    SAMPLE_HUMANIZED_PREVIEW,
    extraer_terminos_tecnicos,
    destilacion,
    narracion_A,
    narracion_B,
)
from .style_profiler import StyleProfilerEngine
from .color_analyzer import ColorAnalyzerEngine
from .image_humanizer import ImageHumanizerEngine, ensure_sample_ai_image
from .pdf_humanizer import ensure_sample_canva_pdf
from .pdf_sanitizer import PDFMetadataSanitizer, extract_and_clean_pdf_images, strip_image_metadata_pillow
from .visual_auditor import PDFVisualAuditor, VisualAuditReport
from .color_engine import ColorEngine, BASE_COLOR_PROFILES, COLOR_ROLES, contrast_ratio, suggest_accessible_color
from .typography_manager import TypographyManager, CURATED_WINDOWS_FONTS
from .pdf_extractor import (
    PDFStructuralExtractor,
    extract_structured_pdf,
    render_pdf_thumbnails_b64,
    render_pdf_page_b64,
)
from .pdf_builder import PDFDocumentBuilder, humanize_pdf_pages_batched, humanize_single_pdf_block, classify_pdf_document_type
from .pdf_surgical_editor import apply_surgical_edits_to_pdf

__all__ = [
    "StrictAdversarialAuditor",
    "SpacyNLPGuard",
    "UnicodeSanitizer",
    "HistoryManager",
    "DocxExporter",
    "LearningManager",
    "TextPostProcessor",
    "HybridEvaluatorAssemblerService",
    "PresentationStylistEngine",
    "RealImageFetcher",
    "TextHumanizerEngine",
    "HumanizerEngine",
    "EmbeddedGGUFConnector",
    "SAMPLE_AI_TEXT",
    "SAMPLE_HUMANIZED_PREVIEW",
    "extraer_terminos_tecnicos",
    "destilacion",
    "narracion_A",
    "narracion_B",
    "StyleProfilerEngine",
    "ColorAnalyzerEngine",
    "ImageHumanizerEngine",
    "ensure_sample_ai_image",
    "ensure_sample_canva_pdf",
    "PDFMetadataSanitizer",
    "extract_and_clean_pdf_images",
    "strip_image_metadata_pillow",
    "PDFVisualAuditor",
    "VisualAuditReport",
    "ColorEngine",
    "BASE_COLOR_PROFILES",
    "COLOR_ROLES",
    "contrast_ratio",
    "suggest_accessible_color",
    "TypographyManager",
    "CURATED_WINDOWS_FONTS",
    "PDFStructuralExtractor",
    "extract_structured_pdf",
    "render_pdf_thumbnails_b64",
    "render_pdf_page_b64",
    "PDFDocumentBuilder",
    "humanize_pdf_pages_batched",
    "humanize_single_pdf_block",
    "classify_pdf_document_type",
    "apply_surgical_edits_to_pdf",
]
