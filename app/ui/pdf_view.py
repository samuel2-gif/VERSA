import asyncio
import logging
import os
import threading
import time
from copy import deepcopy
from pathlib import Path
import flet as ft
try:
    import pymupdf as fitz
except ImportError:
    import fitz
from core import (
    TypographyManager,
    PDFStructuralExtractor,
    PDFDocumentBuilder,
    humanize_pdf_pages_batched,
    humanize_single_pdf_block,
    apply_surgical_edits_to_pdf,
    render_pdf_page_b64,
    extract_and_clean_pdf_images,
    strip_image_metadata_pillow,
)
from core.pdf_extractor import classify_pdf_document, extract_preservable_regions
from core.pdf_builder import (
    prewarm_pdf_ollama_model,
    is_pdf_ollama_warming_up,
    preanalyze_pdf_pages,
    scan_pdf_ai_micro_marks,
    apply_pdf_micro_marks_cleanup,
    build_type_c_small_batches,
    humanize_type_c_in_small_batches,
    rebuild_infographic_with_template,
    estimate_pdf_humanize_seconds,
)
from core.pdf_surgical_editor import (
    evaluate_block_fit,
    render_single_page_surgical_image,
    draw_active_bbox_overlay_b64,
)
from core.image_humanizer import humanize_image
from core.real_image_fetcher import RealImageFetcher
from .components import build_base64_image
from .stickman_loader import StickmanLoader
from .theme import (
    BORDER_RADIUS,
    BG_CARD,
    BG_ELEVATED,
    BG_INPUT,
    BORDER_SUBTLE,
    BORDER_STRONG,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    TEXT_MUTED,
    ACCENT_PRIMARY,
    ACCENT_BRIGHT,
    ACCENT_EMERALD_SOFT,
    ACCENT_SLATE,
    SAFE_HUMAN_GREEN,
    SAFE_HUMAN_BG,
    WARN_AMBER,
    WARN_BG,
    ALERT_AI_RED,
)


_pdf_view_logger = logging.getLogger(__name__)


TEXT_COLOR_OPTIONS: list[tuple[str, str, tuple[float, float, float] | None]] = [
    ("auto", "Color original", None),
    ("#111111", "Negro (#111111)", (0.067, 0.067, 0.067)),
    ("#333333", "Gris oscuro (#333333)", (0.2, 0.2, 0.2)),
    ("#1B365D", "Azul marino (#1B365D)", (0.106, 0.212, 0.365)),
    ("#7A1C1C", "Vino oscuro (#7A1C1C)", (0.478, 0.11, 0.11)),
    ("#FFFFFF", "Blanco (#FFFFFF)", (1.0, 1.0, 1.0)),
]

FONT_SIZE_OPTIONS: list[tuple[str, str]] = [
    ("auto", "Tamaño original"),
    ("8", "8 pt"),
    ("9", "9 pt"),
    ("10", "10 pt"),
    ("11", "11 pt"),
    ("12", "12 pt"),
    ("14", "14 pt"),
    ("16", "16 pt"),
    ("18", "18 pt"),
]


class PDFHumanizerView(ft.Container):
    """
    Estudio completo y autocontenido de PDF / Canva con modelo único `versa-3b-v2`:
    - Paso 1: Carga asíncrona (< 1 s) con botón inmediato 'Cancelar carga' (load_token + Event).
    - Paso 2: Ajustes rápidos (Metadatos Info+XMP, Escudo estructural).
    - Paso 3: Humanización con versa-3b-v2 + Toggle Modo APA 7, Visor 50% con reemplazo manual
      de imágenes raster bajo demanda (xref) y Editor de Bloques 50% con comparación
      Original/Humanizado, candado de términos por sesión, controles de estilo del texto
      humanizado y regeneración individual por bloque con historial en caché.
    """

    MODE_MAP = {
        "Estándar": "Estándar Natural",
        "Académico": "Académico / Explicativo",
        "Fluido": "Cotidiano / Fluido",
    }
    LEVEL_MAP = {
        "Medio": "Medio",
        "Alto": "Fuerte",
    }

    def __init__(
        self,
        page: ft.Page,
        file_picker: ft.FilePicker | None,
        sample_pdf_path: str,
        sample_image_path: str,
        get_style_profile=None,
    ):
        super().__init__(
            expand=True,
            padding=16,
            opacity=1.0,
            animate_opacity=ft.Animation(180, ft.AnimationCurve.EASE_OUT),
        )
        self.app_page = page
        self.file_picker = file_picker
        self.stickman_loader = StickmanLoader(page)
        self.sample_pdf_path = sample_pdf_path
        self.sample_image_path = sample_image_path
        self.get_style_profile = get_style_profile

        self.current_pdf_path: str | None = None
        self.extracted_payload: dict | None = None
        self.original_pages: list[dict] = []
        self.humanized_pages: list[dict] = []

        # Estado en memoria de sesión (sin escribir en disco ni en learning_data.json)
        self._page_image_overrides: dict[int, list[dict]] = {}
        self._image_xref_replacements: dict[int, dict[int, bytes]] = {}
        self._page_image_xrefs: dict[int, list[int]] = {}
        self._page_style_overrides: dict[int, dict] = {}
        self._page_render_cache: dict[int, str] = {}
        self._humanize_block_cache: dict[tuple, str | None] = {}
        self._block_versions: dict[str, list[str]] = {}
        self._block_version_idx: dict[str, int] = {}
        self._session_protected_terms: list[str] = []
        self._manual_unlocked_blocks: set[str] = set()
        self._micro_marks_summary: dict = {}
        self._fit_debounce_timers: dict[str, threading.Timer] = {}
        self._raw_pdf_bytes: bytes | None = None
        self._page_preview_cache: dict[int, tuple[bytes, tuple[float, float]]] = {}
        self._active_block_bbox: list[float] | None = None
        self._live_preview_timer: threading.Timer | None = None
        self._live_preview_token: int = 0

        self.active_page_idx: int = 0
        self.has_humanized_output: bool = False
        self.last_exported_path: str | None = None

        # Control de concurrencia y cancelación inmediata de carga y humanización
        self._is_busy: bool = False
        self._is_loading_pdf: bool = False
        self._cancel_event = threading.Event()
        self._load_cancel_event = threading.Event()
        self._load_token: int = 0
        self._regen_busy_blocks: set[str] = set()

        # =====================================================================
        # PASO 1: CARGAR PDF (UN SOLO BOTÓN ACTIVO SEGÚN ESTADO) + CANCELAR
        # =====================================================================
        self.load_pdf_btn = ft.OutlinedButton(
            content="Cambiar PDF",
            icon=ft.Icons.UPLOAD_FILE_ROUNDED,
            visible=False,  # Oculto en estado vacío para no duplicar el botón central
            on_click=self._on_pick_pdf_file,
        )
        self.cancel_load_btn = ft.OutlinedButton(
            content="Cancelar carga",
            icon=ft.Icons.CANCEL_OUTLINED,
            visible=False,
            on_click=self._on_cancel_load_click,
        )
        self.pdf_file_status = ft.Text(
            "Sube un PDF para detectar su estructura y editarlo página por página conservando su diseño.",
            size=12,
            color=TEXT_SECONDARY,
        )
        self.pdf_sanitize_status = ft.Text("", size=11.5, color=SAFE_HUMAN_GREEN, visible=False)
        self.blocks_summary_row = ft.Row(spacing=8, run_spacing=8, wrap=True, visible=False)
        self.extract_stats_text = ft.Text("", size=11, color=TEXT_MUTED, visible=False)

        # =====================================================================
        # PASO 2: AJUSTES RÁPIDOS (SIN PALETA GLOBAL DE COLORES)
        # =====================================================================
        self.double_metadata_clean_switch = ft.Switch(
            label="Limpiar metadatos al exportar (Info + XMP)",
            value=True,
            active_color=SAFE_HUMAN_GREEN,
            label_text_style=ft.TextStyle(size=12, weight=ft.FontWeight.W_500, color=TEXT_PRIMARY),
        )
        self.structural_shield_switch = ft.Switch(
            label="Escudo estructural",
            value=True,
            active_color=SAFE_HUMAN_GREEN,
            label_text_style=ft.TextStyle(size=12, weight=ft.FontWeight.W_500, color=TEXT_PRIMARY),
            on_change=self._on_structural_shield_toggle,
        )

        # =====================================================================
        # PASO 3: HUMANIZACIÓN DIRECTA (SIN "SOLO JUEZ") + OPCIONES DESPLEGABLES
        # =====================================================================
        self._options_expanded: bool = False
        self.options_toggle_btn = ft.OutlinedButton(
            content="Opciones",
            icon=ft.Icons.EXPAND_MORE_ROUNDED,
            on_click=self._on_toggle_options_drawer,
        )
        self.humanize_mode_dropdown = ft.Dropdown(
            label="Modo",
            value="Estándar",
            width=140,
            dense=True,
            bgcolor=BG_INPUT,
            color=TEXT_PRIMARY,
            border_color=BORDER_SUBTLE,
            border_radius=BORDER_RADIUS,
            text_size=12,
            options=[
                ft.DropdownOption(key="Estándar", text="Estándar"),
                ft.DropdownOption(key="Académico", text="Académico"),
                ft.DropdownOption(key="Fluido", text="Fluido"),
            ],
        )
        self.humanize_level_dropdown = ft.Dropdown(
            label="Nivel",
            value="Medio",
            width=115,
            dense=True,
            bgcolor=BG_INPUT,
            color=TEXT_PRIMARY,
            border_color=BORDER_SUBTLE,
            border_radius=BORDER_RADIUS,
            text_size=12,
            options=[
                ft.DropdownOption(key="Medio", text="Medio"),
                ft.DropdownOption(key="Alto", text="Alto"),
            ],
        )
        self.apa7_pdf_switch = ft.Switch(
            label="Modo APA 7",
            value=False,
            active_color=ACCENT_PRIMARY,
            tooltip="Protección estricta de citas inline, tono académico en tercera persona y cero muletillas informales.",
            label_text_style=ft.TextStyle(size=12, weight=ft.FontWeight.W_500, color=TEXT_PRIMARY),
        )
        # v10.59: Reconstrucción Editorial unificada siempre disponible
        # Grupo C: Controles compactos de rango de páginas y estimación de tiempo local
        self.range_start_field = ft.TextField(
            label="Desde pág.",
            value="1",
            width=76,
            dense=True,
            bgcolor=BG_INPUT,
            color=TEXT_PRIMARY,
            border_color=BORDER_SUBTLE,
            border_radius=BORDER_RADIUS,
            text_size=11,
            keyboard_type=ft.KeyboardType.NUMBER,
            on_change=self._on_page_range_change,
        )
        self.range_end_field = ft.TextField(
            label="Hasta pág.",
            value="1",
            width=76,
            dense=True,
            bgcolor=BG_INPUT,
            color=TEXT_PRIMARY,
            border_color=BORDER_SUBTLE,
            border_radius=BORDER_RADIUS,
            text_size=11,
            keyboard_type=ft.KeyboardType.NUMBER,
            on_change=self._on_page_range_change,
        )
        self.eta_estimate_text = ft.Text("", size=11, color=TEXT_SECONDARY, visible=False)
        # v10.45c: Botón único de acción principal en progresión secuencial + botón secundario Repetir
        self._workflow_state: str = "IDLE"
        self._rebuild_package: dict | None = None
        self.main_action_btn = ft.FilledButton(
            content="Humanizar PDF",
            icon=ft.Icons.AUTO_FIX_HIGH_ROUNDED,
            bgcolor=ACCENT_PRIMARY,
            color="#FFFFFF",
            disabled=True,
            on_click=self._on_main_action_click,
        )
        self.repeat_action_btn = ft.OutlinedButton(
            content="Repetir",
            icon=ft.Icons.REFRESH_ROUNDED,
            visible=False,
            on_click=self._on_repeat_action_click,
        )

        # Barra de progreso unificada con botón Cancelar (carga o humanización)
        self.progress_ring = ft.ProgressRing(width=18, height=18, stroke_width=2.4, color=ACCENT_PRIMARY)
        self.progress_status_text = ft.Text("Preparando...", size=12, weight=ft.FontWeight.W_600, color=TEXT_PRIMARY, expand=True)
        self.cancel_pdf_btn = ft.OutlinedButton(
            content="Cancelar",
            icon=ft.Icons.STOP_CIRCLE_OUTLINED,
            visible=False,
            on_click=self._on_cancel_pdf_task,
        )
        self.progress_bar = ft.ProgressBar(value=None, color=ACCENT_PRIMARY, bgcolor=BG_INPUT, height=6, border_radius=4)
        self.progress_banner = ft.Container(
            bgcolor=BG_ELEVATED,
            border=ft.Border.all(1.2, ACCENT_PRIMARY),
            border_radius=BORDER_RADIUS,
            padding=12,
            visible=False,
            content=ft.Column(
                spacing=8,
                controls=[
                    ft.Row(
                        spacing=10,
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                        controls=[
                            self.progress_ring,
                            self.progress_status_text,
                            self.cancel_load_btn,
                            self.cancel_pdf_btn,
                        ],
                    ),
                    self.progress_bar,
                ],
            ),
        )

        # Banner de pre-análisis con confirmación opcional si < 40% páginas a humanizar
        self._pending_humanize_args: tuple | None = None
        self.preanalysis_text = ft.Text("", size=12, weight=ft.FontWeight.W_600, color=WARN_AMBER, expand=True)
        self.preanalysis_continue_btn = ft.FilledButton(
            content="Continuar",
            icon=ft.Icons.PLAY_ARROW_ROUNDED,
            bgcolor=ACCENT_PRIMARY,
            color="#FFFFFF",
            on_click=self._on_preanalysis_continue,
        )
        self.preanalysis_cancel_btn = ft.OutlinedButton(
            content="Cancelar",
            icon=ft.Icons.CLOSE_ROUNDED,
            on_click=self._on_preanalysis_cancel,
        )
        self.preanalysis_banner = ft.Container(
            bgcolor=WARN_BG,
            border=ft.Border.all(1.2, WARN_AMBER),
            border_radius=BORDER_RADIUS,
            padding=12,
            visible=False,
            content=ft.Row(
                spacing=10,
                wrap=True,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                controls=[
                    ft.Icon(ft.Icons.ANALYTICS_OUTLINED, size=18, color=WARN_AMBER),
                    self.preanalysis_text,
                    self.preanalysis_continue_btn,
                    self.preanalysis_cancel_btn,
                ],
            ),
        )

        # Banner de finalización
        self.done_banner_text = ft.Text("", size=12.5, weight=ft.FontWeight.W_600, color=SAFE_HUMAN_GREEN)
        self.done_banner = ft.Container(
            bgcolor=SAFE_HUMAN_BG,
            border=ft.Border.all(1.2, SAFE_HUMAN_GREEN),
            border_radius=BORDER_RADIUS,
            padding=12,
            visible=False,
            content=ft.Row(
                spacing=8,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                controls=[
                    ft.Icon(ft.Icons.CHECK_CIRCLE_ROUNDED, size=18, color=SAFE_HUMAN_GREEN),
                    self.done_banner_text,
                ],
            ),
        )

        # =====================================================================
        # COLUMNA IZQUIERDA (50%): VISOR DE PÁGINA + IMÁGENES BAJO DEMANDA (XREF)
        # =====================================================================
        self.prev_page_btn = ft.OutlinedButton(
            content="Anterior",
            icon=ft.Icons.CHEVRON_LEFT_ROUNDED,
            disabled=True,
            on_click=self._on_prev_page,
        )
        self.next_page_btn = ft.OutlinedButton(
            content="Siguiente",
            icon=ft.Icons.CHEVRON_RIGHT_ROUNDED,
            disabled=True,
            on_click=self._on_next_page,
        )
        self.page_indicator_text = ft.Text("Página 0 de 0", size=12, weight=ft.FontWeight.W_600, color=TEXT_PRIMARY)
        self.page_jump_dropdown = ft.Dropdown(
            label="Ir a",
            width=110,
            dense=True,
            bgcolor=BG_INPUT,
            color=TEXT_PRIMARY,
            border_color=BORDER_SUBTLE,
            border_radius=BORDER_RADIUS,
            text_size=11.5,
            disabled=True,
            on_select=self._on_page_jump_select,
            options=[],
        )
        self.large_page_preview_holder = ft.Container(
            bgcolor=BG_ELEVATED,
            border=ft.Border.all(1, BORDER_STRONG),
            border_radius=BORDER_RADIUS,
            padding=14,
            min_height=440,
            alignment=ft.Alignment(0, 0),
            content=ft.Column(
                spacing=10,
                tight=True,
                horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                controls=[
                    ft.Container(
                        width=48,
                        height=48,
                        border_radius=12,
                        bgcolor=ACCENT_EMERALD_SOFT,
                        border=ft.Border.all(1, ACCENT_PRIMARY),
                        alignment=ft.Alignment(0, 0),
                        content=ft.Icon(ft.Icons.PICTURE_AS_PDF_OUTLINED, size=24, color=ACCENT_BRIGHT),
                    ),
                    ft.Text(
                        "Sin documento PDF cargado",
                        size=13.5,
                        weight=ft.FontWeight.W_600,
                        color=TEXT_PRIMARY,
                    ),
                    ft.Text(
                        "Selecciona un archivo PDF para auditar bloques, limpiar micro-marcas e inspeccionar páginas.",
                        size=11.5,
                        color=TEXT_SECONDARY,
                        text_align=ft.TextAlign.CENTER,
                    ),
                    ft.OutlinedButton(
                        content="Seleccionar PDF",
                        icon=ft.Icons.UPLOAD_FILE_ROUNDED,
                        style=ft.ButtonStyle(color=TEXT_PRIMARY),
                        on_click=self._on_pick_pdf_file,
                    ),
                ],
            ),
        )

        # Cambio manual de imágenes bajo demanda (evaluado solo al ver la página por xref)
        self.page_img_status_text = ft.Text(
            "Carga un PDF para inspeccionar imágenes de la página.",
            size=11.0,
            color=TEXT_SECONDARY,
        )
        self.page_img_intensity_dropdown = ft.Dropdown(
            value="medio",
            width=96,
            dense=True,
            text_size=11.0,
            bgcolor=BG_INPUT,
            color=TEXT_PRIMARY,
            border_color=BORDER_SUBTLE,
            visible=False,
            options=[
                ft.DropdownOption(key="suave", text="Suave"),
                ft.DropdownOption(key="medio", text="Medio"),
                ft.DropdownOption(key="fuerte", text="Fuerte"),
            ],
        )
        self.humanize_page_img_btn = ft.FilledButton(
            content="Humanizar imagen (Orgánico)",
            icon=ft.Icons.AUTO_FIX_HIGH_ROUNDED,
            bgcolor=ACCENT_PRIMARY,
            color="#FFFFFF",
            visible=False,
            on_click=self._on_humanize_page_image_click,
        )
        self.replace_page_img_btn = ft.OutlinedButton(
            content="Reemplazar / Foto de referencia",
            icon=ft.Icons.ADD_PHOTO_ALTERNATE_OUTLINED,
            visible=False,
            on_click=self._on_replace_page_image_click,
        )
        self.search_real_photo_btn = ft.OutlinedButton(
            content="Buscar foto real",
            icon=ft.Icons.PUBLIC_ROUNDED,
            visible=False,
            on_click=self._on_search_real_photo_click,
        )
        self.restore_page_img_btn = ft.OutlinedButton(
            content="Restaurar original",
            icon=ft.Icons.RESTORE_ROUNDED,
            visible=False,
            on_click=self._on_restore_page_image_click,
        )
        self.page_img_action_bar = ft.Container(
            bgcolor=BG_INPUT,
            border=ft.Border.all(1, BORDER_SUBTLE),
            border_radius=BORDER_RADIUS,
            padding=ft.Padding.symmetric(horizontal=8, vertical=6),
            content=ft.Column(
                spacing=5,
                tight=True,
                controls=[
                    self.page_img_status_text,
                    ft.Row(
                        spacing=6,
                        wrap=True,
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                        controls=[
                            self.humanize_page_img_btn,
                            self.page_img_intensity_dropdown,
                            self.replace_page_img_btn,
                            self.search_real_photo_btn,
                            self.restore_page_img_btn,
                        ],
                    ),
                ],
            ),
        )

        # =====================================================================
        # COLUMNA DERECHA (50%): EDITOR DE BLOQUES, COMPARACIÓN, ESTILO Y CANDADO
        # =====================================================================
        self.view_toggle_selector = ft.SegmentedButton(
            selected=["humanizado"],
            allow_multiple_selection=False,
            allow_empty_selection=False,
            on_change=self._on_text_view_toggle,
            segments=[
                ft.Segment(value="humanizado", label=ft.Text("Humanizado", size=11.5), icon=ft.Icon(ft.Icons.AUTO_AWESOME_ROUNDED, size=14)),
                ft.Segment(value="original", label=ft.Text("Original", size=11.5), icon=ft.Icon(ft.Icons.ARTICLE_OUTLINED, size=14)),
            ],
        )
        self.active_page_editor_title = ft.Text("Bloques de Página", size=12.5, weight=ft.FontWeight.W_600, color=TEXT_PRIMARY)

        # Candado rápido de términos por sesión (parte superior del editor)
        self.protected_terms_field = ft.TextField(
            hint_text="Términos a proteger separados por coma",
            dense=True,
            expand=True,
            bgcolor=BG_CARD,
            color=TEXT_PRIMARY,
            border_color=BORDER_SUBTLE,
            border_radius=BORDER_RADIUS,
            text_size=11.5,
            prefix_icon=ft.Icons.LOCK_OUTLINE_ROUNDED,
            on_submit=self._on_apply_protected_terms,
        )
        self.apply_protected_terms_btn = ft.OutlinedButton(
            content="Aplicar",
            icon=ft.Icons.CHECK_ROUNDED,
            on_click=self._on_apply_protected_terms,
        )
        self.protected_terms_status = ft.Text("", size=10.5, color=SAFE_HUMAN_GREEN, visible=False)

        # v10.42: Alerta clara para PDF escaneado o texto en curvas (sin texto seleccionable)
        self.scanned_pdf_banner = ft.Container(
            bgcolor=WARN_BG,
            border=ft.Border.all(1, WARN_AMBER),
            border_radius=BORDER_RADIUS,
            padding=ft.Padding.symmetric(horizontal=10, vertical=8),
            visible=False,
            content=ft.Row(
                spacing=8,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                controls=[
                    ft.Icon(ft.Icons.WARNING_AMBER_ROUNDED, size=18, color=WARN_AMBER),
                    ft.Text(
                        "Este PDF parece estar escaneado o con texto convertido a curvas/imagen: no contiene texto seleccionable editable.",
                        size=11.5,
                        color=WARN_AMBER,
                        expand=True,
                    ),
                ],
            ),
        )

        # Diagnóstico de tipo de PDF, trazado editorial automático y comparador Original vs. Reconstruido
        self.pdf_classification: dict | None = None
        self.preservable_regions: dict | None = None
        self._selected_template_id: str = "C1"
        self._rebuilt_pdf_bytes: bytes | None = None
        self._rebuilt_page_b64_cache: dict[int, str] = {}
        self._rebuilt_page_count: int = 0
        self._rebuilt_active_page_idx: int = 0
        self._type_c_cancel_event = threading.Event()
        self.preview_compare_selector = ft.SegmentedButton(
            selected=["original"],
            allow_multiple_selection=False,
            allow_empty_selection=False,
            visible=False,
            on_change=self._on_preview_compare_change,
            segments=[
                ft.Segment(value="original", label=ft.Text("Original", size=11), icon=ft.Icon(ft.Icons.DESCRIPTION_OUTLINED, size=14)),
                ft.Segment(value="reconstruido", label=ft.Text("Reconstruido", size=11), icon=ft.Icon(ft.Icons.AUTO_AWESOME_ROUNDED, size=14)),
            ],
        )

        # v10.41: Resumen Forense de Micro-Marcas de IA del Juez + botón de limpieza en 1 clic
        self.micro_marks_badge_text = ft.Text(
            "Micro-marcas detectadas: 0",
            size=11,
            weight=ft.FontWeight.W_600,
            color=WARN_AMBER,
        )
        self.micro_marks_detail_text = ft.Text("", size=10.5, color=TEXT_SECONDARY)
        self.clean_micro_marks_btn = ft.FilledButton(
            content="Limpiar micro-marcas (Juez)",
            icon=ft.Icons.CLEANING_SERVICES_ROUNDED,
            bgcolor=ACCENT_PRIMARY,
            color="#FFFFFF",
            visible=False,
            on_click=self._on_clean_micro_marks_click,
        )
        self.micro_marks_bar = ft.Container(
            bgcolor=WARN_BG,
            border=ft.Border.all(1, WARN_AMBER),
            border_radius=BORDER_RADIUS,
            padding=ft.Padding.symmetric(horizontal=10, vertical=7),
            visible=False,
            content=ft.Row(
                alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                wrap=True,
                spacing=8,
                controls=[
                    ft.Column(
                        spacing=2,
                        tight=True,
                        controls=[
                            self.micro_marks_badge_text,
                            self.micro_marks_detail_text,
                        ],
                    ),
                    self.clean_micro_marks_btn,
                ],
            ),
        )

        # 2 controles opcionales de estilo (solo para texto humanizado, visibles solo si la página tiene bloques editados)
        self.page_text_color_dropdown = ft.Dropdown(
            label="Color de texto",
            value="auto",
            width=165,
            dense=True,
            bgcolor=BG_CARD,
            color=TEXT_PRIMARY,
            border_color=BORDER_SUBTLE,
            border_radius=BORDER_RADIUS,
            text_size=11.5,
            on_select=self._on_page_style_override_change,
            options=[ft.DropdownOption(key=k, text=lbl) for k, lbl, _ in TEXT_COLOR_OPTIONS],
        )
        self.page_font_size_dropdown = ft.Dropdown(
            label="Tamaño fuente",
            value="auto",
            width=140,
            dense=True,
            bgcolor=BG_CARD,
            color=TEXT_PRIMARY,
            border_color=BORDER_SUBTLE,
            border_radius=BORDER_RADIUS,
            text_size=11.5,
            on_select=self._on_page_style_override_change,
            options=[ft.DropdownOption(key=k, text=lbl) for k, lbl in FONT_SIZE_OPTIONS],
        )
        self.page_style_controls_row = ft.Row(
            spacing=8,
            run_spacing=6,
            wrap=True,
            visible=False,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
            controls=[
                ft.Icon(ft.Icons.FORMAT_COLOR_TEXT_ROUNDED, size=15, color=TEXT_SECONDARY),
                self.page_text_color_dropdown,
                self.page_font_size_dropdown,
            ],
        )

        # Lista de tarjetas por bloque (sustituye la caja plana única)
        self.blocks_editor_col = ft.Column(
            spacing=10,
            scroll=ft.ScrollMode.AUTO,
            controls=[
                ft.Text(
                    "Carga y humaniza un PDF para ver aquí las tarjetas editables por bloque.",
                    size=12,
                    color=TEXT_MUTED,
                )
            ],
        )
        self.blocks_editor_container = ft.Container(
            expand=True,
            bgcolor=BG_CARD,
            border=ft.Border.all(1, BORDER_SUBTLE),
            border_radius=BORDER_RADIUS,
            padding=8,
            content=self.blocks_editor_col,
        )

        # =====================================================================
        # EXPORTACIÓN REAL (PDF / CANVA .PPTX / CANVA .CSV) — DROPDOWN COMPACTO
        # =====================================================================
        self.export_format_selector = ft.Dropdown(
            label="Formato",
            value="pdf_surgical",
            width=136,
            dense=True,
            bgcolor=BG_INPUT,
            color=TEXT_PRIMARY,
            border_color=BORDER_SUBTLE,
            border_radius=BORDER_RADIUS,
            text_size=12,
            on_select=self._on_export_format_change,
            options=[
                ft.DropdownOption(key="pdf_surgical", text="PDF"),
                ft.DropdownOption(key="pptx", text="Canva .pptx"),
                ft.DropdownOption(key="csv", text="Canva .csv"),
            ],
        )
        self.export_btn = ft.FilledButton(
            content="Exportar",
            icon=ft.Icons.FILE_DOWNLOAD_ROUNDED,
            bgcolor=ACCENT_PRIMARY,
            color="#FFFFFF",
            height=44,
            disabled=True,
            style=ft.ButtonStyle(
                padding=ft.Padding.symmetric(horizontal=22, vertical=10),
                shape=ft.RoundedRectangleBorder(radius=BORDER_RADIUS),
            ),
            on_click=self._on_export_document_click,
        )
        self.export_status_text = ft.Text(
            "Aplica Edición Quirúrgica transparente (fill=None) conservando 100% de fondos e ilustraciones (0 Info + 0 XMP).",
            size=11.5,
            color=TEXT_SECONDARY,
        )
        self.open_exported_file_btn = ft.OutlinedButton(
            content="Abrir archivo",
            icon=ft.Icons.OPEN_IN_NEW_ROUNDED,
            visible=False,
            on_click=self._on_open_exported_file,
        )
        self.open_exported_folder_btn = ft.OutlinedButton(
            content="Abrir carpeta",
            icon=ft.Icons.FOLDER_OPEN_ROUNDED,
            visible=False,
            on_click=self._on_open_exported_folder,
        )

        self._build_layout()

    # =========================================================================
    # UTILIDADES UI
    # =========================================================================
    @property
    def is_processing(self) -> bool:
        return bool(self._is_busy)

    def will_unmount(self):
        if self._is_busy:
            return

    def _safe_update(self):
        try:
            self.app_page.update()
        except Exception:
            pass

    def _start_loader(self, title: str, subtitle: str = "", progress: float | None = None):
        try:
            self.stickman_loader.start(
                title=title,
                subtitle=subtitle or title,
                generic_mode=True,
            )
            if progress is not None:
                self.stickman_loader.update_status(title, subtitle or title, progress=progress)
        except Exception:
            pass

    def _stop_loader(self, celebrate: bool = False, done_msg: str = "Documento listo"):
        try:
            if celebrate and self.stickman_loader.visible:
                try:
                    self.app_page.run_task(
                        self.stickman_loader.finish_approved_and_fade_out,
                        done_msg,
                    )
                    return
                except Exception:
                    pass
            self.stickman_loader.stop()
        except Exception:
            pass

    def _update_progress_granular(self, msg: str, val: float | None = None):
        self.progress_status_text.value = msg
        if val is not None:
            self.progress_bar.value = val
        if self.stickman_loader.visible:
            title = "Cargando PDF..." if self._is_loading_pdf else "Procesando PDF..."
            self.stickman_loader.update_status(title, msg, progress=val)
        try:
            self.progress_status_text.update()
            self.progress_bar.update()
        except Exception:
            pass

    def _show_toast(self, message: str, bgcolor: str = BG_CARD):
        snack = ft.SnackBar(
            content=ft.Text(message, size=12, color="#FFFFFF"),
            bgcolor=bgcolor,
            duration=3000,
        )
        try:
            self.app_page.overlay.append(snack)
            snack.open = True
            self.app_page.update()
        except Exception:
            pass

    def _set_busy(
        self,
        busy: bool,
        status_msg: str = "",
        progress_val: float | None = None,
        is_loading: bool = False,
    ):
        self._is_busy = busy
        self._is_loading_pdf = bool(busy and is_loading)
        has_pages = len(self.original_pages) > 0
        # Si está cargando, dejar visible 'Cancelar carga' y deshabilitar acciones pesadas
        self.load_pdf_btn.disabled = busy and (not is_loading)
        self.cancel_load_btn.visible = bool(busy and is_loading)
        self.main_action_btn.disabled = busy or (not has_pages)
        self.repeat_action_btn.disabled = busy or (not has_pages)
        self.export_btn.disabled = busy or (not has_pages)
        self.structural_shield_switch.disabled = busy
        self.prev_page_btn.disabled = busy or (self.active_page_idx <= 0)
        self.next_page_btn.disabled = busy or (self.active_page_idx >= max(0, len(self.original_pages) - 1))
        self.page_jump_dropdown.disabled = busy or (not has_pages)
        if busy:
            self.done_banner.visible = False
            self.progress_banner.visible = True
            self.progress_status_text.value = status_msg or "Procesando..."
            self.progress_bar.value = progress_val
            loader_title = "Cargando PDF..." if is_loading else "Procesando PDF..."
            self._start_loader(loader_title, status_msg or "Procesando...", progress=progress_val)
        else:
            self.progress_banner.visible = False
            self.cancel_load_btn.visible = False
            self._stop_loader(celebrate=False)
        self._safe_update()

    def _make_count_chip(self, label: str, value: str, color_hex: str) -> ft.Container:
        return ft.Container(
            bgcolor=BG_CARD,
            border=ft.Border.all(1, color_hex),
            border_radius=12,
            padding=ft.Padding.symmetric(horizontal=10, vertical=4),
            content=ft.Text(f"{label}: {value}", size=11, weight=ft.FontWeight.W_600, color=color_hex),
        )

    def _get_working_pdf_path(self) -> str | None:
        if self.current_pdf_path and os.path.exists(self.current_pdf_path):
            return self.current_pdf_path
        return None

    # =========================================================================
    # PASO 1: CARGA ASÍNCRONA DE PDF + BOTÓN "CANCELAR CARGA" INMEDIATO
    # =========================================================================
    def _on_cancel_load_click(self, e=None):
        """Aborta de inmediato la carga de PDF en curso y libera la UI al instante (1 solo page.update)."""
        self._load_cancel_event.set()
        self._load_token += 1
        self._is_loading_pdf = False
        self.pdf_file_status.value = "Carga cancelada. Puedes seleccionar otro archivo PDF de inmediato."
        self.pdf_file_status.color = WARN_AMBER
        self._set_busy(False)

    async def _on_pick_pdf_file(self, e):
        if (self._is_busy and not self._is_loading_pdf) or not self.file_picker:
            return
        files = await self.file_picker.pick_files(
            dialog_title="Seleccionar PDF para humanizar",
            allowed_extensions=["pdf"],
            allow_multiple=False,
        )
        if files and len(files) > 0 and files[0].path:
            pdf_path = files[0].path
            if not os.path.exists(pdf_path):
                self._show_toast("El archivo PDF seleccionado no existe.", ALERT_AI_RED)
                return

            # Si había una carga anterior activa, invalidar su token y cancelar su evento
            self._load_cancel_event.set()
            self._load_token += 1
            my_token = self._load_token
            my_cancel_ev = threading.Event()
            self._load_cancel_event = my_cancel_ev

            self._set_busy(True, f"Cargando {os.path.basename(pdf_path)}...", progress_val=None, is_loading=True)
            try:
                t0 = time.perf_counter()
                shield_on = bool(self.structural_shield_switch.value)
                data = await asyncio.to_thread(
                    self._read_pdf_off_main_thread,
                    pdf_path,
                    shield_on,
                    my_cancel_ev,
                )
                if my_token != self._load_token or my_cancel_ev.is_set() or data.get("cancelled"):
                    return
                t_io = time.perf_counter()
                self._apply_loaded_pdf_data(pdf_path, data)
                t_ui = time.perf_counter()
                _pdf_view_logger.info(
                    "[PDF Load] %s | io=%.3fs (open=%.3fs, extract=%.3fs, p1=%.3fs) | ui_apply=%.3fs | total=%.3fs",
                    os.path.basename(pdf_path),
                    t_io - t0,
                    data.get("t_open", 0.0),
                    data.get("t_extract", 0.0),
                    data.get("t_render", 0.0),
                    t_ui - t_io,
                    t_ui - t0,
                )
            except Exception as exc:
                if my_token == self._load_token and not my_cancel_ev.is_set():
                    self._show_toast(f"Error al cargar el PDF: {exc}", ALERT_AI_RED)
            finally:
                if my_token == self._load_token:
                    self._set_busy(False)
                    if not my_cancel_ev.is_set() and not is_pdf_ollama_warming_up():
                        t_warm = threading.Timer(0.8, prewarm_pdf_ollama_model)
                        t_warm.daemon = True
                        t_warm.start()

    @staticmethod
    def _read_pdf_off_main_thread(
        pdf_path: str,
        shield_on: bool,
        cancel_event: threading.Event | None = None,
    ) -> dict:
        """Lectura pura en hilo secundario en memoria (sin bloquear el archivo en Windows) con puntos de cancelación."""
        if cancel_event is not None and cancel_event.is_set():
            return {"cancelled": True}
        t0 = time.perf_counter()
        pdf_bytes = Path(pdf_path).read_bytes()
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        del pdf_bytes
        t1 = time.perf_counter()
        try:
            if cancel_event is not None and cancel_event.is_set():
                return {"cancelled": True}
            payload = PDFStructuralExtractor.extract_structured_pdf(
                pdf_path,
                structural_shield=shield_on,
                doc=doc,
            )
            t2 = time.perf_counter()
            if cancel_event is not None and cancel_event.is_set():
                return {"cancelled": True}
            classification = classify_pdf_document(doc, payload.get("pages") or [])
            preservable_regions = (
                extract_preservable_regions(doc, payload.get("pages") or [])
                if isinstance(classification, dict) and classification.get("doc_type") in ("infografia_latex", "infografia_canva")
                else None
            )
            rendered_p1 = render_pdf_page_b64(pdf_path, page_index=0, zoom=1.0, doc=doc)
            t3 = time.perf_counter()
        finally:
            doc.close()
        return {
            "cancelled": False,
            "payload": payload,
            "classification": classification,
            "preservable_regions": preservable_regions,
            "rendered_p1": rendered_p1,
            "t_open": t1 - t0,
            "t_extract": t2 - t1,
            "t_render": t3 - t2,
        }

    def _apply_loaded_pdf_data(self, pdf_path: str, data: dict):
        """Aplica los datos extraídos a los controles de Flet en un único pase limpio."""
        self.current_pdf_path = pdf_path
        if self.double_metadata_clean_switch.value:
            self.pdf_sanitize_status.value = "Metadatos (Info + XMP) se limpiarán automáticamente al exportar."
            self.pdf_sanitize_status.color = SAFE_HUMAN_GREEN
        else:
            self.pdf_sanitize_status.value = "Limpieza de metadatos al exportar desactivada."
            self.pdf_sanitize_status.color = TEXT_MUTED
        self.pdf_sanitize_status.visible = True

        self._page_render_cache.clear()
        self._page_preview_cache.clear()
        self._page_image_overrides = {}
        self._image_xref_replacements = {}
        self._page_style_overrides = {}
        self._humanize_block_cache.clear()
        self._block_versions.clear()
        self._block_version_idx.clear()
        self._manual_unlocked_blocks.clear()
        for tmr in list(self._fit_debounce_timers.values()):
            try:
                tmr.cancel()
            except Exception:
                pass
        self._fit_debounce_timers.clear()
        if self._live_preview_timer is not None:
            try:
                self._live_preview_timer.cancel()
            except Exception:
                pass
            self._live_preview_timer = None
        self._active_block_bbox = None
        self._live_preview_token += 1
        try:
            with open(pdf_path, "rb") as _pf:
                self._raw_pdf_bytes = _pf.read()
        except Exception:
            self._raw_pdf_bytes = None

        payload = data["payload"]
        self.extracted_payload = payload
        self.original_pages = deepcopy(payload.get("pages") or [])
        self.humanized_pages = deepcopy(payload.get("pages") or [])
        self.active_page_idx = 0
        self.scanned_pdf_banner.visible = bool(payload.get("is_scanned_or_outlined", False))

        # Diagnóstico de tipo de PDF, trazado editorial automático y reinicio de comparador
        cls_info = data.get("classification") if isinstance(data.get("classification"), dict) else None
        self.pdf_classification = cls_info
        self.preservable_regions = data.get("preservable_regions") if isinstance(data.get("preservable_regions"), dict) else None
        self._rebuilt_pdf_bytes = None
        self._rebuilt_page_b64_cache.clear()
        self._rebuilt_page_count = 0
        self._rebuilt_active_page_idx = 0
        self.preview_compare_selector.visible = False
        self.preview_compare_selector.selected = ["original"]
        if cls_info:
            d_type = str(cls_info.get("doc_type") or "")
            self.load_pdf_btn.visible = True
            self.load_pdf_btn.content = "Cambiar PDF"
            if d_type in ("infografia_latex", "infografia_canva"):
                self._selected_template_id = "C1" if d_type == "infografia_latex" else "D1"
            else:
                self._selected_template_id = "D1"

        # v10.41: Escaneo forense determinista de micro-marcas al cargar (<50 ms, sin LLM)
        self._refresh_micro_marks_summary(do_update=False)
        self._rebuild_package = None
        total_p_loaded = max(1, len(self.original_pages))
        self.range_start_field.value = "1"
        self.range_end_field.value = str(total_p_loaded)
        self._refresh_eta_estimate(do_update=False)
        fixable_init = int((self._micro_marks_summary or {}).get("fixable_blocks", 0) or 0)
        self._workflow_state = "CLEAN_MARKS" if fixable_init > 0 else "HUMANIZE"
        self._sync_main_action_button(do_update=False)

        h_counts = payload.get("hierarchy_counts") or {}
        self.blocks_summary_row.controls = [
            self._make_count_chip("Páginas", str(payload["page_count"]), ACCENT_SLATE),
            self._make_count_chip("Editables", str(payload["editable_count"]), SAFE_HUMAN_GREEN),
            self._make_count_chip("Protegidos", str(payload["protected_count"]), WARN_AMBER if payload["protected_count"] > 0 else TEXT_SECONDARY),
        ]
        self.blocks_summary_row.visible = True
        self.extract_stats_text.value = (
            f"{payload['editable_word_count']} palabras editables • "
            f"{h_counts.get('titulo', 0)} tít., {h_counts.get('subtitulo', 0)} subtít., "
            f"{h_counts.get('parrafo', 0)} párr., {h_counts.get('lista', 0)} list., {h_counts.get('tabla', 0)} tablas"
        )
        self.extract_stats_text.visible = True

        self.page_jump_dropdown.options = [
            ft.DropdownOption(key=str(i), text=f"Pág. {i + 1}")
            for i in range(len(self.original_pages))
        ]
        self.page_jump_dropdown.value = "0" if self.original_pages else None
        self.page_jump_dropdown.disabled = len(self.original_pages) == 0

        self._page_image_xrefs = dict(payload.get("image_xrefs_by_page") or {})
        self.pdf_file_status.value = (
            f"PDF activo: {os.path.basename(pdf_path)} "
            f"({'Presentación' if payload.get('doc_type') == 'presentacion' else 'Documento'})"
        )
        self.pdf_file_status.color = TEXT_PRIMARY
        self.has_humanized_output = False
        self.open_exported_file_btn.visible = False
        self.open_exported_folder_btn.visible = False
        self.view_toggle_selector.selected = ["original"]

        rendered_p1 = data.get("rendered_p1")
        if rendered_p1 and rendered_p1.get("b64_png"):
            self._page_render_cache[0] = rendered_p1["b64_png"]

        self._show_active_page(0, do_update=False)

    def _on_structural_shield_toggle(self, e):
        if self._is_busy:
            return
        target = self._get_working_pdf_path()
        if target:
            self._run_structural_extraction_sync(target)
            self._show_active_page(self.active_page_idx, do_update=True)

    def _load_pdf_worker(
        self,
        pdf_path: str,
        token: int | None = None,
        cancel_ev: threading.Event | None = None,
    ):
        my_token = self._load_token if token is None else token
        my_cancel = self._load_cancel_event if cancel_ev is None else cancel_ev
        try:
            shield_on = bool(self.structural_shield_switch.value)
            data = self._read_pdf_off_main_thread(pdf_path, shield_on, my_cancel)
            if my_token != self._load_token or my_cancel.is_set() or data.get("cancelled"):
                return
            self._apply_loaded_pdf_data(pdf_path, data)
        except Exception as exc:
            if my_token == self._load_token and not my_cancel.is_set():
                self._show_toast(f"Error al cargar el PDF: {exc}", ALERT_AI_RED)
        finally:
            if my_token == self._load_token:
                self._set_busy(False)
                if not my_cancel.is_set() and not is_pdf_ollama_warming_up():
                    t_warm = threading.Timer(0.8, prewarm_pdf_ollama_model)
                    t_warm.daemon = True
                    t_warm.start()

    def _run_structural_extraction_sync(self, working_pdf: str, doc=None):
        shield_on = bool(self.structural_shield_switch.value)
        payload = PDFStructuralExtractor.extract_structured_pdf(
            working_pdf,
            structural_shield=shield_on,
            doc=doc,
        )
        self.extracted_payload = payload
        self.original_pages = deepcopy(payload.get("pages") or [])
        self.humanized_pages = deepcopy(payload.get("pages") or [])
        self.active_page_idx = min(self.active_page_idx, max(0, len(self.original_pages) - 1))

        h_counts = payload.get("hierarchy_counts") or {}
        self.blocks_summary_row.controls = [
            self._make_count_chip("Páginas", str(payload["page_count"]), ACCENT_SLATE),
            self._make_count_chip("Editables", str(payload["editable_count"]), SAFE_HUMAN_GREEN),
            self._make_count_chip("Protegidos", str(payload["protected_count"]), WARN_AMBER if payload["protected_count"] > 0 else TEXT_SECONDARY),
        ]
        self.blocks_summary_row.visible = True
        self.extract_stats_text.value = (
            f"{payload['editable_word_count']} palabras editables • "
            f"{h_counts.get('titulo', 0)} tít., {h_counts.get('subtitulo', 0)} subtít., "
            f"{h_counts.get('parrafo', 0)} párr., {h_counts.get('lista', 0)} list., {h_counts.get('tabla', 0)} tablas"
        )
        self.extract_stats_text.visible = True

        self.page_jump_dropdown.options = [
            ft.DropdownOption(key=str(i), text=f"Pág. {i + 1}")
            for i in range(len(self.original_pages))
        ]
        self.page_jump_dropdown.value = str(self.active_page_idx) if self.original_pages else None
        self.page_jump_dropdown.disabled = len(self.original_pages) == 0

    # =========================================================================
    # VISOR DE PÁGINA (50%) + IMÁGENES RASTER BAJO DEMANDA (XREF)
    # =========================================================================
    def _show_active_page(self, page_idx: int, do_update: bool = True, doc=None):
        total = len(self.original_pages)
        if total == 0:
            self.page_indicator_text.value = "Página 0 de 0"
            self.prev_page_btn.disabled = True
            self.next_page_btn.disabled = True
            self.blocks_editor_col.controls = [
                ft.Text("Carga un PDF para ver aquí los bloques.", size=12, color=TEXT_MUTED)
            ]
            if do_update:
                self._safe_update()
            return

        safe_idx = max(0, min(total - 1, int(page_idx)))
        self.active_page_idx = safe_idx
        self.page_indicator_text.value = f"Página {safe_idx + 1} de {total}"
        self.page_jump_dropdown.value = str(safe_idx)
        self.prev_page_btn.disabled = self._is_busy or (safe_idx <= 0)
        self.next_page_btn.disabled = self._is_busy or (safe_idx >= total - 1)

        # Renderizado lazy bajo demanda con caché ligera (máximo 3 páginas en RAM)
        pdf_src = self._get_working_pdf_path()
        if pdf_src or doc is not None:
            b64_img = self._page_render_cache.get(safe_idx)
            if not b64_img:
                rendered = render_pdf_page_b64(pdf_src, page_index=safe_idx, zoom=1.0, doc=doc)
                if rendered and rendered.get("b64_png"):
                    b64_img = rendered["b64_png"]
                    if len(self._page_render_cache) >= 3:
                        oldest_k = next(iter(self._page_render_cache))
                        del self._page_render_cache[oldest_k]
                    self._page_render_cache[safe_idx] = b64_img
            if b64_img:
                self.large_page_preview_holder.content = build_base64_image(b64_img, height=500)

        self._sync_page_image_controls(do_update=False)
        self._sync_editor_for_active_page(do_update=False)
        if do_update:
            self._safe_update()

    def _sync_page_image_controls(self, do_update: bool = True):
        """Evalúa solo al ver la página si hay imágenes raster con xref válido."""
        has_pages = len(self.original_pages) > 0
        if not has_pages:
            self.page_img_status_text.value = "Carga un PDF para inspeccionar imágenes de la página."
            self.page_img_status_text.color = TEXT_MUTED
            self.humanize_page_img_btn.visible = False
            self.page_img_intensity_dropdown.visible = False
            self.replace_page_img_btn.visible = False
            self.search_real_photo_btn.visible = False
            self.restore_page_img_btn.visible = False
            if do_update:
                self._safe_update()
            return

        p_num = self.active_page_idx + 1
        xrefs = [int(x) for x in (self._page_image_xrefs.get(p_num) or []) if int(x) > 0]
        has_repl = bool(self._image_xref_replacements.get(p_num))

        if xrefs:
            self.humanize_page_img_btn.visible = True
            self.humanize_page_img_btn.disabled = self._is_busy
            self.page_img_intensity_dropdown.visible = True
            self.page_img_intensity_dropdown.disabled = self._is_busy
            self.replace_page_img_btn.visible = True
            self.replace_page_img_btn.disabled = self._is_busy
            self.search_real_photo_btn.visible = True
            self.search_real_photo_btn.disabled = self._is_busy
            self.restore_page_img_btn.visible = has_repl
            self.restore_page_img_btn.disabled = self._is_busy
            if has_repl:
                self.page_img_status_text.value = (
                    f"Página {p_num}: imagen raster (xref {xrefs[0]}) actualizada y lista para exportar."
                )
                self.page_img_status_text.color = SAFE_HUMAN_GREEN
            else:
                self.page_img_status_text.value = (
                    f"Página {p_num}: {len(xrefs)} imagen(es) raster detectada(s) (xref {xrefs[0]})."
                )
                self.page_img_status_text.color = TEXT_SECONDARY
        else:
            self.humanize_page_img_btn.visible = False
            self.humanize_page_img_btn.disabled = True
            self.page_img_intensity_dropdown.visible = False
            self.page_img_intensity_dropdown.disabled = True
            self.replace_page_img_btn.visible = False
            self.replace_page_img_btn.disabled = True
            self.search_real_photo_btn.visible = False
            self.search_real_photo_btn.disabled = True
            self.restore_page_img_btn.visible = False
            self.restore_page_img_btn.disabled = True
            self.page_img_status_text.value = (
                "Esta página contiene ilustraciones vectoriales que no se pueden procesar como imagen raster."
            )
            self.page_img_status_text.color = TEXT_MUTED

        if do_update:
            self._safe_update()

    def apply_clean_bytes_to_active_page_xref(self, raw_bytes: bytes, source_label: str = "Imagen") -> bool:
        """Limpia EXIF con `strip_image_metadata_pillow()` y asigna al `xref` activo manteniendo proporción."""
        if not raw_bytes:
            return False
        p_num = self.active_page_idx + 1
        xrefs = [int(x) for x in (self._page_image_xrefs.get(p_num) or []) if int(x) > 0]
        if not xrefs:
            return False
        clean_b, meta = strip_image_metadata_pillow(raw_bytes)
        target_xref = xrefs[0]
        self._image_xref_replacements.setdefault(p_num, {})[target_xref] = clean_b
        self._page_image_overrides[p_num] = [{
            "page": p_num,
            "xref": target_xref,
            "bytes": clean_b,
            "custom_name": source_label,
            **meta,
        }]
        self._sync_page_image_controls(do_update=True)
        self._schedule_live_surgical_preview(delay_s=0.0, invalidate_page=True)
        return True

    def _on_humanize_page_image_click(self, e):
        if self._is_busy or not self.original_pages:
            return
        self.humanize_active_page_image(
            intensity=str(self.page_img_intensity_dropdown.value or "medio"),
            run_async=True,
        )

    def humanize_active_page_image(self, intensity: str = "medio", run_async: bool = True) -> bool:
        """Extrae el xref raster activo del PDF y aplica `humanize_image()` en segundo plano."""
        p_num = self.active_page_idx + 1
        xrefs = [int(x) for x in (self._page_image_xrefs.get(p_num) or []) if int(x) > 0]
        if not xrefs:
            return False
        target_xref = xrefs[0]

        def _work() -> bool:
            ok = False
            try:
                raw_b = (self._image_xref_replacements.get(p_num) or {}).get(target_xref)
                if not raw_b:
                    pdf_bytes = self._raw_pdf_bytes
                    if not pdf_bytes and self.current_pdf_path and os.path.exists(self.current_pdf_path):
                        with open(self.current_pdf_path, "rb") as f_p:
                            pdf_bytes = f_p.read()
                    if not pdf_bytes:
                        return False
                    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc_tmp:
                        ext_img = doc_tmp.extract_image(target_xref) or {}
                        raw_b = ext_img.get("image")
                if not raw_b:
                    return False

                res = humanize_image(
                    source=raw_b,
                    intensity=intensity,
                    inject_camera_exif=False,
                    respect_classifier=False,
                )
                ok = self.apply_clean_bytes_to_active_page_xref(
                    res["image_bytes_out"],
                    source_label=f"humanizada_{intensity}",
                )
                if ok:
                    self._show_toast(
                        f"Imagen (xref {target_xref}) humanizada ({res['intensity_used']}, 0 metadatos) en Página {p_num}.",
                        SAFE_HUMAN_GREEN,
                    )
                return ok
            except Exception as exc:
                self._show_toast(f"No se pudo humanizar la imagen raster: {exc}", ALERT_AI_RED)
                return False
            finally:
                self._stop_loader(celebrate=False)
                self.humanize_page_img_btn.disabled = self._is_busy
                self._safe_update()

        if run_async:
            self.humanize_page_img_btn.disabled = True
            self.page_img_status_text.value = f"Humanizando imagen raster (xref {target_xref}) en Página {p_num}..."
            self._start_loader(
                "Procesando imagen...",
                f"Humanizando imagen raster (xref {target_xref}) en Página {p_num}",
            )
            self._safe_update()
            threading.Thread(target=_work, daemon=True).start()
            return True
        return _work()

    def _on_search_real_photo_click(self, e):
        if self._is_busy or not self.original_pages:
            return
        p_num = self.active_page_idx + 1
        xrefs = [int(x) for x in (self._page_image_xrefs.get(p_num) or []) if int(x) > 0]
        if not xrefs:
            self._show_toast(
                "Esta página contiene ilustraciones vectoriales que no se pueden procesar como imagen raster.",
                WARN_AMBER,
            )
            return

        query_tf = ft.TextField(
            label="Buscar fotografía real en Wikimedia Commons",
            hint_text="Ej. university library, laboratory microscope, modern office",
            value="education study workspace",
            dense=True,
            expand=True,
            bgcolor=BG_INPUT,
            color=TEXT_PRIMARY,
            border_color=BORDER_SUBTLE,
        )
        status_lbl = ft.Text("Escribe un término y presiona Buscar (100% gratis, sin API key).", size=11.5, color=TEXT_SECONDARY)
        results_col = ft.Column(spacing=8, scroll=ft.ScrollMode.AUTO, height=340, width=560)

        dlg = ft.AlertDialog(
            modal=True,
            bgcolor=BG_CARD,
            title=ft.Row(
                spacing=8,
                controls=[
                    ft.Icon(ft.Icons.PUBLIC_ROUNDED, size=18, color=ACCENT_PRIMARY),
                    ft.Text(f"Buscar foto real (Página {p_num}, xref {xrefs[0]})", size=14, weight=ft.FontWeight.W_700, color=TEXT_PRIMARY),
                ],
            ),
            content=ft.Column(
                spacing=8,
                tight=True,
                width=580,
                controls=[
                    ft.Row(
                        spacing=8,
                        controls=[
                            query_tf,
                            ft.FilledButton(
                                content="Buscar",
                                icon=ft.Icons.SEARCH_ROUNDED,
                                bgcolor=ACCENT_PRIMARY,
                                color="#FFFFFF",
                                on_click=lambda _: _run_search(),
                            ),
                        ],
                    ),
                    status_lbl,
                    results_col,
                ],
            ),
            actions=[
                ft.TextButton(content="Cerrar", on_click=lambda _: _close_dlg()),
            ],
        )

        def _close_dlg():
            try:
                self.app_page.pop_dialog()
            except Exception:
                dlg.open = False
            self._safe_update()

        def _use_photo(item: dict):
            status_lbl.value = f"Descargando y limpiando EXIF de «{item.get('title', '')[:40]}»..."
            self._start_loader("Descargando foto real...", f"Aplicando foto en Página {p_num}")
            self._safe_update()

            def _dl_work():
                try:
                    raw_b = RealImageFetcher.download_photo_bytes(item.get("download_url") or item.get("preview_url"))
                    if not raw_b:
                        status_lbl.value = "No se pudo descargar la foto (verifica tu conexión)."
                        self._safe_update()
                        return
                    ok = self.apply_clean_bytes_to_active_page_xref(
                        raw_b,
                        source_label=item.get("title", "wikimedia_photo"),
                    )
                    if ok:
                        _close_dlg()
                        self._show_toast(
                            f"Foto real aplicada (sin EXIF, proporción preservada) en Página {p_num}.",
                            SAFE_HUMAN_GREEN,
                        )
                finally:
                    self._stop_loader(celebrate=False)

            threading.Thread(target=_dl_work, daemon=True).start()

        def _run_search():
            q = (query_tf.value or "").strip()
            if not q:
                return
            status_lbl.value = "Buscando en Wikimedia Commons..."
            results_col.controls.clear()
            self._safe_update()

            def _srch_work():
                res = RealImageFetcher.search_wikimedia_photos(q, limit=6, timeout_sec=8.0)
                items = res.get("results") or []
                status_lbl.value = res.get("message", "")
                results_col.controls.clear()
                for it in items:
                    thumb_b = RealImageFetcher.download_photo_bytes(it.get("preview_url"), timeout_sec=6.0)
                    thumb_ctrl = (
                        ft.Image(src=thumb_b, width=104, height=72, fit=ft.BoxFit.COVER, border_radius=6)
                        if thumb_b
                        else ft.Container(
                            width=104,
                            height=72,
                            bgcolor=BG_INPUT,
                            border_radius=6,
                            alignment=ft.Alignment(0, 0),
                            content=ft.Icon(ft.Icons.IMAGE_OUTLINED, size=24, color=TEXT_MUTED),
                        )
                    )
                    results_col.controls.append(
                        ft.Container(
                            bgcolor=BG_INPUT,
                            border=ft.Border.all(1, BORDER_SUBTLE),
                            border_radius=8,
                            padding=8,
                            content=ft.Row(
                                spacing=10,
                                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                                controls=[
                                    thumb_ctrl,
                                    ft.Column(
                                        expand=True,
                                        spacing=3,
                                        tight=True,
                                        controls=[
                                            ft.Text(it.get("title", ""), size=11.5, weight=ft.FontWeight.W_600, color=TEXT_PRIMARY, max_lines=1, overflow=ft.TextOverflow.ELLIPSIS),
                                            ft.Text(f"Autor: {it.get('author', '--')}", size=10.5, color=TEXT_SECONDARY, max_lines=1, overflow=ft.TextOverflow.ELLIPSIS),
                                            ft.Text(f"Licencia: {it.get('license', '--')}", size=10.5, color=SAFE_HUMAN_GREEN, max_lines=1, overflow=ft.TextOverflow.ELLIPSIS),
                                        ],
                                    ),
                                    ft.FilledButton(
                                        content="Usar foto",
                                        bgcolor=ACCENT_PRIMARY,
                                        color="#FFFFFF",
                                        on_click=lambda _, cand=it: _use_photo(cand),
                                    ),
                                ],
                            ),
                        )
                    )
                self._safe_update()

            threading.Thread(target=_srch_work, daemon=True).start()

        try:
            self.app_page.show_dialog(dlg)
        except Exception:
            self.app_page.overlay.append(dlg)
            dlg.open = True
            self._safe_update()

    async def _on_replace_page_image_click(self, e):
        if self._is_busy or not self.file_picker or not self.original_pages:
            return
        p_num = self.active_page_idx + 1
        xrefs = [int(x) for x in (self._page_image_xrefs.get(p_num) or []) if int(x) > 0]
        if not xrefs:
            self._show_toast(
                "Esta página contiene ilustraciones vectoriales que no se pueden procesar como imagen raster.",
                WARN_AMBER,
            )
            return
        files = await self.file_picker.pick_files(
            dialog_title=f"Reemplazar imagen raster (xref {xrefs[0]}) en Página {p_num}",
            file_type=ft.FilePickerFileType.IMAGE,
            allow_multiple=False,
        )
        if files and len(files) > 0 and files[0].path:
            self.replace_active_page_image(files[0].path)

    def replace_active_page_image(self, image_path: str):
        if not image_path or not os.path.exists(image_path):
            return
        p_num = self.active_page_idx + 1
        xrefs = [int(x) for x in (self._page_image_xrefs.get(p_num) or []) if int(x) > 0]
        if not xrefs:
            return
        try:
            with open(image_path, "rb") as f:
                raw_b = f.read()
            ok = self.apply_clean_bytes_to_active_page_xref(raw_b, source_label=os.path.basename(image_path))
            del raw_b
            if ok:
                self._show_toast(
                    f"Imagen limpia (sin EXIF) lista para reemplazar xref {xrefs[0]} en Página {p_num}.",
                    SAFE_HUMAN_GREEN,
                )
        except Exception as exc:
            self._show_toast(f"No se pudo cargar la imagen: {exc}", ALERT_AI_RED)

    def _on_restore_page_image_click(self, e):
        p_num = self.active_page_idx + 1
        self._image_xref_replacements.pop(p_num, None)
        self._page_image_overrides.pop(p_num, None)
        self._sync_page_image_controls(do_update=True)
        self._schedule_live_surgical_preview(delay_s=0.0, invalidate_page=True)
        self._show_toast(f"Imagen original restaurada en Página {p_num}.", ACCENT_SLATE)

    # =========================================================================
    # PANEL DERECHO: CANDADO DE TÉRMINOS, ESTILO POR PÁGINA Y TARJETAS DE BLOQUE
    # =========================================================================
    def _parse_protected_terms(self) -> list[str]:
        raw = str(self.protected_terms_field.value or "")
        terms = [t.strip() for t in raw.split(",") if t.strip()]
        # Deduplicar preservando orden
        seen: set[str] = set()
        out: list[str] = []
        for t in terms:
            tl = t.lower()
            if tl not in seen:
                seen.add(tl)
                out.append(t)
        return out

    def _on_apply_protected_terms(self, e=None):
        terms = self._parse_protected_terms()
        self._session_protected_terms = terms
        if terms:
            self.protected_terms_status.value = (
                f"Candado activo en sesión ({len(terms)} término(s)): {', '.join(terms[:6])}"
                + ("..." if len(terms) > 6 else "")
            )
            self.protected_terms_status.visible = True
        else:
            self.protected_terms_status.value = ""
            self.protected_terms_status.visible = False
        self._safe_update()

    def _on_page_style_override_change(self, e):
        if not self.original_pages:
            return
        p_num = self.active_page_idx + 1
        c_key = self.page_text_color_dropdown.value or "auto"
        sz_key = self.page_font_size_dropdown.value or "auto"

        ov: dict = {}
        for k, _, rgb_val in TEXT_COLOR_OPTIONS:
            if k == c_key and rgb_val is not None:
                ov["color_key"] = k
                ov["text_color_rgb"] = rgb_val
                break
        if sz_key != "auto":
            try:
                ov["size_key"] = sz_key
                ov["font_size"] = float(sz_key)
            except Exception:
                pass

        if ov:
            self._page_style_overrides[p_num] = ov
        else:
            self._page_style_overrides.pop(p_num, None)
        self._safe_update()

    def _page_has_edited_blocks(self, page_idx: int) -> bool:
        if page_idx < 0 or page_idx >= len(self.humanized_pages):
            return False
        for blk in (self.humanized_pages[page_idx].get("blocks") or []):
            hum = blk.get("humanized")
            orig = str(blk.get("original") or "").strip()
            if isinstance(hum, str) and hum.strip() and hum.strip().lower() != orig.lower():
                return True
        return False

    def _refresh_micro_marks_summary(self, do_update: bool = True):
        """Ejecuta el escáner forense determinista sobre `humanized_pages` y actualiza el badge del Juez."""
        summary = scan_pdf_ai_micro_marks(self.humanized_pages)
        self._micro_marks_summary = summary
        total_m = int(summary.get("total_marks", 0))
        fixable_b = int(summary.get("fixable_blocks", 0))
        by_cat = summary.get("by_category") or {}

        if total_m > 0:
            parts = []
            if by_cat.get("structural_prompt_leak", 0):
                parts.append(f"{by_cat['structural_prompt_leak']} fugas ZONA/REGLA")
            if by_cat.get("invisible_unicode", 0):
                parts.append(f"{by_cat['invisible_unicode']} Unicode/guiones IA")
            if by_cat.get("ai_cliche_lexical", 0):
                parts.append(f"{by_cat['ai_cliche_lexical']} clichés IA")
            if by_cat.get("broken_punctuation", 0):
                parts.append(f"{by_cat['broken_punctuation']} puntuación")
            self.micro_marks_badge_text.value = f"Micro-marcas detectadas: {total_m}"
            self.micro_marks_detail_text.value = " · ".join(parts)
            self.clean_micro_marks_btn.content = f"Limpiar micro-marcas ({fixable_b})"
            self.clean_micro_marks_btn.visible = fixable_b > 0
            self.micro_marks_bar.visible = False  # Integrado en la barra compacta superior (v10.43)
        else:
            self.micro_marks_badge_text.value = "Micro-marcas detectadas: 0"
            self.micro_marks_detail_text.value = ""
            self.clean_micro_marks_btn.content = "Limpiar micro-marcas"
            self.clean_micro_marks_btn.visible = False
            self.micro_marks_bar.visible = False
        if do_update:
            self._safe_update()

    def _is_infographic_doc(self) -> bool:
        d_type = str((self.pdf_classification or {}).get("doc_type") or "")
        return d_type in ("infografia_latex", "infografia_canva")

    def _is_beta_templates_enabled(self) -> bool:
        """v10.59: Reconstrucción Editorial unificada siempre disponible para infografías (sin Beta)."""
        return self._is_infographic_doc()

    def _get_selected_page_range(self) -> tuple[int, int]:
        total = max(1, len(self.original_pages))
        try:
            s_p = int(str(self.range_start_field.value or "1").strip())
        except Exception:
            s_p = 1
        try:
            e_p = int(str(self.range_end_field.value or str(total)).strip())
        except Exception:
            e_p = total
        s_p = max(1, min(total, s_p))
        e_p = max(s_p, min(total, e_p))
        return s_p, e_p

    def _refresh_eta_estimate(self, do_update: bool = False):
        if not self.original_pages:
            self.eta_estimate_text.value = ""
            self.eta_estimate_text.visible = False
            if do_update:
                self._safe_update()
            return
        s_p, e_p = self._get_selected_page_range()
        proc_sel = "humanize_all"
        eta = estimate_pdf_humanize_seconds(
            self.original_pages,
            start_page=s_p,
            end_page=e_p,
            processing_mode=proc_sel,
        )
        self.eta_estimate_text.value = (
            f"Estimado: {eta['estimated_label']} (pág. {s_p}–{e_p}, {eta['eligible_blocks']} bloq.)"
        )
        self.eta_estimate_text.visible = True
        if do_update:
            self._safe_update()

    def _on_page_range_change(self, e=None):
        self._refresh_eta_estimate(do_update=True)

    def _sync_main_action_button(self, do_update: bool = False):
        """
        v10.45c + Grupo C: Actualiza el botón único de acción principal (`main_action_btn`),
        `repeat_action_btn` y el énfasis de `export_btn` según `_workflow_state` y el interruptor Beta:
          CLEAN_MARKS -> HUMANIZE -> [REBUILD_READY si Beta activo] -> READY_TO_EXPORT.
        """
        has_pages = len(self.original_pages) > 0
        state = self._workflow_state if has_pages else "IDLE"
        fixable_m = int((self._micro_marks_summary or {}).get("fixable_blocks", 0) or 0)
        use_beta_flow = self._is_beta_templates_enabled()

        if state == "IDLE":
            self.main_action_btn.visible = True
            self.main_action_btn.content = "Humanizar PDF"
            self.main_action_btn.icon = ft.Icons.AUTO_FIX_HIGH_ROUNDED
            self.main_action_btn.bgcolor = ACCENT_PRIMARY
            self.main_action_btn.disabled = True
            self.repeat_action_btn.visible = False
            self.export_btn.bgcolor = ACCENT_SLATE
        elif state == "CLEAN_MARKS":
            self.main_action_btn.visible = True
            self.main_action_btn.content = f"Limpiar marcas ({fixable_m})" if fixable_m > 0 else "Limpiar marcas"
            self.main_action_btn.icon = ft.Icons.CLEANING_SERVICES_ROUNDED
            self.main_action_btn.bgcolor = WARN_AMBER
            self.main_action_btn.disabled = self._is_busy
            self.repeat_action_btn.visible = False
            self.export_btn.bgcolor = ACCENT_SLATE
        elif state == "HUMANIZE":
            self.main_action_btn.visible = True
            self.main_action_btn.content = "Preparar y humanizar" if use_beta_flow else "Humanizar PDF"
            self.main_action_btn.icon = ft.Icons.AUTO_FIX_HIGH_ROUNDED
            self.main_action_btn.bgcolor = ACCENT_PRIMARY
            self.main_action_btn.disabled = self._is_busy
            self.repeat_action_btn.visible = False
            self.export_btn.bgcolor = ACCENT_SLATE
        elif state == "REBUILD_READY" and use_beta_flow:
            self.main_action_btn.visible = True
            self.main_action_btn.content = "Preparar reconstrucción"
            self.main_action_btn.icon = ft.Icons.LAYERS_ROUNDED
            self.main_action_btn.bgcolor = ACCENT_PRIMARY
            self.main_action_btn.disabled = self._is_busy
            self.repeat_action_btn.visible = True
            self.repeat_action_btn.disabled = self._is_busy
            self.export_btn.bgcolor = ACCENT_PRIMARY
        else:  # READY_TO_EXPORT
            self.main_action_btn.visible = False
            self.repeat_action_btn.visible = True
            self.repeat_action_btn.disabled = self._is_busy
            self.export_btn.bgcolor = ACCENT_PRIMARY

        if do_update:
            self._safe_update()

    def _on_main_action_click(self, e=None):
        """Despacha la acción secuencial correspondiente al estado actual del documento."""
        if self._is_busy or not self.original_pages:
            return
        if self._workflow_state == "CLEAN_MARKS":
            self._on_clean_micro_marks_click(e)
        elif self._workflow_state == "HUMANIZE":
            if self._is_beta_templates_enabled():
                self._on_prepare_type_c_click(e)
            else:
                self._on_humanize_pdf_click(e)
        elif self._workflow_state == "REBUILD_READY" and self._is_beta_templates_enabled():
            self._on_prepare_rebuild_click(e)

    def _render_rebuilt_preview_page(self, page_idx: int, do_update: bool = True):
        """Renderiza en el visor izquierdo la página `page_idx` del PDF reconstruido con PyMuPDF."""
        if not self._rebuilt_pdf_bytes or self._rebuilt_page_count <= 0:
            return
        safe_i = max(0, min(self._rebuilt_page_count - 1, int(page_idx)))
        self._rebuilt_active_page_idx = safe_i
        b64_png = self._rebuilt_page_b64_cache.get(safe_i)
        if not b64_png:
            doc_r = fitz.open(stream=self._rebuilt_pdf_bytes, filetype="pdf")
            try:
                rend = render_pdf_page_b64(None, page_index=safe_i, zoom=1.15, doc=doc_r)
                b64_png = (rend or {}).get("b64_png") or ""
            finally:
                doc_r.close()
            if b64_png:
                self._rebuilt_page_b64_cache[safe_i] = b64_png
        if b64_png:
            self.large_page_preview_holder.content = build_base64_image(b64_png, height=500)
        self.page_indicator_text.value = f"Reconstruido {safe_i + 1} / {self._rebuilt_page_count}"
        self.prev_page_btn.disabled = self._is_busy or (safe_i <= 0)
        self.next_page_btn.disabled = self._is_busy or (safe_i >= self._rebuilt_page_count - 1)
        if do_update:
            self._safe_update()

    def _on_preview_compare_change(self, e=None):
        """Alterna el visor izquierdo entre el PDF Original y el PDF Reconstruido."""
        sel = list(self.preview_compare_selector.selected or ["original"])
        mode = sel[0] if sel else "original"
        if mode == "reconstruido" and self._rebuilt_pdf_bytes:
            self._render_rebuilt_preview_page(self._rebuilt_active_page_idx, do_update=True)
        else:
            self._show_active_page(self.active_page_idx, do_update=True)

    def _on_prepare_rebuild_click(self, e=None):
        """Ensambla la reconstrucción editorial unificada (PyMuPDF) y activa el comparador."""
        if self._is_busy or not self.humanized_pages:
            return
        src_bytes = self._raw_pdf_bytes
        if not src_bytes and self.current_pdf_path and os.path.exists(self.current_pdf_path):
            try:
                src_bytes = Path(self.current_pdf_path).read_bytes()
                self._raw_pdf_bytes = src_bytes
            except Exception:
                src_bytes = None
        if not src_bytes:
            self._show_toast("No se encontraron los bytes del PDF origen para reconstruir.", ALERT_AI_RED)
            return

        reg_data = self.preservable_regions
        if reg_data is None:
            doc_tmp = fitz.open(stream=src_bytes, filetype="pdf")
            try:
                reg_data = extract_preservable_regions(doc_tmp, self.humanized_pages)
            finally:
                doc_tmp.close()
            self.preservable_regions = reg_data

        tpl_id = str(self._selected_template_id or ("C1" if (self.pdf_classification or {}).get("doc_type") == "infografia_latex" else "D1")).upper()
        res = rebuild_infographic_with_template(
            source_pdf_bytes=src_bytes,
            pages_data=self.humanized_pages,
            preserved_regions=reg_data,
            template_id=tpl_id,
            output_pdf_path=None,
            clean_metadata=bool(self.double_metadata_clean_switch.value),
        )
        if not res.get("success") or not res.get("pdf_bytes"):
            self._show_toast("No se pudo ensamblar la reconstrucción editorial.", ALERT_AI_RED)
            return

        self._rebuilt_pdf_bytes = res["pdf_bytes"]
        self._rebuilt_page_b64_cache.clear()
        self._rebuilt_page_count = int(res.get("page_count", 1) or 1)
        self._rebuilt_active_page_idx = 0
        self._rebuild_package = {
            "template_id": tpl_id,
            "page_count": self._rebuilt_page_count,
            "regions_placed": int(res.get("regions_placed", 0) or 0),
            "text_blocks_placed": int(res.get("text_blocks_placed", 0) or 0),
            "ready": True,
        }
        self._workflow_state = "READY_TO_EXPORT"
        self.preview_compare_selector.visible = True
        self.preview_compare_selector.selected = ["reconstruido"]
        msg = (
            f"Reconstrucción editorial lista: {self._rebuilt_page_count} pág., "
            f"{res.get('regions_placed', 0)} región(es) preservadas y {res.get('text_blocks_placed', 0)} bloque(s) limpios. Pulsa Exportar."
        )
        self.done_banner.bgcolor = SAFE_HUMAN_BG
        self.done_banner.border = ft.Border.all(1.2, SAFE_HUMAN_GREEN)
        self.done_banner_text.color = SAFE_HUMAN_GREEN
        self.done_banner_text.value = msg
        self.done_banner.visible = True
        self._sync_main_action_button(do_update=False)
        self._render_rebuilt_preview_page(0, do_update=True)

    def _on_repeat_action_click(self, e=None):
        """Permite regresar al estado HUMANIZE para reintentar con otros parámetros."""
        if self._is_busy or not self.original_pages:
            return
        self._rebuilt_pdf_bytes = None
        self._rebuilt_page_b64_cache.clear()
        self._rebuilt_page_count = 0
        self.preview_compare_selector.visible = False
        self.preview_compare_selector.selected = ["original"]
        self._workflow_state = "HUMANIZE"
        self._sync_main_action_button(do_update=False)
        self._show_active_page(self.active_page_idx, do_update=True)

    def _on_clean_micro_marks_click(self, e):
        """Aplica limpieza quirúrgica en 1 clic sobre micro-marcas corregibles sin tocar fórmulas ni autores."""
        if not self.humanized_pages or self._is_busy:
            return
        cleaned_n = apply_pdf_micro_marks_cleanup(self.humanized_pages)
        self._refresh_micro_marks_summary(do_update=False)
        self._workflow_state = "HUMANIZE"
        self._sync_main_action_button(do_update=False)
        if cleaned_n > 0:
            self.has_humanized_output = True
            self._page_preview_cache.clear()
            self.view_toggle_selector.selected = ["humanizado"]
            self._sync_editor_for_active_page(do_update=False)
            self._schedule_live_surgical_preview(delay_s=0.0, invalidate_page=True)
            self._show_toast(
                f"Juez limpió micro-marcas en {cleaned_n} bloque(s) (original conservado intacto).",
                SAFE_HUMAN_GREEN,
            )
        else:
            self._show_toast("No hay micro-marcas automáticas pendientes por limpiar.", ACCENT_SLATE)
        self._safe_update()

    def _schedule_live_surgical_preview(
        self,
        active_bbox: list[float] | tuple[float, ...] | None = None,
        delay_s: float = 0.40,
        invalidate_page: bool = False,
    ):
        """
        v10.43: Vista previa quirúrgica en 2 capas:
        - Si `invalidate_page=False` y la página está en caché, solo dibuja el overlay naranja con Pillow (<25 ms).
        - Si `invalidate_page=True`, invalida únicamente la caché de la página activa y re-renderiza con debounce.
        """
        if active_bbox is not None:
            self._active_block_bbox = list(active_bbox)
        if not self._raw_pdf_bytes or not self.humanized_pages:
            return
        if invalidate_page:
            self._page_preview_cache.pop(self.active_page_idx, None)
        if self._live_preview_timer is not None:
            try:
                self._live_preview_timer.cancel()
            except Exception:
                pass
            self._live_preview_timer = None

        self._live_preview_token += 1
        token = self._live_preview_token

        def _dispatch():
            try:
                self.app_page.run_task(self._run_live_surgical_preview_async, token)
            except Exception:
                pass

        if delay_s <= 0.0:
            _dispatch()
        else:
            tmr = threading.Timer(float(delay_s), _dispatch)
            tmr.daemon = True
            self._live_preview_timer = tmr
            tmr.start()

    async def _run_live_surgical_preview_async(self, token: int):
        if token != self._live_preview_token or not self._raw_pdf_bytes:
            return
        idx = self.active_page_idx
        if idx < 0 or idx >= len(self.humanized_pages):
            return
        p_num = idx + 1
        bbox_hl = list(self._active_block_bbox) if self._active_block_bbox else None

        cached_base = self._page_preview_cache.get(idx)
        if cached_base is not None:
            base_png, dims = cached_base
        else:
            page_snapshot = deepcopy(self.humanized_pages[idx])
            p_ov = dict(self._page_style_overrides.get(p_num) or {})
            p_imgs = dict(self._image_xref_replacements.get(p_num) or {})
            raw_bytes = self._raw_pdf_bytes
            base_png, dims = await asyncio.to_thread(
                render_single_page_surgical_image,
                raw_bytes,
                page_snapshot,
                1.0,
                None,
                p_ov,
                p_imgs,
            )
            if token != self._live_preview_token or not base_png:
                return
            self._page_preview_cache[idx] = (base_png, dims)

        b64_img = await asyncio.to_thread(draw_active_bbox_overlay_b64, base_png, dims, bbox_hl)
        if token != self._live_preview_token or not b64_img:
            return
        self.large_page_preview_holder.content = build_base64_image(b64_img, height=520)
        self._safe_update()

    def _on_focus_block_card(self, blk: dict):
        """Resalta al instante (<25 ms vía caché) la caja del bloque enfocado en el visor izquierdo."""
        bb = blk.get("bbox")
        if isinstance(bb, (list, tuple)) and len(bb) == 4:
            self._schedule_live_surgical_preview(active_bbox=bb, delay_s=0.0, invalidate_page=False)

    def _on_restore_single_block(self, blk: dict):
        """v10.42/43: Restaura únicamente este bloque a su texto original e invalida caché de esta página."""
        orig_t = str(blk.get("original") or "").strip()
        blk["humanized"] = None
        blk["user_edited"] = False
        blk["text"] = orig_t
        blk["texto_final"] = orig_t
        blk["word_count"] = len(orig_t.split())
        self._refresh_micro_marks_summary(do_update=False)
        self._sync_editor_for_active_page(do_update=False)
        self._schedule_live_surgical_preview(active_bbox=blk.get("bbox"), delay_s=0.0, invalidate_page=True)
        self._show_toast("Bloque restaurado a su texto original.", ACCENT_SLATE)
        self._safe_update()

    def _on_unlock_protected_block(self, blk: dict):
        """Desbloquea manualmente un bloque protegido en sesión (con aviso si es fórmula)."""
        bid = str(blk.get("block_id") or blk.get("id") or "")
        if not bid:
            return
        self._manual_unlocked_blocks.add(bid)
        self.view_toggle_selector.selected = ["humanizado"]
        reason = str(blk.get("protection_reason") or "").lower()
        if any(k in reason for k in ("fórmula", "formula", "ecuación", "ecuacion", "matemát")):
            self._show_toast("Bloque de fórmula desbloqueado manualmente: edita con cuidado los símbolos.", WARN_AMBER)
        else:
            self._show_toast("Bloque desbloqueado para edición manual en esta sesión.", ACCENT_SLATE)
        self._sync_editor_for_active_page(do_update=True)

    @staticmethod
    def _fit_status_color(status: str) -> str:
        if status == "exact":
            return SAFE_HUMAN_GREEN
        if status == "shrink":
            return WARN_AMBER
        return ALERT_AI_RED

    def _schedule_block_fit_check(self, block_dict: dict, candidate_text: str, fit_label_ctrl: ft.Text):
        bid = str(block_dict.get("block_id") or block_dict.get("id") or "blk")
        prev_tmr = self._fit_debounce_timers.pop(bid, None)
        if prev_tmr is not None:
            try:
                prev_tmr.cancel()
            except Exception:
                pass

        def _run_fit():
            try:
                res = evaluate_block_fit(block_dict, candidate_text)
                fit_label_ctrl.value = res.get("label", "")
                fit_label_ctrl.color = self._fit_status_color(str(res.get("status", "exact")))
                fit_label_ctrl.visible = True
                try:
                    fit_label_ctrl.update()
                except Exception:
                    self._safe_update()
            except Exception:
                pass

        tmr = threading.Timer(0.25, _run_fit)
        tmr.daemon = True
        self._fit_debounce_timers[bid] = tmr
        tmr.start()

    def _on_block_field_change(self, block_dict: dict, new_val: str, fit_label_ctrl: ft.Text | None = None):
        clean_v = str(new_val or "").strip()
        block_dict["humanized"] = clean_v
        block_dict["texto_final"] = clean_v
        block_dict["text"] = clean_v
        block_dict["word_count"] = len(clean_v.split())
        block_dict["user_edited"] = True
        if fit_label_ctrl is not None:
            self._schedule_block_fit_check(block_dict, clean_v, fit_label_ctrl)
        self._schedule_live_surgical_preview(active_bbox=block_dict.get("bbox"), delay_s=0.40, invalidate_page=True)
        # Mostrar controles de estilo si la página ahora tiene bloques editados
        has_ed = self._page_has_edited_blocks(self.active_page_idx)
        if has_ed != self.page_style_controls_row.visible:
            self.page_style_controls_row.visible = has_ed
            self._safe_update()

    def _on_switch_block_version(self, blk: dict, delta: int):
        bid = str(blk.get("block_id") or blk.get("id") or "")
        versions = self._block_versions.get(bid) or []
        if len(versions) <= 1:
            return
        cur_i = self._block_version_idx.get(bid, len(versions) - 1)
        new_i = (cur_i + delta) % len(versions)
        self._block_version_idx[bid] = new_i
        chosen = versions[new_i]
        blk["humanized"] = chosen
        blk["texto_final"] = chosen
        blk["text"] = chosen
        blk["word_count"] = len(chosen.split())
        self._sync_editor_for_active_page(do_update=True)

    def _on_regenerate_single_block_click(self, page_idx: int, blk_idx: int):
        if self._is_busy or page_idx >= len(self.humanized_pages):
            return
        blocks = self.humanized_pages[page_idx].get("blocks") or []
        if blk_idx < 0 or blk_idx >= len(blocks):
            return
        blk = blocks[blk_idx]
        bid = str(blk.get("block_id") or blk.get("id") or f"p{page_idx + 1}_b{blk_idx + 1}")
        if bid in self._regen_busy_blocks:
            return

        orig_txt = str(blk.get("original") or "").strip()
        prev_ctx = ""
        if blk_idx > 0:
            pb = blocks[blk_idx - 1]
            prev_ctx = str(pb.get("humanized") or pb.get("texto_final") or pb.get("original") or "").strip()

        # Guardar versión actual antes de regenerar para poder alternar en caché
        cur_txt = str(blk.get("humanized") or blk.get("texto_final") or orig_txt).strip()
        vers = self._block_versions.setdefault(bid, [])
        if cur_txt and cur_txt not in vers:
            vers.append(cur_txt)

        mode_key = self.humanize_mode_dropdown.value or "Estándar"
        level_key = self.humanize_level_dropdown.value or "Medio"
        skill_mode = self.MODE_MAP.get(mode_key, "Estándar Natural")
        level = self.LEVEL_MAP.get(level_key, "Medio")
        apa7_on = bool(self.apa7_pdf_switch.value)
        terms = list(self._session_protected_terms or self._parse_protected_terms())

        self._regen_busy_blocks.add(bid)
        self._sync_editor_for_active_page(do_update=True)

        def _regen_worker():
            try:
                res = humanize_single_pdf_block(
                    orig_text=orig_txt,
                    prev_context=prev_ctx,
                    skill_mode=skill_mode,
                    level=level,
                    apa7_mode=apa7_on,
                    protected_terms=terms,
                    is_list=(str(blk.get("role", "")).lower() == "lista"),
                    temperature_bump=0.06 * min(3, len(vers)),
                )
                if res.get("success") and res.get("text"):
                    new_t = str(res["text"]).strip()
                    blk["humanized"] = new_t
                    blk["texto_final"] = new_t
                    blk["text"] = new_t
                    blk["word_count"] = len(new_t.split())
                    if new_t not in vers:
                        vers.append(new_t)
                    self._block_version_idx[bid] = vers.index(new_t)
                    self.has_humanized_output = True
                    self.view_toggle_selector.selected = ["humanizado"]
                    self._show_toast(
                        f"Bloque regenerado en {res.get('elapsed_sec', 0.0):.1f}s (v{len(vers)}).",
                        SAFE_HUMAN_GREEN,
                    )
                else:
                    self._show_toast(
                        res.get("error") or "No se pudo generar una variante distinta dentro del límite.",
                        WARN_AMBER,
                    )
            except Exception as exc:
                self._show_toast(f"Error al regenerar bloque: {exc}", ALERT_AI_RED)
            finally:
                self._regen_busy_blocks.discard(bid)
                self._sync_editor_for_active_page(do_update=True)

        threading.Thread(target=_regen_worker, daemon=True).start()

    def _sync_editor_for_active_page(self, do_update: bool = True):
        if not self.original_pages:
            return
        sel = list(self.view_toggle_selector.selected or ["humanizado"])
        mode = sel[0] if sel else "humanizado"
        idx = self.active_page_idx
        p_num = idx + 1

        # Sincronizar controles opcionales de estilo (visibles solo si la página tiene bloques editados)
        has_edited = self._page_has_edited_blocks(idx)
        self.page_style_controls_row.visible = has_edited
        ov = self._page_style_overrides.get(p_num) or {}
        self.page_text_color_dropdown.value = ov.get("color_key", "auto")
        self.page_font_size_dropdown.value = ov.get("size_key", "auto")

        blocks = self.humanized_pages[idx].get("blocks") or []
        orig_blocks = self.original_pages[idx].get("blocks") or []

        if mode == "original":
            self.active_page_editor_title.value = f"Original — Página {p_num}"
        else:
            lbl = "Humanizado (bloques editables)" if self.has_humanized_output else "Bloques editables (sin humanizar)"
            self.active_page_editor_title.value = f"{lbl} — Página {p_num}"

        cards: list[ft.Control] = []
        shown_count = 0

        for b_idx, blk in enumerate(blocks):
            is_prot = bool(blk.get("protected", False))
            bid = str(blk.get("block_id") or blk.get("id") or f"p{p_num}_b{b_idx + 1}")
            is_manually_unlocked = bid in self._manual_unlocked_blocks
            effective_prot = is_prot and (not is_manually_unlocked)
            orig_t = str(
                orig_blocks[b_idx].get("original")
                if b_idx < len(orig_blocks)
                else blk.get("original") or ""
            ).strip()
            hum_raw = blk.get("humanized")
            is_modified = isinstance(hum_raw, str) and hum_raw.strip().lower() != orig_t.lower()
            display_t = orig_t if mode == "original" else (str(hum_raw).strip() if hum_raw is not None else orig_t)
            if not display_t and not is_modified:
                continue

            micro_marks = blk.get("ai_micro_marks") or []
            # En modo humanizado tras procesar, mostrar también bloques protegidos con micro-marcas o desbloqueados
            if self.has_humanized_output and effective_prot and not is_modified and not micro_marks:
                continue

            shown_count += 1
            role_lbl = str(blk.get("role") or "parrafo").capitalize()
            is_regen = bid in self._regen_busy_blocks
            vers = self._block_versions.get(bid) or []
            ver_idx = self._block_version_idx.get(bid, max(0, len(vers) - 1))

            header_left: list[ft.Control] = [
                ft.Container(
                    bgcolor=SAFE_HUMAN_BG if is_modified else BG_INPUT,
                    border=ft.Border.all(1, SAFE_HUMAN_GREEN if is_modified else BORDER_SUBTLE),
                    border_radius=8,
                    padding=ft.Padding.symmetric(horizontal=7, vertical=2),
                    on_click=lambda _, b=blk: self._on_focus_block_card(b),
                    content=ft.Text(
                        f"Bloque {shown_count} • {role_lbl}" + (" • Editado" if is_modified else ""),
                        size=10.5,
                        weight=ft.FontWeight.W_600,
                        color=SAFE_HUMAN_GREEN if is_modified else TEXT_SECONDARY,
                    ),
                ),
            ]
            if blk.get("user_edited"):
                header_left.append(
                    ft.Container(
                        bgcolor=ACCENT_EMERALD_SOFT,
                        border=ft.Border.all(1, ACCENT_PRIMARY),
                        border_radius=8,
                        padding=ft.Padding.symmetric(horizontal=6, vertical=2),
                        content=ft.Text(
                            "Editado manualmente (protegido del Juez)",
                            size=9.5,
                            weight=ft.FontWeight.W_600,
                            color=TEXT_PRIMARY,
                        ),
                    )
                )
            # Chips discretos de micro-marcas detectadas en este bloque
            for mm in micro_marks[:2]:
                mm_lbl = str(mm.get("label") or "Micro-marca")[:28]
                mm_cat = str(mm.get("category") or "")
                mm_col = ALERT_AI_RED if mm_cat == "structural_prompt_leak" else WARN_AMBER
                header_left.append(
                    ft.Container(
                        bgcolor=WARN_BG,
                        border=ft.Border.all(1, mm_col),
                        border_radius=8,
                        padding=ft.Padding.symmetric(horizontal=6, vertical=2),
                        content=ft.Text(mm_lbl, size=9.5, weight=ft.FontWeight.W_600, color=mm_col),
                    )
                )

            header_controls: list[ft.Control] = [
                ft.Row(spacing=5, wrap=True, tight=True, controls=header_left),
            ]

            if len(vers) > 1 and mode == "humanizado":
                header_controls.append(
                    ft.Row(
                        spacing=2,
                        tight=True,
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                        controls=[
                            ft.IconButton(
                                icon=ft.Icons.CHEVRON_LEFT_ROUNDED,
                                icon_size=15,
                                tooltip="Versión anterior en caché",
                                on_click=lambda _, b=blk: self._on_switch_block_version(b, -1),
                            ),
                            ft.Text(f"v{ver_idx + 1}/{len(vers)}", size=10.5, color=TEXT_SECONDARY),
                            ft.IconButton(
                                icon=ft.Icons.CHEVRON_RIGHT_ROUNDED,
                                icon_size=15,
                                tooltip="Siguiente versión en caché",
                                on_click=lambda _, b=blk: self._on_switch_block_version(b, 1),
                            ),
                        ],
                    )
                )

            if is_modified:
                header_controls.append(
                    ft.IconButton(
                        icon=ft.Icons.RESTORE_ROUNDED,
                        icon_size=16,
                        icon_color=TEXT_SECONDARY,
                        tooltip="Restaurar este bloque a su texto original",
                        disabled=self._is_busy,
                        on_click=lambda _, b=blk: self._on_restore_single_block(b),
                    )
                )

            if effective_prot:
                header_controls.append(
                    ft.TextButton(
                        content="Editar igualmente",
                        icon=ft.Icons.LOCK_OPEN_ROUNDED,
                        tooltip=f"Desbloquear manualmente ({blk.get('protection_reason') or 'Protegido'})",
                        on_click=lambda _, b=blk: self._on_unlock_protected_block(b),
                    )
                )
            elif mode == "humanizado":
                if is_regen:
                    header_controls.append(ft.ProgressRing(width=15, height=15, stroke_width=2, color=ACCENT_PRIMARY))
                else:
                    header_controls.append(
                        ft.IconButton(
                            icon=ft.Icons.REFRESH_ROUNDED,
                            icon_size=16,
                            icon_color=ACCENT_PRIMARY,
                            tooltip="Regenerar solo este bloque",
                            disabled=self._is_busy,
                            on_click=lambda _, pi=idx, bi=b_idx: self._on_regenerate_single_block_click(pi, bi),
                        )
                    )

            can_edit_now = (mode == "humanizado") and (not effective_prot)
            fit_label = ft.Text("", size=10.5, weight=ft.FontWeight.W_600, color=SAFE_HUMAN_GREEN, visible=False)
            if can_edit_now:
                try:
                    init_fit = evaluate_block_fit(blk, display_t)
                    fit_label.value = init_fit.get("label", "")
                    fit_label.color = self._fit_status_color(str(init_fit.get("status", "exact")))
                    fit_label.visible = True
                except Exception:
                    pass

            tf = ft.TextField(
                value=display_t,
                multiline=True,
                min_lines=2,
                max_lines=7,
                read_only=(not can_edit_now),
                bgcolor=BG_INPUT,
                color=TEXT_PRIMARY if mode == "humanizado" else TEXT_SECONDARY,
                border_color=BORDER_SUBTLE,
                border_radius=BORDER_RADIUS,
                text_size=12,
                on_focus=lambda _, b=blk: self._on_focus_block_card(b),
                on_change=(
                    None
                    if not can_edit_now
                    else (lambda e, b=blk, fl=fit_label: self._on_block_field_change(b, e.control.value, fl))
                ),
            )

            cards.append(
                ft.Container(
                    bgcolor=BG_INPUT,
                    border=ft.Border.all(1, BORDER_SUBTLE),
                    border_radius=BORDER_RADIUS,
                    padding=10,
                    content=ft.Column(
                        spacing=6,
                        controls=[
                            ft.Row(
                                alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                                wrap=True,
                                controls=header_controls,
                            ),
                            tf,
                            fit_label,
                        ],
                    ),
                )
            )

        if not cards:
            prot_n = sum(1 for b in blocks if b.get("protected"))
            cards.append(
                ft.Container(
                    bgcolor=BG_INPUT,
                    border=ft.Border.all(1, BORDER_SUBTLE),
                    border_radius=BORDER_RADIUS,
                    padding=14,
                    content=ft.Text(
                        f"Página {p_num} conservada intacta ({prot_n} bloque(s) protegido(s) por Escudo Estructural).",
                        size=12,
                        color=TEXT_SECONDARY,
                    ),
                )
            )

        self.blocks_editor_col.controls = cards
        if do_update:
            self._safe_update()

    def _on_prev_page(self, e):
        sel = list(self.preview_compare_selector.selected or ["original"])
        if self.preview_compare_selector.visible and sel and sel[0] == "reconstruido" and self._rebuilt_pdf_bytes:
            if self._rebuilt_active_page_idx > 0:
                self._render_rebuilt_preview_page(self._rebuilt_active_page_idx - 1, do_update=True)
            return
        if self.active_page_idx > 0:
            self._show_active_page(self.active_page_idx - 1, do_update=True)

    def _on_next_page(self, e):
        sel = list(self.preview_compare_selector.selected or ["original"])
        if self.preview_compare_selector.visible and sel and sel[0] == "reconstruido" and self._rebuilt_pdf_bytes:
            if self._rebuilt_active_page_idx < self._rebuilt_page_count - 1:
                self._render_rebuilt_preview_page(self._rebuilt_active_page_idx + 1, do_update=True)
            return
        if self.active_page_idx < len(self.original_pages) - 1:
            self._show_active_page(self.active_page_idx + 1, do_update=True)

    def _on_page_jump_select(self, e):
        val = self.page_jump_dropdown.value
        if val is not None and str(val).isdigit():
            self._show_active_page(int(val), do_update=True)

    def _on_text_view_toggle(self, e):
        self._sync_editor_for_active_page(do_update=True)

    # =========================================================================
    # PASO 3: HUMANIZACIÓN OPTIMIZADA (MODELO ÚNICO versa-3b-v2)
    # =========================================================================
    def _on_cancel_type_c_click(self, e=None):
        self._type_c_cancel_event.set()
        self._update_progress_granular("Cancelando preparación de infografía...", None)

    def _run_unified_infographic_pipeline(
        self,
        pages_snap: list[dict],
        cls_snap: dict,
        skill_mode: str,
        level: str,
        apa7_on: bool,
        prot_terms: list[str],
        proc_mode: str,
        raw_bytes_snap: bytes | None,
        pdf_path_snap: str | None,
        on_step_progress=None,
        cancel_event: threading.Event | None = None,
        llm_caller=None,
    ) -> tuple[dict, dict | None]:
        """
        v10.45b: Flujo unificado en orden para infografías (Tipo C / Tipo D):
          1. Limpieza determinista de micro-marcas y etiquetas IA.
          2. Extracción de regiones preservables (`extract_preservable_regions`).
          3. Humanización por lotes chicos (`humanize_type_c_in_small_batches`) respetando
             el `Modo` y `Nivel` activos.
        """
        if callable(on_step_progress):
            on_step_progress("Paso 1/3: Limpiando micro-marcas y etiquetas IA...", 0.12)
        scan_pdf_ai_micro_marks(pages_snap)
        pre_cleaned = apply_pdf_micro_marks_cleanup(pages_snap)

        if callable(on_step_progress):
            on_step_progress("Paso 2/3: Identificando gráficas y zonas preservables...", 0.28)
        reg_data = self.preservable_regions
        if reg_data is None and (raw_bytes_snap or (pdf_path_snap and os.path.exists(pdf_path_snap))):
            doc_tmp = (
                fitz.open(stream=raw_bytes_snap, filetype="pdf")
                if raw_bytes_snap
                else fitz.open(pdf_path_snap)
            )
            try:
                reg_data = extract_preservable_regions(doc_tmp, pages_snap)
            finally:
                doc_tmp.close()
            self.preservable_regions = reg_data

        def _cb_batch(msg: str, done_b: int, tot_b: int):
            if callable(on_step_progress):
                frac = 0.35 + (0.62 * (done_b / float(max(1, tot_b))))
                on_step_progress(f"Paso 3/3: {msg}", min(0.98, frac))

        res = humanize_type_c_in_small_batches(
            pages_snap,
            doc_classification=cls_snap,
            skill_mode=skill_mode,
            level=level,
            apa7_mode=apa7_on,
            protected_terms=prot_terms,
            processing_mode=proc_mode,
            on_progress=_cb_batch,
            cancel_event=cancel_event,
            llm_caller=llm_caller,
        )
        res["pre_cleaned_step1"] = pre_cleaned
        return res, reg_data

    def _on_prepare_type_c_click(self, e=None):
        if self._is_busy or not self.humanized_pages:
            return
        self._type_c_cancel_event.clear()
        self.cancel_pdf_btn.disabled = False
        self.cancel_pdf_btn.visible = True
        self._set_busy(True, "Preparando infografía...", progress_val=0.05)

        skill_mode = self.humanize_mode_dropdown.value or "Estándar Natural"
        level = self.humanize_level_dropdown.value or "Medio"
        apa7_on = bool(self.apa7_pdf_switch.value)
        proc_sel = "humanize_all"
        prot_terms = list(self._session_protected_terms)
        pages_snap = deepcopy(self.humanized_pages)
        cls_snap = deepcopy(self.pdf_classification) if isinstance(self.pdf_classification, dict) else {"doc_type": "infografia_latex"}
        raw_bytes_snap = self._raw_pdf_bytes
        pdf_path_snap = self.current_pdf_path

        def _worker():
            try:
                res, reg_data = self._run_unified_infographic_pipeline(
                    pages_snap=pages_snap,
                    cls_snap=cls_snap,
                    skill_mode=skill_mode,
                    level=level,
                    apa7_on=apa7_on,
                    prot_terms=prot_terms,
                    proc_mode=proc_sel,
                    raw_bytes_snap=raw_bytes_snap,
                    pdf_path_snap=pdf_path_snap,
                    on_step_progress=self._update_progress_granular,
                    cancel_event=self._type_c_cancel_event,
                )

                self.humanized_pages = res.get("pages") or self.humanized_pages
                self.has_humanized_output = True
                self.view_toggle_selector.selected = ["humanizado"]
                self._page_preview_cache.clear()
                self._refresh_micro_marks_summary(do_update=False)

                tot_reg = int((reg_data or {}).get("total_regions", 0) or 0)
                b_proc = int(res.get("batches_processed", 0) or 0)
                b_tot = int(res.get("batches_total", 0) or 0)
                b_mod = int(res.get("blocks_modified", 0) or 0) + int(res.get("pre_cleaned_step1", 0) or 0)

                if res.get("cancelled"):
                    summary_msg = (
                        f"Preparación cancelada ({b_proc}/{b_tot} lotes): "
                        f"{tot_reg} región(es) preservada(s) y {b_mod} bloque(s) actualizados."
                    )
                else:
                    summary_msg = f"Listo: {tot_reg} región(es) preservada(s) y {b_mod} bloque(s) humanizados."
                    self._workflow_state = "REBUILD_READY"

                self.done_banner_text.value = summary_msg
                self.done_banner.visible = True
                self._sync_main_action_button(do_update=False)

                self._sync_editor_for_active_page(do_update=False)
                self._schedule_live_surgical_preview(delay_s=0.0, invalidate_page=True)
            except Exception as exc:
                self._show_toast(f"Error al preparar infografía: {exc}", ALERT_AI_RED)
            finally:
                self.cancel_pdf_btn.visible = False
                self._set_busy(False)

        threading.Thread(target=_worker, daemon=True).start()

    def _on_cancel_pdf_task(self, e):
        self._cancel_event.set()
        self._type_c_cancel_event.set()
        self.cancel_pdf_btn.disabled = True
        self.progress_status_text.value = "Cancelando proceso tras finalizar la página en curso..."
        self._safe_update()

    def _on_preanalysis_continue(self, e):
        args = self._pending_humanize_args
        self._pending_humanize_args = None
        self.preanalysis_banner.visible = False
        if not args or self._is_busy:
            self._safe_update()
            return
        skill_mode, level, processing_mode, apa7_on = args
        self._cancel_event.clear()
        self.cancel_pdf_btn.visible = True
        self.cancel_pdf_btn.disabled = False
        start_lbl = "Iniciando motor local..." if is_pdf_ollama_warming_up() else "Humanizando páginas seleccionadas..."
        self._set_busy(True, start_lbl, progress_val=0.06)
        threading.Thread(
            target=self._humanize_pdf_worker,
            args=(skill_mode, level, processing_mode, apa7_on, True),
            daemon=True,
        ).start()

    def _on_preanalysis_cancel(self, e):
        self._pending_humanize_args = None
        self.preanalysis_banner.visible = False
        self._safe_update()

    def _on_humanize_pdf_click(self, e):
        if self._is_busy or not self.original_pages:
            return
        # Capturar términos protegidos actuales si el usuario escribió y no pulsó Aplicar
        self._session_protected_terms = self._parse_protected_terms()

        mode_key = self.humanize_mode_dropdown.value or "Estándar"
        level_key = self.humanize_level_dropdown.value or "Medio"
        skill_mode = self.MODE_MAP.get(mode_key, "Estándar Natural")
        level = self.LEVEL_MAP.get(level_key, "Medio")
        processing_mode = "humanize_all"
        apa7_on = bool(self.apa7_pdf_switch.value)

        self.preanalysis_banner.visible = False
        self._cancel_event.clear()
        self.cancel_pdf_btn.visible = True
        self.cancel_pdf_btn.disabled = False
        s_p, e_p = self._get_selected_page_range()
        eta_now = estimate_pdf_humanize_seconds(
            self.original_pages,
            start_page=s_p,
            end_page=e_p,
            processing_mode=processing_mode,
        )
        start_lbl = (
            f"Iniciando motor local ({eta_now['estimated_label']}, pág. {s_p}–{e_p})..."
            if is_pdf_ollama_warming_up()
            else f"Procesando pág. {s_p}–{e_p} ({eta_now['estimated_label']})..."
        )
        self._set_busy(True, start_lbl, progress_val=0.04)
        threading.Thread(
            target=self._humanize_pdf_worker,
            args=(skill_mode, level, processing_mode, apa7_on, False),
            daemon=True,
        ).start()

    def _humanize_pdf_worker(
        self,
        skill_mode: str,
        level: str,
        processing_mode: str = "humanize_all",
        apa7_mode: bool = False,
        skip_confirm: bool = False,
    ):
        last_prog_tick = [0.0]
        try:
            pre = None
            if not skip_confirm:
                pre = preanalyze_pdf_pages(
                    pages_data=self.original_pages,
                    skill_mode=skill_mode,
                    min_words=4,
                    processing_mode=processing_mode,
                    triage_ai_threshold=35.0,
                )
                self._update_progress_granular(pre["summary_message"], 0.08)
                if pre["count_to_humanize"] == 0:
                    self.done_banner.bgcolor = SAFE_HUMAN_BG
                    self.done_banner.border = ft.Border.all(1.2, SAFE_HUMAN_GREEN)
                    self.done_banner_text.color = SAFE_HUMAN_GREEN
                    self.done_banner_text.value = pre["summary_message"]
                    self.done_banner.visible = True
                    return
                if pre["needs_confirmation"]:
                    self._pending_humanize_args = (skill_mode, level, processing_mode, apa7_mode)
                    self.preanalysis_text.value = f"{pre['summary_message']} ¿Deseas continuar?"
                    self.preanalysis_banner.visible = True
                    return

            if is_pdf_ollama_warming_up():
                self._update_progress_granular("Iniciando motor local...", 0.09)

            def _on_prog(msg: str, cur: int, tot: int):
                now = time.monotonic()
                if (now - last_prog_tick[0]) < 0.50 and cur < tot:
                    return
                last_prog_tick[0] = now
                denom = max(1, int(tot))
                self._update_progress_granular(msg, max(0.05, min(0.98, cur / float(denom))))

            def _on_page_done(done_p_idx: int, updated_page_obj: dict):
                if 0 <= done_p_idx < len(self.humanized_pages):
                    self.humanized_pages[done_p_idx] = deepcopy(updated_page_obj)
                    self._page_preview_cache.pop(done_p_idx, None)
                    if done_p_idx == self.active_page_idx:
                        self.has_humanized_output = True
                        self.view_toggle_selector.selected = ["humanizado"]
                        self._sync_editor_for_active_page(do_update=False)
                        self._schedule_live_surgical_preview(delay_s=0.0, invalidate_page=True)

            eff_workers = 2 if (0 < len(self.original_pages) < 4 or (pre and 0 < pre["count_to_humanize"] < 4)) else 1

            s_p, e_p = self._get_selected_page_range()
            res = humanize_pdf_pages_batched(
                pages_data=self.humanized_pages if self.humanized_pages else self.original_pages,
                skill_mode=skill_mode,
                level=level,
                fast_mode=True,
                min_words=4,
                triage_ai_threshold=35.0,
                timeout_per_call=45.0,
                max_workers=eff_workers,
                processing_mode=processing_mode,
                block_cache=self._humanize_block_cache,
                protected_terms=list(self._session_protected_terms),
                apa7_mode=apa7_mode,
                cancel_event=self._cancel_event,
                on_progress=_on_prog,
                priority_page_idx=self.active_page_idx,
                on_page_done=_on_page_done,
                start_page=s_p,
                end_page=e_p,
            )
            self.humanized_pages = res["pages"]
            self.has_humanized_output = True
            self._page_preview_cache.clear()

            # Inicializar caché de versiones v1 para cada bloque humanizado
            for p_obj in self.humanized_pages:
                for blk in (p_obj.get("blocks") or []):
                    hum = blk.get("humanized")
                    if isinstance(hum, str) and hum.strip():
                        bid = str(blk.get("block_id") or blk.get("id") or "")
                        if bid:
                            vers = self._block_versions.setdefault(bid, [])
                            if hum.strip() not in vers:
                                vers.append(hum.strip())
                            self._block_version_idx[bid] = vers.index(hum.strip())

            self.view_toggle_selector.selected = ["humanizado"]
            self._sync_editor_for_active_page(do_update=False)
            self._schedule_live_surgical_preview(delay_s=0.0, invalidate_page=True)

            mod_n = int(res.get("actually_modified_count", 0))
            tot_el = int(res.get("humanized_blocks_count", 0))
            t_skip = int(res.get("triage_skipped_pages", 0))
            p_fail = int(res.get("failed_pages", 0))
            was_canc = bool(res.get("cancelled", False))

            if was_canc:
                self.done_banner.bgcolor = WARN_BG
                self.done_banner.border = ft.Border.all(1.2, WARN_AMBER)
                self.done_banner_text.color = WARN_AMBER
                self.done_banner_text.value = (
                    f"Proceso cancelado por el usuario. {mod_n} bloque(s) reescritos antes de detenerse."
                )
            elif mod_n > 0 or t_skip == len(self.original_pages):
                self.done_banner.bgcolor = SAFE_HUMAN_BG
                self.done_banner.border = ft.Border.all(1.2, SAFE_HUMAN_GREEN)
                self.done_banner_text.color = SAFE_HUMAN_GREEN
                apa_tag = " • Modo APA 7" if apa7_mode else ""
                fail_str = f" • {p_fail} pág. fallida(s) conservadas" if p_fail else ""
                self.done_banner_text.value = (
                    f"Listo: {mod_n}/{tot_el} bloques reescritos ({t_skip} pág. conservadas{apa_tag}{fail_str})."
                )
                self._show_toast(
                    f"PDF completado: {mod_n} bloques reescritos.",
                    SAFE_HUMAN_GREEN,
                )
            else:
                self.done_banner.bgcolor = WARN_BG
                self.done_banner.border = ft.Border.all(1.2, WARN_AMBER)
                self.done_banner_text.color = WARN_AMBER
                self.done_banner_text.value = (
                    f"Advertencia: 0 de {tot_el} bloques fueron modificados ({p_fail} pág. fallidas)."
                )
                self._show_toast("Advertencia: 0 bloques modificados en el PDF.", WARN_AMBER)
            self.done_banner.visible = True
            if not was_canc:
                self._workflow_state = "REBUILD_READY" if self._is_beta_templates_enabled() else "READY_TO_EXPORT"
                self._sync_main_action_button(do_update=False)
        except Exception as exc:
            self._show_toast(f"Error al humanizar PDF: {exc}", ALERT_AI_RED)
        finally:
            self.cancel_pdf_btn.visible = False
            self._set_busy(False)

    # =========================================================================
    # EXPORTACIÓN REAL (PDF QUIRÚRGICO TRANSPARENTE / CANVA .PPTX / .CSV)
    # =========================================================================
    def _on_toggle_options_drawer(self, e=None):
        self._options_expanded = not self._options_expanded
        self.options_drawer.visible = self._options_expanded
        self.options_toggle_btn.icon = (
            ft.Icons.EXPAND_LESS_ROUNDED if self._options_expanded else ft.Icons.EXPAND_MORE_ROUNDED
        )
        self._safe_update()

    def _on_export_format_change(self, e):
        fmt = str(self.export_format_selector.value or "pdf_surgical")
        if fmt == "pdf_surgical":
            self.export_status_text.value = (
                "Aplicará Edición Quirúrgica transparente (fill=None) conservando 100% de fondos, vectores e ilustraciones (0 Info + 0 XMP)."
            )
        elif fmt == "pptx":
            self.export_status_text.value = "Exportará una presentación .pptx 100% editable para importar directamente en Canva."
        else:
            self.export_status_text.value = "Exportará un archivo .csv (Pagina, Titulo, Contenido) para Creación en lote de Canva."
        self._safe_update()

    async def _on_export_document_click(self, e):
        if self._is_busy or not self.humanized_pages:
            return
        fmt = str(self.export_format_selector.value or "pdf_surgical")

        stem = Path(self.current_pdf_path).stem if self.current_pdf_path else "documento_versa"
        ext_map = {"pdf_surgical": "pdf", "pptx": "pptx", "csv": "csv"}
        ext = ext_map.get(fmt, "pdf")
        default_name = f"{stem}_versa.{ext}"

        save_path = None
        if self.file_picker:
            try:
                save_path = await self.file_picker.save_file(
                    dialog_title=f"Guardar exportación ({ext.upper()})",
                    file_name=default_name,
                    allowed_extensions=[ext],
                )
            except Exception:
                save_path = None

        if not save_path:
            return
        if not save_path.lower().endswith(f".{ext}"):
            save_path = f"{save_path}.{ext}"

        self._set_busy(True, "Aplicando edición quirúrgica...", progress_val=0.08)
        threading.Thread(
            target=self._export_worker,
            args=(fmt, save_path),
            daemon=True,
        ).start()

    def _export_worker(self, fmt: str, save_path: str):
        merged_imgs: dict[int, list[dict]] = {}
        last_ui_tick = [0.0]

        def _on_export_progress(msg: str, frac: float):
            now = time.monotonic()
            if (now - last_ui_tick[0]) < 0.14 and frac < 0.84:
                return
            last_ui_tick[0] = now
            self._update_progress_granular(msg, max(0.05, min(0.98, float(frac))))

        try:
            canvas_fmt = (
                "presentacion_16_9"
                if (self.extracted_payload or {}).get("doc_type") == "presentacion"
                else "vertical_carta_a4"
            )
            font_info = TypographyManager.resolve_font_for_pdf(commit_rotation=True)["font"]
            src_pdf = self._get_working_pdf_path()

            if fmt == "pptx":
                _on_export_progress("Preparando imágenes limpias para Canva (.pptx)...", 0.25)
                if src_pdf:
                    img_res = extract_and_clean_pdf_images(src_pdf, in_memory=True)
                    if img_res.get("success"):
                        for im in img_res.get("images", []):
                            p_n = int(im.get("page", 1))
                            merged_imgs.setdefault(p_n, []).append(im)
                for p_n, ov_list in self._page_image_overrides.items():
                    merged_imgs[p_n] = list(ov_list)
                _on_export_progress("Guardando presentación .pptx...", 0.75)
                res = PDFDocumentBuilder.export_canva_pptx(
                    pages_data=self.humanized_pages,
                    output_path=save_path,
                    canvas_format=canvas_fmt,
                    font_info=font_info,
                    source_pdf_path=src_pdf,
                    images_by_page_override=merged_imgs,
                )
            elif fmt == "csv":
                _on_export_progress("Guardando archivo .csv...", 0.75)
                res = PDFDocumentBuilder.export_canva_csv(
                    pages_data=self.humanized_pages,
                    output_path=save_path,
                )
            elif fmt == "pdf_surgical" and self._rebuilt_pdf_bytes and self._is_beta_templates_enabled():
                _on_export_progress("Guardando PDF reconstruido limpio (0 Info + 0 XMP)...", 0.75)
                out_p = Path(save_path)
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_bytes(self._rebuilt_pdf_bytes)
                pkg = self._rebuild_package or {}
                res = {
                    "success": True,
                    "output_path": str(out_p),
                    "blocks_touched": int(pkg.get("text_blocks_placed", 0) or 0),
                }
            else:
                res = apply_surgical_edits_to_pdf(
                    source_pdf_path=src_pdf or "",
                    pages_data=self.humanized_pages,
                    output_pdf_path=save_path,
                    font_family=font_info,
                    clean_output_metadata=bool(self.double_metadata_clean_switch.value),
                    page_style_overrides=dict(self._page_style_overrides),
                    image_xref_replacements=dict(self._image_xref_replacements),
                    on_progress=_on_export_progress,
                )

            if not res.get("success"):
                self._show_toast(f"Error al exportar: {res.get('error', 'desconocido')}", ALERT_AI_RED)
                return

            self.last_exported_path = res["output_path"]
            self.open_exported_file_btn.visible = True
            self.open_exported_folder_btn.visible = True
            self.export_status_text.value = f"Exportado correctamente: {res['output_path']}"
            self.export_status_text.color = SAFE_HUMAN_GREEN
            self.done_banner.bgcolor = SAFE_HUMAN_BG
            self.done_banner.border = ft.Border.all(1.2, SAFE_HUMAN_GREEN)
            self.done_banner_text.color = SAFE_HUMAN_GREEN
            self.done_banner_text.value = (
                f"PDF listo: {os.path.basename(res['output_path'])} "
                f"({res.get('blocks_touched', 0)} bloque(s) editados, 0 Info + 0 XMP)."
                if fmt == "pdf_surgical"
                else f"Archivo listo: {os.path.basename(res['output_path'])}."
            )
            self.done_banner.visible = True
            self._show_toast(f"Exportado: {os.path.basename(res['output_path'])}", SAFE_HUMAN_GREEN)
        except Exception as exc:
            self._show_toast(f"Error inesperado al exportar: {exc}", ALERT_AI_RED)
        finally:
            merged_imgs.clear()
            self._set_busy(False)

    def _on_open_exported_file(self, e):
        if self.last_exported_path and os.path.exists(self.last_exported_path):
            try:
                os.startfile(self.last_exported_path)
            except Exception as exc:
                self._show_toast(f"No se pudo abrir el archivo: {exc}", WARN_AMBER)

    def _on_open_exported_folder(self, e):
        if self.last_exported_path and os.path.exists(self.last_exported_path):
            try:
                os.startfile(os.path.dirname(self.last_exported_path))
            except Exception as exc:
                self._show_toast(f"No se pudo abrir la carpeta: {exc}", WARN_AMBER)

    # =========================================================================
    # LAYOUT COMPACTO "CERO SCROLL GLOBAL" (v10.43): BARRA 2 FILAS + 50%/50% FIJO
    # =========================================================================
    def _build_layout(self):
        # Fila 1: Archivo + chips compactos + Acción principal (Humanizar PDF / Repetir) + Exportar destacado
        top_row_1 = ft.Row(
            alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
            wrap=True,
            spacing=8,
            run_spacing=4,
            controls=[
                ft.Row(
                    spacing=6,
                    wrap=True,
                    vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    controls=[
                        self.load_pdf_btn,
                        self.pdf_file_status,
                        self.blocks_summary_row,
                    ],
                ),
                ft.Row(
                    spacing=8,
                    wrap=True,
                    vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    controls=[
                        self.main_action_btn,
                        self.repeat_action_btn,
                        self.export_btn,
                        self.open_exported_file_btn,
                        self.open_exported_folder_btn,
                    ],
                ),
            ],
        )

        # Fila 2: Controles esenciales (Modo, Nivel, Formato compacto, Opciones desplegable)
        top_row_2 = ft.Row(
            alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
            wrap=True,
            spacing=8,
            run_spacing=4,
            controls=[
                ft.Row(
                    spacing=8,
                    wrap=True,
                    vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    controls=[
                        self.humanize_mode_dropdown,
                        self.humanize_level_dropdown,
                        self.export_format_selector,
                        self.options_toggle_btn,
                    ],
                ),
                self.eta_estimate_text,
            ],
        )

        # Panel desplegable de Opciones (cerrado por defecto para dar >= 65% de altura al visor 50/50)
        self.options_drawer = ft.Container(
            visible=False,
            bgcolor=BG_INPUT,
            border=ft.Border.all(1, BORDER_SUBTLE),
            border_radius=BORDER_RADIUS,
            padding=ft.Padding.symmetric(horizontal=10, vertical=6),
            content=ft.Row(
                alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                wrap=True,
                spacing=10,
                run_spacing=6,
                controls=[
                    ft.Row(
                        spacing=6,
                        tight=True,
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                        controls=[
                            self.range_start_field,
                            self.range_end_field,
                        ],
                    ),
                    ft.Row(
                        spacing=10,
                        tight=True,
                        wrap=True,
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                        controls=[
                            self.double_metadata_clean_switch,
                            self.structural_shield_switch,
                            self.apa7_pdf_switch,
                        ],
                    ),
                ],
            ),
        )

        top_toolbar_card = ft.Container(
            bgcolor=BG_CARD,
            border=ft.Border.all(1, BORDER_SUBTLE),
            border_radius=BORDER_RADIUS,
            padding=ft.Padding.symmetric(horizontal=10, vertical=6),
            content=ft.Column(
                spacing=5,
                tight=True,
                controls=[
                    top_row_1,
                    top_row_2,
                    self.options_drawer,
                ],
            ),
        )

        # Columna Izquierda (50%, fija): Visor PDF expandido + barra compacta de páginas e imágenes
        self.large_page_preview_holder.height = None
        self.large_page_preview_holder.expand = True
        left_viewer_panel = ft.Container(
            expand=True,
            bgcolor=BG_CARD,
            border=ft.Border.all(1, BORDER_SUBTLE),
            border_radius=BORDER_RADIUS,
            padding=10,
            content=ft.Column(
                expand=True,
                spacing=8,
                horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
                controls=[
                    ft.Row(
                        alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                        wrap=True,
                        spacing=6,
                        controls=[
                            ft.Row(
                                spacing=6,
                                tight=True,
                                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                                controls=[self.prev_page_btn, self.page_indicator_text, self.next_page_btn, self.page_jump_dropdown],
                            ),
                            ft.Row(
                                spacing=4,
                                tight=True,
                                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                                controls=[self.preview_compare_selector],
                            ),
                        ],
                    ),
                    self.page_img_action_bar,
                    self.large_page_preview_holder,
                ],
            ),
        )

        # Columna Derecha (50%, scroll interno): Inspector y tarjetas editables por bloque
        right_editor_panel = ft.Container(
            expand=True,
            bgcolor=BG_CARD,
            border=ft.Border.all(1, BORDER_SUBTLE),
            border_radius=BORDER_RADIUS,
            padding=10,
            content=ft.Column(
                expand=True,
                spacing=6,
                horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
                controls=[
                    ft.Row(
                        alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                        wrap=True,
                        spacing=6,
                        controls=[
                            self.active_page_editor_title,
                            self.view_toggle_selector,
                        ],
                    ),
                    ft.Row(
                        spacing=6,
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                        controls=[
                            self.protected_terms_field,
                            self.apply_protected_terms_btn,
                        ],
                    ),
                    self.protected_terms_status,
                    self.scanned_pdf_banner,
                    self.page_style_controls_row,
                    self.blocks_editor_container,
                ],
            ),
        )

        left_viewer_stack = ft.Stack(
            expand=True,
            controls=[
                left_viewer_panel,
                self.stickman_loader,
            ],
        )

        workspace_static = ft.Row(
            expand=True,
            spacing=12,
            vertical_alignment=ft.CrossAxisAlignment.STRETCH,
            controls=[
                left_viewer_stack,
                right_editor_panel,
            ],
        )

        self.content = ft.Column(
            expand=True,
            spacing=8,
            controls=[
                top_toolbar_card,
                self.progress_banner,
                self.preanalysis_banner,
                self.done_banner,
                workspace_static,
            ],
        )
