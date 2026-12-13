import io
import os
import subprocess
import sys
import threading
from pathlib import Path

import flet as ft
from PIL import Image

from core.image_humanizer import (
    HONEST_LIMITATIONS_NOTICE,
    ImageHumanizerEngine,
    audit_image,
    blend_reference_region,
    humanize_image,
    humanize_image_batch,
)
from core.pdf_sanitizer import strip_image_metadata_pillow
from .stickman_loader import StickmanLoader
from .theme import (
    ACCENT_BRIGHT,
    ACCENT_EMERALD_SOFT,
    ACCENT_PRIMARY,
    ACCENT_SLATE,
    ALERT_AI_RED,
    BG_CARD,
    BG_ELEVATED,
    BG_INPUT,
    BG_MAIN,
    BG_PANEL,
    BORDER_RADIUS,
    BORDER_STRONG,
    BORDER_SUBTLE,
    SAFE_HUMAN_GREEN,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    WARN_AMBER,
)


_CLASS_LABELS = {
    "fotografia": ("Fotografía", SAFE_HUMAN_GREEN),
    "ilustracion": ("Ilustración", ACCENT_SLATE),
    "captura": ("Captura (sin procesar)", WARN_AMBER),
    "vector": ("Vector (sin procesar)", WARN_AMBER),
}

_CORNER_WATERMARK_PRESETS = {
    "Sup. Izq.": [0.01, 0.01, 0.24, 0.14],
    "Sup. Der.": [0.76, 0.01, 0.99, 0.14],
    "Inf. Izq.": [0.01, 0.86, 0.24, 0.99],
    "Inf. Der.": [0.76, 0.86, 0.99, 0.99],
}

_PROTECTED_REGION_PRESETS = {
    "Encabezado": [0.04, 0.02, 0.96, 0.16],
    "Pie": [0.04, 0.84, 0.96, 0.98],
    "Centro": [0.22, 0.25, 0.78, 0.75],
}


class ImageHumanizerView(ft.Container):
    """
    v10.53 — Estudio de Humanización de Imágenes (Layout estático 50% / 50% sin scroll global).
    Conectado directamente a `classify_image_type`, `audit_image`, `humanize_image` y
    `humanize_image_batch` de `app/core/image_humanizer.py`.
    """

    def __init__(self, page: ft.Page, file_picker: ft.FilePicker, sample_image_path: str):
        super().__init__(
            expand=True,
            bgcolor=BG_MAIN,
            padding=ft.Padding.symmetric(horizontal=14, vertical=10),
            opacity=1.0,
            animate_opacity=ft.Animation(180, ft.AnimationCurve.EASE_OUT),
        )
        self.app_page = page
        self.file_picker = file_picker
        self.stickman_loader = StickmanLoader(page)
        self.sample_image_path = sample_image_path

        # Estado del estudio
        self._ui_lock = threading.Lock()
        self._is_processing: bool = False
        self._cancel_event = threading.Event()
        self._batch_paths: list[str] = []
        self._active_index: int = 0
        self._current_source_path: str | None = None
        self._orig_bytes: bytes | None = None
        self._orig_size: tuple[int, int] = (0, 0)
        self._last_audit: dict | None = None
        self._last_result: dict | None = None
        self._batch_results: list[dict] = []
        self._view_mode: str = "original"  # "original" | "processed"
        self._zoom_100: bool = False
        self._protected_rects: list[list[float]] = []
        self._watermark_rects: list[list[float]] = []
        self._ref_photo_path: str | None = None
        self._ref_photo_bytes: bytes | None = None
        self._metadata_only_mode: bool = False
        self._last_exported_file: str | None = None
        self._last_exported_dir: str | None = None

        # ======================================================================
        # 1. BARRA SUPERIOR COMPACTA (OCULTA BOTONES DUPLICADOS EN ESTADO VACÍO)
        # ======================================================================
        self.load_single_btn = ft.OutlinedButton(
            content="Cambiar imagen",
            icon=ft.Icons.ADD_PHOTO_ALTERNATE_OUTLINED,
            style=ft.ButtonStyle(color=TEXT_PRIMARY),
            visible=False,
            on_click=self._on_pick_single_click,
        )
        self.load_batch_btn = ft.OutlinedButton(
            content="Cambiar lote",
            icon=ft.Icons.COLLECTIONS_OUTLINED,
            style=ft.ButtonStyle(color=TEXT_SECONDARY),
            visible=False,
            on_click=self._on_pick_batch_click,
        )
        self.class_chip_dot = ft.Container(width=7, height=7, border_radius=4, bgcolor=ACCENT_SLATE)
        self.class_chip_text = ft.Text("Sin imagen", size=11.5, weight=ft.FontWeight.W_600, color=TEXT_SECONDARY)
        self.class_chip = ft.Container(
            bgcolor=BG_CARD,
            border=ft.Border.all(1, BORDER_SUBTLE),
            border_radius=14,
            padding=ft.Padding.symmetric(horizontal=10, vertical=5),
            content=ft.Row(
                spacing=6,
                tight=True,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                controls=[self.class_chip_dot, self.class_chip_text],
            ),
        )
        self.intensity_dropdown = ft.Dropdown(
            label="Intensidad",
            value="medio",
            width=128,
            dense=True,
            text_size=12,
            bgcolor=BG_INPUT,
            color=TEXT_PRIMARY,
            border_color=BORDER_SUBTLE,
            options=[
                ft.DropdownOption(key="suave", text="Suave"),
                ft.DropdownOption(key="medio", text="Medio"),
                ft.DropdownOption(key="fuerte", text="Fuerte"),
            ],
        )
        self.process_btn = ft.FilledButton(
            content="Procesar imagen",
            icon=ft.Icons.AUTO_FIX_HIGH_ROUNDED,
            bgcolor=ACCENT_PRIMARY,
            color="#FFFFFF",
            on_click=self._on_process_click,
        )
        self.cancel_btn = ft.OutlinedButton(
            content="Cancelar",
            icon=ft.Icons.CANCEL_OUTLINED,
            style=ft.ButtonStyle(color=ALERT_AI_RED),
            visible=False,
            on_click=self._on_cancel_click,
        )
        self.file_name_label = ft.Text(
            "Carga una imagen PNG, JPG o WebP para auditar y procesar.",
            size=11.5,
            color=TEXT_MUTED,
            overflow=ft.TextOverflow.ELLIPSIS,
            max_lines=1,
        )

        # ======================================================================
        # 2. COLUMNA IZQUIERDA (50% — VISOR INTERACTIVO EN MEMORIA)
        # ======================================================================
        self.btn_view_original = ft.FilledButton(
            content="Original",
            icon=ft.Icons.IMAGE_OUTLINED,
            bgcolor=ACCENT_PRIMARY,
            color="#FFFFFF",
            on_click=lambda _: self._set_view_mode("original"),
        )
        self.btn_view_processed = ft.OutlinedButton(
            content="Procesada",
            icon=ft.Icons.AUTO_AWESOME_OUTLINED,
            disabled=True,
            on_click=lambda _: self._set_view_mode("processed"),
        )
        self.btn_zoom_toggle = ft.OutlinedButton(
            content="Zoom 100%",
            icon=ft.Icons.ZOOM_IN_ROUNDED,
            on_click=self._on_toggle_zoom_click,
        )
        self.batch_prev_btn = ft.IconButton(
            icon=ft.Icons.CHEVRON_LEFT_ROUNDED,
            icon_size=18,
            icon_color=TEXT_SECONDARY,
            visible=False,
            tooltip="Imagen anterior del lote",
            on_click=lambda _: self._step_batch_index(-1),
        )
        self.batch_index_label = ft.Text("", size=11.5, color=TEXT_SECONDARY, visible=False)
        self.batch_next_btn = ft.IconButton(
            icon=ft.Icons.CHEVRON_RIGHT_ROUNDED,
            icon_size=18,
            icon_color=TEXT_SECONDARY,
            visible=False,
            tooltip="Siguiente imagen del lote",
            on_click=lambda _: self._step_batch_index(1),
        )

        self.viewer_placeholder = ft.Column(
            spacing=10,
            tight=True,
            horizontal_alignment=ft.CrossAxisAlignment.CENTER,
            controls=[
                ft.Container(
                    width=50,
                    height=50,
                    border_radius=12,
                    bgcolor=ACCENT_EMERALD_SOFT,
                    border=ft.Border.all(1, ACCENT_PRIMARY),
                    alignment=ft.Alignment(0, 0),
                    content=ft.Icon(ft.Icons.IMAGE_OUTLINED, size=25, color=ACCENT_BRIGHT),
                ),
                ft.Text("Sin imagen cargada", size=13.5, weight=ft.FontWeight.W_600, color=TEXT_PRIMARY),
                ft.Text(
                    "Carga una imagen individual o un lote para auditar metadatos y aplicar revelado orgánico.",
                    size=11.5,
                    color=TEXT_SECONDARY,
                    text_align=ft.TextAlign.CENTER,
                ),
                ft.Row(
                    spacing=8,
                    tight=True,
                    controls=[
                        ft.OutlinedButton(
                            content="Cargar imagen",
                            icon=ft.Icons.ADD_PHOTO_ALTERNATE_OUTLINED,
                            style=ft.ButtonStyle(color=TEXT_PRIMARY),
                            on_click=self._on_pick_single_click,
                        ),
                        ft.OutlinedButton(
                            content="Cargar lote",
                            icon=ft.Icons.COLLECTIONS_OUTLINED,
                            style=ft.ButtonStyle(color=TEXT_SECONDARY),
                            on_click=self._on_pick_batch_click,
                        ),
                    ],
                ),
            ],
        )
        self.viewer_stage = ft.Container(
            expand=True,
            bgcolor=BG_ELEVATED,
            border=ft.Border.all(1, BORDER_STRONG),
            border_radius=BORDER_RADIUS,
            padding=10,
            alignment=ft.Alignment(0, 0),
            content=self.viewer_placeholder,
        )
        self.viewer_meta_footer = ft.Text(
            "Resolución: -- · Modo: --",
            size=11,
            color=TEXT_MUTED,
        )

        # ======================================================================
        # 3. COLUMNA DERECHA (50% — AUDITORÍA, PRESETS, REGIONES Y EXPORTACIÓN)
        # ======================================================================
        # 3.1 Tarjeta de Auditoría Forense
        self.audit_meta_summary = ft.Text(
            "Metadatos detectados: --",
            size=12,
            weight=ft.FontWeight.W_600,
            color=TEXT_PRIMARY,
        )
        self.audit_meta_list = ft.Column(spacing=3, tight=True)
        self.trait_oversat = ft.Text("Sobresaturación: --", size=11.5, color=TEXT_SECONDARY)
        self.trait_plastic = ft.Text("Suavizado plástico: --", size=11.5, color=TEXT_SECONDARY)
        self.trait_sharp = ft.Text("Nitidez uniforme: --", size=11.5, color=TEXT_SECONDARY)
        self.trait_neon = ft.Text("Paleta neón: --", size=11.5, color=TEXT_SECONDARY)
        self.honest_notice_box = ft.Container(
            bgcolor=BG_ELEVATED,
            border=ft.Border.all(1, BORDER_SUBTLE),
            border_radius=8,
            padding=ft.Padding.symmetric(horizontal=10, vertical=7),
            content=ft.Row(
                spacing=8,
                vertical_alignment=ft.CrossAxisAlignment.START,
                controls=[
                    ft.Icon(ft.Icons.INFO_OUTLINE_ROUNDED, size=15, color=TEXT_SECONDARY),
                    ft.Text(
                        HONEST_LIMITATIONS_NOTICE,
                        size=10.8,
                        color=TEXT_SECONDARY,
                        expand=True,
                    ),
                ],
            ),
        )

        # 3.2 Presets y Opciones
        self.preset_meta_btn = ft.OutlinedButton(
            content="Solo Metadatos",
            icon=ft.Icons.CLEANING_SERVICES_OUTLINED,
            on_click=lambda _: self._apply_quick_preset("solo_metadatos"),
        )
        self.preset_natural_btn = ft.OutlinedButton(
            content="Natural / Sutil",
            icon=ft.Icons.TUNE_ROUNDED,
            on_click=lambda _: self._apply_quick_preset("natural"),
        )
        self.preset_camera_btn = ft.OutlinedButton(
            content="Cámara Real",
            icon=ft.Icons.CAMERA_ALT_OUTLINED,
            on_click=lambda _: self._apply_quick_preset("camara_real"),
        )
        self.format_dropdown = ft.Dropdown(
            label="Formato de salida",
            value="PNG",
            width=195,
            dense=True,
            text_size=12,
            bgcolor=BG_INPUT,
            color=TEXT_PRIMARY,
            border_color=BORDER_SUBTLE,
            on_select=self._on_format_change,
            options=[
                ft.DropdownOption(key="PNG", text="PNG (sin pérdida)"),
                ft.DropdownOption(key="JPEG", text="JPG (calidad alta)"),
                ft.DropdownOption(key="WEBP", text="WebP"),
            ],
        )
        self.inject_exif_switch = ft.Switch(
            label="Inyectar EXIF de cámara realista (solo JPG)",
            value=False,
            disabled=True,
            active_color=ACCENT_PRIMARY,
            on_change=self._on_exif_switch_change,
        )
        self.camera_profile_dropdown = ft.Dropdown(
            label="Perfil de cámara",
            value=next(iter(ImageHumanizerEngine.CAMERA_PROFILES.keys())),
            width=260,
            dense=True,
            text_size=11.5,
            bgcolor=BG_INPUT,
            color=TEXT_PRIMARY,
            border_color=BORDER_SUBTLE,
            visible=False,
            options=[
                ft.DropdownOption(key=k, text=k)
                for k in ImageHumanizerEngine.CAMERA_PROFILES.keys()
            ],
        )
        self.mode_hint_text = ft.Text(
            "Modo activo: Revelado orgánico + limpieza total de metadatos.",
            size=11,
            color=TEXT_MUTED,
        )

        # 3.3 Regiones selectivas (protected_rects y watermark_remove_rects)
        self.prot_x0 = self._coord_field("x0", "0.05")
        self.prot_y0 = self._coord_field("y0", "0.05")
        self.prot_x1 = self._coord_field("x1", "0.95")
        self.prot_y1 = self._coord_field("y1", "0.20")
        self.prot_chips_row = ft.Row(spacing=6, wrap=True)

        self.wm_x0 = self._coord_field("x0", "0.76")
        self.wm_y0 = self._coord_field("y0", "0.86")
        self.wm_x1 = self._coord_field("x1", "0.99")
        self.wm_y1 = self._coord_field("y1", "0.99")
        self.wm_chips_row = ft.Row(spacing=6, wrap=True)

        # Restauración de región con Foto de Referencia (v10.54)
        self.ref_upload_btn = ft.OutlinedButton(
            content="Subir foto de referencia (restaurar zona)",
            icon=ft.Icons.COMPARE_ROUNDED,
            on_click=self._on_pick_reference_photo_click,
        )
        self.ref_match_tone_switch = ft.Switch(
            label="Igualar tono/luz",
            value=True,
            active_color=ACCENT_PRIMARY,
        )
        self.ref_apply_btn = ft.FilledButton(
            content="Aplicar restauración",
            icon=ft.Icons.AUTO_FIX_NORMAL_ROUNDED,
            bgcolor=ACCENT_PRIMARY,
            color="#FFFFFF",
            visible=False,
            on_click=self._on_apply_reference_restore_click,
        )
        self.ref_clear_btn = ft.TextButton(
            content="Quitar referencia",
            visible=False,
            on_click=self._on_clear_reference_photo_click,
        )
        self.ref_status_text = ft.Text(
            "Sin foto de referencia cargada (usa la última caja protegida o las coordenadas de arriba).",
            size=10.8,
            color=TEXT_MUTED,
        )

        # 3.4 Exportación y Progreso
        self.progress_bar = ft.ProgressBar(
            value=0.0,
            height=5,
            color=ACCENT_PRIMARY,
            bgcolor=BG_INPUT,
            visible=False,
        )
        self.status_text = ft.Text(
            "Listo para auditar o procesar.",
            size=11.5,
            color=TEXT_SECONDARY,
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
            on_click=self._on_export_click,
        )
        self.open_file_btn = ft.OutlinedButton(
            content="Abrir archivo",
            icon=ft.Icons.OPEN_IN_NEW_ROUNDED,
            visible=False,
            on_click=self._on_open_exported_file,
        )
        self.open_folder_btn = ft.OutlinedButton(
            content="Abrir carpeta",
            icon=ft.Icons.FOLDER_OPEN_ROUNDED,
            visible=False,
            on_click=self._on_open_exported_folder,
        )

        self._build_layout()
        # v10.59: Sin carga automática de imagen de muestra; arranca en estado vacío limpio.

    @property
    def is_processing(self) -> bool:
        return self._is_processing

    def _coord_field(self, label: str, default: str) -> ft.TextField:
        return ft.TextField(
            label=label,
            value=default,
            width=62,
            dense=True,
            text_size=11,
            bgcolor=BG_INPUT,
            color=TEXT_PRIMARY,
            border_color=BORDER_SUBTLE,
            content_padding=ft.Padding.symmetric(horizontal=6, vertical=6),
        )

    def _section_card(self, title: str, icon, body_controls: list[ft.Control]) -> ft.Container:
        return ft.Container(
            bgcolor=BG_CARD,
            border=ft.Border.all(1, BORDER_SUBTLE),
            border_radius=BORDER_RADIUS,
            padding=12,
            content=ft.Column(
                spacing=8,
                tight=True,
                controls=[
                    ft.Row(
                        spacing=7,
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                        controls=[
                            ft.Icon(icon, size=16, color=ACCENT_PRIMARY),
                            ft.Text(title, size=12.5, weight=ft.FontWeight.W_700, color=TEXT_PRIMARY),
                        ],
                    ),
                    *body_controls,
                ],
            ),
        )

    def _build_layout(self):
        top_bar = ft.Container(
            bgcolor=BG_PANEL,
            border=ft.Border.all(1, BORDER_SUBTLE),
            border_radius=BORDER_RADIUS,
            padding=ft.Padding.symmetric(horizontal=12, vertical=8),
            content=ft.Row(
                alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                wrap=True,
                spacing=8,
                controls=[
                    ft.Row(
                        spacing=8,
                        tight=True,
                        wrap=True,
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                        controls=[
                            self.load_single_btn,
                            self.load_batch_btn,
                            self.class_chip,
                        ],
                    ),
                    ft.Row(
                        spacing=8,
                        tight=True,
                        wrap=True,
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                        controls=[
                            self.intensity_dropdown,
                            self.process_btn,
                            self.cancel_btn,
                        ],
                    ),
                ],
            ),
        )

        # Columna Izquierda (50%)
        self.viewer_controls_row = ft.Row(
            alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
            wrap=True,
            spacing=6,
            visible=False,
            controls=[
                ft.Row(
                    spacing=6,
                    tight=True,
                    controls=[self.btn_view_original, self.btn_view_processed],
                ),
                ft.Row(
                    spacing=4,
                    tight=True,
                    vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    controls=[
                        self.batch_prev_btn,
                        self.batch_index_label,
                        self.batch_next_btn,
                        self.btn_zoom_toggle,
                    ],
                ),
            ],
        )
        left_col = ft.Container(
            expand=True,
            bgcolor=BG_PANEL,
            border=ft.Border.all(1, BORDER_SUBTLE),
            border_radius=BORDER_RADIUS,
            padding=10,
            content=ft.Column(
                expand=True,
                spacing=8,
                controls=[
                    self.viewer_controls_row,
                    self.file_name_label,
                    self.viewer_stage,
                    self.viewer_meta_footer,
                ],
            ),
        )
        left_col_stack = ft.Stack(
            expand=1,
            controls=[
                left_col,
                self.stickman_loader,
            ],
        )

        # Columna Derecha (50% con scroll interno) — Auditoría compacta en estado vacío
        self.audit_empty_hint = ft.Text(
            "Carga una imagen para ver su auditoría forense y rasgos visibles.",
            size=11.5,
            color=TEXT_MUTED,
            visible=True,
        )
        self.audit_details_col = ft.Column(
            spacing=7,
            tight=True,
            visible=False,
            controls=[
                self.audit_meta_summary,
                self.audit_meta_list,
                ft.Divider(height=1, color=BORDER_SUBTLE),
                ft.Row(
                    spacing=14,
                    wrap=True,
                    controls=[
                        ft.Column(spacing=3, tight=True, controls=[self.trait_oversat, self.trait_plastic]),
                        ft.Column(spacing=3, tight=True, controls=[self.trait_sharp, self.trait_neon]),
                    ],
                ),
                self.honest_notice_box,
            ],
        )
        audit_card = self._section_card(
            "Auditoría Forense y Rasgos Visibles",
            ft.Icons.FIND_IN_PAGE_OUTLINED,
            [
                self.audit_empty_hint,
                self.audit_details_col,
            ],
        )

        options_card = ft.Container(
            bgcolor=BG_CARD,
            border=ft.Border.all(1, BORDER_SUBTLE),
            border_radius=BORDER_RADIUS,
            content=ft.ExpansionTile(
                title=ft.Text("Presets y Formato de Salida", size=12.5, weight=ft.FontWeight.W_700, color=TEXT_PRIMARY),
                subtitle=ft.Text("Preset rápido, formato PNG/JPG/WebP y EXIF opcional de cámara", size=11, color=TEXT_SECONDARY),
                leading=ft.Icon(ft.Icons.TUNE_ROUNDED, size=18, color=ACCENT_PRIMARY),
                bgcolor=BG_CARD,
                collapsed_bgcolor=BG_CARD,
                expanded=True,
                controls_padding=ft.Padding.all(12),
                controls=[
                    ft.Column(
                        spacing=8,
                        tight=True,
                        controls=[
                            ft.Row(
                                spacing=6,
                                wrap=True,
                                controls=[self.preset_meta_btn, self.preset_natural_btn, self.preset_camera_btn],
                            ),
                            ft.Row(
                                spacing=10,
                                wrap=True,
                                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                                controls=[self.format_dropdown, self.inject_exif_switch],
                            ),
                            self.camera_profile_dropdown,
                            self.mode_hint_text,
                        ],
                    ),
                ],
            ),
        )

        regions_card = ft.Container(
            bgcolor=BG_CARD,
            border=ft.Border.all(1, BORDER_SUBTLE),
            border_radius=BORDER_RADIUS,
            content=ft.ExpansionTile(
                title=ft.Text("Regiones Selectivas y Foto de Referencia", size=12.5, weight=ft.FontWeight.W_700, color=TEXT_PRIMARY),
                subtitle=ft.Text("Proteger texto/logos, limpiar marcas de agua y restaurar zona con referencia", size=11, color=TEXT_SECONDARY),
                leading=ft.Icon(ft.Icons.CROP_FREE_ROUNDED, size=18, color=ACCENT_PRIMARY),
                bgcolor=BG_CARD,
                collapsed_bgcolor=BG_CARD,
                expanded=False,
                controls_padding=ft.Padding.all(12),
                controls=[
                    ft.Column(
                        spacing=8,
                        tight=True,
                        controls=[
                            ft.Text("Proteger zonas intactas (texto/logos):", size=11.5, weight=ft.FontWeight.W_600, color=TEXT_PRIMARY),
                            ft.Row(
                                spacing=6,
                                wrap=True,
                                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                                controls=[
                                    *[
                                        ft.OutlinedButton(
                                            content=lbl,
                                            on_click=lambda _, r=rect: self.add_protected_rect(r),
                                        )
                                        for lbl, rect in _PROTECTED_REGION_PRESETS.items()
                                    ],
                                    ft.TextButton(content="Limpiar", on_click=lambda _: self.clear_protected_rects()),
                                ],
                            ),
                            ft.Row(
                                spacing=5,
                                wrap=True,
                                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                                controls=[
                                    self.prot_x0,
                                    self.prot_y0,
                                    self.prot_x1,
                                    self.prot_y1,
                                    ft.OutlinedButton(
                                        content="Añadir",
                                        icon=ft.Icons.ADD_ROUNDED,
                                        on_click=self._on_add_manual_protected,
                                    ),
                                ],
                            ),
                            self.prot_chips_row,
                            ft.Divider(height=1, color=BORDER_SUBTLE),
                            ft.Text("Limpiar marca de agua en esquina/fondo uniforme:", size=11.5, weight=ft.FontWeight.W_600, color=TEXT_PRIMARY),
                            ft.Row(
                                spacing=6,
                                wrap=True,
                                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                                controls=[
                                    *[
                                        ft.OutlinedButton(
                                            content=lbl,
                                            on_click=lambda _, r=rect: self.add_watermark_rect(r),
                                        )
                                        for lbl, rect in _CORNER_WATERMARK_PRESETS.items()
                                    ],
                                    ft.TextButton(content="Limpiar", on_click=lambda _: self.clear_watermark_rects()),
                                ],
                            ),
                            ft.Row(
                                spacing=5,
                                wrap=True,
                                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                                controls=[
                                    self.wm_x0,
                                    self.wm_y0,
                                    self.wm_x1,
                                    self.wm_y1,
                                    ft.OutlinedButton(
                                        content="Añadir",
                                        icon=ft.Icons.ADD_ROUNDED,
                                        on_click=self._on_add_manual_watermark,
                                    ),
                                ],
                            ),
                            self.wm_chips_row,
                            ft.Divider(height=1, color=BORDER_SUBTLE),
                            ft.Text("Restaurar zona fielmente con Foto de Referencia:", size=11.5, weight=ft.FontWeight.W_600, color=TEXT_PRIMARY),
                            ft.Row(
                                spacing=8,
                                wrap=True,
                                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                                controls=[self.ref_upload_btn, self.ref_match_tone_switch],
                            ),
                            ft.Row(
                                spacing=6,
                                wrap=True,
                                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                                controls=[self.ref_apply_btn, self.ref_clear_btn],
                            ),
                            self.ref_status_text,
                        ],
                    ),
                ],
            ),
        )

        export_card = self._section_card(
            "Exportación y Lote",
            ft.Icons.SAVE_ALT_ROUNDED,
            [
                self.progress_bar,
                self.status_text,
                ft.Row(
                    spacing=8,
                    wrap=True,
                    vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    controls=[self.export_btn, self.open_file_btn, self.open_folder_btn],
                ),
            ],
        )

        right_col = ft.Container(
            expand=1,
            bgcolor=BG_PANEL,
            border=ft.Border.all(1, BORDER_SUBTLE),
            border_radius=BORDER_RADIUS,
            padding=10,
            content=ft.Column(
                expand=True,
                spacing=10,
                scroll=ft.ScrollMode.AUTO,
                controls=[audit_card, options_card, regions_card, export_card],
            ),
        )

        # Layout estático sin scroll global
        self.content = ft.Column(
            expand=True,
            spacing=10,
            controls=[
                top_bar,
                ft.Row(
                    expand=True,
                    spacing=10,
                    vertical_alignment=ft.CrossAxisAlignment.STRETCH,
                    controls=[left_col_stack, right_col],
                ),
            ],
        )

    def _safe_update(self):
        with self._ui_lock:
            try:
                if self.page is not None:
                    self.update()
                elif self.app_page is not None:
                    self.app_page.update()
            except Exception:
                pass

    # ==========================================================================
    # CARGA INDIVIDUAL Y POR LOTES
    # ==========================================================================
    async def _on_pick_single_click(self, e):
        if self._is_processing:
            return
        try:
            files = await self.file_picker.pick_files(
                dialog_title="Seleccionar imagen",
                allow_multiple=False,
                allowed_extensions=["png", "jpg", "jpeg", "webp"],
            )
            if files and len(files) > 0 and getattr(files[0], "path", None):
                self._batch_paths = []
                self._batch_results = []
                self._active_index = 0
                self.load_image_from_path(files[0].path, update_ui=True)
        except Exception as exc:
            self.status_text.value = f"Error al seleccionar imagen: {exc}"
            self._safe_update()

    async def _on_pick_batch_click(self, e):
        if self._is_processing:
            return
        try:
            files = await self.file_picker.pick_files(
                dialog_title="Seleccionar lote de imágenes",
                allow_multiple=True,
                allowed_extensions=["png", "jpg", "jpeg", "webp"],
            )
            paths = [f.path for f in (files or []) if getattr(f, "path", None)]
            if paths:
                self.load_batch_paths(paths, update_ui=True)
        except Exception as exc:
            self.status_text.value = f"Error al seleccionar lote: {exc}"
            self._safe_update()

    def load_batch_paths(self, paths: list[str], update_ui: bool = True):
        valid = [p for p in (paths or []) if os.path.exists(p)]
        if not valid:
            return
        self._batch_paths = valid
        self._batch_results = []
        self._active_index = 0
        self.load_image_from_path(valid[0], keep_batch=True, update_ui=update_ui)

    def load_image_from_path(self, path: str, keep_batch: bool = False, update_ui: bool = True):
        if not path or not os.path.exists(path):
            return
        if not keep_batch:
            self._batch_paths = []
            self._batch_results = []
            self._active_index = 0

        raw = Path(path).read_bytes()
        self._current_source_path = path
        self._orig_bytes = raw
        with Image.open(io.BytesIO(raw)) as im:
            self._orig_size = (im.width, im.height)
            fmt_up = (im.format or "PNG").upper()
            mode_str = im.mode

        # Auditoría + Clasificación inmediata (determinista, sin Ollama)
        self._last_audit = audit_image(path)
        self._last_result = None
        self._view_mode = "original"
        self._last_exported_file = None
        self._last_exported_dir = None

        # Si es captura o vector, sugerir automáticamente Solo Metadatos
        cls_info = self._last_audit["classification"]
        self._metadata_only_mode = not bool(cls_info.get("should_process", True))

        # Ajustar formato sugerido (preservar PNG si tiene alpha)
        if mode_str in ("RGBA", "LA", "PA"):
            self.format_dropdown.value = "PNG"
        elif fmt_up in ("JPEG", "JPG"):
            self.format_dropdown.value = "JPEG"
        elif fmt_up == "WEBP":
            self.format_dropdown.value = "WEBP"
        else:
            self.format_dropdown.value = "PNG"
        self._sync_exif_controls_state()

        self._refresh_header_and_batch_nav()
        self._render_audit_panel(self._last_audit)
        self._refresh_viewer()
        self.btn_view_processed.disabled = True
        self.export_btn.disabled = True
        self.open_file_btn.visible = False
        self.open_folder_btn.visible = False
        self.status_text.value = (
            "Listo: modo Solo Metadatos sugerido para captura/vector."
            if self._metadata_only_mode
            else "Imagen auditada. Lista para procesar."
        )
        if update_ui:
            self._safe_update()

    def _refresh_header_and_batch_nav(self):
        has_img = self._orig_bytes is not None
        self.load_single_btn.visible = has_img
        self.load_batch_btn.visible = has_img
        self.viewer_controls_row.visible = has_img

        in_batch = len(self._batch_paths) > 1
        self.batch_prev_btn.visible = in_batch
        self.batch_next_btn.visible = in_batch
        self.batch_index_label.visible = in_batch
        if in_batch:
            self.batch_index_label.value = f"{self._active_index + 1} / {len(self._batch_paths)}"
            self.process_btn.content = f"Procesar lote ({len(self._batch_paths)})"
        else:
            self.process_btn.content = "Procesar imagen"

        fname = os.path.basename(self._current_source_path) if self._current_source_path else "Sin archivo"
        self.file_name_label.value = (
            f"Lote ({len(self._batch_paths)} imágenes) · Activa: {fname}"
            if in_batch
            else f"Archivo activo: {fname}"
        )

        if self._last_audit:
            c_type = str(self._last_audit["classification"].get("type", "fotografia"))
            lbl, col = _CLASS_LABELS.get(c_type, ("Fotografía", SAFE_HUMAN_GREEN))
            self.class_chip_dot.bgcolor = col
            self.class_chip_text.value = lbl
            self.class_chip_text.color = col
            self.viewer_meta_footer.value = (
                f"Resolución: {self._last_audit.get('resolution', '--')} · "
                f"Formato: {self._last_audit.get('format', '--')} ({self._last_audit.get('mode', '--')})"
            )

        self.mode_hint_text.value = (
            "Modo activo: Solo limpieza de metadatos (sin alterar píxeles)."
            if self._metadata_only_mode
            else "Modo activo: Revelado orgánico + limpieza total de metadatos."
        )

    def _step_batch_index(self, delta: int):
        if len(self._batch_paths) <= 1 or self._is_processing:
            return
        self._active_index = (self._active_index + delta) % len(self._batch_paths)
        path = self._batch_paths[self._active_index]
        raw = Path(path).read_bytes()
        self._current_source_path = path
        self._orig_bytes = raw
        with Image.open(io.BytesIO(raw)) as im:
            self._orig_size = (im.width, im.height)
        self._last_audit = audit_image(path)
        self._last_result = (
            self._batch_results[self._active_index]
            if self._active_index < len(self._batch_results)
            else None
        )
        self.btn_view_processed.disabled = self._last_result is None
        if self._last_result is None:
            self._view_mode = "original"
        self._refresh_header_and_batch_nav()
        self._render_audit_panel(self._last_audit)
        self._refresh_viewer()
        self._safe_update()

    # ==========================================================================
    # VISOR INTERACTIVO (Original / Procesada + Zoom 100% / Ajustar)
    # ==========================================================================
    def _set_view_mode(self, mode: str):
        if mode == "processed" and self._last_result is None:
            return
        self._view_mode = mode
        is_orig = (mode == "original")
        self.btn_view_original.bgcolor = ACCENT_PRIMARY if is_orig else BG_CARD
        self.btn_view_processed.disabled = self._last_result is None
        self._refresh_viewer()
        self._safe_update()

    def _on_toggle_zoom_click(self, e):
        self._zoom_100 = not self._zoom_100
        self.btn_zoom_toggle.content = "Ajustar" if self._zoom_100 else "Zoom 100%"
        self.btn_zoom_toggle.icon = ft.Icons.FIT_SCREEN_ROUNDED if self._zoom_100 else ft.Icons.ZOOM_IN_ROUNDED
        self._refresh_viewer()
        self._safe_update()

    def _refresh_viewer(self):
        img_bytes = (
            (self._last_result.get("preview_after_bytes") or self._last_result.get("image_bytes_out"))
            if (self._view_mode == "processed" and self._last_result)
            else self._orig_bytes
        )
        if not img_bytes:
            self.viewer_stage.content = self.viewer_placeholder
            return

        w, h = self._orig_size if self._orig_size[0] > 0 else (640, 480)
        if self._zoom_100:
            img_ctrl = ft.Image(
                src=img_bytes,
                width=w,
                height=h,
                fit=ft.BoxFit.NONE,
                gapless_playback=True,
            )
            self.viewer_stage.content = ft.Column(
                expand=True,
                scroll=ft.ScrollMode.AUTO,
                controls=[
                    ft.Row(
                        scroll=ft.ScrollMode.AUTO,
                        controls=[img_ctrl],
                    )
                ],
            )
        else:
            self.viewer_stage.content = ft.Image(
                src=img_bytes,
                expand=True,
                fit=ft.BoxFit.CONTAIN,
                gapless_playback=True,
            )

    # ==========================================================================
    # AUDITORÍA, PRESETS Y REGIONES SELECTIVAS
    # ==========================================================================
    def _render_audit_panel(self, audit_data: dict | None, post_clean_meta: int | None = None):
        self.audit_meta_list.controls.clear()
        if not audit_data:
            self.audit_empty_hint.visible = True
            self.audit_details_col.visible = False
            self.audit_meta_summary.value = "Metadatos detectados: --"
            return
        self.audit_empty_hint.visible = False
        self.audit_details_col.visible = True

        tags = audit_data.get("metadata_tags") or []
        m_cnt = len(tags)
        if post_clean_meta is not None:
            self.audit_meta_summary.value = f"Metadatos: {m_cnt} antes → {post_clean_meta} después de procesar"
            self.audit_meta_summary.color = SAFE_HUMAN_GREEN if post_clean_meta == 0 else WARN_AMBER
        else:
            self.audit_meta_summary.value = (
                f"Metadatos detectados: {m_cnt} etiquetas"
                + (" (rastros IA)" if audit_data.get("ai_metadata_detected") else "")
            )
            self.audit_meta_summary.color = ALERT_AI_RED if audit_data.get("ai_metadata_detected") else TEXT_PRIMARY

        if tags:
            for t in tags[:6]:
                col = ALERT_AI_RED if t.get("is_ai_signature") else TEXT_SECONDARY
                self.audit_meta_list.controls.append(
                    ft.Text(
                        f"[{t.get('source')}] {t.get('tag')}: {str(t.get('value', ''))[:70]}",
                        size=10.8,
                        color=col,
                        max_lines=1,
                        overflow=ft.TextOverflow.ELLIPSIS,
                    )
                )
        else:
            self.audit_meta_list.controls.append(
                ft.Text("Sin etiquetas EXIF, XMP, PNG info ni C2PA detectadas.", size=11, color=SAFE_HUMAN_GREEN)
            )

        tr = audit_data.get("visual_traits") or {}
        self.trait_oversat.value = f"Sobresaturación: {tr.get('oversaturation_score', 0.0):.1f}/100"
        self.trait_plastic.value = f"Suavizado plástico: {tr.get('plastic_smoothing_score', 0.0):.1f}/100"
        self.trait_sharp.value = f"Nitidez uniforme: {tr.get('uniform_sharpness_score', 0.0):.1f}/100"
        self.trait_neon.value = f"Paleta neón: {tr.get('neon_palette_pct', 0.0):.1f}%"

    def _apply_quick_preset(self, preset_id: str):
        if preset_id == "solo_metadatos":
            self._metadata_only_mode = True
            self.inject_exif_switch.value = False
            self.camera_profile_dropdown.visible = False
        elif preset_id == "natural":
            self._metadata_only_mode = False
            self.intensity_dropdown.value = "suave"
            self.inject_exif_switch.value = False
            self.camera_profile_dropdown.visible = False
        elif preset_id == "camara_real":
            self._metadata_only_mode = False
            self.intensity_dropdown.value = "medio"
            self.format_dropdown.value = "JPEG"
            self.inject_exif_switch.disabled = False
            self.inject_exif_switch.value = True
            self.camera_profile_dropdown.visible = True
        self._sync_exif_controls_state()
        self._refresh_header_and_batch_nav()
        self._safe_update()

    def _on_format_change(self, e):
        self._sync_exif_controls_state()
        self._safe_update()

    def _on_exif_switch_change(self, e):
        self.camera_profile_dropdown.visible = bool(self.inject_exif_switch.value) and (
            str(self.format_dropdown.value or "PNG").upper() == "JPEG"
        )
        self._safe_update()

    def _sync_exif_controls_state(self):
        is_jpg = str(self.format_dropdown.value or "PNG").upper() == "JPEG"
        self.inject_exif_switch.disabled = not is_jpg
        if not is_jpg:
            self.inject_exif_switch.value = False
        self.camera_profile_dropdown.visible = is_jpg and bool(self.inject_exif_switch.value)

    def _parse_rect_fields(self, fx0, fy0, fx1, fy1) -> list[float] | None:
        try:
            vals = [max(0.0, min(1.0, float(f.value))) for f in (fx0, fy0, fx1, fy1)]
            if vals[2] <= vals[0] or vals[3] <= vals[1]:
                return None
            return [round(v, 3) for v in vals]
        except Exception:
            return None

    def add_protected_rect(self, rect: list[float]):
        if rect and len(rect) == 4 and rect not in self._protected_rects:
            self._protected_rects.append(list(rect))
            self._rebuild_region_chips()
            self._safe_update()

    def clear_protected_rects(self):
        self._protected_rects.clear()
        self._rebuild_region_chips()
        self._safe_update()

    def _on_add_manual_protected(self, e):
        r = self._parse_rect_fields(self.prot_x0, self.prot_y0, self.prot_x1, self.prot_y1)
        if r:
            self.add_protected_rect(r)

    def add_watermark_rect(self, rect: list[float]):
        if rect and len(rect) == 4 and rect not in self._watermark_rects:
            self._watermark_rects.append(list(rect))
            self._rebuild_region_chips()
            self._safe_update()

    def clear_watermark_rects(self):
        self._watermark_rects.clear()
        self._rebuild_region_chips()
        self._safe_update()

    def _on_add_manual_watermark(self, e):
        r = self._parse_rect_fields(self.wm_x0, self.wm_y0, self.wm_x1, self.wm_y1)
        if r:
            self.add_watermark_rect(r)

    # ==========================================================================
    # RESTAURACIÓN FIEL CON FOTO DE REFERENCIA (v10.54)
    # ==========================================================================
    async def _on_pick_reference_photo_click(self, e):
        if self._is_processing:
            return
        try:
            files = await self.file_picker.pick_files(
                dialog_title="Seleccionar foto de referencia para restaurar zona",
                allow_multiple=False,
                allowed_extensions=["png", "jpg", "jpeg", "webp"],
            )
            if files and len(files) > 0 and getattr(files[0], "path", None):
                self.load_reference_photo(files[0].path, update_ui=True)
        except Exception as exc:
            self.status_text.value = f"Error al cargar foto de referencia: {exc}"
            self._safe_update()

    def load_reference_photo(self, ref_path: str, update_ui: bool = True):
        if not ref_path or not os.path.exists(ref_path):
            return
        self._ref_photo_path = ref_path
        self._ref_photo_bytes = Path(ref_path).read_bytes()
        self.ref_apply_btn.visible = True
        self.ref_clear_btn.visible = True
        self.ref_status_text.value = f"Referencia lista: {os.path.basename(ref_path)}"
        self.ref_status_text.color = SAFE_HUMAN_GREEN
        if update_ui:
            self._safe_update()

    def _on_clear_reference_photo_click(self, e):
        self._ref_photo_path = None
        self._ref_photo_bytes = None
        self.ref_apply_btn.visible = False
        self.ref_clear_btn.visible = False
        self.ref_status_text.value = "Sin foto de referencia cargada."
        self.ref_status_text.color = TEXT_MUTED
        self._safe_update()

    def _on_apply_reference_restore_click(self, e):
        self.apply_reference_restore_now()

    def apply_reference_restore_now(self, target_rect: list[float] | None = None):
        """Aplica `blend_reference_region` sobre la imagen activa (procesada u original) antes de exportar."""
        if not self._ref_photo_bytes or not self._orig_bytes:
            return
        rect = (
            target_rect
            or (self._protected_rects[-1] if self._protected_rects else None)
            or self._parse_rect_fields(self.prot_x0, self.prot_y0, self.prot_x1, self.prot_y1)
            or [0.22, 0.25, 0.78, 0.75]
        )
        base_bytes = (
            self._last_result["image_bytes_out"]
            if (self._last_result and self._last_result.get("image_bytes_out"))
            else self._orig_bytes
        )
        self._start_loader("Procesando imagen...", "Restaurando zona con foto de referencia...")
        try:
            blended_pil = blend_reference_region(
                base_img=base_bytes,
                ref_img=self._ref_photo_bytes,
                target_rect=rect,
                ref_rect=rect,
                feather_px=12,
                match_tone=bool(self.ref_match_tone_switch.value),
            )
            out_fmt = str(self.format_dropdown.value or "PNG").upper()
            if out_fmt == "JPG":
                out_fmt = "JPEG"
            raw_buf = io.BytesIO()
            if out_fmt == "JPEG":
                blended_pil.convert("RGB").save(raw_buf, format="JPEG", quality=95, subsampling=0)
            elif out_fmt == "WEBP":
                blended_pil.save(raw_buf, format="WEBP", quality=92)
            else:
                blended_pil.save(raw_buf, format="PNG")
            clean_bytes, _ = strip_image_metadata_pillow(raw_buf.getvalue(), output_format=out_fmt, max_side_px=0)

            prev_buf = io.BytesIO()
            blended_pil.save(prev_buf, format="PNG")
            prev_bytes = prev_buf.getvalue()

            if self._last_result is None:
                self._last_result = {
                    "image_bytes_out": clean_bytes,
                    "jpeg_bytes_out": clean_bytes,
                    "output_format": out_fmt,
                    "preview_after_bytes": prev_bytes,
                    "intensity_used": "referencia",
                    "mean_pixel_delta": 0.0,
                }
            else:
                self._last_result["image_bytes_out"] = clean_bytes
                self._last_result["jpeg_bytes_out"] = clean_bytes
                self._last_result["preview_after_bytes"] = prev_bytes

            self._view_mode = "processed"
            self.btn_view_processed.disabled = False
            self.export_btn.disabled = False
            self.status_text.value = f"Zona {rect} restaurada con foto de referencia (sin metadatos)."
            self._refresh_viewer()
            self._safe_update()
        except Exception as exc:
            self.status_text.value = f"Error al restaurar zona con referencia: {exc}"
            self._safe_update()
        finally:
            self._stop_loader(celebrate=False)

    def _rebuild_region_chips(self):
        self.prot_chips_row.controls = [
            ft.Container(
                bgcolor=BG_INPUT,
                border=ft.Border.all(1, SAFE_HUMAN_GREEN),
                border_radius=10,
                padding=ft.Padding.symmetric(horizontal=7, vertical=2),
                content=ft.Text(f"Prot: {r}", size=10.5, color=TEXT_PRIMARY),
            )
            for r in self._protected_rects
        ]
        self.wm_chips_row.controls = [
            ft.Container(
                bgcolor=BG_INPUT,
                border=ft.Border.all(1, WARN_AMBER),
                border_radius=10,
                padding=ft.Padding.symmetric(horizontal=7, vertical=2),
                content=ft.Text(f"Marca: {r}", size=10.5, color=TEXT_PRIMARY),
            )
            for r in self._watermark_rects
        ]

    # ==========================================================================
    # PROCESAMIENTO (INDIVIDUAL Y LOTE COOPERATIVO EN SEGUNDO PLANO)
    # ==========================================================================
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

    def _stop_loader(self, celebrate: bool = False, done_msg: str = "Imagen lista"):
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

    def _on_process_click(self, e):
        if self._is_processing or not self._current_source_path:
            return
        self._start_processing_worker()

    def _on_cancel_click(self, e):
        self._cancel_event.set()
        self.status_text.value = "Cancelando procesamiento..."
        if self.stickman_loader.visible:
            self.stickman_loader.update_status("Cancelando...", "Deteniendo procesamiento en curso")
        self._safe_update()

    def _start_processing_worker(self):
        self._is_processing = True
        self._cancel_event.clear()
        self.process_btn.disabled = True
        self.load_single_btn.disabled = True
        self.load_batch_btn.disabled = True
        self.export_btn.disabled = True
        self.cancel_btn.visible = True
        self.progress_bar.visible = True
        is_batch = len(self._batch_paths) > 1
        self.progress_bar.value = 0.0 if is_batch else None
        self.status_text.value = "Procesando lote..." if is_batch else "Procesando imagen..."
        if is_batch:
            self._start_loader(
                "Procesando lote...",
                f"Lote: 0 de {len(self._batch_paths)} imágenes",
                progress=0.0,
            )
        else:
            self._start_loader(
                "Procesando imagen...",
                "Aplicando revelado orgánico y limpieza forense...",
            )
        self._safe_update()

        t = threading.Thread(target=self._process_worker_thread, daemon=True)
        t.start()

    def _process_worker_thread(self):
        intensity = str(self.intensity_dropdown.value or "medio")
        out_fmt = str(self.format_dropdown.value or "PNG").upper()
        inject_exif = bool(self.inject_exif_switch.value) and (out_fmt == "JPEG")
        cam_prof = str(self.camera_profile_dropdown.value or next(iter(ImageHumanizerEngine.CAMERA_PROFILES.keys())))
        prot = list(self._protected_rects) or None
        wm = list(self._watermark_rects) or None
        meta_only = bool(self._metadata_only_mode)
        was_cancelled = False
        had_error = False

        try:
            if len(self._batch_paths) > 1:
                def _on_prog(done: int, total: int, lbl: str):
                    frac = done / max(1, total)
                    self.progress_bar.value = frac
                    self.status_text.value = f"Procesando lote: {done}/{total} ({lbl})..."
                    self.stickman_loader.update_status(
                        "Procesando lote...",
                        f"Imagen {done} de {total} · {lbl}",
                        progress=frac,
                    )
                    self._safe_update()

                b_res = humanize_image_batch(
                    sources=list(self._batch_paths),
                    intensity=intensity,
                    output_format=out_fmt,
                    protected_rects=prot,
                    watermark_remove_rects=wm,
                    inject_camera_exif=inject_exif,
                    camera_profile=cam_prof,
                    metadata_only=meta_only,
                    respect_classifier=True,
                    on_progress=_on_prog,
                    cancel_event=self._cancel_event,
                )
                was_cancelled = bool(b_res.get("cancelled", False))
                self._batch_results = b_res["results"]
                if self._batch_results:
                    idx_show = min(self._active_index, len(self._batch_results) - 1)
                    self._last_result = self._batch_results[idx_show]
                    self._view_mode = "processed"
                    post_aud = audit_image(self._last_result["image_bytes_out"])
                    self._render_audit_panel(self._last_audit, post_clean_meta=post_aud["metadata_count"])
                self.status_text.value = (
                    f"Lote cancelado: {b_res['processed_count']} de {b_res['total_count']} imágenes listas."
                    if was_cancelled
                    else f"Lote completado: {b_res['processed_count']} imágenes procesadas."
                )
            else:
                res = humanize_image(
                    source=self._current_source_path,
                    intensity=intensity,
                    output_format=out_fmt,
                    protected_rects=prot,
                    watermark_remove_rects=wm,
                    inject_camera_exif=inject_exif,
                    camera_profile=cam_prof,
                    metadata_only=meta_only,
                    respect_classifier=False,
                )
                self._last_result = res
                self._view_mode = "processed"
                post_aud = audit_image(res["image_bytes_out"])
                self._render_audit_panel(self._last_audit, post_clean_meta=post_aud["metadata_count"])
                self.status_text.value = (
                    f"Listo ({res['intensity_used']}): delta={res['mean_pixel_delta']}, "
                    f"metadatos={post_aud['metadata_count']}."
                )
        except Exception as exc:
            had_error = True
            self.status_text.value = f"Error al procesar: {exc}"
        finally:
            self._is_processing = False
            self.process_btn.disabled = False
            self.load_single_btn.disabled = False
            self.load_batch_btn.disabled = False
            self.cancel_btn.visible = False
            self.progress_bar.visible = False
            self.btn_view_processed.disabled = self._last_result is None
            self.export_btn.disabled = (self._last_result is None and not self._batch_results)
            self._stop_loader(
                celebrate=(not was_cancelled and not had_error),
                done_msg="Lote completado" if len(self._batch_paths) > 1 else "Imagen lista",
            )
            self._refresh_viewer()
            self._safe_update()

    # ==========================================================================
    # EXPORTACIÓN Y APERTURA DE ARCHIVO / CARPETA
    # ==========================================================================
    async def _on_export_click(self, e):
        if self._is_processing:
            return
        ext_map = {"PNG": "png", "JPEG": "jpg", "WEBP": "webp"}
        out_fmt = str(self.format_dropdown.value or "PNG").upper()
        ext = ext_map.get(out_fmt, "png")

        try:
            if len(self._batch_results) > 1:
                out_dir = await self.file_picker.get_directory_path(
                    dialog_title="Seleccionar carpeta de salida para el lote"
                )
                if not out_dir:
                    return
                saved_paths = []
                for res in self._batch_results:
                    stem = Path(res.get("label", "imagen")).stem
                    dest = Path(out_dir) / f"{stem}_versa.{ext}"
                    dest.write_bytes(res["image_bytes_out"])
                    saved_paths.append(str(dest))
                if saved_paths:
                    self._last_exported_file = saved_paths[0]
                    self._last_exported_dir = out_dir
                    self.open_file_btn.visible = True
                    self.open_folder_btn.visible = True
                    self.status_text.value = f"Lote exportado: {len(saved_paths)} archivos en {out_dir}"
                    self._safe_update()
            elif self._last_result is not None:
                stem = Path(self._current_source_path or "imagen").stem
                dest_path = await self.file_picker.save_file(
                    dialog_title="Guardar imagen procesada",
                    file_name=f"{stem}_versa.{ext}",
                    allowed_extensions=[ext],
                )
                if not dest_path:
                    return
                Path(dest_path).write_bytes(self._last_result["image_bytes_out"])
                self._last_exported_file = dest_path
                self._last_exported_dir = str(Path(dest_path).parent)
                self.open_file_btn.visible = True
                self.open_folder_btn.visible = True
                self.status_text.value = f"Exportado correctamente: {os.path.basename(dest_path)}"
                self._safe_update()
        except Exception as exc:
            self.status_text.value = f"Error al exportar: {exc}"
            self._safe_update()

    def _on_open_exported_file(self, e):
        if self._last_exported_file and os.path.exists(self._last_exported_file):
            try:
                if sys.platform.startswith("win"):
                    os.startfile(self._last_exported_file)
                else:
                    subprocess.Popen(["xdg-open", self._last_exported_file])
            except Exception:
                pass

    def _on_open_exported_folder(self, e):
        if self._last_exported_dir and os.path.exists(self._last_exported_dir):
            try:
                if sys.platform.startswith("win"):
                    os.startfile(self._last_exported_dir)
                else:
                    subprocess.Popen(["xdg-open", self._last_exported_dir])
            except Exception:
                pass
