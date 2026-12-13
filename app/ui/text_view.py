import os
import asyncio
import subprocess
import threading
import flet as ft
from core import (
    TextHumanizerEngine,
    StyleProfilerEngine,
    UnicodeSanitizer,
    DocxExporter,
    LearningManager,
    SAMPLE_AI_TEXT,
)
from core.post_processor import TextPostProcessor
from core.vector_rules_store import LocalRulesVectorStore
from .stickman_loader import StickmanLoader
from .theme import (
    BORDER_RADIUS,
    BG_MAIN,
    BG_CARD,
    BG_INPUT,
    BORDER_SUBTLE,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    TEXT_MUTED,
    ACCENT_PRIMARY,
    ACCENT_SLATE,
    SAFE_HUMAN_GREEN,
    SAFE_HUMAN_BG,
    ALERT_AI_RED,
    ALERT_AI_BG,
    WARN_AMBER,
    WARN_BG,
    BG_ELEVATED,
    ACCENT_BRIGHT,
    ACCENT_EMERALD_SOFT,
    HEATMAP_HIGH_BG,
    HEATMAP_LOW_BG,
    score_color,
    score_bg,
    heatmap_bg,
    tier_color,
)
from .visual_audit_view import VisualAuditPDFPanel


class TextHumanizerView(ft.Container):
    """
    Interfaz de VERSA (Versa Prose Processor) — Arquitectura limpia de 3 vistas controladas
    exclusivamente desde el NavigationRail lateral de AppShell (cero pestañas duplicadas y cero emojis):
    1. editor      ("Análisis y Humanización"): Entrada/Salida limpias (TEXT_PRIMARY), botón primario Emerald
                   "Analizar", botón rojo "Cancelar" en vivo, renderizado progresivo por párrafo,
                   Mapa de Calor opcional sin emojis, autoguardado de borrador y Reporte de Auditoría Final.
    2. auditoria   ("Auditoría y Calibración"): Comparador Diff Visual con clichés tachados, tarjetas
                   colapsables por párrafo (auto-expandidas solo si hay Veto / >45% IA / fallo),
                   chips rápidos de % IA Real (0/25/50/75/100%) + campo numérico exacto, doble puntaje
                   separado (Precisión del Medidor vs Calidad de Humanización) y calibración asíncrona.
    3. laboratorio ("Laboratorio & Sandbox A/B"): 4 acordeones ExpansionTile ordenados:
                   (1) Reglas & Sandbox A/B, (2) Benchmark & Rollback, (3) Sesgos por Detector, (4) Motor & Debug.
    """

    def __init__(
        self,
        page: ft.Page,
        file_picker: ft.FilePicker,
        on_engine_change=None,
        on_history_updated=None,
        on_learning_updated=None,
        lazy_init: bool = True,
    ):
        super().__init__(
            expand=True,
            padding=14,
            bgcolor=BG_MAIN,
            opacity=1.0,
            animate_opacity=ft.Animation(180, ft.AnimationCurve.EASE_OUT),
        )
        self.app_page = page
        self.file_picker = file_picker
        self.on_engine_change = on_engine_change
        self.on_history_updated = on_history_updated
        self.on_learning_updated = on_learning_updated

        self.active_subview = "editor"
        self.selected_level = "Medio"
        self.selected_length = "Igual (100%)"
        self.selected_skill = "Estándar Natural"
        self.current_style_profile = StyleProfilerEngine.analyze_style("")
        self.is_mobile_hardware = os.environ.get("FLET_PLATFORM", "").lower() in ("android", "ios")
        self.is_fullscreen = False
        self.engine_ready = not lazy_init
        self.is_processing = False
        self.cancel_event: threading.Event | None = None

        self.last_estimated_human = 93.8
        self.last_estimated_uncertain = 3.9
        self.last_estimated_ai = 2.3
        self.last_sandbox_rule_id = None
        self.last_result: dict | None = None
        self.last_pass_1_snapshot: dict | None = None
        self.last_diff_breakdown: list[dict] = []
        self.last_sentence_audits: list[dict] = []
        self.paragraph_feedback_controls: list[dict] = []
        self.heatmap_enabled = False
        self._autosave_timer: threading.Timer | None = None
        self._typewriter_token: int = 0

        self._build_controls()
        self._build_layout()

        if not lazy_init:
            self.on_lazy_startup_ready(
                TextHumanizerEngine.detect_active_engine(),
                LearningManager.load_data(),
            )

    # =========================================================================
    # ARRANQUE DIFERIDO (LAZY STARTUP) & ATAJOS
    # =========================================================================
    def on_lazy_startup_ready(self, engine_info: dict, learning_state: dict):
        """Se ejecuta cuando el hilo de Lazy Startup termina de preparar Ollama y la BD vectorial."""
        self.engine_ready = True
        self.analyze_btn.disabled = False
        self.analyze_btn.content = "Analizar"

        # Restaurar borrador guardado automáticamente si existe; sin cargar texto de muestra por defecto (v10.59)
        saved_draft = LearningManager.load_draft_text()
        if saved_draft.strip():
            self.input_field.value = saved_draft
            self._refresh_input_counters(saved_draft, do_update=False)
            self._initialize_fast_preview(use_existing_input=True)
        else:
            self.input_field.value = ""
            self._refresh_input_counters("", do_update=False)

        self._sync_ollama_models_ui(engine_info=engine_info, do_update=False)
        self._refresh_learning_ui_state(state_override=learning_state, do_update=False)
        try:
            eng_model = str((engine_info or {}).get("model") or "qwen2.5:3b")
            eng_online = bool((engine_info or {}).get("online", False))
            self.config_engine_status_text.value = (
                f"Motor local activo: {eng_model}" if eng_online else f"Motor local inactivo ({eng_model})"
            )
            st_d = learning_state if isinstance(learning_state, dict) else {}
            p_pts = int(st_d.get("points", 100))
            q_pts = int(st_d.get("humanization_quality_points", 100))
            self.config_points_summary_text.value = (
                f"Precisión del medidor: {p_pts} pts  ·  Calidad de humanización: {q_pts} pts"
            )
        except Exception:
            pass
        try:
            self.app_page.update()
        except Exception:
            pass

    def trigger_analyze_shortcut(self):
        """Atajo Ctrl+Enter invocado desde AppShell."""
        if not self.engine_ready or self.is_processing:
            return
        if not (self.input_field.value or "").strip():
            return
        try:
            self.app_page.run_task(self._run_humanization_async, None)
        except Exception:
            pass

    def set_fullscreen_mode(self, is_fullscreen: bool):
        self.is_fullscreen = bool(is_fullscreen)
        try:
            self.app_page.update()
        except Exception:
            pass

    def set_hardware_mobile_mode(self, is_mobile: bool):
        self.is_mobile_hardware = bool(is_mobile)
        if self.is_mobile_hardware and self.selected_level == "Fuerte":
            self.selected_level = "Medio"
            self.level_selector.selected = ["Medio"]
            self.mobile_warning_banner.visible = True
        else:
            self.mobile_warning_banner.visible = False
        try:
            self.app_page.update()
        except Exception:
            pass

    def switch_to_subview(
        self,
        view_key: str,
        do_update: bool = True,
        refresh_state: bool = True,
        start_opacity: float = 1.0,
    ):
        key = str(view_key or "editor").lower()
        if key not in ("editor", "auditoria", "laboratorio"):
            key = "editor"
        self.active_subview = key
        for k_name, wrap_ctrl in (
            ("editor", self.editor_wrap),
            ("auditoria", self.auditoria_wrap),
            ("laboratorio", self.laboratorio_wrap),
        ):
            is_act = (k_name == key)
            wrap_ctrl.visible = is_act
            wrap_ctrl.opacity = float(start_opacity) if is_act else 0.0
        self.editor_container.visible = (key == "editor")
        self.auditoria_container.visible = (key == "auditoria")
        self.laboratorio_container.visible = (key == "laboratorio")
        if refresh_state and key in ("auditoria", "laboratorio"):
            self._refresh_learning_ui_state(do_update=False)
        if do_update:
            try:
                self.app_page.update()
            except Exception:
                pass

    def _show_toast(self, message: str, bgcolor: str = BG_CARD):
        snack = ft.SnackBar(
            content=ft.Text(message, size=12, color="#FFFFFF"),
            bgcolor=bgcolor,
            duration=2800,
        )
        try:
            self.app_page.overlay.append(snack)
            snack.open = True
            self.app_page.update()
        except Exception:
            pass

    # =========================================================================
    # CONSTRUCCIÓN DE CONTROLES (CERO EMOJIS, ESTÉTICA VERSA)
    # =========================================================================
    def _build_controls(self):
        # --- Controles de Vista 1: Editor Principal ("Análisis y Humanización") ---
        self.level_selector = ft.SegmentedButton(
            selected=["Medio"],
            allow_multiple_selection=False,
            allow_empty_selection=False,
            show_selected_icon=False,
            on_change=self._on_level_change,
            tooltip=(
                "Suave: destilación + narración A (máxima velocidad, triaje <45% activo). "
                "Medio: destilación + narración A y B en paralelo (1 pasada). "
                "Fuerte: A y B en paralelo + bucle correctivo profundo hasta <=45% IA."
            ),
            segments=[
                ft.Segment(
                    value="Suave",
                    label=ft.Text("Suave", size=12),
                    icon=ft.Icon(ft.Icons.BOLT_ROUNDED, size=15),
                ),
                ft.Segment(
                    value="Medio",
                    label=ft.Text("Medio", size=12),
                    icon=ft.Icon(ft.Icons.TUNE_ROUNDED, size=15),
                ),
                ft.Segment(
                    value="Fuerte",
                    label=ft.Text("Fuerte", size=12),
                    icon=ft.Icon(ft.Icons.LAYERS_ROUNDED, size=15),
                ),
            ],
        )

        self.skill_dropdown = ft.Dropdown(
            label="Perfil de voz",
            value="Estándar Natural",
            bgcolor=BG_INPUT,
            color=TEXT_PRIMARY,
            border_color=BORDER_SUBTLE,
            border_radius=BORDER_RADIUS,
            width=200,
            dense=True,
            content_padding=ft.Padding.symmetric(horizontal=10, vertical=8),
            text_size=12,
            on_select=self._on_skill_change,
            options=[
                ft.DropdownOption(key="Estándar Natural", text="Estándar Natural"),
                ft.DropdownOption(key="Cotidiano / Fluido", text="Cotidiano / Fluido"),
                ft.DropdownOption(key="Académico / Explicativo", text="Académico / Explicativo"),
            ],
        )

        self.style_drawer_btn = ft.OutlinedButton(
            content="Mi estilo",
            icon=ft.Icons.FINGERPRINT_ROUNDED,
            tooltip="Adjuntar muestra personal de escritura para imitar ritmo y vocabulario",
            on_click=self._toggle_style_drawer,
        )

        # Botón primario Emerald (ACCENT_PRIMARY)
        self.analyze_btn = ft.FilledButton(
            content="Iniciando..." if not self.engine_ready else "Analizar",
            icon=ft.Icons.AUTO_FIX_HIGH_ROUNDED,
            bgcolor=ACCENT_PRIMARY,
            color="#FFFFFF",
            disabled=not self.engine_ready,
            tooltip="Ejecutar análisis y humanización (Ctrl+Enter)",
            style=ft.ButtonStyle(
                shape=ft.RoundedRectangleBorder(radius=BORDER_RADIUS),
                padding=ft.Padding.symmetric(horizontal=18, vertical=12),
            ),
            on_click=self._run_humanization_async,
        )

        # Botón rojo de Cancelar en vivo (visible solo mientras se procesa)
        self.cancel_btn = ft.FilledButton(
            content="Cancelar",
            icon=ft.Icons.STOP_CIRCLE_OUTLINED,
            bgcolor=ALERT_AI_RED,
            color="#FFFFFF",
            visible=False,
            tooltip="Detener de inmediato el bucle de generación de párrafos",
            style=ft.ButtonStyle(
                shape=ft.RoundedRectangleBorder(radius=BORDER_RADIUS),
                padding=ft.Padding.symmetric(horizontal=14, vertical=12),
            ),
            on_click=self._on_cancel_processing,
        )

        self.mobile_warning_banner = ft.Container(
            bgcolor=WARN_BG,
            border=ft.Border.all(1, WARN_AMBER),
            border_radius=BORDER_RADIUS,
            padding=ft.Padding.symmetric(horizontal=12, vertical=7),
            visible=False,
            content=ft.Row(
                spacing=8,
                controls=[
                    ft.Icon(ft.Icons.WARNING_AMBER_ROUNDED, size=16, color=WARN_AMBER),
                    ft.Text(
                        "En vista móvil se recomienda usar Suave o Medio para optimizar memoria.",
                        size=11.5,
                        color=WARN_AMBER,
                    ),
                ],
            ),
        )

        # Panel plegable "Mi Estilo"
        self.style_sample_field = ft.TextField(
            value="",
            multiline=True,
            min_lines=3,
            max_lines=5,
            bgcolor=BG_INPUT,
            color=TEXT_PRIMARY,
            border_color=BORDER_SUBTLE,
            border_radius=BORDER_RADIUS,
            text_size=12,
            hint_text="Pega 1 o 2 párrafos escritos por ti para adaptar la voz y cadencia...",
            on_change=self._on_style_sample_change,
        )
        self.style_status_text = ft.Text("Sin muestra personal cargada.", size=11, color=TEXT_SECONDARY)
        self.style_drawer_card = ft.Container(
            bgcolor=BG_CARD,
            border=ft.Border.all(1, BORDER_SUBTLE),
            border_radius=BORDER_RADIUS,
            padding=12,
            visible=False,
            content=ft.Column(
                spacing=8,
                controls=[
                    ft.Row(
                        alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                        wrap=True,
                        controls=[
                            ft.Text("Muestra de Estilo Personal", size=12.5, weight=ft.FontWeight.W_600, color=TEXT_PRIMARY),
                            ft.Row(
                                spacing=6,
                                controls=[
                                    ft.OutlinedButton(
                                        content="Subir .txt/.pdf",
                                        icon=ft.Icons.UPLOAD_FILE_ROUNDED,
                                        on_click=self._pick_style_reference_file,
                                    ),
                                    ft.TextButton(content="Limpiar", on_click=self._clear_style_sample),
                                ],
                            ),
                        ],
                    ),
                    self.style_sample_field,
                    self.style_status_text,
                ],
            ),
        )

        # Campo compacto de palabras protegidas
        self.protected_words_field = ft.TextField(
            value="",
            bgcolor=BG_INPUT,
            color=TEXT_PRIMARY,
            border_color=BORDER_SUBTLE,
            border_radius=BORDER_RADIUS,
            text_size=12,
            dense=True,
            content_padding=ft.Padding.symmetric(horizontal=10, vertical=8),
            label="Palabras protegidas (términos inmutables)",
            hint_text="Ej. ADN, Python, 1996, Super Mario 64",
            prefix_icon=ft.Icons.LOCK_OUTLINE_ROUNDED,
        )

        # Overlay procedural al 100% sobre el área de Salida (v10.40)
        self.stickman_loader = StickmanLoader(self.app_page)

        # Progreso en vivo (renderizado progresivo por párrafo)
        self.parallel_progress_bar = ft.ProgressBar(
            value=0.0,
            color=ACCENT_PRIMARY,
            bgcolor=BG_INPUT,
            height=4,
            border_radius=4,
        )
        self.progress_status_text = ft.Text("", size=11.5, color=TEXT_SECONDARY)
        self.progress_panel = ft.Container(
            bgcolor=BG_CARD,
            border=ft.Border.all(1, BORDER_SUBTLE),
            border_radius=BORDER_RADIUS,
            padding=ft.Padding.symmetric(horizontal=14, vertical=9),
            visible=False,
            content=ft.Column(
                spacing=6,
                controls=[
                    ft.Row(
                        spacing=8,
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                        controls=[
                            ft.ProgressRing(width=14, height=14, stroke_width=2, color=ACCENT_PRIMARY),
                            self.progress_status_text,
                        ],
                    ),
                    self.parallel_progress_bar,
                ],
            ),
        )

        # Columna Izquierda: Entrada
        self.input_counter_text = ft.Text("0 palabras | 0 párrafos", size=11, color=TEXT_MUTED)
        self.input_ai_badge = ft.Container(
            bgcolor=BG_INPUT,
            border=ft.Border.all(1, BORDER_SUBTLE),
            border_radius=12,
            padding=ft.Padding.symmetric(horizontal=9, vertical=3),
            content=ft.Text("Entrada: --% IA", size=11, weight=ft.FontWeight.W_600, color=TEXT_SECONDARY),
        )
        self.input_field = ft.TextField(
            value="",
            multiline=True,
            expand=True,
            min_lines=None,
            max_lines=None,
            bgcolor=BG_INPUT,
            color=TEXT_PRIMARY,
            border_color=BORDER_SUBTLE,
            focused_border_color=ACCENT_SLATE,
            border_radius=BORDER_RADIUS,
            content_padding=ft.Padding.all(12),
            text_size=13,
            hint_text="Pega aquí el texto a analizar y humanizar (los saltos huérfanos de PDF/Word se unen automáticamente)...",
            on_change=self._on_input_text_change,
        )

        # Columna Derecha: Salida (Texto claro TEXT_PRIMARY — NUNCA verde consola)
        self.output_metrics_row = ft.Row(spacing=6, wrap=True)
        self.output_field = ft.TextField(
            value="",
            multiline=True,
            expand=True,
            min_lines=None,
            max_lines=None,
            bgcolor=BG_INPUT,
            color=TEXT_PRIMARY,
            border_color=BORDER_SUBTLE,
            focused_border_color=ACCENT_SLATE,
            border_radius=BORDER_RADIUS,
            content_padding=ft.Padding.all(12),
            text_size=13,
            hint_text="La versión final humanizada y auditada aparecerá aquí...",
        )

        # Vista opcional de Mapa de Calor (sin emojis — resaltado suave traslúcido por oración)
        self.heatmap_switch = ft.Switch(
            label="Mapa de calor",
            value=False,
            active_color=ACCENT_PRIMARY,
            label_text_style=ft.TextStyle(size=11.5, color=TEXT_SECONDARY),
            on_change=self._on_toggle_heatmap,
        )
        self.heatmap_content_col = ft.Column(spacing=10, scroll=ft.ScrollMode.AUTO, expand=True)
        self.heatmap_box = ft.Container(
            expand=True,
            bgcolor=BG_INPUT,
            border=ft.Border.all(1, BORDER_SUBTLE),
            border_radius=BORDER_RADIUS,
            padding=14,
            visible=False,
            content=self.heatmap_content_col,
        )

        self.restore_pass1_btn = ft.OutlinedButton(
            content="Pasada 1",
            icon=ft.Icons.UNDO_ROUNDED,
            disabled=True,
            tooltip="Restaurar la versión de Pasada 1 si el bucle posterior no te convence",
            on_click=self._on_restore_pass_1_global,
        )
        self.recalc_btn = ft.OutlinedButton(
            content="Recalcular",
            icon=ft.Icons.REFRESH_ROUNDED,
            tooltip="Reevaluar métricas tras editar manualmente la salida",
            on_click=self._recalculate_manual_metrics,
        )
        self.export_docx_btn = ft.OutlinedButton(
            content="Exportar .docx",
            icon=ft.Icons.FILE_DOWNLOAD_OUTLINED,
            on_click=self._export_docx,
        )
        self.copy_result_btn = ft.FilledButton(
            content="Copiar",
            icon=ft.Icons.CONTENT_COPY_ROUNDED,
            bgcolor=ACCENT_SLATE,
            color="#FFFFFF",
            on_click=self._copy_result,
        )

        # Tarjeta desplegable (colapsada por defecto): Reporte de Auditoría Final + Decisiones del Juez Interno
        self.audit_report_summary_text = ft.Text(
            "Reporte de Auditoría Final • Pendiente de análisis",
            size=13,
            weight=ft.FontWeight.W_600,
            color=TEXT_PRIMARY,
        )
        self.audit_report_status_icon = ft.Icon(
            ft.Icons.VERIFIED_OUTLINED,
            size=18,
            color=SAFE_HUMAN_GREEN,
        )
        self.audit_report_items_col = ft.Column(spacing=10)
        self.judge_decisions_col = ft.Column(spacing=6)
        self.audit_report_tile = ft.ExpansionTile(
            leading=self.audit_report_status_icon,
            title=self.audit_report_summary_text,
            bgcolor=BG_CARD,
            collapsed_bgcolor=BG_CARD,
            expanded=False,
            controls_padding=ft.Padding.symmetric(horizontal=14, vertical=8),
            controls=[
                ft.Container(
                    height=190,
                    content=ft.Column(
                        spacing=10,
                        scroll=ft.ScrollMode.AUTO,
                        controls=[
                            ft.Text(
                                "Checklist Pre-Copiado",
                                size=12.5,
                                weight=ft.FontWeight.W_600,
                                color=TEXT_PRIMARY,
                            ),
                            self.audit_report_items_col,
                            ft.Divider(height=1, color=BORDER_SUBTLE),
                            ft.Row(
                                spacing=6,
                                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                                controls=[
                                    ft.Icon(ft.Icons.GAVEL_ROUNDED, size=15, color=ACCENT_PRIMARY),
                                    ft.Text(
                                        "Decisiones del Juez Interno",
                                        size=12.5,
                                        weight=ft.FontWeight.W_600,
                                        color=TEXT_PRIMARY,
                                    ),
                                ],
                            ),
                            self.judge_decisions_col,
                        ],
                    ),
                )
            ],
        )
        self.audit_report_card = ft.Container(
            bgcolor=BG_CARD,
            border=ft.Border.all(1, BORDER_SUBTLE),
            border_radius=BORDER_RADIUS,
            content=self.audit_report_tile,
        )

        # --- Controles de Vista 2: Auditoría y Calibración ---
        self.removed_cliches_wrap = ft.Row(spacing=6, run_spacing=6, wrap=True)
        self.diff_side_by_side_visible = False
        self.diff_side_by_side_btn = ft.OutlinedButton(
            content="Ver Comparador Diff Lado a Lado",
            icon=ft.Icons.COMPARE_ARROWS_ROUNDED,
            on_click=self._toggle_side_by_side_diff,
        )
        self.diff_side_by_side_col = ft.Column(spacing=8, visible=False)

        self.paragraph_summary_text = ft.Text(
            "Ejecuta un análisis en la vista Texto para ver el desglose por párrafo.",
            size=11.5,
            color=TEXT_SECONDARY,
        )
        self.paragraphs_breakdown_col = ft.Column(spacing=8)

        # Doble Puntaje separado (Precisión del Medidor vs Calidad de Humanización)
        self.accuracy_points_val = ft.Text("100 pts", size=20, weight=ft.FontWeight.BOLD, color=TEXT_PRIMARY)
        self.accuracy_points_sub = ft.Text("Precisión del Medidor", size=11.5, color=TEXT_SECONDARY)
        self.accuracy_stats_text = ft.Text("Aciertos: 0 | Neutros: 0 | Penalizaciones: 0", size=10.5, color=TEXT_MUTED)

        self.quality_points_val = ft.Text("100 pts", size=20, weight=ft.FontWeight.BOLD, color=TEXT_PRIMARY)
        self.quality_points_sub = ft.Text("Calidad de Humanización", size=11.5, color=TEXT_SECONDARY)
        self.quality_stats_text = ft.Text("Aprobados <=45%: 0 | Zonas medias: 0 | >45%: 0", size=10.5, color=TEXT_MUTED)

        self.ext_detector_dropdown = ft.Dropdown(
            label="Detector externo",
            value="ZeroGPT",
            bgcolor=BG_INPUT,
            color=TEXT_PRIMARY,
            border_color=BORDER_SUBTLE,
            border_radius=BORDER_RADIUS,
            width=185,
            dense=True,
            text_size=12,
            on_select=self._on_detector_profile_change,
            options=[
                ft.DropdownOption(key="ZeroGPT", text="ZeroGPT"),
                ft.DropdownOption(key="GPTZero", text="GPTZero"),
                ft.DropdownOption(key="Turnitin", text="Turnitin"),
                ft.DropdownOption(key="Originality.ai", text="Originality.ai"),
                ft.DropdownOption(key="Copyleaks", text="Copyleaks"),
            ],
        )
        self.ext_human_field = ft.TextField(
            label="% Humano Real",
            hint_text="0–100",
            width=130,
            dense=True,
            bgcolor=BG_INPUT,
            color=TEXT_PRIMARY,
            border_color=BORDER_SUBTLE,
            border_radius=BORDER_RADIUS,
            text_size=12,
        )
        self.ext_uncertain_field = ft.TextField(
            label="% Incierto Real",
            hint_text="0–100",
            width=130,
            dense=True,
            bgcolor=BG_INPUT,
            color=TEXT_PRIMARY,
            border_color=BORDER_SUBTLE,
            border_radius=BORDER_RADIUS,
            text_size=12,
        )
        self.ext_percentage_field = ft.TextField(
            label="% IA Real",
            hint_text="0–100",
            width=120,
            dense=True,
            bgcolor=BG_INPUT,
            color=TEXT_PRIMARY,
            border_color=BORDER_SUBTLE,
            border_radius=BORDER_RADIUS,
            text_size=12,
        )
        self.feedback_obs_field = ft.TextField(
            label="Observaciones o sugerencia de mejora (opcional)",
            hint_text="Ej. Sonó demasiado formal en el cierre del segundo párrafo",
            dense=True,
            bgcolor=BG_INPUT,
            color=TEXT_PRIMARY,
            border_color=BORDER_SUBTLE,
            border_radius=BORDER_RADIUS,
            text_size=12,
        )
        self.banned_words_manual_field = ft.TextField(
            label="Muletillas a prohibir (separadas por coma)",
            hint_text="Ej. en última instancia, paradigma multifacético",
            dense=True,
            bgcolor=BG_INPUT,
            color=TEXT_PRIMARY,
            border_color=BORDER_SUBTLE,
            border_radius=BORDER_RADIUS,
            text_size=12,
        )
        self.learning_verdict_banner = ft.Container(
            bgcolor=BG_INPUT,
            border=ft.Border.all(1, BORDER_SUBTLE),
            border_radius=BORDER_RADIUS,
            padding=10,
            visible=False,
            content=ft.Text("", size=11.5, color=TEXT_PRIMARY),
        )

        # --- Controles de Vista 3: Laboratorio (4 Acordeones ExpansionTile) ---
        # 1) Reglas & Sandbox A/B (incluye el checkbox "Forzar prueba A/B de Sandbox" movido del editor)
        self.force_sandbox_checkbox = ft.Checkbox(
            label="Forzar prueba A/B de Sandbox en el próximo análisis",
            value=False,
            active_color=ACCENT_PRIMARY,
            label_style=ft.TextStyle(size=12, color=TEXT_PRIMARY),
        )
        self.lab_rule_input = ft.TextField(
            label="Proponer nueva regla de estilo o corrección",
            hint_text="Ej. Evita cerrar párrafos con adverbios en -mente y alterna frases cortas",
            dense=True,
            bgcolor=BG_INPUT,
            color=TEXT_PRIMARY,
            border_color=BORDER_SUBTLE,
            border_radius=BORDER_RADIUS,
            text_size=12,
            expand=True,
        )
        self.lab_curator_feedback = ft.Text("", size=11.5, color=TEXT_SECONDARY)
        self.sandbox_quota_dropdown = ft.Dropdown(
            label="Cupo diario Sandbox",
            value="5",
            width=155,
            dense=True,
            bgcolor=BG_INPUT,
            color=TEXT_PRIMARY,
            border_color=BORDER_SUBTLE,
            border_radius=BORDER_RADIUS,
            text_size=12,
            on_select=self._on_sandbox_quota_change,
            options=[
                ft.DropdownOption(key="3", text="3 pruebas / día"),
                ft.DropdownOption(key="5", text="5 pruebas / día"),
                ft.DropdownOption(key="8", text="8 pruebas / día"),
                ft.DropdownOption(key="10", text="10 pruebas / día"),
            ],
        )
        self.vector_db_status_text = ft.Text("Base vectorial: cargando...", size=11, color=TEXT_SECONDARY)
        self.approved_improvements_col = ft.Column(spacing=6)
        self.human_review_col = ft.Column(spacing=8)
        self.sandbox_rules_col = ft.Column(spacing=8)
        self.positive_rules_wrap = ft.Row(spacing=6, run_spacing=6, wrap=True)
        self.negative_rules_wrap = ft.Row(spacing=6, run_spacing=6, wrap=True)
        self.banned_phrases_wrap = ft.Row(spacing=6, run_spacing=6, wrap=True)

        # 2) Benchmark & Rollback
        self.benchmark_summary_text = ft.Text(
            "Último Benchmark: sin ejecuciones recientes.",
            size=12,
            color=TEXT_SECONDARY,
        )
        self.benchmark_btn = ft.FilledButton(
            content="Ejecutar Benchmark (5 textos)",
            icon=ft.Icons.SPEED_ROUNDED,
            bgcolor=ACCENT_SLATE,
            color="#FFFFFF",
            on_click=self._on_run_manual_benchmark,
        )
        self.benchmark_details_col = ft.Column(spacing=6)
        self.versions_rollback_col = ft.Column(spacing=8)

        # 3) Sesgos por Detector
        self.detector_profiles_col = ft.Column(spacing=6)
        self.calibration_history_col = ft.Column(spacing=6)

        # 4) Motor & Debug
        self._last_ollama_tags_info: dict = {}
        self.ollama_model_dropdown = ft.Dropdown(
            label="Modelo Local Activo",
            value="qwen2.5:3b",
            width=260,
            dense=True,
            bgcolor=BG_INPUT,
            color=TEXT_PRIMARY,
            border_color=BORDER_SUBTLE,
            border_radius=BORDER_RADIUS,
            text_size=12,
            on_select=self._on_ollama_model_change,
            options=[
                ft.DropdownOption(key=m, text=m)
                for m in LearningManager.SUPPORTED_OLLAMA_MODELS
            ],
        )
        self.refresh_ollama_models_btn = ft.IconButton(
            icon=ft.Icons.REFRESH_ROUNDED,
            icon_size=18,
            icon_color=TEXT_SECONDARY,
            tooltip="Re-escanear modelos instalados en Ollama (/api/tags)",
            on_click=self._on_refresh_ollama_models,
        )
        self.ollama_models_status_text = ft.Text(
            "Detectando modelos locales en Ollama (/api/tags)...",
            size=11.5,
            color=TEXT_SECONDARY,
        )
        self.multi_model_duel_switch = ft.Switch(
            label="Modo Duelo Multi-Modelo (Contendiente A vs. Contendiente B)",
            value=False,
            disabled=True,
            active_color=ACCENT_PRIMARY,
            label_text_style=ft.TextStyle(size=12, color=TEXT_PRIMARY),
            on_change=self._on_toggle_multi_model_duel,
        )
        self.duel_contender_a_dropdown = ft.Dropdown(
            label="Contendiente A",
            value="versa-3b-v2",
            width=230,
            dense=True,
            bgcolor=BG_INPUT,
            color=TEXT_PRIMARY,
            border_color=BORDER_SUBTLE,
            border_radius=BORDER_RADIUS,
            text_size=12,
            on_select=self._on_duel_contenders_change,
            options=[
                ft.DropdownOption(key=m, text=m)
                for m in LearningManager.SUPPORTED_OLLAMA_MODELS
            ],
        )
        self.duel_contender_b_dropdown = ft.Dropdown(
            label="Contendiente B",
            value="versa-3b",
            width=230,
            dense=True,
            bgcolor=BG_INPUT,
            color=TEXT_PRIMARY,
            border_color=BORDER_SUBTLE,
            border_radius=BORDER_RADIUS,
            text_size=12,
            on_select=self._on_duel_contenders_change,
            options=[
                ft.DropdownOption(key=m, text=m)
                for m in LearningManager.SUPPORTED_OLLAMA_MODELS
            ],
        )
        self.multi_model_duel_hint = ft.Text(
            "Requiere al menos 2 modelos instalados en Ollama (/api/tags). Por defecto: versa-3b-v2 vs. versa-3b.",
            size=11,
            color=TEXT_MUTED,
        )
        self.build_lora_dataset_btn = ft.OutlinedButton(
            content="Generar dataset LoRA (versa-3b)",
            icon=ft.Icons.AUTO_AWESOME_ROUNDED,
            on_click=self._on_build_lora_dataset_click,
        )
        self.lora_dataset_status_text = ft.Text(
            "Construye lora_training/dataset_versa.jsonl desde el banco humano (con checkpointing).",
            size=11,
            color=TEXT_MUTED,
        )
        self.binoculars_switch = ft.Switch(
            label="Perplejidad cruzada (Binoculars) — opcional, más lento",
            value=False,
            active_color=ACCENT_PRIMARY,
            label_text_style=ft.TextStyle(size=12, color=TEXT_PRIMARY),
            on_change=self._on_toggle_binoculars,
        )
        self.veto_threshold_label = ft.Text("Umbral de Veto por párrafo: 45% IA", size=12, color=TEXT_PRIMARY)
        self.veto_threshold_slider = ft.Slider(
            min=25,
            max=45,
            divisions=20,
            value=45,
            label="{value}% IA",
            active_color=ACCENT_PRIMARY,
            on_change_end=self._on_veto_threshold_change,
        )
        self.force_inversion_switch = ft.Switch(
            label="Forzar inversión de orden de ideas (consecuencia antes que causa)",
            value=False,
            active_color=ACCENT_PRIMARY,
            label_text_style=ft.TextStyle(size=12, color=TEXT_PRIMARY),
            on_change=self._on_toggle_force_idea_inversion,
        )
        self.debug_telemetry_switch = ft.Switch(
            label="Telemetría de depuración (logs/debug_candidatas.json)",
            value=False,
            active_color=ACCENT_PRIMARY,
            label_text_style=ft.TextStyle(size=12, color=TEXT_PRIMARY),
            on_change=self._on_toggle_debug_telemetry,
        )
        self.evaluator_endpoint_field = ft.TextField(
            label="Endpoint Evaluador Híbrido remoto (opcional)",
            hint_text="http://127.0.0.1:8080/evaluate (vacío = local)",
            dense=True,
            bgcolor=BG_INPUT,
            color=TEXT_PRIMARY,
            border_color=BORDER_SUBTLE,
            border_radius=BORDER_RADIUS,
            text_size=12,
            expand=True,
        )

        # 5) Banco de Ejemplos Humanos por Modalidad (Few-Shot + Limpiador WhatsApp)
        self.editing_human_example_id: str | None = None
        self.human_bank_filter_dropdown = ft.Dropdown(
            label="Filtrar por modalidad",
            value="todas",
            width=260,
            dense=True,
            bgcolor=BG_INPUT,
            color=TEXT_PRIMARY,
            border_color=BORDER_SUBTLE,
            border_radius=BORDER_RADIUS,
            text_size=12,
            on_select=self._on_human_bank_filter_change,
            options=[
                ft.DropdownOption(key="todas", text="Todas (0)"),
                *[
                    ft.DropdownOption(key=k, text=f"{lbl} (0)")
                    for k, lbl in LearningManager.HUMAN_EXAMPLE_MODALITIES.items()
                ],
            ],
        )
        self.human_bank_modality_dropdown = ft.Dropdown(
            label="Modalidad destino",
            value="estandar",
            width=210,
            dense=True,
            bgcolor=BG_INPUT,
            color=TEXT_PRIMARY,
            border_color=BORDER_SUBTLE,
            border_radius=BORDER_RADIUS,
            text_size=12,
            options=[
                ft.DropdownOption(key=k, text=lbl)
                for k, lbl in LearningManager.HUMAN_EXAMPLE_MODALITIES.items()
            ],
        )
        self.human_bank_framing_dropdown = ft.Dropdown(
            label="Encuadre (opcional)",
            value="cualquiera",
            width=180,
            dense=True,
            bgcolor=BG_INPUT,
            color=TEXT_PRIMARY,
            border_color=BORDER_SUBTLE,
            border_radius=BORDER_RADIUS,
            text_size=12,
            options=[
                ft.DropdownOption(key=k, text=lbl)
                for k, lbl in LearningManager.HUMAN_EXAMPLE_FRAMINGS.items()
            ],
        )
        self.human_bank_wa_clean_checkbox = ft.Checkbox(
            label="Limpiar formato de WhatsApp",
            value=True,
            active_color=ACCENT_PRIMARY,
            label_style=ft.TextStyle(size=12, color=TEXT_PRIMARY),
        )
        self.human_bank_text_field = ft.TextField(
            label="Pegar ejemplo humano nuevo o fragmento de chat (50–120 palabras ideal)",
            hint_text="Pega aquí texto escrito por humanos o un chat exportado de WhatsApp...",
            multiline=True,
            min_lines=3,
            max_lines=6,
            bgcolor=BG_INPUT,
            color=TEXT_PRIMARY,
            border_color=BORDER_SUBTLE,
            border_radius=BORDER_RADIUS,
            text_size=12,
        )
        self.human_bank_save_btn = ft.FilledButton(
            content="Guardar ejemplo",
            icon=ft.Icons.SAVE_ALT_ROUNDED,
            bgcolor=ACCENT_PRIMARY,
            color="#FFFFFF",
            on_click=self._on_save_human_example,
        )
        self.human_bank_cancel_edit_btn = ft.TextButton(
            content="Cancelar edición",
            visible=False,
            on_click=self._on_cancel_edit_human_example,
        )
        self.human_bank_status_text = ft.Text(
            "Ejemplos curados protegidos en config/human_reference_examples.json (caché RAM).",
            size=11.5,
            color=TEXT_SECONDARY,
        )
        self.human_bank_guide_col = ft.Column(spacing=6, tight=True)
        self.human_bank_list_col = ft.Column(spacing=8)

    # =========================================================================
    # ENSAMBLADO DE LAS 3 VISTAS PRINCIPALES
    # =========================================================================
    def _build_layout(self):
        # -------- VISTA 1: EDITOR PRINCIPAL (v10.40: estático sin scroll global) --------
        editor_header = ft.Container(
            padding=ft.Padding.only(top=6, bottom=0),
            content=ft.Column(
                spacing=8,
                controls=[
                    ft.Row(
                        alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                        wrap=True,
                        spacing=10,
                        run_spacing=8,
                        controls=[
                            ft.Text(
                                "Análisis y Humanización",
                                size=19,
                                weight=ft.FontWeight.BOLD,
                                color=TEXT_PRIMARY,
                            ),
                            ft.Row(
                                spacing=8,
                                wrap=True,
                                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                                controls=[
                                    self.level_selector,
                                    self.skill_dropdown,
                                    self.style_drawer_btn,
                                    self.cancel_btn,
                                    self.analyze_btn,
                                ],
                            ),
                        ],
                    ),
                    self.protected_words_field,
                ],
            ),
        )

        input_card = ft.Container(
            expand=True,
            bgcolor=BG_CARD,
            border=ft.Border.all(1, BORDER_SUBTLE),
            border_radius=BORDER_RADIUS,
            padding=12,
            content=ft.Column(
                expand=True,
                spacing=8,
                horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
                controls=[
                    ft.Row(
                        alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                        wrap=True,
                        controls=[
                            ft.Row(
                                spacing=8,
                                tight=True,
                                controls=[
                                    ft.Text("Entrada", size=14.5, weight=ft.FontWeight.W_600, color=TEXT_PRIMARY),
                                    self.input_ai_badge,
                                ],
                            ),
                            ft.Row(
                                spacing=2,
                                tight=True,
                                controls=[
                                    ft.IconButton(
                                        icon=ft.Icons.UPLOAD_FILE_ROUNDED,
                                        icon_size=17,
                                        icon_color=TEXT_SECONDARY,
                                        tooltip="Cargar documento (.txt o .pdf)",
                                        on_click=self._pick_input_document,
                                    ),
                                    ft.IconButton(
                                        icon=ft.Icons.CONTENT_PASTE_ROUNDED,
                                        icon_size=17,
                                        icon_color=TEXT_SECONDARY,
                                        tooltip="Pegar y limpiar marcas Unicode",
                                        on_click=self._paste_to_input,
                                    ),
                                    ft.IconButton(
                                        icon=ft.Icons.DELETE_OUTLINE_ROUNDED,
                                        icon_size=17,
                                        icon_color=TEXT_SECONDARY,
                                        tooltip="Limpiar entrada",
                                        on_click=self._clear_input,
                                    ),
                                ],
                            ),
                        ],
                    ),
                    self.input_field,
                    ft.Row(
                        alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                        controls=[
                            self.input_counter_text,
                            ft.Text("Ctrl+Enter para analizar | Autoguardado activo", size=10.5, color=TEXT_MUTED),
                        ],
                    ),
                ],
            ),
        )

        # Stack 100% del área de Salida: texto / mapa de calor + overlay bloqueante con StickmanLoader
        self.output_stack = ft.Stack(
            expand=True,
            controls=[
                self.output_field,
                self.heatmap_box,
                self.stickman_loader,
            ],
        )

        output_card = ft.Container(
            expand=True,
            bgcolor=BG_CARD,
            border=ft.Border.all(1, BORDER_SUBTLE),
            border_radius=BORDER_RADIUS,
            padding=12,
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
                        run_spacing=4,
                        controls=[
                            ft.Row(
                                spacing=8,
                                wrap=True,
                                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                                controls=[
                                    ft.Text("Salida", size=14.5, weight=ft.FontWeight.W_600, color=TEXT_PRIMARY),
                                    self.output_metrics_row,
                                ],
                            ),
                            self.heatmap_switch,
                        ],
                    ),
                    # Acciones de Salida arriba (v10.40: elimina barra inferior que obligaba a hacer scroll)
                    ft.Row(
                        alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                        wrap=True,
                        spacing=6,
                        run_spacing=4,
                        controls=[
                            ft.Row(
                                spacing=6,
                                wrap=True,
                                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                                controls=[
                                    self.restore_pass1_btn,
                                    self.recalc_btn,
                                ],
                            ),
                            ft.Row(
                                spacing=6,
                                wrap=True,
                                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                                controls=[
                                    self._ensure_apa7_docx_switch(),
                                    self.export_docx_btn,
                                    self.copy_result_btn,
                                ],
                            ),
                        ],
                    ),
                    self.output_stack,
                ],
            ),
        )

        two_columns = ft.Row(
            expand=True,
            spacing=12,
            vertical_alignment=ft.CrossAxisAlignment.STRETCH,
            controls=[
                input_card,
                output_card,
            ],
        )

        self.editor_container = ft.Column(
            expand=True,
            spacing=8,
            visible=True,
            controls=[
                editor_header,
                self.mobile_warning_banner,
                self.style_drawer_card,
                two_columns,
                self.audit_report_card,
            ],
        )

        # -------- VISTA 2: AUDITORÍA Y CALIBRACIÓN --------
        diff_card = ft.Container(
            bgcolor=BG_CARD,
            border=ft.Border.all(1, BORDER_SUBTLE),
            border_radius=BORDER_RADIUS,
            padding=14,
            content=ft.Column(
                spacing=10,
                controls=[
                    ft.Row(
                        alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                        wrap=True,
                        controls=[
                            ft.Column(
                                spacing=2,
                                controls=[
                                    ft.Text(
                                        "Comparador Diff Visual (Clichés de IA Eliminados)",
                                        size=14,
                                        weight=ft.FontWeight.W_600,
                                        color=TEXT_PRIMARY,
                                    ),
                                    ft.Text(
                                        "Frases y muletillas de IA neutralizadas automáticamente en entrada y salida.",
                                        size=11,
                                        color=TEXT_MUTED,
                                    ),
                                ],
                            ),
                            self.diff_side_by_side_btn,
                        ],
                    ),
                    self.removed_cliches_wrap,
                    self.diff_side_by_side_col,
                ],
            ),
        )

        paragraphs_card = ft.Container(
            bgcolor=BG_CARD,
            border=ft.Border.all(1, BORDER_SUBTLE),
            border_radius=BORDER_RADIUS,
            padding=14,
            content=ft.Column(
                spacing=10,
                controls=[
                    ft.Row(
                        alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                        wrap=True,
                        controls=[
                            ft.Text(
                                "Desglose por Párrafo (Tarjetas Colapsables)",
                                size=14,
                                weight=ft.FontWeight.W_600,
                                color=TEXT_PRIMARY,
                            ),
                            self.paragraph_summary_text,
                        ],
                    ),
                    ft.Text(
                        "Los párrafos aprobados (<=45% IA) inician colapsados; los vetados o >45% se expanden automáticamente.",
                        size=11,
                        color=TEXT_MUTED,
                    ),
                    self.paragraphs_breakdown_col,
                ],
            ),
        )

        # Doble puntaje en 2 tarjetas independientes + formulario de calibración
        dual_scores_row = ft.ResponsiveRow(
            spacing=12,
            run_spacing=12,
            controls=[
                ft.Container(
                    col={"xs": 12, "md": 6},
                    bgcolor=BG_INPUT,
                    border=ft.Border.all(1, BORDER_SUBTLE),
                    border_radius=BORDER_RADIUS,
                    padding=14,
                    content=ft.Column(
                        spacing=4,
                        controls=[
                            ft.Row(
                                spacing=8,
                                controls=[
                                    ft.Icon(ft.Icons.TRACK_CHANGES_ROUNDED, size=18, color=ACCENT_PRIMARY),
                                    self.accuracy_points_sub,
                                ],
                            ),
                            self.accuracy_points_val,
                            self.accuracy_stats_text,
                        ],
                    ),
                ),
                ft.Container(
                    col={"xs": 12, "md": 6},
                    bgcolor=BG_INPUT,
                    border=ft.Border.all(1, BORDER_SUBTLE),
                    border_radius=BORDER_RADIUS,
                    padding=14,
                    content=ft.Column(
                        spacing=4,
                        controls=[
                            ft.Row(
                                spacing=8,
                                controls=[
                                    ft.Icon(ft.Icons.VERIFIED_OUTLINED, size=18, color=SAFE_HUMAN_GREEN),
                                    self.quality_points_sub,
                                ],
                            ),
                            self.quality_points_val,
                            self.quality_stats_text,
                        ],
                    ),
                ),
            ],
        )

        calibration_card = ft.Container(
            bgcolor=BG_CARD,
            border=ft.Border.all(1, BORDER_SUBTLE),
            border_radius=BORDER_RADIUS,
            padding=16,
            content=ft.Column(
                spacing=12,
                controls=[
                    ft.Text(
                        "Calibración con Detector Externo (Doble Puntaje)",
                        size=14.5,
                        weight=ft.FontWeight.W_600,
                        color=TEXT_PRIMARY,
                    ),
                    dual_scores_row,
                    ft.Row(
                        spacing=10,
                        wrap=True,
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                        controls=[
                            self.ext_detector_dropdown,
                            self.ext_human_field,
                            self.ext_uncertain_field,
                            self.ext_percentage_field,
                            ft.FilledButton(
                                content="Calibrar y Guardar",
                                icon=ft.Icons.SAVE_ALT_ROUNDED,
                                bgcolor=ACCENT_PRIMARY,
                                color="#FFFFFF",
                                on_click=self._on_submit_external_feedback,
                            ),
                        ],
                    ),
                    ft.ResponsiveRow(
                        spacing=10,
                        run_spacing=8,
                        controls=[
                            ft.Container(col={"xs": 12, "md": 6}, content=self.feedback_obs_field),
                            ft.Container(col={"xs": 12, "md": 6}, content=self.banned_words_manual_field),
                        ],
                    ),
                    self.learning_verdict_banner,
                ],
            ),
        )

        self.audit_text_subpanel = ft.Column(
            spacing=14,
            visible=True,
            controls=[
                diff_card,
                paragraphs_card,
                calibration_card,
            ],
        )
        self.visual_audit_pdf_panel = VisualAuditPDFPanel(self.app_page, self.file_picker)
        self.audit_visual_subpanel = ft.Column(
            spacing=14,
            visible=False,
            controls=[self.visual_audit_pdf_panel],
        )

        self.audit_subtab_text_btn = ft.FilledButton(
            content="Auditoría de Texto y Calibración",
            icon=ft.Icons.FACT_CHECK_ROUNDED,
            bgcolor=ACCENT_PRIMARY,
            color="#FFFFFF",
            on_click=lambda _: self._switch_audit_subtab("texto"),
        )
        self.audit_subtab_visual_btn = ft.OutlinedButton(
            content="Auditoría Visual (PDF)",
            icon=ft.Icons.PICTURE_AS_PDF_ROUNDED,
            on_click=lambda _: self._switch_audit_subtab("visual_pdf"),
        )

        self.auditoria_container = ft.Column(
            expand=True,
            spacing=14,
            scroll=ft.ScrollMode.AUTO,
            visible=False,
            controls=[
                ft.Row(
                    alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                    vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    wrap=True,
                    controls=[
                        ft.Text("Auditoría y Calibración", size=20, weight=ft.FontWeight.BOLD, color=TEXT_PRIMARY),
                        ft.Row(
                            spacing=8,
                            wrap=True,
                            controls=[
                                self.audit_subtab_text_btn,
                                self.audit_subtab_visual_btn,
                            ],
                        ),
                    ],
                ),
                self.audit_text_subpanel,
                self.audit_visual_subpanel,
            ],
        )

        # -------- VISTA 3: LABORATORIO (4 ACORDEONES EXPANSIONTILE) --------
        quick_chips_row = ft.Row(
            spacing=6,
            run_spacing=6,
            wrap=True,
            controls=[
                ft.OutlinedButton(
                    content=chip_data["chip_label"],
                    on_click=lambda _, cid=chip_id: self._on_quick_chip_click(cid),
                )
                for chip_id, chip_data in LearningManager.QUICK_RULE_CHIPS.items()
            ],
        )

        acc_reglas_sandbox = ft.Container(
            bgcolor=BG_CARD,
            border=ft.Border.all(1, BORDER_SUBTLE),
            border_radius=BORDER_RADIUS,
            content=ft.ExpansionTile(
                title=ft.Text("Reglas & Sandbox A/B", size=14, weight=ft.FontWeight.W_600, color=TEXT_PRIMARY),
                subtitle=ft.Text("Curador en 2 etapas, pruebas A/B, tabla de mejoras y reglas 3+3", size=11.5, color=TEXT_SECONDARY),
                leading=ft.Icon(ft.Icons.SCIENCE_OUTLINED, color=ACCENT_PRIMARY),
                expanded=True,
                controls_padding=ft.Padding.all(14),
                controls=[
                    ft.Column(
                        spacing=12,
                        controls=[
                            ft.Row(
                                alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                                wrap=True,
                                controls=[
                                    self.force_sandbox_checkbox,
                                    self.sandbox_quota_dropdown,
                                ],
                            ),
                            ft.Row(
                                spacing=8,
                                controls=[
                                    self.lab_rule_input,
                                    ft.FilledButton(
                                        content="Enviar al Curador",
                                        icon=ft.Icons.ADD_TASK_ROUNDED,
                                        bgcolor=ACCENT_PRIMARY,
                                        color="#FFFFFF",
                                        on_click=self._on_propose_rule_in_lab,
                                    ),
                                ],
                            ),
                            self.lab_curator_feedback,
                            quick_chips_row,
                            ft.Divider(height=1, color=BORDER_SUBTLE),
                            ft.Text("Mejoras Cuantitativas Aprobadas (Antes vs Después)", size=12.5, weight=ft.FontWeight.W_600, color=TEXT_PRIMARY),
                            self.approved_improvements_col,
                            ft.Divider(height=1, color=BORDER_SUBTLE),
                            ft.Text("Revisión Humana Pendiente", size=12.5, weight=ft.FontWeight.W_600, color=TEXT_PRIMARY),
                            self.human_review_col,
                            ft.Divider(height=1, color=BORDER_SUBTLE),
                            ft.Text("Reglas Activas en Sandbox A/B", size=12.5, weight=ft.FontWeight.W_600, color=TEXT_PRIMARY),
                            self.sandbox_rules_col,
                            ft.Divider(height=1, color=BORDER_SUBTLE),
                            ft.Row(
                                alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                                wrap=True,
                                controls=[
                                    ft.Text("Reglas Activas 3+3 y Memoria Vectorial", size=12.5, weight=ft.FontWeight.W_600, color=TEXT_PRIMARY),
                                    self.vector_db_status_text,
                                ],
                            ),
                            ft.Text("Reglas Positivas (qué hacer):", size=11.5, color=SAFE_HUMAN_GREEN),
                            self.positive_rules_wrap,
                            ft.Text("Reglas Negativas (qué evitar):", size=11.5, color=ALERT_AI_RED),
                            self.negative_rules_wrap,
                            ft.Text("Muletillas personalizadas bloqueadas:", size=11.5, color=TEXT_SECONDARY),
                            self.banned_phrases_wrap,
                        ],
                    ),
                ],
            ),
        )

        acc_benchmark_rollback = ft.Container(
            bgcolor=BG_CARD,
            border=ft.Border.all(1, BORDER_SUBTLE),
            border_radius=BORDER_RADIUS,
            content=ft.ExpansionTile(
                title=ft.Text("Benchmark & Rollback", size=14, weight=ft.FontWeight.W_600, color=TEXT_PRIMARY),
                subtitle=ft.Text("Suite de regresión de 5 textos en segundo plano e historial de versiones", size=11.5, color=TEXT_SECONDARY),
                leading=ft.Icon(ft.Icons.HISTORY_TOGGLE_OFF_ROUNDED, color=ACCENT_SLATE),
                expanded=False,
                controls_padding=ft.Padding.all(14),
                controls=[
                    ft.Column(
                        spacing=12,
                        controls=[
                            ft.Row(
                                alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                                wrap=True,
                                controls=[
                                    self.benchmark_summary_text,
                                    self.benchmark_btn,
                                ],
                            ),
                            self.benchmark_details_col,
                            ft.Divider(height=1, color=BORDER_SUBTLE),
                            ft.Text("Historial de Versiones y Rollback", size=12.5, weight=ft.FontWeight.W_600, color=TEXT_PRIMARY),
                            self.versions_rollback_col,
                        ],
                    ),
                ],
            ),
        )

        acc_sesgos = ft.Container(
            bgcolor=BG_CARD,
            border=ft.Border.all(1, BORDER_SUBTLE),
            border_radius=BORDER_RADIUS,
            content=ft.ExpansionTile(
                title=ft.Text("Sesgos por Detector", size=14, weight=ft.FontWeight.W_600, color=TEXT_PRIMARY),
                subtitle=ft.Text("Calibración independiente para ZeroGPT, GPTZero, Turnitin, Originality y Copyleaks", size=11.5, color=TEXT_SECONDARY),
                leading=ft.Icon(ft.Icons.TUNE_ROUNDED, color=ACCENT_SLATE),
                expanded=False,
                controls_padding=ft.Padding.all(14),
                controls=[
                    ft.Column(
                        spacing=12,
                        controls=[
                            self.detector_profiles_col,
                            ft.Divider(height=1, color=BORDER_SUBTLE),
                            ft.Text("Últimas calibraciones registradas", size=12.5, weight=ft.FontWeight.W_600, color=TEXT_PRIMARY),
                            self.calibration_history_col,
                        ],
                    ),
                ],
            ),
        )

        acc_motor_debug = ft.Container(
            bgcolor=BG_CARD,
            border=ft.Border.all(1, BORDER_SUBTLE),
            border_radius=BORDER_RADIUS,
            content=ft.ExpansionTile(
                title=ft.Text("Motor & Debug", size=14, weight=ft.FontWeight.W_600, color=TEXT_PRIMARY),
                subtitle=ft.Text("Modelo Local Activo (Ollama /api/tags), Modo Duelo (Contendiente A vs B), dataset LoRA y debug", size=11.5, color=TEXT_SECONDARY),
                leading=ft.Icon(ft.Icons.MEMORY_ROUNDED, color=ACCENT_SLATE),
                expanded=False,
                controls_padding=ft.Padding.all(14),
                controls=[
                    ft.Column(
                        spacing=12,
                        controls=[
                            ft.Row(
                                spacing=10,
                                wrap=True,
                                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                                controls=[
                                    self.ollama_model_dropdown,
                                    self.refresh_ollama_models_btn,
                                    self.ollama_models_status_text,
                                ],
                            ),
                            ft.Column(
                                spacing=6,
                                controls=[
                                    self.multi_model_duel_switch,
                                    ft.Row(
                                        spacing=10,
                                        wrap=True,
                                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                                        controls=[
                                            self.duel_contender_a_dropdown,
                                            self.duel_contender_b_dropdown,
                                        ],
                                    ),
                                    self.multi_model_duel_hint,
                                ],
                            ),
                            ft.Row(
                                spacing=10,
                                wrap=True,
                                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                                controls=[
                                    self.build_lora_dataset_btn,
                                    self.lora_dataset_status_text,
                                ],
                            ),
                            ft.Divider(height=1, color=BORDER_SUBTLE),
                            self.binoculars_switch,
                            ft.Column(
                                spacing=2,
                                controls=[
                                    self.veto_threshold_label,
                                    self.veto_threshold_slider,
                                ],
                            ),
                            self.force_inversion_switch,
                            self.debug_telemetry_switch,
                            ft.Row(
                                spacing=8,
                                controls=[
                                    self.evaluator_endpoint_field,
                                    ft.OutlinedButton(
                                        content="Guardar endpoint",
                                        icon=ft.Icons.SAVE_ROUNDED,
                                        on_click=self._on_save_evaluator_endpoint,
                                    ),
                                ],
                            ),
                        ],
                    ),
                ],
            ),
        )

        acc_human_bank = ft.Container(
            bgcolor=BG_CARD,
            border=ft.Border.all(1, BORDER_SUBTLE),
            border_radius=BORDER_RADIUS,
            content=ft.ExpansionTile(
                title=ft.Text("Banco de Ejemplos Humanos por Modalidad", size=14, weight=ft.FontWeight.W_600, color=TEXT_PRIMARY),
                subtitle=ft.Text("Referencias Few-Shot reales por modalidad con limpiador automático de chats de WhatsApp", size=11.5, color=TEXT_SECONDARY),
                leading=ft.Icon(ft.Icons.MENU_BOOK_ROUNDED, color=ACCENT_PRIMARY),
                bgcolor=BG_CARD,
                collapsed_bgcolor=BG_CARD,
                expanded=False,
                controls_padding=ft.Padding.all(14),
                controls=[
                    ft.Column(
                        spacing=12,
                        tight=True,
                        controls=[
                            self.human_bank_guide_col,
                            ft.Row(
                                alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                                wrap=True,
                                spacing=10,
                                run_spacing=8,
                                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                                controls=[
                                    self.human_bank_filter_dropdown,
                                    ft.OutlinedButton(
                                        content="Importar lote (.txt / .json)",
                                        icon=ft.Icons.UPLOAD_FILE_ROUNDED,
                                        tooltip="Cargar varios ejemplos humanos o chats exportados de WhatsApp (.txt, .md, .json, .pdf)",
                                        on_click=self._on_import_human_examples_batch,
                                    ),
                                ],
                            ),
                            ft.Divider(height=1, color=BORDER_SUBTLE),
                            ft.Row(
                                spacing=10,
                                run_spacing=8,
                                wrap=True,
                                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                                controls=[
                                    self.human_bank_modality_dropdown,
                                    self.human_bank_framing_dropdown,
                                    self.human_bank_wa_clean_checkbox,
                                ],
                            ),
                            self.human_bank_text_field,
                            ft.Row(
                                spacing=8,
                                wrap=True,
                                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                                controls=[
                                    self.human_bank_save_btn,
                                    self.human_bank_cancel_edit_btn,
                                    self.human_bank_status_text,
                                ],
                            ),
                            ft.Divider(height=1, color=BORDER_SUBTLE),
                            self.human_bank_list_col,
                        ],
                    ),
                ],
            ),
        )

        # -------- VISTA 3: CONFIGURACIÓN GENERAL + MODO AVANZADO (v10.56) --------
        self.config_engine_status_text = ft.Text(
            "Motor local: verificando estado de Ollama...",
            size=12.5,
            weight=ft.FontWeight.W_600,
            color=TEXT_PRIMARY,
        )
        self.config_points_summary_text = ft.Text(
            "Precisión del medidor: -- pts  ·  Calidad de humanización: -- pts",
            size=11.5,
            color=TEXT_SECONDARY,
        )
        config_overview_card = ft.Container(
            bgcolor=BG_CARD,
            border=ft.Border.all(1, BORDER_SUBTLE),
            border_radius=BORDER_RADIUS,
            padding=14,
            content=ft.Row(
                alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                wrap=True,
                spacing=10,
                controls=[
                    ft.Row(
                        spacing=10,
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                        controls=[
                            ft.Container(
                                width=36,
                                height=36,
                                border_radius=9,
                                bgcolor=BG_ELEVATED,
                                border=ft.Border.all(1, BORDER_SUBTLE),
                                alignment=ft.Alignment(0, 0),
                                content=ft.Icon(ft.Icons.MEMORY_ROUNDED, size=19, color=ACCENT_BRIGHT),
                            ),
                            ft.Column(
                                spacing=2,
                                tight=True,
                                controls=[
                                    self.config_engine_status_text,
                                    self.config_points_summary_text,
                                ],
                            ),
                        ],
                    ),
                    ft.Container(
                        bgcolor=ACCENT_EMERALD_SOFT,
                        border=ft.Border.all(1, ACCENT_PRIMARY),
                        border_radius=12,
                        padding=ft.Padding.symmetric(horizontal=10, vertical=4),
                        content=ft.Text("100% Local", size=11, weight=ft.FontWeight.W_600, color=ACCENT_BRIGHT),
                    ),
                ],
            ),
        )

        self.advanced_mode_switch = ft.Switch(
            label="Modo Avanzado (Laboratorio, Sandbox y Debug)",
            value=False,
            active_color=ACCENT_PRIMARY,
            on_change=self._on_toggle_advanced_mode,
        )
        advanced_toggle_card = ft.Container(
            bgcolor=BG_CARD,
            border=ft.Border.all(1, BORDER_SUBTLE),
            border_radius=BORDER_RADIUS,
            padding=ft.Padding.symmetric(horizontal=14, vertical=10),
            content=ft.Row(
                alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                wrap=True,
                controls=[
                    self.advanced_mode_switch,
                    ft.Text(
                        "Oculta herramientas técnicas (Sandbox A/B, Benchmark, Sesgos y Debug) para uso cotidiano.",
                        size=11,
                        color=TEXT_MUTED,
                    ),
                ],
            ),
        )

        self.load_sample_advanced_btn = ft.OutlinedButton(
            content="Cargar texto de muestra",
            icon=ft.Icons.DESCRIPTION_OUTLINED,
            tooltip="Carga un párrafo de prueba en el editor de Texto (solo Modo Avanzado)",
            on_click=self._load_sample,
        )
        self.advanced_lab_container = ft.Container(
            visible=False,
            opacity=0.0,
            animate_opacity=ft.Animation(180, ft.AnimationCurve.EASE_OUT),
            content=ft.Column(
                spacing=12,
                tight=True,
                controls=[
                    ft.Container(
                        bgcolor=BG_CARD,
                        border=ft.Border.all(1, BORDER_SUBTLE),
                        border_radius=BORDER_RADIUS,
                        padding=ft.Padding.symmetric(horizontal=14, vertical=10),
                        content=ft.Row(
                            alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                            vertical_alignment=ft.CrossAxisAlignment.CENTER,
                            wrap=True,
                            controls=[
                                ft.Text("Utilidades de prueba", size=12.5, weight=ft.FontWeight.W_600, color=TEXT_PRIMARY),
                                self.load_sample_advanced_btn,
                            ],
                        ),
                    ),
                    acc_reglas_sandbox,
                    acc_benchmark_rollback,
                    acc_sesgos,
                    acc_motor_debug,
                ],
            ),
        )

        self.laboratorio_container = ft.Column(
            expand=True,
            spacing=12,
            scroll=ft.ScrollMode.AUTO,
            visible=False,
            controls=[
                ft.Column(
                    spacing=2,
                    tight=True,
                    controls=[
                        ft.Text("Configuración", size=20, weight=ft.FontWeight.BOLD, color=TEXT_PRIMARY),
                        ft.Text(
                            "Estado del motor local, banco personal de estilo y herramientas avanzadas.",
                            size=12,
                            color=TEXT_SECONDARY,
                        ),
                    ],
                ),
                config_overview_card,
                acc_human_bank,
                advanced_toggle_card,
                self.advanced_lab_container,
            ],
        )

        self.editor_wrap = ft.Container(
            expand=True,
            visible=True,
            opacity=1.0,
            animate_opacity=ft.Animation(180, ft.AnimationCurve.EASE_OUT),
            content=self.editor_container,
        )
        self.auditoria_wrap = ft.Container(
            expand=True,
            visible=False,
            opacity=0.0,
            animate_opacity=ft.Animation(180, ft.AnimationCurve.EASE_OUT),
            content=self.auditoria_container,
        )
        self.laboratorio_wrap = ft.Container(
            expand=True,
            visible=False,
            opacity=0.0,
            animate_opacity=ft.Animation(180, ft.AnimationCurve.EASE_OUT),
            content=self.laboratorio_container,
        )

        self.content = ft.Stack(
            expand=True,
            controls=[
                self.editor_wrap,
                self.auditoria_wrap,
                self.laboratorio_wrap,
            ],
        )

    def _on_toggle_advanced_mode(self, e=None):
        is_adv = bool(self.advanced_mode_switch.value)
        self.advanced_lab_container.visible = is_adv
        self.advanced_lab_container.opacity = 1.0 if is_adv else 0.0
        try:
            self.advanced_lab_container.update()
        except Exception:
            try:
                self.app_page.update()
            except Exception:
                pass

    def _switch_audit_subtab(self, target: str):
        is_visual = (target == "visual_pdf")
        self.audit_text_subpanel.visible = not is_visual
        self.audit_visual_subpanel.visible = is_visual
        self.audit_subtab_text_btn.bgcolor = BG_CARD if is_visual else ACCENT_PRIMARY
        self.audit_subtab_text_btn.color = TEXT_SECONDARY if is_visual else "#FFFFFF"
        if is_visual:
            self.audit_subtab_visual_btn.style = ft.ButtonStyle(bgcolor=ACCENT_PRIMARY, color="#FFFFFF")
        else:
            self.audit_subtab_visual_btn.style = None
        try:
            self.app_page.update()
        except Exception:
            pass

    def load_external_text_into_editor(self, text: str, source_label: str = "PDF"):
        """Carga texto extraído desde PDF/Canva directo en la caja de entrada del humanizador."""
        clean_t = str(text or "").strip()
        if not clean_t:
            return
        self.input_field.value = clean_t
        self._refresh_input_counters(clean_t, do_update=False)
        try:
            LearningManager.save_draft_text(clean_t)
        except Exception:
            pass
        try:
            self.app_page.update()
        except Exception:
            pass
        self._show_toast(
            f"Texto estructurado de {source_label} cargado en el editor (listo para versa-3b-v2).",
            SAFE_HUMAN_GREEN,
        )

    # =========================================================================
    # PREVIEW INICIAL Y CONTADORES + AUTOGUARDADO DE BORRADOR
    # =========================================================================
    def _initialize_fast_preview(self, use_existing_input: bool = False):
        if not use_existing_input:
            self.input_field.value = SAMPLE_AI_TEXT
        raw_in = (self.input_field.value or "").strip()
        if not raw_in:
            return
        self._refresh_input_counters(raw_in, do_update=False)
        m_bef = TextHumanizerEngine.analyze_text(raw_in)
        self.input_ai_badge.content.value = f"Entrada: {m_bef['ai_probability']:.0f}% IA"
        self.input_ai_badge.content.color = score_color(m_bef["ai_probability"])

        if not use_existing_input:
            preview_out = TextHumanizerEngine.get_fast_sample_preview()
            m_aft = TextHumanizerEngine.analyze_text(preview_out, reference_original=raw_in)
            from core.ai_detector import StrictAdversarialAuditor
            m_aft_veto = StrictAdversarialAuditor.audit_paragraphs_with_veto(preview_out, reference_original=raw_in)
            audit_card = TextHumanizerEngine.build_final_audit_report_card(raw_in, preview_out, m_aft_veto)
            diff_b = TextHumanizerEngine.build_diff_breakdown_difflib(
                orig_text=raw_in,
                human_text=preview_out,
                level=self.selected_level,
                engine_badge="Vista previa local",
                paragraph_scores=m_aft_veto.get("paragraph_scores", []),
            )
            self._apply_results_to_ui(
                {
                    "original_text": raw_in,
                    "sanitized_input": raw_in,
                    "humanized_text": preview_out,
                    "metrics_before": m_bef,
                    "metrics_after": m_aft_veto,
                    "audit_report_card": audit_card,
                    "diff_breakdown": diff_b,
                    "pass_1_snapshot": None,
                    "cancelled": False,
                },
                do_update=False,
            )

    def load_from_history_entry(self, entry: dict):
        orig = str(entry.get("original_text", ""))
        hum = str(entry.get("humanized_text", ""))
        self.input_field.value = orig
        self.output_field.value = hum
        if entry.get("level") in ("Suave", "Medio", "Fuerte"):
            self.selected_level = entry["level"]
            self.level_selector.selected = [self.selected_level]
        if entry.get("skill"):
            self.selected_skill = entry["skill"]
            self.skill_dropdown.value = self.selected_skill
        if entry.get("protected_words"):
            self.protected_words_field.value = ", ".join(entry["protected_words"])
        self._refresh_input_counters(orig, do_update=False)
        self._recalculate_manual_metrics(None)

    def _refresh_input_counters(self, txt: str, do_update: bool = True):
        words = len((txt or "").split())
        paras = len(TextHumanizerEngine.split_paragraphs_strict(txt)) if (txt or "").strip() else 0
        self.input_counter_text.value = f"{words} palabras | {paras} párrafos"
        if do_update:
            try:
                self.app_page.update()
            except Exception:
                pass

    def _schedule_draft_autosave(self, text: str):
        if self._autosave_timer is not None:
            try:
                self._autosave_timer.cancel()
            except Exception:
                pass
        self._autosave_timer = threading.Timer(0.6, LearningManager.save_draft_text, args=(text,))
        self._autosave_timer.daemon = True
        self._autosave_timer.start()

    def _on_input_text_change(self, e):
        txt = self.input_field.value or ""
        self._refresh_input_counters(txt, do_update=True)
        self._schedule_draft_autosave(txt)

    # =========================================================================
    # EVENTOS DE CONTROLES DE EDITOR Y ARCHIVOS
    # =========================================================================
    def _on_level_change(self, e):
        sel = list(self.level_selector.selected or ["Medio"])
        chosen = sel[0] if sel else "Medio"
        if self.is_mobile_hardware and chosen == "Fuerte":
            self.mobile_warning_banner.visible = True
        else:
            self.mobile_warning_banner.visible = False
        self.selected_level = chosen
        try:
            self.app_page.update()
        except Exception:
            pass

    def _on_skill_change(self, e):
        self.selected_skill = self.skill_dropdown.value or "Estándar Natural"

    def _toggle_style_drawer(self, e):
        self.style_drawer_card.visible = not self.style_drawer_card.visible
        try:
            self.app_page.update()
        except Exception:
            pass

    def _on_style_sample_change(self, e):
        sample = (self.style_sample_field.value or "").strip()
        self.current_style_profile = StyleProfilerEngine.analyze_style(sample)
        if sample:
            w_n = len(sample.split())
            self.style_status_text.value = f"Estilo personal activo ({w_n} palabras analizadas)."
            self.style_status_text.color = SAFE_HUMAN_GREEN
        else:
            self.style_status_text.value = "Sin muestra personal cargada."
            self.style_status_text.color = TEXT_SECONDARY
        try:
            self.app_page.update()
        except Exception:
            pass

    async def _pick_style_reference_file(self, e):
        files = await self.file_picker.pick_files(
            dialog_title="Seleccionar muestra de escritura (.txt o .pdf)",
            file_type=ft.FilePickerFileType.CUSTOM,
            allowed_extensions=["txt", "pdf"],
            allow_multiple=False,
        )
        if files and len(files) > 0 and files[0].path:
            extracted = await asyncio.to_thread(StyleProfilerEngine.extract_text_from_file, files[0].path)
            if extracted:
                self.style_sample_field.value = extracted[:2500]
                self._on_style_sample_change(None)

    def _clear_style_sample(self, e):
        self.style_sample_field.value = ""
        self._on_style_sample_change(None)

    async def _paste_to_input(self, e):
        try:
            clip_txt = await self.app_page.clipboard.get()
            if clip_txt:
                paras = TextHumanizerEngine.split_paragraphs_strict(clip_txt)
                cleaned_p = []
                purged_n = 0
                for p in paras:
                    s = UnicodeSanitizer.sanitize(p, skill_mode=self.selected_skill)
                    cleaned_p.append(s["cleaned_text"])
                    purged_n += s["total_purged"]
                joined = "\n\n".join(cleaned_p)
                self.input_field.value = joined
                self._schedule_draft_autosave(joined)
                m_bef = TextHumanizerEngine.analyze_text(joined)
                self.input_ai_badge.content.value = f"Entrada: {m_bef['ai_probability']:.0f}% IA"
                self.input_ai_badge.content.color = score_color(m_bef["ai_probability"])
                self._refresh_input_counters(joined, do_update=True)
                if purged_n > 0:
                    self._show_toast(f"Texto pegado y saneado ({purged_n} marcas Unicode eliminadas).", ACCENT_SLATE)
        except Exception:
            pass

    def _clear_input(self, e):
        self.input_field.value = ""
        self.input_ai_badge.content.value = "Entrada: 0% IA"
        self.input_ai_badge.content.color = TEXT_SECONDARY
        self._schedule_draft_autosave("")
        self._refresh_input_counters("", do_update=True)

    async def _load_sample(self, e):
        self.input_field.value = SAMPLE_AI_TEXT
        self._schedule_draft_autosave(SAMPLE_AI_TEXT)
        self._refresh_input_counters(SAMPLE_AI_TEXT, do_update=True)
        await self._run_humanization_async(None)

    async def _pick_input_document(self, e):
        files = await self.file_picker.pick_files(
            dialog_title="Cargar documento (.txt o .pdf)",
            file_type=ft.FilePickerFileType.CUSTOM,
            allowed_extensions=["txt", "pdf"],
            allow_multiple=False,
        )
        if files and len(files) > 0 and files[0].path:
            extracted = await asyncio.to_thread(StyleProfilerEngine.extract_text_from_file, files[0].path)
            if extracted:
                paras = TextHumanizerEngine.split_paragraphs_strict(extracted)
                cleaned_p = [UnicodeSanitizer.sanitize(p, skill_mode=self.selected_skill)["cleaned_text"] for p in paras]
                joined = "\n\n".join(cleaned_p)
                self.input_field.value = joined
                self._schedule_draft_autosave(joined)
                m_bef = TextHumanizerEngine.analyze_text(joined)
                self.input_ai_badge.content.value = f"Entrada: {m_bef['ai_probability']:.0f}% IA"
                self.input_ai_badge.content.color = score_color(m_bef["ai_probability"])
                self._refresh_input_counters(joined, do_update=True)

    @staticmethod
    def _copy_text_windows_fallback(text: str) -> bool:
        """Respaldo nativo en Windows vía clip.exe (UTF-16 con BOM para tildes/ñ) sin dependencias nuevas."""
        if os.name != "nt":
            return False
        try:
            subprocess.run(
                ["clip"],
                input=text.encode("utf-16le"),
                check=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            return True
        except Exception:
            return False

    async def _copy_result(self, e):
        raw_out = (self.output_field.value or "").strip()
        if not raw_out:
            return
        clean_copy = DocxExporter.clean_text_for_export_or_copy(raw_out)
        clean_copy = TextPostProcessor.sanitize_final_ai_micro_marks(clean_copy, preserve_quotes=False)
        self.output_field.value = clean_copy

        copied_ok = False
        try:
            if not hasattr(self, "_clipboard_service") or self._clipboard_service is None:
                self._clipboard_service = ft.Clipboard()
                services = getattr(self.app_page, "services", None)
                if isinstance(services, list) and self._clipboard_service not in services:
                    services.append(self._clipboard_service)
                    self.app_page.update()
            await self._clipboard_service.set(clean_copy)
            copied_ok = True
        except Exception:
            copied_ok = False

        if not copied_ok:
            copied_ok = self._copy_text_windows_fallback(clean_copy)

        if copied_ok:
            self._show_toast("Texto copiado", SAFE_HUMAN_GREEN)
        else:
            self._show_toast("No se pudo copiar al portapapeles.", ALERT_AI_RED)

    def _ensure_apa7_docx_switch(self) -> ft.Switch:
        if not hasattr(self, "apa7_docx_switch"):
            self.apa7_docx_switch = ft.Switch(
                label="Formato APA 7",
                value=False,
                active_color=ACCENT_PRIMARY,
                tooltip="Exportación Word (.docx) en formato APA 7: márgenes 2.54 cm, Times New Roman 12 pt, doble espacio, sangría 1.27 cm y sangría francesa en Referencias.",
                label_text_style=ft.TextStyle(size=11.5, weight=ft.FontWeight.W_500, color=TEXT_PRIMARY),
            )
        return self.apa7_docx_switch

    async def _export_docx(self, e):
        out_txt = (self.output_field.value or "").strip()
        if not out_txt:
            return
        apa7_on = bool(getattr(self, "apa7_docx_switch", None) and self.apa7_docx_switch.value)
        docx_bytes = DocxExporter.build_docx_bytes(
            out_txt,
            title="Documento VERSA",
            apa7_format=apa7_on,
        )
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        auto_path = os.path.join(base_dir, "assets", "samples", "texto_humanizado.docx")
        try:
            with open(auto_path, "wb") as f:
                f.write(docx_bytes)
        except Exception:
            pass

        save_path = await self.file_picker.save_file(
            dialog_title="Exportar documento limpio (.docx)" + (" — APA 7" if apa7_on else ""),
            file_name="documento_versa_apa7.docx" if apa7_on else "documento_versa.docx",
            allowed_extensions=["docx"],
            src_bytes=docx_bytes,
        )
        final_dest = save_path or auto_path
        if save_path:
            with open(save_path, "wb") as f:
                f.write(docx_bytes)
        apa_lbl = " (APA 7)" if apa7_on else ""
        self._show_toast(f"Exportado .docx limpio{apa_lbl} en: {os.path.basename(final_dest)}", SAFE_HUMAN_GREEN)

    def _set_output_actions_lock(self, locked: bool, do_update: bool = False):
        """v10.39: Bloquea Copiar, Exportar .docx, Recalcular, Pasada 1 y Mapa de Calor durante el proceso."""
        self._set_heatmap_processing_lock(locked, do_update=False)
        for btn_attr in ("copy_result_btn", "export_docx_btn", "recalc_btn"):
            btn = getattr(self, btn_attr, None)
            if btn is not None:
                try:
                    btn.disabled = bool(locked)
                except Exception:
                    pass
        try:
            has_pass1 = bool(
                isinstance(self.last_pass_1_snapshot, dict) and self.last_pass_1_snapshot.get("text")
            )
            self.restore_pass1_btn.disabled = True if locked else (not has_pass1)
        except Exception:
            pass
        if do_update:
            try:
                self.app_page.update()
            except Exception:
                pass

    def _set_heatmap_processing_lock(self, locked: bool, do_update: bool = False):
        """Bloquea el Mapa de Calor durante el procesamiento y devuelve la vista al texto normal."""
        if locked:
            self.heatmap_enabled = False
            self.heatmap_switch.value = False
            self.heatmap_switch.disabled = True
            self.output_field.visible = True
            self.heatmap_box.visible = False
        else:
            self.heatmap_switch.disabled = False
        if do_update:
            try:
                self.heatmap_switch.update()
                self.output_field.update()
                self.heatmap_box.update()
            except Exception:
                try:
                    self.app_page.update()
                except Exception:
                    pass

    def _on_toggle_heatmap(self, e):
        if self.is_processing:
            self.heatmap_switch.value = False
            self.heatmap_enabled = False
            self.output_field.visible = True
            self.heatmap_box.visible = False
            try:
                self.heatmap_switch.update()
            except Exception:
                pass
            return
        self.heatmap_enabled = bool(self.heatmap_switch.value)
        self.output_field.visible = not self.heatmap_enabled
        self.heatmap_box.visible = self.heatmap_enabled
        if self.heatmap_enabled:
            self._render_heatmap_view()
        try:
            self.app_page.update()
        except Exception:
            pass

    def _render_heatmap_view(self, text_override: str | None = None):
        """Renderiza el Mapa de Calor limpio sin emojis: frases con fondo traslúcido y subrayado sutil."""
        self.heatmap_content_col.controls.clear()
        txt = (text_override if text_override is not None else (self.output_field.value or "")).strip()
        if not txt:
            self.heatmap_content_col.controls.append(
                ft.Text("No hay texto humanizado para mostrar en el mapa de calor.", size=12, color=TEXT_MUTED)
            )
            return

        # Leyenda discreta sin emojis
        legend = ft.Row(
            spacing=12,
            wrap=True,
            controls=[
                self._make_legend_dot(SAFE_HUMAN_GREEN, "Natural (<20% IA)"),
                self._make_legend_dot(WARN_AMBER, "Zona media (20%–45% IA)"),
                self._make_legend_dot(ALERT_AI_RED, "Alta probabilidad (>45% IA)"),
            ],
        )
        self.heatmap_content_col.controls.append(legend)

        paras = TextHumanizerEngine.split_paragraphs_strict(txt)
        from core.ai_detector import StrictAdversarialAuditor
        for p_idx, para in enumerate(paras):
            p_aud = StrictAdversarialAuditor.audit_text(para)
            sent_auds = p_aud.get("sentence_audits", [])
            spans = []
            for sa in sent_auds:
                s_txt = str(sa.get("text", "")).strip()
                s_ai = float(sa.get("ai_score", 5.0))
                if not s_txt:
                    continue
                spans.append(
                    ft.TextSpan(
                        text=f"{s_txt} ",
                        style=ft.TextStyle(
                            color=TEXT_PRIMARY,
                            bgcolor=heatmap_bg(s_ai),
                            decoration=ft.TextDecoration.UNDERLINE,
                            decoration_color=score_color(s_ai),
                            size=13,
                        ),
                    )
                )
            if spans:
                self.heatmap_content_col.controls.append(
                    ft.Container(
                        padding=ft.Padding.only(bottom=6),
                        content=ft.Text(spans=spans, selectable=True),
                    )
                )
            else:
                self.heatmap_content_col.controls.append(
                    ft.Text(para, size=13, color=TEXT_PRIMARY, selectable=True)
                )

    @staticmethod
    def _make_legend_dot(color: str, label: str) -> ft.Row:
        return ft.Row(
            spacing=5,
            tight=True,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
            controls=[
                ft.Container(width=8, height=8, border_radius=4, bgcolor=color),
                ft.Text(label, size=10.5, color=TEXT_SECONDARY),
            ],
        )

    # =========================================================================
    # EJECUCIÓN DE HUMANIZACIÓN CON CANCELACIÓN Y RENDERIZADO PROGRESIVO
    # =========================================================================
    def _on_cancel_processing(self, e):
        if self.cancel_event is not None:
            self.cancel_event.set()
        self.cancel_btn.disabled = True
        self.progress_status_text.value = "Deteniendo procesamiento..."
        try:
            self.app_page.update()
        except Exception:
            pass

    def _update_progress_live(self, msg: str):
        def _apply():
            self.stickman_loader.set_progress(max(self.stickman_loader._progress, 0.08), status_msg=msg)

        ui_loop = getattr(self, "_ui_loop", None)
        if ui_loop is not None and not ui_loop.is_closed():
            try:
                ui_loop.call_soon_threadsafe(_apply)
                return
            except Exception:
                pass
        _apply()

    def _update_paragraph_progress_live(self, completed: int, total: int, msg: str):
        frac = min(0.96, max(0.08, float(completed) / float(max(1, total))))

        def _apply():
            self.stickman_loader.set_progress(frac, status_msg=msg)

        ui_loop = getattr(self, "_ui_loop", None)
        if ui_loop is not None and not ui_loop.is_closed():
            try:
                ui_loop.call_soon_threadsafe(_apply)
                return
            except Exception:
                pass
        _apply()

    def _on_paragraph_ready_live(self, para_idx: int, total_paras: int, para_text: str, partial_list: list[str]):
        """v10.40c: No vuelca borradores intermedios en Salida; sincroniza Ronda N y veredicto del Juez."""
        round_num = int(para_idx) + 1
        frac = min(0.95, float(round_num) / float(max(1, total_paras)))
        status_msg = f"Humanizando y auditando texto (Ronda {round_num} de {total_paras})..."
        winner_lbl = "A" if (int(para_idx) % 2 == 0) else "B"

        def _apply_live_progress_only():
            self.stickman_loader.set_progress(frac, status_msg=status_msg)
            self.stickman_loader.trigger_round_verdict(
                winner=winner_lbl,
                round_number=round_num,
                total_rounds=total_paras,
            )

        ui_loop = getattr(self, "_ui_loop", None)
        if ui_loop is not None and not ui_loop.is_closed():
            try:
                ui_loop.call_soon_threadsafe(_apply_live_progress_only)
                return
            except Exception:
                pass
        _apply_live_progress_only()

    async def _animate_output_typewriter(self, final_text: str, token: int):
        """v10.39: Animación fluida de escritura progresiva para la versión final aprobada (~1.5–2s)."""
        text = str(final_text or "")
        if token != self._typewriter_token:
            return
        if not text:
            self.output_field.value = ""
            try:
                self.output_field.update()
            except Exception:
                pass
            return

        n_chars = len(text)
        # 6 caracteres cada 14 ms para textos cortos/medianos; paso adaptativo para ~400+ palabras (~1.6s total)
        step = 6 if n_chars <= 700 else max(6, min(28, n_chars // 110))
        delay_s = 0.014 if n_chars <= 700 else 0.015

        self.output_field.visible = True
        self.heatmap_box.visible = False
        pos = 0
        while pos < n_chars:
            if token != self._typewriter_token:
                return
            pos = min(n_chars, pos + step)
            self.output_field.value = text[:pos]
            try:
                self.output_field.update()
            except Exception:
                return
            if pos < n_chars:
                await asyncio.sleep(delay_s)

        if token == self._typewriter_token:
            self.output_field.value = text
            try:
                self.output_field.update()
            except Exception:
                pass

    async def _run_humanization_async(self, e):
        raw_text = (self.input_field.value or "").strip()
        if not raw_text or self.is_processing:
            return

        self.is_processing = True
        self._typewriter_token += 1
        local_tw_token = self._typewriter_token
        try:
            self._ui_loop = asyncio.get_running_loop()
        except Exception:
            self._ui_loop = None
        self.cancel_event = threading.Event()
        self.analyze_btn.disabled = True
        self.cancel_btn.visible = True
        self.cancel_btn.disabled = False
        self._set_output_actions_lock(True, do_update=False)

        total_p = len(TextHumanizerEngine.split_paragraphs_strict(raw_text))
        try:
            init_ai_pct = float(TextHumanizerEngine.analyze_text(raw_text).get("ai_probability", 75.0))
        except Exception:
            init_ai_pct = 75.0
        self.output_field.read_only = True
        self.output_field.value = ""
        self.stickman_loader.start(
            initial_ai_pct=init_ai_pct,
            status_msg=f"Humanizando y auditando texto (Ronda 1 de {total_p})...",
            round_number=1,
            total_rounds=total_p,
        )
        try:
            self.app_page.update()
        except Exception:
            pass

        prot_raw = self.protected_words_field.value or ""
        force_sbx = bool(self.force_sandbox_checkbox.value)

        try:
            res = await asyncio.to_thread(
                TextHumanizerEngine.humanize_text,
                raw_text,
                "Académico Natural",
                self.selected_level,
                0.85,
                self.current_style_profile,
                self._update_progress_live,
                prot_raw,
                self.selected_length,
                self.selected_skill,
                True,
                self._update_paragraph_progress_live,
                force_sbx,
                self.cancel_event,
                self._on_paragraph_ready_live,
            )
            if res.get("sanitized_input"):
                self.input_field.value = res["sanitized_input"]
            final_hum_txt = self._apply_results_to_ui(res, animate_output=True)
            if res.get("cancelled"):
                await self.stickman_loader.stop_and_fade_out()
                await self._animate_output_typewriter(final_hum_txt, local_tw_token)
                self._show_toast("Análisis detenido por el usuario. Se conservó el progreso parcial.", WARN_AMBER)
            else:
                # Extraer ganador real mayoritario (Versión A vs Versión B) de diff_breakdown si existe
                final_winner = "A"
                try:
                    wins_a, wins_b = 0, 0
                    for item in (res.get("diff_breakdown") or []):
                        if isinstance(item, dict):
                            wp = str(item.get("winning_profile") or "").lower()
                            if "nota" in wp or "técnic" in wp or "narración b" in wp or " b" in wp:
                                wins_b += 1
                            elif "oral" in wp or "narración a" in wp or " a" in wp:
                                wins_a += 1
                    if wins_b > wins_a:
                        final_winner = "B"
                except Exception:
                    final_winner = "A"
                # Secuencia v10.40c: Veredicto -> Gran Final dramático -> Fade-out 400ms -> Typewriter -> Desbloqueo
                await self.stickman_loader.finish_approved_and_fade_out(
                    status_msg="Texto aprobado",
                    winner=final_winner,
                )
                await self._animate_output_typewriter(final_hum_txt, local_tw_token)
                if self.on_history_updated:
                    self.on_history_updated()
        finally:
            self.is_processing = False
            self._ui_loop = None
            self.cancel_event = None
            if self.stickman_loader.visible:
                self.stickman_loader.stop_immediate()
            self.cancel_btn.visible = False
            self.output_field.read_only = False
            self.analyze_btn.disabled = not self.engine_ready
            self._set_output_actions_lock(False, do_update=False)
            try:
                self.app_page.update()
            except Exception:
                pass

    async def _on_rehumanize_single_paragraph(self, paragraph_index: int, trigger_btn: ft.Control | None = None):
        orig_txt = (self.input_field.value or "").strip()
        curr_txt = (self.output_field.value or orig_txt).strip()
        if not orig_txt or self.is_processing:
            return

        self.is_processing = True
        self._typewriter_token += 1
        local_tw_token = self._typewriter_token
        self._set_output_actions_lock(True, do_update=False)
        rehacer_btns = list(getattr(self, "_rehumanize_para_buttons", None) or [])
        if trigger_btn is not None and trigger_btn not in rehacer_btns:
            rehacer_btns.append(trigger_btn)
        for rb in rehacer_btns:
            try:
                rb.disabled = True
            except Exception:
                pass
        self.output_field.read_only = True
        self.stickman_loader.start(
            initial_ai_pct=70.0,
            status_msg=f"Rehaciendo Párrafo #{paragraph_index + 1} desde el original...",
            round_number=paragraph_index + 1,
        )
        self.stickman_loader.set_progress(0.25)
        try:
            self.app_page.update()
        except Exception:
            pass

        prot_raw = self.protected_words_field.value or ""
        try:
            res = await asyncio.to_thread(
                TextHumanizerEngine.rehumanize_single_paragraph,
                orig_txt,
                curr_txt,
                paragraph_index,
                self.selected_level,
                self.selected_skill,
                prot_raw,
                self.current_style_profile,
            )
            final_hum_txt = self._apply_results_to_ui(res, animate_output=True)
            await self.stickman_loader.finish_approved_and_fade_out(status_msg=f"Párrafo #{paragraph_index + 1} listo")
            await self._animate_output_typewriter(final_hum_txt, local_tw_token)
            self._show_toast(f"Párrafo #{paragraph_index + 1} regenerado y reevaluado.", SAFE_HUMAN_GREEN)
        finally:
            self.is_processing = False
            if self.stickman_loader.visible:
                self.stickman_loader.stop_immediate()
            self.output_field.read_only = False
            self._set_output_actions_lock(False, do_update=False)
            for rb in list(getattr(self, "_rehumanize_para_buttons", None) or []) + (
                [trigger_btn] if trigger_btn is not None else []
            ):
                try:
                    rb.disabled = False
                except Exception:
                    pass
            try:
                self.app_page.update()
            except Exception:
                pass

    def _on_restore_pass_1_global(self, e):
        if not self.last_pass_1_snapshot or not self.last_pass_1_snapshot.get("text"):
            return
        self._typewriter_token += 1
        self.output_field.value = self.last_pass_1_snapshot["text"]
        self._recalculate_manual_metrics(None)
        self._show_toast("Versión de Pasada 1 restaurada en Salida.", ACCENT_SLATE)

    def _recalculate_manual_metrics(self, e):
        orig_txt = (self.input_field.value or "").strip()
        edited_txt = (self.output_field.value or "").strip()
        if not edited_txt:
            return
        from core.ai_detector import StrictAdversarialAuditor
        m_bef = TextHumanizerEngine.analyze_text(orig_txt) if orig_txt else TextHumanizerEngine.analyze_text(edited_txt)
        m_aft = StrictAdversarialAuditor.audit_paragraphs_with_veto(edited_txt, reference_original=orig_txt)
        audit_card = TextHumanizerEngine.build_final_audit_report_card(orig_txt, edited_txt, m_aft)
        diff_b = TextHumanizerEngine.build_diff_breakdown_difflib(
            orig_text=orig_txt or edited_txt,
            human_text=edited_txt,
            level=self.selected_level,
            engine_badge="Recálculo manual",
            paragraph_scores=m_aft.get("paragraph_scores", []),
        )
        self._apply_results_to_ui(
            {
                "original_text": orig_txt,
                "sanitized_input": orig_txt,
                "humanized_text": edited_txt,
                "metrics_before": m_bef,
                "metrics_after": m_aft,
                "audit_report_card": audit_card,
                "diff_breakdown": diff_b,
                "pass_1_snapshot": self.last_pass_1_snapshot,
                "cancelled": False,
            }
        )

    # =========================================================================
    # RENDERIZADO DE RESULTADOS (EDITOR + REPORTE FINAL + AUDITORÍA)
    # =========================================================================
    def _apply_results_to_ui(self, res: dict, do_update: bool = True, animate_output: bool = False) -> str:
        self.last_result = res
        m_bef = res.get("metrics_before") or {}
        m_aft = res.get("metrics_after") or {}
        hum_text = TextPostProcessor.sanitize_final_ai_micro_marks(
            str(res.get("humanized_text") or ""),
            preserve_quotes=False,
        )
        orig_text = str(res.get("sanitized_input") or res.get("original_text") or "")

        if not animate_output:
            self.output_field.value = hum_text
        else:
            self.output_field.value = ""
        self.last_estimated_human = float(m_aft.get("human_probability", 90.0))
        self.last_estimated_uncertain = float(m_aft.get("uncertain_probability", 5.0))
        self.last_estimated_ai = float(m_aft.get("ai_probability", 5.0))
        self.last_sandbox_rule_id = res.get("active_sandbox_rule_id")
        self.last_pass_1_snapshot = res.get("pass_1_snapshot")
        self.last_diff_breakdown = res.get("diff_breakdown") or []
        self.last_sentence_audits = m_aft.get("sentence_audits") or []

        if not animate_output:
            self.restore_pass1_btn.disabled = not bool(
                isinstance(self.last_pass_1_snapshot, dict) and self.last_pass_1_snapshot.get("text")
            )
        else:
            self.restore_pass1_btn.disabled = True

        # Badge de Entrada
        ai_bef = float(m_bef.get("ai_probability", 0.0))
        self.input_ai_badge.content.value = f"Entrada: {ai_bef:.0f}% IA"
        self.input_ai_badge.content.color = score_color(ai_bef)

        # Badges limpios de Salida (sin emojis, wrap=True para evitar recortes)
        ai_aft = self.last_estimated_ai
        hum_aft = self.last_estimated_human
        mad_ai = float(m_aft.get("mad_ai", 0.0))
        verdict_ok = ai_aft <= 45.0 and not bool(m_aft.get("paragraph_veto_triggered", False))
        v_label = "APROBADO <=45%" if verdict_ok else "RECHAZADO >45%"
        v_col = SAFE_HUMAN_GREEN if verdict_ok else ALERT_AI_RED

        self.output_metrics_row.controls = [
            self._make_metric_pill(f"{hum_aft:.1f}% Humano", SAFE_HUMAN_GREEN),
            self._make_metric_pill(f"{ai_aft:.1f}% IA (MAD ±{mad_ai:.1f}%)", score_color(ai_aft)),
            self._make_metric_pill(v_label, v_col),
        ]

        # Sincronizar siempre el Mapa de Calor con el texto final sanitizado para que alternar vista muestre lo último
        self._render_heatmap_view(text_override=hum_text)

        self._render_final_audit_card(
            res.get("audit_report_card") or {},
            m_aft,
            judge_decisions_log=res.get("judge_decisions_log") or m_aft.get("judge_decisions_log") or [],
        )
        self._render_auditoria_view(orig_text, hum_text, m_aft, self.last_diff_breakdown)

        if self.on_engine_change and res.get("engine_used"):
            self.on_engine_change(res["engine_used"])

        if do_update:
            try:
                self.app_page.update()
            except Exception:
                pass
        return hum_text

    @staticmethod
    def _make_metric_pill(text: str, color: str) -> ft.Container:
        return ft.Container(
            bgcolor=BG_INPUT,
            border=ft.Border.all(1, color),
            border_radius=12,
            padding=ft.Padding.symmetric(horizontal=9, vertical=3),
            content=ft.Text(text, size=11, weight=ft.FontWeight.W_600, color=color),
        )

    def _render_final_audit_card(
        self,
        card_data: dict,
        m_aft: dict,
        judge_decisions_log: list[dict] | None = None,
    ):
        """Renderiza la tarjeta desplegable 'Reporte de Auditoría Final' + 'Decisiones del Juez Interno' (sin emojis)."""
        self.audit_report_items_col.controls.clear()
        self.judge_decisions_col.controls.clear()

        card_data = card_data if isinstance(card_data, dict) else {}
        m_aft = m_aft if isinstance(m_aft, dict) else {}
        decisions = list(
            judge_decisions_log
            if judge_decisions_log is not None
            else (card_data.get("judge_decisions_log") or m_aft.get("judge_decisions_log") or [])
        )
        rem_cliches = card_data.get("remaining_cliches_list") or []
        cliches_cnt = len(rem_cliches)
        zero_cliches = bool(card_data.get("zero_cliches", cliches_cnt == 0))
        sem_ok = bool(card_data.get("terms_and_citations_intact", True))
        cites_pres = int(card_data.get("citations_preserved_count", 0))
        cites_tot = int(card_data.get("citations_total_count", 0))
        cites_label = (
            f"APA/IEEE preservada ({cites_pres}/{cites_tot})"
            if cites_tot > 0
            else "APA/IEEE preservada"
        )
        conn_details = m_aft.get("connector_density_details") or []
        conn_ok = len(conn_details) == 0
        conn_label = "Correcta (<=1/40 palabras)" if conn_ok else f"Exceso ({len(conn_details)} párrafo(s))"
        zero_ger = bool(card_data.get("zero_tail_gerunds", True))
        voice_ok = bool(card_data.get("voice_consistent", True))
        low_mad = bool(card_data.get("low_mad", True))
        mad_v = float(m_aft.get("mad_ai", 0.0))
        ai_pct = float(m_aft.get("ai_probability", 0.0))
        ceiling_ok = bool(card_data.get("under_45_ceiling", ai_pct <= 45.0))
        mattr_val = float(m_aft.get("mattr_25", 0.0))
        inflesz_info = m_aft.get("inflesz_readability") or {}
        inflesz_sc = float(inflesz_info.get("score", 60.0))

        # Resumen compacto de 1 línea en la cabecera colapsada (v10.37 2C: jerarquía visual honesta)
        verdict_word = "APROBADO" if ceiling_ok else "RECHAZADO"
        dec_count = len(decisions)
        dec_label = f"{dec_count} decisión del Juez" if dec_count == 1 else f"{dec_count} decisiones del Juez"
        para_scores_list = m_aft.get("paragraph_scores") if isinstance(m_aft.get("paragraph_scores"), list) else []
        total_paras = int(m_aft.get("total_paragraphs") or len(para_scores_list) or 1)
        paras_needing_rev = int(m_aft.get("paragraphs_needing_review", 0) or 0)
        human_ok_paras = max(0, total_paras - paras_needing_rev)
        review_notice = str(m_aft.get("review_notice") or "").strip()
        copy_notice = str(m_aft.get("copy_notice") or "").strip()
        headline_text = f"{human_ok_paras} de {total_paras} párrafos humanos"
        headline_color = (
            SAFE_HUMAN_GREEN
            if paras_needing_rev == 0
            else (WARN_AMBER if human_ok_paras > 0 else ALERT_AI_RED)
        )
        self.audit_report_summary_text.value = (
            f"{headline_text} • {ai_pct:.0f}% IA (MAD {mad_v:.1f}) • {cliches_cnt} clichés • {dec_label}"
        )
        self.audit_report_status_icon.name = (
            ft.Icons.VERIFIED_OUTLINED if ceiling_ok else ft.Icons.ERROR_OUTLINE_ROUNDED
        )
        self.audit_report_status_icon.color = SAFE_HUMAN_GREEN if ceiling_ok else ALERT_AI_RED

        # Titular principal de la tarjeta (2C): X de Y párrafos humanos + % IA y MAD como dato secundario
        self.audit_report_items_col.controls.append(
            ft.Container(
                bgcolor=BG_INPUT,
                border=ft.Border.all(1, BORDER_SUBTLE),
                border_radius=8,
                padding=ft.Padding.symmetric(horizontal=12, vertical=8),
                content=ft.Column(
                    spacing=3,
                    controls=[
                        ft.Row(
                            alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                            vertical_alignment=ft.CrossAxisAlignment.CENTER,
                            controls=[
                                ft.Text(
                                    headline_text,
                                    size=14,
                                    weight=ft.FontWeight.W_700,
                                    color=headline_color,
                                ),
                                ft.Text(
                                    f"{ai_pct:.0f}% IA  |  MAD {mad_v:.1f}",
                                    size=11.5,
                                    weight=ft.FontWeight.W_600,
                                    color=TEXT_SECONDARY,
                                ),
                            ],
                        ),
                        ft.Text(
                            f"Promedio ponderado global: {ai_pct:.1f}% IA • Estado global: {verdict_word}",
                            size=11,
                            color=TEXT_MUTED,
                        ),
                    ],
                ),
            )
        )

        if paras_needing_rev > 0 and review_notice:
            self.audit_report_items_col.controls.append(
                ft.Container(
                    bgcolor=WARN_BG,
                    border=ft.Border.all(1, WARN_AMBER),
                    border_radius=8,
                    padding=ft.Padding.symmetric(horizontal=10, vertical=6),
                    content=ft.Row(
                        spacing=6,
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                        controls=[
                            ft.Icon(ft.Icons.EDIT_NOTE_ROUNDED, size=15, color=WARN_AMBER),
                            ft.Text(review_notice, size=11.5, weight=ft.FontWeight.W_600, color=WARN_AMBER),
                        ],
                    ),
                )
            )
        if copy_notice:
            self.audit_report_items_col.controls.append(
                ft.Container(
                    bgcolor=BG_INPUT,
                    border=ft.Border.all(1, ACCENT_SLATE),
                    border_radius=8,
                    padding=ft.Padding.symmetric(horizontal=10, vertical=6),
                    content=ft.Row(
                        spacing=6,
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                        controls=[
                            ft.Icon(ft.Icons.CONTENT_COPY_ROUNDED, size=14, color=ACCENT_SLATE),
                            ft.Text(copy_notice, size=11.5, weight=ft.FontWeight.W_500, color=TEXT_SECONDARY),
                        ],
                    ),
                )
            )

        rows = [
            (
                zero_cliches,
                f"{cliches_cnt} clichés de IA detectados",
                "Limpio" if zero_cliches else "Revisar",
                1.0 if zero_cliches else 0.35,
            ),
            (
                sem_ok,
                f"Términos técnicos y citas: {cites_label}",
                "Verificado" if sem_ok else "Alerta",
                1.0 if sem_ok else 0.45,
            ),
            (
                conn_ok,
                f"Densidad de conectores: {conn_label}",
                "Óptima" if conn_ok else "Alta",
                0.88 if conn_ok else 0.4,
            ),
            (
                zero_ger and voice_ok,
                f"{'0 gerundios de cola' if zero_ger else 'Gerundios de cola detectados'} | {'Voz consistente' if voice_ok else 'Revisar consistencia de voz'}",
                "OK" if (zero_ger and voice_ok) else "Revisar",
                0.95 if (zero_ger and voice_ok) else 0.35,
            ),
            (
                low_mad and ceiling_ok,
                f"Techo <=45% IA ({ai_pct:.1f}% IA) | MAD ±{mad_v:.1f}% | MATTR-25: {mattr_val:.2f} | INFLESZ: {inflesz_sc:.0f}",
                "Aprobado" if (low_mad and ceiling_ok) else "Requiere ajuste",
                max(0.15, min(1.0, (100.0 - ai_pct) / 100.0)),
            ),
        ]

        for is_ok, title_str, badge_str, bar_val in rows:
            icon_name = ft.Icons.CHECK_CIRCLE_OUTLINE_ROUNDED if is_ok else ft.Icons.ERROR_OUTLINE_ROUNDED
            icon_col = SAFE_HUMAN_GREEN if is_ok else ALERT_AI_RED
            self.audit_report_items_col.controls.append(
                ft.Row(
                    alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                    vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    wrap=True,
                    spacing=10,
                    controls=[
                        ft.Row(
                            spacing=8,
                            tight=True,
                            controls=[
                                ft.Icon(icon_name, size=17, color=icon_col),
                                ft.Text(title_str, size=12.5, color=TEXT_PRIMARY),
                            ],
                        ),
                        ft.Row(
                            spacing=10,
                            tight=True,
                            vertical_alignment=ft.CrossAxisAlignment.CENTER,
                            controls=[
                                ft.Container(
                                    bgcolor=BG_INPUT,
                                    border=ft.Border.all(1, BORDER_SUBTLE),
                                    border_radius=8,
                                    padding=ft.Padding.symmetric(horizontal=8, vertical=3),
                                    content=ft.Text(badge_str, size=10.5, color=TEXT_SECONDARY),
                                ),
                                ft.Container(
                                    width=96,
                                    content=ft.ProgressBar(
                                        value=bar_val,
                                        color=ACCENT_PRIMARY if is_ok else ALERT_AI_RED,
                                        bgcolor=BG_INPUT,
                                        height=5,
                                        border_radius=4,
                                    ),
                                ),
                            ],
                        ),
                    ],
                )
            )

        # Subsección dedicada: Decisiones del Juez Interno (registro exclusivo del judge_decisions_log)
        if not decisions:
            self.judge_decisions_col.controls.append(
                ft.Text(
                    "Evaluación directa sin reintentos adicionales registrados.",
                    size=11.5,
                    color=TEXT_MUTED,
                )
            )
        else:
            for dec in decisions:
                if isinstance(dec, dict):
                    act = str(dec.get("action", "info"))
                    summary_line = str(dec.get("summary") or dec.get("reason") or "")
                else:
                    act = "info"
                    summary_line = str(dec or "")
                if act in ("aprobado", "reintento_aprobado", "triaje"):
                    d_icon = ft.Icons.CHECK_CIRCLE_OUTLINE_ROUNDED
                    d_col = SAFE_HUMAN_GREEN
                elif act in ("reintento", "early_stop"):
                    d_icon = ft.Icons.AUTORENEW_ROUNDED
                    d_col = WARN_AMBER
                else:
                    d_icon = ft.Icons.ERROR_OUTLINE_ROUNDED
                    d_col = ALERT_AI_RED
                self.judge_decisions_col.controls.append(
                    ft.Container(
                        bgcolor=BG_INPUT,
                        border=ft.Border.all(1, BORDER_SUBTLE),
                        border_radius=8,
                        padding=ft.Padding.symmetric(horizontal=10, vertical=7),
                        content=ft.Row(
                            spacing=8,
                            vertical_alignment=ft.CrossAxisAlignment.CENTER,
                            controls=[
                                ft.Icon(d_icon, size=15, color=d_col),
                                ft.Text(summary_line, size=11.5, color=TEXT_PRIMARY, expand=True),
                            ],
                        ),
                    )
                )

    def _render_auditoria_view(self, orig_text: str, hum_text: str, m_aft: dict, diff_breakdown: list[dict]):
        """Renderiza Vista 2: Clichés tachados + Diff lado a lado + Tarjetas colapsables por párrafo."""
        self._rehumanize_para_buttons = []
        # 1. Detectar clichés presentes en el original que fueron eliminados en la salida
        self.removed_cliches_wrap.controls.clear()
        orig_low = (orig_text or "").lower()
        hum_low = (hum_text or "").lower()
        removed_hits: list[str] = []
        for rx_comp, _ in TextPostProcessor._COMPILED_AI_CLICHE_REPLACEMENTS:
            m = rx_comp.search(orig_low)
            if m:
                phrase = m.group(0).strip()
                if phrase and phrase not in hum_low and phrase not in removed_hits:
                    removed_hits.append(phrase)
        for rx_op in TextPostProcessor._COMPILED_CLICHE_OPENINGS:
            m = rx_op.search(orig_low)
            if m:
                phrase = m.group(0).strip(" ,.")
                if phrase and phrase not in hum_low and phrase not in removed_hits:
                    removed_hits.append(phrase)

        if not removed_hits:
            self.removed_cliches_wrap.controls.append(
                ft.Container(
                    bgcolor=BG_INPUT,
                    border=ft.Border.all(1, BORDER_SUBTLE),
                    border_radius=8,
                    padding=ft.Padding.symmetric(horizontal=10, vertical=5),
                    content=ft.Text(
                        "Sin clichés clásicos de IA detectados en el texto original.",
                        size=11.5,
                        color=TEXT_SECONDARY,
                    ),
                )
            )
        else:
            for cl in removed_hits[:12]:
                self.removed_cliches_wrap.controls.append(
                    ft.Container(
                        bgcolor=ALERT_AI_BG,
                        border=ft.Border.all(1, ALERT_AI_RED),
                        border_radius=8,
                        padding=ft.Padding.symmetric(horizontal=9, vertical=4),
                        content=ft.Row(
                            spacing=5,
                            tight=True,
                            controls=[
                                ft.Icon(ft.Icons.CLOSE_ROUNDED, size=12, color=ALERT_AI_RED),
                                ft.Text(
                                    cl,
                                    size=11,
                                    color=ALERT_AI_RED,
                                    style=ft.TextStyle(decoration=ft.TextDecoration.LINE_THROUGH),
                                ),
                            ],
                        ),
                    )
                )

        # 2. Comparador Diff lado a lado (colapsable)
        self.diff_side_by_side_col.controls.clear()
        orig_paras = TextHumanizerEngine.split_paragraphs_strict(orig_text)
        hum_paras = TextHumanizerEngine.split_paragraphs_strict(hum_text)
        max_len = max(len(orig_paras), len(hum_paras))
        for i in range(max_len):
            op = orig_paras[i] if i < len(orig_paras) else ""
            hp = hum_paras[i] if i < len(hum_paras) else ""
            self.diff_side_by_side_col.controls.append(
                ft.Container(
                    bgcolor=BG_INPUT,
                    border=ft.Border.all(1, BORDER_SUBTLE),
                    border_radius=BORDER_RADIUS,
                    padding=10,
                    content=ft.ResponsiveRow(
                        spacing=10,
                        run_spacing=8,
                        controls=[
                            ft.Container(
                                col={"xs": 12, "md": 6},
                                content=ft.Column(
                                    spacing=4,
                                    controls=[
                                        ft.Text(f"Original — Párrafo #{i + 1}", size=11, weight=ft.FontWeight.W_600, color=TEXT_MUTED),
                                        ft.Text(op, size=12, color=TEXT_SECONDARY),
                                    ],
                                ),
                            ),
                            ft.Container(
                                col={"xs": 12, "md": 6},
                                content=ft.Column(
                                    spacing=4,
                                    controls=[
                                        ft.Text(f"Humanizado — Párrafo #{i + 1}", size=11, weight=ft.FontWeight.W_600, color=SAFE_HUMAN_GREEN),
                                        ft.Text(hp, size=12, color=TEXT_PRIMARY),
                                    ],
                                ),
                            ),
                        ],
                    ),
                )
            )

        # 3. Tarjetas colapsables por párrafo (auto-expandidas SOLO si Veto / >45% / fallo)
        self.paragraphs_breakdown_col.controls.clear()
        self.paragraph_feedback_controls.clear()

        p_scores = m_aft.get("paragraph_scores") or []
        prom_ai = float(m_aft.get("promedio_simple_ai", self.last_estimated_ai))
        glob_ai = float(m_aft.get("ai_probability", self.last_estimated_ai))
        mad_val = float(m_aft.get("mad_ai", 0.0))
        self.paragraph_summary_text.value = (
            f"Promedio: {prom_ai:.1f}% IA | Global realista: {glob_ai:.1f}% IA | MAD: ±{mad_val:.1f}%"
        )

        # Mapear metadatos extra del diff_breakdown por índice de párrafo
        diff_by_idx: dict[int, dict] = {}
        for d_item in diff_breakdown:
            idx_val = d_item.get("paragraph_index")
            if idx_val is not None:
                diff_by_idx[int(idx_val)] = d_item

        for p_idx, ps in enumerate(p_scores):
            p_ai = float(ps.get("ai_probability", 0.0))
            p_text = str(ps.get("full_paragraph") or (hum_paras[p_idx] if p_idx < len(hum_paras) else ""))
            is_vetoed = bool(ps.get("vetoed", False))
            above_45 = p_ai > 45.0
            d_meta = diff_by_idx.get(p_idx, {})
            fallback_fail = bool(d_meta.get("fallback_failed", False))
            failed_45 = bool(d_meta.get("failed_to_reach_45", False))
            win_frame = str(d_meta.get("winning_profile", "Narración A (Oral)"))
            cand_a = str(d_meta.get("candidate_a_text", ""))
            cand_b = str(d_meta.get("candidate_b_text", ""))
            pass1_txt = str(d_meta.get("pass_1_text", ""))

            needs_attention = is_vetoed or above_45 or fallback_fail or failed_45
            p_col = score_color(p_ai)

            real_ai_field = ft.TextField(
                label=f"% IA Real (Párrafo #{p_idx + 1})",
                hint_text="0–100",
                width=210,
                height=48,
                content_padding=ft.Padding.symmetric(horizontal=12, vertical=10),
                bgcolor=BG_INPUT,
                color=TEXT_PRIMARY,
                border_color=BORDER_SUBTLE,
                border_radius=BORDER_RADIUS,
                text_size=12,
            )
            obs_field = ft.TextField(
                label="Observaciones / Motivo del fallo",
                hint_text="Ej. Repetición, tono rígido o calco...",
                height=48,
                content_padding=ft.Padding.symmetric(horizontal=12, vertical=10),
                bgcolor=BG_INPUT,
                color=TEXT_PRIMARY,
                border_color=BORDER_SUBTLE,
                border_radius=BORDER_RADIUS,
                text_size=12,
            )
            failed_chk = ft.Checkbox(
                label="Falló este párrafo",
                value=False,
                active_color=ALERT_AI_RED,
                label_style=ft.TextStyle(size=12, color=TEXT_PRIMARY),
            )

            # --- Subrayador Interactivo de Palabras/Frases (IA vs. Humano) por Párrafo ---
            word_tokens = [w for w in p_text.split() if w]
            token_states = [""] * len(word_tokens)
            active_mode_box = {"mode": "ai"}
            marked_counter_text = ft.Text(
                "Marcadas: 0 frases IA | 0 frases Humanas",
                size=11,
                color=TEXT_MUTED,
            )

            def _extract_marked_phrases(tokens_ref=word_tokens, states_ref=token_states):
                ai_phrases: list[str] = []
                hum_phrases: list[str] = []
                cur_mode = ""
                cur_buf: list[str] = []

                def _flush():
                    nonlocal cur_buf, cur_mode
                    if cur_buf and cur_mode:
                        joined_p = " ".join(cur_buf).strip()
                        if joined_p:
                            if cur_mode == "ai":
                                ai_phrases.append(joined_p)
                            elif cur_mode == "human":
                                hum_phrases.append(joined_p)
                    cur_buf = []

                for tk, st in zip(tokens_ref, states_ref):
                    if st == cur_mode and st != "":
                        cur_buf.append(tk)
                    else:
                        _flush()
                        cur_mode = st
                        if st != "":
                            cur_buf = [tk]
                _flush()
                return ai_phrases, hum_phrases

            token_chips: list[ft.Container] = []

            def _apply_token_style(chip_ctrl: ft.Container, st_val: str):
                if st_val == "ai":
                    chip_ctrl.bgcolor = HEATMAP_HIGH_BG
                    chip_ctrl.border = ft.Border.all(1, ALERT_AI_RED)
                elif st_val == "human":
                    chip_ctrl.bgcolor = HEATMAP_LOW_BG
                    chip_ctrl.border = ft.Border.all(1, SAFE_HUMAN_GREEN)
                else:
                    chip_ctrl.bgcolor = "transparent"
                    chip_ctrl.border = ft.Border.all(1, "transparent")

            def _update_counter(
                cnt_lbl=marked_counter_text,
                extract_fn=_extract_marked_phrases,
                do_upd: bool = True,
            ):
                ai_p, hum_p = extract_fn()
                cnt_lbl.value = f"Marcadas: {len(ai_p)} frases IA | {len(hum_p)} frases Humanas"
                if do_upd:
                    try:
                        self.app_page.update()
                    except Exception:
                        pass

            for tk_i, tk_word in enumerate(word_tokens):
                chip_c = ft.Container(
                    bgcolor="transparent",
                    border=ft.Border.all(1, "transparent"),
                    border_radius=5,
                    padding=ft.Padding.symmetric(horizontal=3, vertical=1),
                    content=ft.Text(tk_word, size=12.5, color=TEXT_PRIMARY),
                )

                def _on_word_click(
                    _,
                    w_idx=tk_i,
                    c_ref=chip_c,
                    states_ref=token_states,
                    mode_ref=active_mode_box,
                    upd_fn=_update_counter,
                ):
                    cur_m = mode_ref["mode"]
                    states_ref[w_idx] = "" if states_ref[w_idx] == cur_m else cur_m
                    _apply_token_style(c_ref, states_ref[w_idx])
                    upd_fn(do_upd=True)

                chip_c.on_click = _on_word_click
                token_chips.append(chip_c)

            btn_mark_ai = ft.Container(
                bgcolor=HEATMAP_HIGH_BG,
                border=ft.Border.all(1, ALERT_AI_RED),
                border_radius=8,
                padding=ft.Padding.symmetric(horizontal=10, vertical=5),
                content=ft.Row(
                    spacing=5,
                    tight=True,
                    controls=[
                        ft.Icon(ft.Icons.HIGHLIGHT_ALT_ROUNDED, size=13, color=ALERT_AI_RED),
                        ft.Text("Marcar IA", size=11, weight=ft.FontWeight.W_600, color=TEXT_PRIMARY),
                    ],
                ),
            )
            btn_mark_human = ft.Container(
                bgcolor=BG_INPUT,
                border=ft.Border.all(1, BORDER_SUBTLE),
                border_radius=8,
                padding=ft.Padding.symmetric(horizontal=10, vertical=5),
                content=ft.Row(
                    spacing=5,
                    tight=True,
                    controls=[
                        ft.Icon(ft.Icons.CHECK_ROUNDED, size=13, color=SAFE_HUMAN_GREEN),
                        ft.Text("Marcar Humano", size=11, weight=ft.FontWeight.W_600, color=TEXT_SECONDARY),
                    ],
                ),
            )
            btn_clear_marks = ft.Container(
                bgcolor=BG_INPUT,
                border=ft.Border.all(1, BORDER_SUBTLE),
                border_radius=8,
                padding=ft.Padding.symmetric(horizontal=10, vertical=5),
                content=ft.Row(
                    spacing=5,
                    tight=True,
                    controls=[
                        ft.Icon(ft.Icons.FORMAT_CLEAR_ROUNDED, size=13, color=TEXT_SECONDARY),
                        ft.Text("Limpiar marcas", size=11, color=TEXT_SECONDARY),
                    ],
                ),
            )

            def _sync_mode_buttons(
                mode_val: str,
                mode_ref=active_mode_box,
                b_ai=btn_mark_ai,
                b_hum=btn_mark_human,
            ):
                mode_ref["mode"] = mode_val
                if mode_val == "ai":
                    b_ai.bgcolor = HEATMAP_HIGH_BG
                    b_ai.border = ft.Border.all(1, ALERT_AI_RED)
                    b_ai.content.controls[1].color = TEXT_PRIMARY
                    b_hum.bgcolor = BG_INPUT
                    b_hum.border = ft.Border.all(1, BORDER_SUBTLE)
                    b_hum.content.controls[1].color = TEXT_SECONDARY
                else:
                    b_hum.bgcolor = HEATMAP_LOW_BG
                    b_hum.border = ft.Border.all(1, SAFE_HUMAN_GREEN)
                    b_hum.content.controls[1].color = TEXT_PRIMARY
                    b_ai.bgcolor = BG_INPUT
                    b_ai.border = ft.Border.all(1, BORDER_SUBTLE)
                    b_ai.content.controls[1].color = TEXT_SECONDARY
                try:
                    self.app_page.update()
                except Exception:
                    pass

            def _clear_all_marks(
                _=None,
                states_ref=token_states,
                chips_ref=token_chips,
                upd_fn=_update_counter,
            ):
                for j in range(len(states_ref)):
                    states_ref[j] = ""
                    _apply_token_style(chips_ref[j], "")
                upd_fn(do_upd=True)

            btn_mark_ai.on_click = lambda _, fn=_sync_mode_buttons: fn("ai")
            btn_mark_human.on_click = lambda _, fn=_sync_mode_buttons: fn("human")
            btn_clear_marks.on_click = _clear_all_marks

            highlighter_toolbar = ft.Row(
                spacing=6,
                run_spacing=6,
                wrap=True,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                controls=[
                    btn_mark_ai,
                    btn_mark_human,
                    btn_clear_marks,
                ],
            )
            interactive_paragraph_box = ft.Container(
                bgcolor=BG_INPUT,
                border=ft.Border.all(1, BORDER_SUBTLE),
                border_radius=10,
                padding=10,
                content=ft.Row(
                    wrap=True,
                    spacing=4,
                    run_spacing=4,
                    controls=token_chips if token_chips else [ft.Text(p_text, size=12.5, color=TEXT_PRIMARY)],
                ),
            )

            self.paragraph_feedback_controls.append(
                {
                    "paragraph_index": p_idx,
                    "text": p_text,
                    "winning_frame": win_frame,
                    "estimated_ai": p_ai,
                    "real_ai_field": real_ai_field,
                    "obs_field": obs_field,
                    "failed_checkbox": failed_chk,
                    "get_marked_phrases": _extract_marked_phrases,
                    "clear_marks": _clear_all_marks,
                }
            )

            # Chips rápidos de % IA Real (0%, 25%, 50%, 75%, 100%)
            def _make_quick_pct_chip(pct_val: int, target_tf: ft.TextField, target_chk: ft.Checkbox) -> ft.Container:
                def _on_pick(_):
                    target_tf.value = str(pct_val)
                    if pct_val >= 50:
                        target_chk.value = True
                    try:
                        self.app_page.update()
                    except Exception:
                        pass

                return ft.Container(
                    bgcolor=BG_INPUT,
                    border=ft.Border.all(1, BORDER_SUBTLE),
                    border_radius=8,
                    padding=ft.Padding.symmetric(horizontal=9, vertical=4),
                    on_click=_on_pick,
                    content=ft.Text(f"{pct_val}%", size=11, color=TEXT_PRIMARY),
                )

            quick_pct_row = ft.Row(
                spacing=6,
                wrap=True,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                controls=[
                    ft.Text("Atajo % IA Real:", size=11, color=TEXT_MUTED),
                    *[_make_quick_pct_chip(v, real_ai_field, failed_chk) for v in (0, 25, 50, 75, 100)],
                ],
            )

            # Selector de candidatas en memoria (Oral A / Nota Técnica B / Pasada 1)
            rehacer_btn = ft.OutlinedButton(
                content="Rehacer párrafo",
                icon=ft.Icons.REFRESH_ROUNDED,
                disabled=bool(self.is_processing),
            )
            rehacer_btn.on_click = (
                lambda _, idx=p_idx, b=rehacer_btn: self.app_page.run_task(
                    self._on_rehumanize_single_paragraph, idx, b
                )
            )
            self._rehumanize_para_buttons.append(rehacer_btn)
            swap_btns = [rehacer_btn]
            if cand_a and cand_a != p_text:
                swap_btns.append(
                    ft.TextButton(
                        content="Usar Oral A",
                        on_click=lambda _, idx=p_idx, t=cand_a: self._on_swap_paragraph_candidate(idx, t, "Oral A"),
                    )
                )
            if cand_b and cand_b != p_text:
                swap_btns.append(
                    ft.TextButton(
                        content="Usar Nota Técnica B",
                        on_click=lambda _, idx=p_idx, t=cand_b: self._on_swap_paragraph_candidate(idx, t, "Nota Técnica B"),
                    )
                )
            if pass1_txt and pass1_txt != p_text:
                swap_btns.append(
                    ft.TextButton(
                        content="Pasada 1",
                        on_click=lambda _, idx=p_idx, t=pass1_txt: self._on_swap_paragraph_candidate(idx, t, "Pasada 1"),
                    )
                )

            status_tag = " [VETO]" if is_vetoed else (" [>45% IA]" if above_45 else (" [FALLO MOTOR]" if fallback_fail else ""))
            badge_circle = ft.Container(
                width=34,
                height=34,
                border_radius=17,
                bgcolor=score_bg(p_ai),
                border=ft.Border.all(1.5, p_col),
                alignment=ft.Alignment(0, 0),
                content=ft.Text(f"{p_ai:.0f}", size=11.5, weight=ft.FontWeight.BOLD, color=p_col),
            )

            issues_list = ps.get("hard_validation_failures") or ps.get("detected_patterns") or []
            issues_str = " | ".join(str(x) for x in issues_list[:3]) if issues_list else "Sin alertas estructurales."

            self.paragraphs_breakdown_col.controls.append(
                ft.Container(
                    bgcolor=BG_CARD,
                    border=ft.Border.all(1, ALERT_AI_RED if needs_attention else BORDER_SUBTLE),
                    border_radius=BORDER_RADIUS,
                    content=ft.ExpansionTile(
                        leading=badge_circle,
                        bgcolor=BG_CARD,
                        collapsed_bgcolor=BG_CARD,
                        title=ft.Text(
                            f"Párrafo #{p_idx + 1} — {p_ai:.1f}% IA{status_tag}",
                            size=13,
                            weight=ft.FontWeight.W_600,
                            color=p_col if needs_attention else TEXT_PRIMARY,
                        ),
                        subtitle=ft.Text(
                            f"{win_frame} | {p_text[:95]}{'...' if len(p_text) > 95 else ''}",
                            size=11,
                            color=TEXT_SECONDARY,
                        ),
                        expanded=needs_attention,
                        controls_padding=ft.Padding.all(12),
                        controls=[
                            ft.Container(
                                bgcolor=BG_CARD,
                                content=ft.Column(
                                    spacing=10,
                                    tight=True,
                                    controls=[
                                        highlighter_toolbar,
                                        interactive_paragraph_box,
                                        marked_counter_text,
                                        ft.Text(f"Diagnóstico: {issues_str}", size=11, color=TEXT_SECONDARY),
                                        quick_pct_row,
                                        ft.Row(
                                            spacing=12,
                                            run_spacing=8,
                                            wrap=True,
                                            vertical_alignment=ft.CrossAxisAlignment.CENTER,
                                            controls=[
                                                real_ai_field,
                                                failed_chk,
                                            ],
                                        ),
                                        ft.Container(
                                            bgcolor=BG_CARD,
                                            height=50,
                                            content=obs_field,
                                        ),
                                        ft.Row(spacing=8, wrap=True, controls=swap_btns),
                                    ],
                                ),
                            )
                        ],
                    ),
                )
            )

    def _toggle_side_by_side_diff(self, e):
        self.diff_side_by_side_visible = not self.diff_side_by_side_visible
        self.diff_side_by_side_col.visible = self.diff_side_by_side_visible
        self.diff_side_by_side_btn.content = (
            "Ocultar Comparador Diff" if self.diff_side_by_side_visible else "Ver Comparador Diff Lado a Lado"
        )
        try:
            self.app_page.update()
        except Exception:
            pass

    def _on_swap_paragraph_candidate(self, paragraph_index: int, new_text: str, frame_label: str):
        curr_paras = TextHumanizerEngine.split_paragraphs_strict(self.output_field.value or "")
        if 0 <= paragraph_index < len(curr_paras):
            curr_paras[paragraph_index] = new_text
            self.output_field.value = "\n\n".join(curr_paras)
            self._recalculate_manual_metrics(None)
            self._show_toast(f"Párrafo #{paragraph_index + 1} cambiado a {frame_label}.", ACCENT_SLATE)

    # =========================================================================
    # CALIBRACIÓN EXTERNA Y LABORATORIO
    # =========================================================================
    @staticmethod
    def _parse_opt_float(val_str: str | None) -> float | None:
        raw = (val_str or "").strip().replace("%", "").replace(",", ".")
        if not raw:
            return None
        try:
            v = float(raw)
            return max(0.0, min(100.0, v))
        except ValueError:
            return None

    def _on_submit_external_feedback(self, e):
        h_val = self._parse_opt_float(self.ext_human_field.value)
        u_val = self._parse_opt_float(self.ext_uncertain_field.value)
        a_val = self._parse_opt_float(self.ext_percentage_field.value)

        paragraph_feedbacks_payload: list[dict] = []
        for p_ctrl in self.paragraph_feedback_controls:
            p_ai_val = self._parse_opt_float(p_ctrl["real_ai_field"].value)
            p_obs_val = (p_ctrl["obs_field"].value or "").strip()
            p_failed_chk = bool(p_ctrl["failed_checkbox"].value)
            ai_marked_list, hum_marked_list = (
                p_ctrl["get_marked_phrases"]()
                if callable(p_ctrl.get("get_marked_phrases"))
                else ([], [])
            )
            if p_ai_val is not None or p_obs_val or p_failed_chk or ai_marked_list or hum_marked_list:
                paragraph_feedbacks_payload.append(
                    {
                        "paragraph_index": p_ctrl["paragraph_index"],
                        "text": p_ctrl["text"],
                        "winning_frame": p_ctrl.get("winning_frame", "Narración A (Oral)"),
                        "estimated_ai": p_ctrl["estimated_ai"],
                        "failed_marked": p_failed_chk,
                        "real_ai": p_ai_val,
                        "real_human": round(max(0.0, 100.0 - p_ai_val), 1) if p_ai_val is not None else None,
                        "observation": p_obs_val,
                        "ai_marked_phrases": ai_marked_list,
                        "human_marked_phrases": hum_marked_list,
                    }
                )

        if h_val is None and u_val is None and a_val is None and not paragraph_feedbacks_payload:
            self.learning_verdict_banner.border = ft.Border.all(1, ALERT_AI_RED)
            self.learning_verdict_banner.content.value = (
                "Ingresa al menos un porcentaje real global o evalúa un párrafo en el desglose."
            )
            self.learning_verdict_banner.content.color = ALERT_AI_RED
            self.learning_verdict_banner.visible = True
            try:
                self.app_page.update()
            except Exception:
                pass
            return

        det_name = self.ext_detector_dropdown.value or "ZeroGPT"
        obs = (self.feedback_obs_field.value or "").strip()
        banned_in = (self.banned_words_manual_field.value or "").strip()
        full_txt = (self.output_field.value or self.input_field.value or "").strip()
        word_count = len(full_txt.split()) if full_txt else 0

        self.learning_verdict_banner.border = ft.Border.all(1, ACCENT_PRIMARY)
        self.learning_verdict_banner.content.value = (
            f"Calibrando perfil {det_name} ({len(paragraph_feedbacks_payload)} párrafo(s) evaluados)..."
        )
        self.learning_verdict_banner.content.color = ACCENT_PRIMARY
        self.learning_verdict_banner.visible = True
        try:
            self.app_page.update()
        except Exception:
            pass

        def _on_async_feedback_done(res: dict):
            ev = res["evaluation"]
            q_ev = res.get("quality_evaluation") or {}
            entry = res["entry"]
            b_col = SAFE_HUMAN_GREEN if (ev["zone"] == "hit" and q_ev.get("quality_zone") != "penalty") else (
                ALERT_AI_RED if (ev["zone"] == "penalty" or q_ev.get("quality_zone") == "penalty") else WARN_AMBER
            )
            adj = " ".join(entry.get("adjustments", []))
            self.learning_verdict_banner.border = ft.Border.all(1, b_col)
            self.learning_verdict_banner.content.value = (
                f"[{det_name}] Real: {ev['real_external_ai']:.1f}% IA vs Estimado: {ev['estimated_ai']:.1f}% IA | "
                f"Precisión: {ev['verdict']} | Calidad: {q_ev.get('quality_verdict', '')} | {adj}"
            )
            self.learning_verdict_banner.content.color = b_col
            self.learning_verdict_banner.visible = True

            self.ext_human_field.value = ""
            self.ext_uncertain_field.value = ""
            self.ext_percentage_field.value = ""
            self.banned_words_manual_field.value = ""
            self.feedback_obs_field.value = ""
            for p_ctrl in self.paragraph_feedback_controls:
                p_ctrl["real_ai_field"].value = ""
                p_ctrl["obs_field"].value = ""
                p_ctrl["failed_checkbox"].value = False
                if callable(p_ctrl.get("clear_marks")):
                    p_ctrl["clear_marks"]()
            self._refresh_learning_ui_state(do_update=True)
            self._show_toast(f"Calibración guardada en perfil {det_name}.", SAFE_HUMAN_GREEN)

        LearningManager.record_feedback_async(
            on_complete=_on_async_feedback_done,
            on_benchmark_complete=self._on_benchmark_async_completed,
            estimated_ai=self.last_estimated_ai,
            real_external_ai=a_val,
            detector_name=det_name,
            observations=obs,
            banned_words_input=banned_in,
            sample_snippet=full_txt[:180],
            real_human_pct=h_val,
            real_uncertain_pct=u_val,
            estimated_human=self.last_estimated_human,
            estimated_uncertain=self.last_estimated_uncertain,
            active_sandbox_rule_id=self.last_sandbox_rule_id,
            full_text_word_count=word_count,
            paragraph_feedbacks=paragraph_feedbacks_payload,
        )

    def _on_benchmark_async_completed(self, bench_res: dict):
        last_r = (bench_res or {}).get("last_result") or {}
        badge = str(last_r.get("summary_badge") or "Benchmark completado.")
        self.benchmark_summary_text.value = badge
        self._refresh_learning_ui_state(do_update=True)
        self._show_toast(f"Benchmark finalizado: {last_r.get('ai_global_realista', 0):.1f}% IA global.", ACCENT_SLATE)

    def _on_run_manual_benchmark(self, e):
        self.benchmark_summary_text.value = "Ejecutando Benchmark en segundo plano (5 textos)..."
        try:
            self.app_page.update()
        except Exception:
            pass
        LearningManager.run_regression_benchmark_async(
            trigger_source="manual",
            on_complete=self._on_benchmark_async_completed,
            use_full_llm=False,
        )

    def _on_propose_rule_in_lab(self, e):
        txt = (self.lab_rule_input.value or "").strip()
        if not txt:
            return
        res = LearningManager.propose_rule_to_sandbox(txt, author_id="usuario_local")
        self.lab_rule_input.value = ""
        self.lab_curator_feedback.value = str(res.get("message") or "Regla evaluada por el Curador.")
        self.lab_curator_feedback.color = SAFE_HUMAN_GREEN if res.get("accepted") else WARN_AMBER
        self._refresh_learning_ui_state(do_update=True)
        self._show_toast("Propuesta procesada por el Curador en 2 etapas.", ACCENT_SLATE)

    def _on_quick_chip_click(self, chip_id: str):
        LearningManager.add_quick_rule_chip(chip_id)
        self._refresh_learning_ui_state(do_update=True)
        self._show_toast("Regla rápida añadida al lote activo.", SAFE_HUMAN_GREEN)

    def _on_simulate_sandbox_trial(self, rule_id: str, simulated_human_pct: float):
        res = LearningManager.evaluate_sandbox_trial(
            rule_id=rule_id,
            real_human_pct=simulated_human_pct,
            real_uncertain_pct=5.0,
            real_ai_pct=max(0.0, 95.0 - simulated_human_pct),
        )
        promoted = bool(res.get("promoted", False))
        self._refresh_learning_ui_state(do_update=True)
        if promoted:
            self._show_toast("Regla promovida desde Sandbox A/B a producción.", SAFE_HUMAN_GREEN)
        else:
            self._show_toast("Prueba A/B registrada en Sandbox.", ACCENT_SLATE)

    def _on_approve_human_review(self, rule_id: str):
        LearningManager.approve_human_review_rule(rule_id)
        self._refresh_learning_ui_state(do_update=True)
        self._show_toast("Regla aprobada hacia Sandbox A/B.", SAFE_HUMAN_GREEN)

    def _on_discard_human_review(self, rule_id: str):
        LearningManager.discard_human_review_rule(rule_id)
        self._refresh_learning_ui_state(do_update=True)
        self._show_toast("Regla descartada de la cola de revisión.", WARN_AMBER)

    def _on_manual_rollback(self, version_id: str):
        LearningManager.rollback_to_version(version_id)
        self._refresh_learning_ui_state(do_update=True)
        self._show_toast(f"Rollback aplicado hacia {version_id}.", WARN_AMBER)

    def _on_delete_rule_tag(self, tag_or_id: str):
        LearningManager.remove_structured_rule(tag_or_id)
        self._refresh_learning_ui_state(do_update=True)

    def _on_delete_banned_tag(self, phrase: str):
        LearningManager.remove_banned_phrase(phrase)
        self._refresh_learning_ui_state(do_update=True)

    def _on_detector_profile_change(self, e):
        det = self.ext_detector_dropdown.value or "ZeroGPT"
        LearningManager.set_active_detector_profile(det)
        self._refresh_learning_ui_state(do_update=True)

    def _sync_ollama_models_ui(self, engine_info: dict | None = None, do_update: bool = False):
        """Sincroniza el selector de Modelo Local Activo y el switch Modo Duelo con Ollama /api/tags."""
        info = engine_info if isinstance(engine_info, dict) and "installed_models" in engine_info else TextHumanizerEngine.detect_active_engine()
        self._last_ollama_tags_info = info or {}
        installed = [
            TextHumanizerEngine.normalize_ollama_model_name(str(m))
            for m in (info.get("installed_models") or [])
            if str(m).strip()
        ]
        is_online = bool(info.get("online", False) and info.get("level") == 1)
        can_duel = bool(info.get("can_multi_model_duel", False))
        active_model = TextHumanizerEngine.normalize_ollama_model_name(
            str(info.get("model") or LearningManager.get_ollama_model() or "versa-3b-v2")
        )

        if is_online and installed:
            # Priorizar versa-3b-v2, luego versa-3b, luego qwen2.5:3b, y después el resto de /api/tags
            priority = [m for m in ("versa-3b-v2", "versa-3b", "qwen2.5:3b") if m in installed]
            others = [m for m in installed if m not in priority]
            ordered_models = priority + others

            def _fmt_model_label(m_name: str) -> str:
                ml = m_name.lower()
                if ml == "versa-3b-v2" or ml.startswith("versa-3b-v2:"):
                    return f"{m_name} (LoRA VERSA v2)"
                if ml.startswith("versa-3b"):
                    return f"{m_name} (LoRA VERSA)"
                return m_name

            model_opts = [
                ft.DropdownOption(key=m, text=_fmt_model_label(m))
                for m in ordered_models
            ]
            self.ollama_model_dropdown.options = list(model_opts)
            if active_model not in ordered_models:
                active_model = ordered_models[0]
            self.ollama_model_dropdown.value = active_model
            self.ollama_models_status_text.value = f"Ollama /api/tags: {', '.join(ordered_models)}"
            self.ollama_models_status_text.color = (
                SAFE_HUMAN_GREEN if (info.get("has_versa_v2") or info.get("has_versa")) else TEXT_SECONDARY
            )

            # Poblar Contendiente A y Contendiente B con valor por defecto inteligente
            self.duel_contender_a_dropdown.options = [
                ft.DropdownOption(key=m, text=_fmt_model_label(m)) for m in ordered_models
            ]
            self.duel_contender_b_dropdown.options = [
                ft.DropdownOption(key=m, text=_fmt_model_label(m)) for m in ordered_models
            ]
            smart_a, smart_b = TextHumanizerEngine.resolve_smart_duel_defaults(ordered_models)
            saved_a, saved_b = LearningManager.get_duel_contenders()
            contender_a = info.get("duel_contender_a") or (saved_a if saved_a in ordered_models else smart_a)
            contender_b = info.get("duel_contender_b") or (saved_b if saved_b in ordered_models else smart_b)
            if contender_a not in ordered_models:
                contender_a = smart_a
            if contender_b not in ordered_models:
                contender_b = smart_b
            self.duel_contender_a_dropdown.value = contender_a
            self.duel_contender_b_dropdown.value = contender_b
            self.duel_contender_a_dropdown.disabled = not can_duel
            self.duel_contender_b_dropdown.disabled = not can_duel
        else:
            fallback_opts = list(LearningManager.SUPPORTED_OLLAMA_MODELS)
            if active_model not in fallback_opts:
                fallback_opts.insert(0, active_model)
            self.ollama_model_dropdown.options = [
                ft.DropdownOption(key=m, text=m) for m in fallback_opts
            ]
            self.ollama_model_dropdown.value = active_model
            self.ollama_models_status_text.value = "Ollama offline — se muestran modelos preconfigurados."
            self.ollama_models_status_text.color = WARN_AMBER

            self.duel_contender_a_dropdown.options = [
                ft.DropdownOption(key=m, text=m) for m in fallback_opts
            ]
            self.duel_contender_b_dropdown.options = [
                ft.DropdownOption(key=m, text=m) for m in fallback_opts
            ]
            saved_a, saved_b = LearningManager.get_duel_contenders()
            contender_a = saved_a if saved_a in fallback_opts else fallback_opts[0]
            contender_b = saved_b if saved_b in fallback_opts else (fallback_opts[1] if len(fallback_opts) > 1 else fallback_opts[0])
            self.duel_contender_a_dropdown.value = contender_a
            self.duel_contender_b_dropdown.value = contender_b
            self.duel_contender_a_dropdown.disabled = True
            self.duel_contender_b_dropdown.disabled = True

        duel_saved = LearningManager.get_multi_model_duel_enabled()
        self.multi_model_duel_switch.disabled = not can_duel
        self.multi_model_duel_switch.value = bool(duel_saved and can_duel)
        if can_duel:
            self.multi_model_duel_hint.value = (
                f"Modo Duelo listo: el Juez enfrentará {contender_a} (A) vs. {contender_b} (B) en paralelo."
            )
            self.multi_model_duel_hint.color = SAFE_HUMAN_GREEN
        else:
            self.multi_model_duel_hint.value = (
                "No disponible aún (requiere al menos 2 modelos instalados en Ollama /api/tags)."
            )
            self.multi_model_duel_hint.color = TEXT_MUTED

        if do_update:
            try:
                self.app_page.update()
            except Exception:
                pass

    def _on_refresh_ollama_models(self, e):
        info = TextHumanizerEngine.detect_active_engine()
        self._sync_ollama_models_ui(engine_info=info, do_update=True)
        if self.on_engine_change:
            if info.get("online") and info.get("level") == 1:
                if info.get("multi_model_duel") and info.get("duel_models"):
                    dm = info["duel_models"]
                    self.on_engine_change(f"{dm['narracion_a']} vs {dm['narracion_b']} activo")
                else:
                    self.on_engine_change(f"{info.get('model', 'qwen2.5:3b')} activo")
            else:
                self.on_engine_change(f"{info.get('model', 'qwen2.5:3b')} offline")
        found = len(info.get("installed_models") or [])
        self._show_toast(
            f"Modelos Ollama actualizados ({found} detectados)." if info.get("online") else "Ollama no responde en localhost:11434.",
            SAFE_HUMAN_GREEN if info.get("online") else WARN_AMBER,
        )

    def _on_ollama_model_change(self, e):
        model_name = self.ollama_model_dropdown.value or "qwen2.5:3b"
        LearningManager.set_ollama_model(model_name)
        TextHumanizerEngine.invalidate_paragraph_cache()
        c_a = self.duel_contender_a_dropdown.value or "versa-3b-v2"
        c_b = self.duel_contender_b_dropdown.value or "versa-3b"
        if self.on_engine_change:
            if self.multi_model_duel_switch.value and not self.multi_model_duel_switch.disabled:
                self.on_engine_change(f"{c_a} vs {c_b} activo")
            else:
                self.on_engine_change(f"{model_name} activo")
        self._show_toast(f"Modelo Local Activo actualizado a {model_name}.", ACCENT_SLATE)

    def _on_duel_contenders_change(self, e):
        c_a = self.duel_contender_a_dropdown.value or "versa-3b-v2"
        c_b = self.duel_contender_b_dropdown.value or "versa-3b"
        LearningManager.set_duel_contenders(c_a, c_b)
        TextHumanizerEngine.invalidate_paragraph_cache()
        self.multi_model_duel_hint.value = (
            f"Modo Duelo listo: el Juez enfrentará {c_a} (A) vs. {c_b} (B) en paralelo."
        )
        self.multi_model_duel_hint.color = SAFE_HUMAN_GREEN
        if self.on_engine_change and self.multi_model_duel_switch.value and not self.multi_model_duel_switch.disabled:
            self.on_engine_change(f"{c_a} vs {c_b} activo")
        try:
            self.app_page.update()
        except Exception:
            pass
        self._show_toast(f"Contendientes del Modo Duelo actualizados: {c_a} (A) vs. {c_b} (B).", ACCENT_SLATE)

    def _on_toggle_multi_model_duel(self, e):
        enabled = bool(self.multi_model_duel_switch.value)
        LearningManager.set_multi_model_duel_enabled(enabled)
        TextHumanizerEngine.invalidate_paragraph_cache()
        active_m = self.ollama_model_dropdown.value or LearningManager.get_ollama_model() or "qwen2.5:3b"
        c_a = self.duel_contender_a_dropdown.value or "versa-3b-v2"
        c_b = self.duel_contender_b_dropdown.value or "versa-3b"
        if enabled:
            LearningManager.set_duel_contenders(c_a, c_b)
        if self.on_engine_change:
            self.on_engine_change(f"{c_a} vs {c_b} activo" if enabled else f"{active_m} activo")
        self._show_toast(
            f"Modo Duelo Multi-Modelo activado (A: {c_a} vs. B: {c_b})."
            if enabled
            else f"Modo Duelo desactivado. Usando modelo único: {active_m}.",
            SAFE_HUMAN_GREEN if enabled else ACCENT_SLATE,
        )

    def _on_build_lora_dataset_click(self, e):
        self.build_lora_dataset_btn.disabled = True
        self.lora_dataset_status_text.value = "Generando lora_training/dataset_versa.jsonl con Ollama local..."
        self.lora_dataset_status_text.color = WARN_AMBER
        try:
            self.app_page.update()
        except Exception:
            pass

        def _worker():
            try:
                import importlib.util
                repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
                script_path = os.path.join(repo_root, "lora_training", "build_dataset.py")
                spec = importlib.util.spec_from_file_location("versa_lora_build_dataset", script_path)
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)

                def _on_prog(done: int, total: int, msg: str):
                    self.lora_dataset_status_text.value = f"Dataset LoRA v2: {done}/{total} — {msg}"
                    try:
                        self.lora_dataset_status_text.update()
                    except Exception:
                        try:
                            self.app_page.update()
                        except Exception:
                            pass

                summary = mod.build_dataset(progress_callback=_on_prog)
                by_mod = ", ".join(f"{k}: {v}" for k, v in sorted(summary.get("total_pairs_by_modality", {}).items()))
                by_dom = ", ".join(f"{k}: {v}" for k, v in sorted(summary.get("total_pairs_by_domain", {}).items()))
                dom_part = f" | Dominios: {by_dom}" if by_dom else ""
                self.lora_dataset_status_text.value = (
                    f"Listo: {summary.get('total_pairs_final', 0)} pares totales ({by_mod}){dom_part} en lora_training/dataset_versa.jsonl"
                )
                self.lora_dataset_status_text.color = SAFE_HUMAN_GREEN
                self._show_toast("Dataset LoRA (dataset_versa.jsonl) generado correctamente.", SAFE_HUMAN_GREEN)
            except Exception as exc:
                self.lora_dataset_status_text.value = f"Error al generar dataset LoRA: {exc}"
                self.lora_dataset_status_text.color = ALERT_AI_RED
                self._show_toast(f"Error generando dataset LoRA: {exc}", ALERT_AI_RED)
            finally:
                self.build_lora_dataset_btn.disabled = False
                try:
                    self.app_page.update()
                except Exception:
                    pass

        threading.Thread(target=_worker, daemon=True).start()

    def _on_sandbox_quota_change(self, e):
        try:
            q_val = int(self.sandbox_quota_dropdown.value or "5")
            LearningManager.set_daily_sandbox_quota(q_val)
            self._show_toast(f"Cupo diario de Sandbox fijado en {q_val} pruebas.", ACCENT_SLATE)
        except Exception:
            pass

    def _on_toggle_binoculars(self, e):
        enabled = bool(self.binoculars_switch.value)
        LearningManager.set_binoculars_enabled(enabled)
        self._show_toast(
            "Binoculars activado para las próximas evaluaciones." if enabled else "Binoculars desactivado (modo rápido).",
            ACCENT_SLATE,
        )

    def _on_veto_threshold_change(self, e):
        val = float(self.veto_threshold_slider.value or 45.0)
        self.veto_threshold_label.value = f"Umbral de Veto por párrafo: {val:.0f}% IA"
        LearningManager.set_per_paragraph_veto_threshold(val)
        try:
            self.app_page.update()
        except Exception:
            pass

    def _on_toggle_force_idea_inversion(self, e):
        LearningManager.set_force_idea_inversion(bool(self.force_inversion_switch.value))

    def _on_toggle_debug_telemetry(self, e):
        LearningManager.set_debug_telemetry_enabled(bool(self.debug_telemetry_switch.value))

    def _on_save_evaluator_endpoint(self, e):
        url = (self.evaluator_endpoint_field.value or "").strip()
        LearningManager.set_evaluator_endpoint(url)
        self._show_toast("Endpoint de evaluador híbrido guardado.", SAFE_HUMAN_GREEN)

    # =========================================================================
    # GESTOR DEL BANCO DE EJEMPLOS HUMANOS POR MODALIDAD (LABORATORIO)
    # =========================================================================
    def _on_human_bank_filter_change(self, e):
        self._refresh_human_examples_ui(do_update=True)

    def _on_save_human_example(self, e):
        raw_txt = (self.human_bank_text_field.value or "").strip()
        mod_k = self.human_bank_modality_dropdown.value or "estandar"
        fr_k = self.human_bank_framing_dropdown.value or "cualquiera"
        clean_wa = bool(self.human_bank_wa_clean_checkbox.value)

        if not raw_txt:
            self.human_bank_status_text.value = "Pega un fragmento humano o chat antes de guardar."
            self.human_bank_status_text.color = WARN_AMBER
            try:
                self.app_page.update()
            except Exception:
                pass
            return

        if self.editing_human_example_id:
            res = LearningManager.update_human_reference_example(
                example_id=self.editing_human_example_id,
                text=raw_txt,
                modality=mod_k,
                framing=fr_k,
                clean_whatsapp=clean_wa,
            )
            self.editing_human_example_id = None
            self.human_bank_save_btn.content = "Guardar ejemplo"
            self.human_bank_cancel_edit_btn.visible = False
            msg = res.get("message", "Ejemplo actualizado.")
            ok = bool(res.get("updated", False))
        else:
            res = LearningManager.add_human_reference_example(
                text=raw_txt,
                modality=mod_k,
                framing=fr_k,
                clean_whatsapp=clean_wa,
            )
            msg = res.get("message", "Ejemplo guardado.")
            ok = int(res.get("added", 0)) > 0

        if ok:
            self.human_bank_text_field.value = ""
        self.human_bank_status_text.value = msg
        self.human_bank_status_text.color = SAFE_HUMAN_GREEN if ok else WARN_AMBER
        self._refresh_human_examples_ui(do_update=True)
        self._show_toast(msg, SAFE_HUMAN_GREEN if ok else WARN_AMBER)

    def _on_start_edit_human_example(self, example_obj: dict):
        self.editing_human_example_id = str(example_obj.get("id") or "")
        self.human_bank_text_field.value = str(example_obj.get("text") or "")
        self.human_bank_modality_dropdown.value = str(example_obj.get("modality") or "estandar")
        self.human_bank_framing_dropdown.value = str(example_obj.get("framing") or "cualquiera")
        self.human_bank_save_btn.content = "Actualizar ejemplo"
        self.human_bank_cancel_edit_btn.visible = True
        self.human_bank_status_text.value = f"Editando ejemplo {self.editing_human_example_id}..."
        self.human_bank_status_text.color = ACCENT_PRIMARY
        try:
            self.app_page.update()
        except Exception:
            pass

    def _on_cancel_edit_human_example(self, e):
        self.editing_human_example_id = None
        self.human_bank_text_field.value = ""
        self.human_bank_save_btn.content = "Guardar ejemplo"
        self.human_bank_cancel_edit_btn.visible = False
        self.human_bank_status_text.value = "Edición cancelada."
        self.human_bank_status_text.color = TEXT_SECONDARY
        try:
            self.app_page.update()
        except Exception:
            pass

    def _on_delete_human_example(self, example_id: str):
        if self.editing_human_example_id == example_id:
            self._on_cancel_edit_human_example(None)
        if LearningManager.delete_human_reference_example(example_id):
            self._refresh_human_examples_ui(do_update=True)
            self._show_toast("Ejemplo humano eliminado del banco.", WARN_AMBER)

    async def _on_import_human_examples_batch(self, e):
        files = await self.file_picker.pick_files(
            dialog_title="Importar lote de ejemplos humanos o chat de WhatsApp (.txt, .json, .md, .pdf)",
            file_type=ft.FilePickerFileType.CUSTOM,
            allowed_extensions=["txt", "json", "md", "pdf"],
            allow_multiple=True,
        )
        if not files:
            return
        mod_k = self.human_bank_modality_dropdown.value or "estandar"
        fr_k = self.human_bank_framing_dropdown.value or "cualquiera"
        clean_wa = bool(self.human_bank_wa_clean_checkbox.value)
        total_added = 0
        for f_item in files:
            if f_item.path:
                res = await asyncio.to_thread(
                    LearningManager.import_human_reference_batch,
                    f_item.path,
                    mod_k,
                    fr_k,
                    clean_wa,
                )
                total_added += int(res.get("added", 0))
        msg = f"Lote importado: {total_added} ejemplo(s) humano(s) nuevo(s) en {LearningManager.HUMAN_EXAMPLE_MODALITIES.get(mod_k, mod_k)}."
        self.human_bank_status_text.value = msg
        self.human_bank_status_text.color = SAFE_HUMAN_GREEN if total_added > 0 else WARN_AMBER
        self._refresh_human_examples_ui(do_update=True)
        self._show_toast(msg, SAFE_HUMAN_GREEN if total_added > 0 else WARN_AMBER)

    def _refresh_human_examples_ui(self, do_update: bool = True):
        counts = LearningManager.get_human_reference_counts()
        cur_filter = self.human_bank_filter_dropdown.value or "todas"
        self.human_bank_filter_dropdown.options = [
            ft.DropdownOption(key="todas", text=f"Todas ({counts.get('todas', 0)})"),
            *[
                ft.DropdownOption(key=k, text=f"{lbl} ({counts.get(k, 0)})")
                for k, lbl in LearningManager.HUMAN_EXAMPLE_MODALITIES.items()
            ],
        ]
        self.human_bank_filter_dropdown.value = cur_filter

        # Indicador de guía por modalidad (mínimo recomendado, diversidad temática y comportamiento en 0 ejemplos)
        div_report = LearningManager.analyze_human_bank_diversity()
        guide_rows: list[ft.Control] = [
            ft.Text(
                f"Guía de Salud del Banco (mínimo recomendado: {div_report['min_recommended']} ejemplos de temas distintos por modalidad)",
                size=11.5,
                weight=ft.FontWeight.W_600,
                color=TEXT_PRIMARY,
            )
        ]
        for m_info in div_report["modalities"]:
            st = m_info["status"]
            badge_col = SAFE_HUMAN_GREEN if st == "ok" else (WARN_AMBER if st == "low" else TEXT_MUTED)
            icon_name = (
                ft.Icons.CHECK_CIRCLE_ROUNDED
                if st == "ok"
                else (ft.Icons.WARNING_AMBER_ROUNDED if st == "low" else ft.Icons.INFO_OUTLINE_ROUNDED)
            )
            guide_rows.append(
                ft.Row(
                    spacing=8,
                    wrap=True,
                    vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    controls=[
                        ft.Icon(icon_name, size=14, color=badge_col),
                        ft.Text(
                            f"{m_info['label']}: {m_info['count']}/{m_info['min_recommended']}",
                            size=11.5,
                            weight=ft.FontWeight.W_600,
                            color=badge_col,
                        ),
                        ft.Text(
                            f"— {m_info['diversity_message']}",
                            size=11,
                            color=TEXT_SECONDARY,
                        ),
                    ],
                )
            )
        guide_rows.append(
            ft.Text(
                div_report["zero_examples_behavior"],
                size=10.8,
                italic=True,
                color=TEXT_MUTED,
            )
        )
        self.human_bank_guide_col.controls = [
            ft.Container(
                bgcolor=BG_INPUT,
                border=ft.Border.all(1, BORDER_SUBTLE),
                border_radius=8,
                padding=10,
                content=ft.Column(spacing=5, tight=True, controls=guide_rows),
            )
        ]

        all_items = LearningManager.load_human_reference_examples()
        shown = [it for it in all_items if cur_filter == "todas" or it.get("modality") == cur_filter]

        self.human_bank_list_col.controls.clear()
        if not shown:
            self.human_bank_list_col.controls.append(
                ft.Text(
                    "No hay ejemplos humanos guardados en esta modalidad.",
                    size=11.5,
                    color=TEXT_MUTED,
                )
            )
        else:
            for it in shown[:30]:
                ex_id = str(it.get("id", ""))
                mod_lbl = LearningManager.HUMAN_EXAMPLE_MODALITIES.get(it.get("modality", "estandar"), it.get("modality", ""))
                fr_lbl = LearningManager.HUMAN_EXAMPLE_FRAMINGS.get(it.get("framing", "cualquiera"), "Cualquiera")
                w_cnt = int(it.get("word_count", len(str(it.get("text", "")).split())))
                txt_snip = str(it.get("text", ""))
                preview = txt_snip[:200] + ("..." if len(txt_snip) > 200 else "")
                self.human_bank_list_col.controls.append(
                    ft.Container(
                        bgcolor=BG_INPUT,
                        border=ft.Border.all(1, BORDER_SUBTLE),
                        border_radius=8,
                        padding=10,
                        content=ft.Column(
                            spacing=6,
                            tight=True,
                            controls=[
                                ft.Row(
                                    alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                                    wrap=True,
                                    vertical_alignment=ft.CrossAxisAlignment.CENTER,
                                    controls=[
                                        ft.Row(
                                            spacing=6,
                                            wrap=True,
                                            controls=[
                                                ft.Container(
                                                    bgcolor=BG_CARD,
                                                    border=ft.Border.all(1, ACCENT_SLATE),
                                                    border_radius=6,
                                                    padding=ft.Padding.symmetric(horizontal=7, vertical=2),
                                                    content=ft.Text(mod_lbl, size=10.5, weight=ft.FontWeight.W_600, color=TEXT_PRIMARY),
                                                ),
                                                ft.Container(
                                                    bgcolor=BG_CARD,
                                                    border=ft.Border.all(1, BORDER_SUBTLE),
                                                    border_radius=6,
                                                    padding=ft.Padding.symmetric(horizontal=7, vertical=2),
                                                    content=ft.Text(f"{fr_lbl} | {w_cnt} pal.", size=10.5, color=TEXT_SECONDARY),
                                                ),
                                            ],
                                        ),
                                        ft.Row(
                                            spacing=4,
                                            tight=True,
                                            controls=[
                                                ft.TextButton(
                                                    content="Editar",
                                                    on_click=lambda _, obj=dict(it): self._on_start_edit_human_example(obj),
                                                ),
                                                ft.TextButton(
                                                    content="Eliminar",
                                                    on_click=lambda _, eid=ex_id: self._on_delete_human_example(eid),
                                                ),
                                            ],
                                        ),
                                    ],
                                ),
                                ft.Text(preview, size=11.5, color=TEXT_PRIMARY),
                            ],
                        ),
                    )
                )
        if do_update:
            try:
                self.app_page.update()
            except Exception:
                pass

    # =========================================================================
    # REFRESCO DE ESTADO DE APRENDIZAJE (AUDITORÍA + LABORATORIO)
    # =========================================================================
    def _refresh_learning_ui_state(self, state_override: dict | None = None, do_update: bool = True):
        state = state_override if isinstance(state_override, dict) else LearningManager.load_data()
        acc_pts = int(state.get("ai_accuracy_points", 100))
        qual_pts = int(state.get("humanization_quality_points", 100))
        tier = state.get("current_tier", LearningManager.get_evolution_tier(acc_pts))
        params = state.get("learned_parameters", {})

        # Notificar a barra superior de AppShell
        if self.on_learning_updated:
            try:
                self.on_learning_updated(acc_pts, tier, quality_points=qual_pts)
            except TypeError:
                self.on_learning_updated(acc_pts, tier)

        # Doble puntaje en Vista Auditoría
        self.accuracy_points_val.value = f"{acc_pts} pts"
        self.accuracy_points_val.color = tier_color(tier.get("tier_id", "estandar"))
        self.accuracy_stats_text.value = (
            f"Aciertos (<5%): {int(state.get('exact_hits_count', 0))} | "
            f"Neutros: {int(state.get('neutral_zone_count', 0))} | "
            f"Penalizaciones: {int(state.get('penalties_count', 0))}"
        )

        self.quality_points_val.value = f"{qual_pts} pts"
        self.quality_points_val.color = SAFE_HUMAN_GREEN if qual_pts >= 90 else (WARN_AMBER if qual_pts >= 70 else ALERT_AI_RED)
        self.quality_stats_text.value = (
            f"Aprobados <=45%: {int(state.get('quality_hits_count', 0))} | "
            f"Zona media: {int(state.get('quality_neutral_count', 0))} | "
            f"Rechazados >45%: {int(state.get('quality_penalties_count', 0))}"
        )

        self.ext_detector_dropdown.value = str(state.get("active_detector_profile", "ZeroGPT"))

        # Controles de Motor & Debug
        saved_model = str(state.get("ollama_model", "qwen2.5:3b"))
        existing_keys = [opt.key for opt in (self.ollama_model_dropdown.options or [])]
        if saved_model in existing_keys:
            self.ollama_model_dropdown.value = saved_model
        can_duel_now = bool(self._last_ollama_tags_info.get("can_multi_model_duel", False))
        self.multi_model_duel_switch.disabled = not can_duel_now
        self.multi_model_duel_switch.value = bool(state.get("multi_model_duel_enabled", False) and can_duel_now)
        self.binoculars_switch.value = bool(state.get("binoculars_enabled", False))
        veto_v = min(45.0, max(25.0, float(params.get("per_paragraph_veto_threshold", 45.0))))
        self.veto_threshold_slider.value = veto_v
        self.veto_threshold_label.value = f"Umbral de Veto por párrafo: {veto_v:.0f}% IA"
        self.force_inversion_switch.value = bool(params.get("force_idea_inversion", False))
        self.debug_telemetry_switch.value = bool(state.get("debug_telemetry_enabled", False))
        self.evaluator_endpoint_field.value = str(state.get("evaluator_endpoint_url", ""))

        quota = state.get("sandbox_daily_quota") or {}
        q_max = str(int(quota.get("max_daily_tests", 5)))
        if q_max in ("3", "5", "8", "10"):
            self.sandbox_quota_dropdown.value = q_max

        # Estado de Base Vectorial con rules_hash
        try:
            v_stats = LocalRulesVectorStore.get_store_stats(state=state)
            r_hash = str(v_stats.get("rules_hash") or "")[:10]
            self.vector_db_status_text.value = (
                f"Vector DB NumPy: {v_stats.get('total_rules', 0)} reglas | dim {v_stats.get('vector_dim', 256)}"
                + (f" | hash {r_hash}" if r_hash else "")
            )
        except Exception:
            self.vector_db_status_text.value = "Vector DB NumPy activa"

        # Tabla cuantitativa de mejoras aprobadas (Punto 9)
        self.approved_improvements_col.controls.clear()
        improvements = state.get("approved_rules_improvements") or []
        if not improvements:
            self.approved_improvements_col.controls.append(
                ft.Text(
                    "Aún no hay reglas promovidas con delta cuantitativo registrado.",
                    size=11.5,
                    color=TEXT_MUTED,
                )
            )
        else:
            for imp in improvements[:8]:
                rep = str(imp.get("report") or "")
                before_ai = float(imp.get("ai_before_pct", 0.0))
                after_ai = float(imp.get("ai_after_pct", 0.0))
                delta_val = float(imp.get("delta_ai_pct", after_ai - before_ai))
                tag_name = str(imp.get("tag") or imp.get("rule_id") or "Regla")
                if not rep:
                    rep = f"Regla aprobada [{tag_name}]: pasó de {before_ai:.1f}% IA a {after_ai:.1f}% IA ({delta_val:+.1f}% mejora)."
                self.approved_improvements_col.controls.append(
                    ft.Container(
                        bgcolor=BG_INPUT,
                        border=ft.Border.all(1, BORDER_SUBTLE),
                        border_radius=8,
                        padding=ft.Padding.symmetric(horizontal=10, vertical=7),
                        content=ft.Row(
                            alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                            wrap=True,
                            controls=[
                                ft.Text(rep, size=11.5, color=TEXT_PRIMARY),
                                ft.Container(
                                    bgcolor=SAFE_HUMAN_BG,
                                    border=ft.Border.all(1, SAFE_HUMAN_GREEN),
                                    border_radius=8,
                                    padding=ft.Padding.symmetric(horizontal=8, vertical=2),
                                    content=ft.Text(f"{delta_val:+.1f}% IA", size=10.5, weight=ft.FontWeight.BOLD, color=SAFE_HUMAN_GREEN),
                                ),
                            ],
                        ),
                    )
                )

        # Cola de revisión humana y reglas en Sandbox A/B
        self.human_review_col.controls.clear()
        self.sandbox_rules_col.controls.clear()
        sandbox_rules = state.get("sandbox_rules") or []
        pending_rev = [r for r in sandbox_rules if r.get("status") == "pendiente_revision_humana"]
        active_sbx = [r for r in sandbox_rules if r.get("status") == "en_sandbox"]

        if not pending_rev:
            self.human_review_col.controls.append(
                ft.Text("No hay reglas pendientes de revisión humana.", size=11.5, color=TEXT_MUTED)
            )
        else:
            for r in pending_rev:
                rid = str(r.get("id", ""))
                self.human_review_col.controls.append(
                    ft.Container(
                        bgcolor=BG_INPUT,
                        border=ft.Border.all(1, WARN_AMBER),
                        border_radius=8,
                        padding=10,
                        content=ft.Row(
                            alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                            wrap=True,
                            controls=[
                                ft.Column(
                                    spacing=2,
                                    controls=[
                                        ft.Text(str(r.get("tag", rid)), size=12, weight=ft.FontWeight.W_600, color=TEXT_PRIMARY),
                                        ft.Text(str(r.get("rule", "")), size=11, color=TEXT_SECONDARY),
                                    ],
                                ),
                                ft.Row(
                                    spacing=6,
                                    controls=[
                                        ft.OutlinedButton(content="Aprobar", on_click=lambda _, i=rid: self._on_approve_human_review(i)),
                                        ft.TextButton(content="Descartar", on_click=lambda _, i=rid: self._on_discard_human_review(i)),
                                    ],
                                ),
                            ],
                        ),
                    )
                )

        if not active_sbx:
            self.sandbox_rules_col.controls.append(
                ft.Text("No hay reglas activas en Sandbox A/B.", size=11.5, color=TEXT_MUTED)
            )
        else:
            for r in active_sbx:
                rid = str(r.get("id", ""))
                comp = int(r.get("trials_completed", 0))
                req = int(r.get("trials_required", 3))
                self.sandbox_rules_col.controls.append(
                    ft.Container(
                        bgcolor=BG_INPUT,
                        border=ft.Border.all(1, BORDER_SUBTLE),
                        border_radius=8,
                        padding=10,
                        content=ft.Row(
                            alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                            wrap=True,
                            controls=[
                                ft.Column(
                                    spacing=2,
                                    controls=[
                                        ft.Text(f"{r.get('tag', rid)} ({comp}/{req} pruebas)", size=12, weight=ft.FontWeight.W_600, color=TEXT_PRIMARY),
                                        ft.Text(str(r.get("verdict_note", r.get("rule", ""))), size=11, color=TEXT_SECONDARY),
                                    ],
                                ),
                                ft.Row(
                                    spacing=6,
                                    controls=[
                                        ft.OutlinedButton(
                                            content="Simular éxito",
                                            on_click=lambda _, i=rid: self._on_simulate_sandbox_trial(i, 82.0),
                                        ),
                                        ft.TextButton(
                                            content="Simular fallo",
                                            on_click=lambda _, i=rid: self._on_simulate_sandbox_trial(i, 38.0),
                                        ),
                                    ],
                                ),
                            ],
                        ),
                    )
                )

        # Reglas Positivas, Negativas y Muletillas (wrap=True para evitar recortes)
        self.positive_rules_wrap.controls = [
            self._make_deletable_pill(str(r.get("tag", r.get("id", ""))), SAFE_HUMAN_GREEN, lambda _, k=str(r.get("id", "")): self._on_delete_rule_tag(k))
            for r in (state.get("reglas_positivas") or [])[:8]
        ]
        self.negative_rules_wrap.controls = [
            self._make_deletable_pill(str(r.get("tag", r.get("id", ""))), ALERT_AI_RED, lambda _, k=str(r.get("id", "")): self._on_delete_rule_tag(k))
            for r in (state.get("reglas_negativas") or [])[:8]
        ]
        banned_list = state.get("banned_custom_phrases") or []
        self.banned_phrases_wrap.controls = (
            [
                self._make_deletable_pill(str(bp), WARN_AMBER, lambda _, p=str(bp): self._on_delete_banned_tag(p))
                for bp in banned_list[:14]
            ]
            if banned_list
            else [ft.Text("Sin muletillas personalizadas.", size=11, color=TEXT_MUTED)]
        )

        # Benchmark y Versiones/Rollback
        try:
            bench_data = LearningManager.load_benchmark_data()
            last_b = bench_data.get("last_result")
            self.benchmark_details_col.controls.clear()
            if last_b:
                self.benchmark_summary_text.value = str(last_b.get("summary_badge", "Benchmark registrado."))
                for tr in (last_b.get("per_text_results") or []):
                    t_ai = float(tr.get("ai_probability", 0.0))
                    self.benchmark_details_col.controls.append(
                        ft.Row(
                            alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                            controls=[
                                ft.Text(f"{tr.get('title', 'Texto')} ({tr.get('text_type', '')})", size=11.5, color=TEXT_PRIMARY),
                                ft.Text(f"{t_ai:.1f}% IA", size=11.5, weight=ft.FontWeight.W_600, color=score_color(t_ai)),
                            ],
                        )
                    )
        except Exception:
            pass

        self.versions_rollback_col.controls.clear()
        for ver in (state.get("historial_versiones") or [])[:6]:
            vid = str(ver.get("version_id", "v1.0"))
            is_active = ver.get("status") == "activa"
            self.versions_rollback_col.controls.append(
                ft.Container(
                    bgcolor=BG_INPUT,
                    border=ft.Border.all(1, SAFE_HUMAN_GREEN if is_active else BORDER_SUBTLE),
                    border_radius=8,
                    padding=10,
                    content=ft.Row(
                        alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                        wrap=True,
                        controls=[
                            ft.Column(
                                spacing=2,
                                controls=[
                                    ft.Text(
                                        f"{vid} — {ver.get('promoted_rule_tag', '')} ({'Activa' if is_active else ver.get('status', '')})",
                                        size=12,
                                        weight=ft.FontWeight.W_600,
                                        color=TEXT_PRIMARY,
                                    ),
                                    ft.Text(str(ver.get("timestamp", "")), size=10.5, color=TEXT_MUTED),
                                ],
                            ),
                            ft.OutlinedButton(
                                content="Restaurar",
                                disabled=is_active,
                                on_click=lambda _, v=vid: self._on_manual_rollback(v),
                            ),
                        ],
                    ),
                )
            )

        # Sesgos por Detector + Historial de Calibración
        self.detector_profiles_col.controls.clear()
        active_det = str(state.get("active_detector_profile", "ZeroGPT"))
        for d_name, d_cfg in (state.get("detector_calibration_profiles") or {}).items():
            is_cur = d_name == active_det
            self.detector_profiles_col.controls.append(
                ft.Container(
                    bgcolor=BG_INPUT,
                    border=ft.Border.all(1, ACCENT_PRIMARY if is_cur else BORDER_SUBTLE),
                    border_radius=8,
                    padding=ft.Padding.symmetric(horizontal=12, vertical=8),
                    content=ft.Row(
                        alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                        wrap=True,
                        controls=[
                            ft.Text(
                                f"{d_name}{' (Activo)' if is_cur else ''}",
                                size=12,
                                weight=ft.FontWeight.W_600,
                                color=TEXT_PRIMARY,
                            ),
                            ft.Text(
                                f"Sesgo IA: {float(d_cfg.get('detector_calibration_bias', 0.0)):+.1f} | "
                                f"Incierto: {float(d_cfg.get('uncertain_calibration_bias', 0.0)):+.1f} | "
                                f"Pruebas: {int(d_cfg.get('tests_count', 0))}",
                                size=11.5,
                                color=TEXT_SECONDARY,
                            ),
                        ],
                    ),
                )
            )

        self.calibration_history_col.controls.clear()
        hist_fb = state.get("feedback_history") or []
        if not hist_fb:
            self.calibration_history_col.controls.append(
                ft.Text("Aún no hay calibraciones registradas.", size=11.5, color=TEXT_MUTED)
            )
        else:
            for hf in hist_fb[:6]:
                self.calibration_history_col.controls.append(
                    ft.Text(
                        f"{hf.get('timestamp', '')} | {hf.get('detector_name', 'Detector')}: "
                        f"Real {float(hf.get('real_external_ai', 0)):.1f}% vs Est {float(hf.get('estimated_ai', 0)):.1f}% "
                        f"| Precisión {int(hf.get('delta_points', 0)):+d} pts | Calidad {int(hf.get('quality_delta_points', 0)):+d} pts",
                        size=11,
                        color=TEXT_SECONDARY,
                    )
                )

        # Refrescar Banco de Ejemplos Humanos por Modalidad
        self._refresh_human_examples_ui(do_update=False)

        if do_update:
            try:
                self.app_page.update()
            except Exception:
                pass

    @staticmethod
    def _make_deletable_pill(label: str, color: str, on_delete) -> ft.Container:
        return ft.Container(
            bgcolor=BG_INPUT,
            border=ft.Border.all(1, color),
            border_radius=12,
            padding=ft.Padding.only(left=9, right=4, top=2, bottom=2),
            content=ft.Row(
                spacing=4,
                tight=True,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                controls=[
                    ft.Text(label, size=11, color=TEXT_PRIMARY),
                    ft.IconButton(
                        icon=ft.Icons.CLOSE_ROUNDED,
                        icon_size=13,
                        icon_color=color,
                        padding=0,
                        width=20,
                        height=20,
                        on_click=on_delete,
                    ),
                ],
            ),
        )
