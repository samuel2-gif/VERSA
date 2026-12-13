import asyncio
import os
import shutil
import subprocess
import sys
import threading
import time
import requests
import flet as ft
from core import (
    TextHumanizerEngine,
    HistoryManager,
    LearningManager,
    SpacyNLPGuard,
)
from core.vector_rules_store import LocalRulesVectorStore
from .theme import (
    MOBILE_BREAKPOINT,
    BORDER_RADIUS,
    BG_MAIN,
    BG_PANEL,
    BG_CARD,
    BG_ELEVATED,
    BG_INPUT,
    BORDER_SUBTLE,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    TEXT_MUTED,
    ACCENT_PRIMARY,
    ACCENT_BRIGHT,
    ACCENT_EMERALD_SOFT,
    ACCENT_SLATE,
    SAFE_HUMAN_GREEN,
    WARN_AMBER,
    ALERT_AI_RED,
    tier_color,
)
from .dashboard_view import DashboardView
from .text_view import TextHumanizerView
from .image_view import ImageHumanizerView
from .pdf_view import PDFHumanizerView


class AppShell(ft.Container):
    """
    Contenedor principal de VERSA (Versa Prose Processor):
    - Identidad de marca VERSA con logotipo vectorial V + pluma (#E86A33 y azul-grisáceo).
    - Arranque diferido (Lazy Startup): pinta la ventana de inmediato y ejecuta en segundo plano
      la carga de base vectorial (con rules_hash), verificación de Ollama y recursos auxiliares.
    - Navegación única lateral (PC) o inferior (móvil): Texto, Auditoría, Laboratorio + módulos
      pausados (Color, Imagen, PDF / Canva) con etiqueta discreta "Próximamente".
    - Modo Pantalla Completa (botón dedicado + tecla F11) y atajo Ctrl+Enter para analizar.
    """

    def __init__(self, page: ft.Page, sample_image_path: str):
        super().__init__(expand=True, bgcolor=BG_MAIN)
        self.app_page = page
        self._raw_sample_image_path = sample_image_path
        self.sample_image_path = sample_image_path
        self.sample_pdf_path = os.path.join(
            os.path.dirname(sample_image_path),
            "muestra_canva_ia.pdf",
        )
        self.current_index = 0
        self.simulated_mobile = False
        self._last_is_mobile: bool | None = None
        self.is_fullscreen = False
        self.engine_ready = False
        self._reconnecting_ollama = False
        self._reconnect_lock = threading.Lock()
        self._nav_token: int = 0
        self._last_nav_click_ts: float = 0.0

        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.brand_mark_path = os.path.join(base_dir, "assets", "brand", "versa_mark_64.png")

        self.file_picker = ft.FilePicker()
        try:
            self.app_page.services.append(self.file_picker)
        except Exception:
            pass

        # Semáforo único de Ollama en la barra superior (arranca en "Iniciando motor...")
        self.engine_status_dot = ft.Container(
            width=8,
            height=8,
            border_radius=4,
            bgcolor=WARN_AMBER,
        )
        self.engine_badge_text = ft.Text(
            "Iniciando motor...",
            size=11.5,
            weight=ft.FontWeight.W_500,
            color=TEXT_PRIMARY,
        )
        self.engine_status_pill = ft.Container(
            bgcolor=BG_CARD,
            border=ft.Border.all(1, BORDER_SUBTLE),
            border_radius=16,
            padding=ft.Padding.symmetric(horizontal=11, vertical=5),
            tooltip="Clic para reconectar Ollama",
            ink=True,
            on_click=self._on_reconnect_ollama_click,
            content=ft.Row(
                spacing=7,
                tight=True,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                controls=[
                    self.engine_status_dot,
                    self.engine_badge_text,
                ],
            ),
        )

        # Indicador único y discreto de calibración/calidad (sin badges duplicados de MODO CRÍTICO)
        self.top_points_text = ft.Text(
            "Precisión: -- | Calidad: --",
            size=11,
            weight=ft.FontWeight.W_500,
            color=TEXT_SECONDARY,
        )
        self.top_points_dot = ft.Container(
            width=7,
            height=7,
            border_radius=4,
            bgcolor=ACCENT_SLATE,
        )
        self.top_points_pill = ft.Container(
            bgcolor=BG_CARD,
            border=ft.Border.all(1, BORDER_SUBTLE),
            border_radius=16,
            padding=ft.Padding.symmetric(horizontal=10, vertical=5),
            tooltip="Puntajes independientes: Precisión del Medidor y Calidad de Humanización",
            content=ft.Row(
                spacing=6,
                tight=True,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                controls=[
                    self.top_points_dot,
                    self.top_points_text,
                ],
            ),
        )

        # Vista principal de Texto (contiene las sub-vistas: editor, auditoria, laboratorio)
        self.text_view = TextHumanizerView(
            self.app_page,
            self.file_picker,
            on_engine_change=self.update_engine_badge,
            on_learning_updated=self.update_points_badge,
            lazy_init=True,
        )
        self.text_view.visible = False
        self.text_view.opacity = 0.0

        # Dashboard central (vista inicial por defecto: índice 0)
        self.dashboard_view = DashboardView(
            self.app_page,
            on_navigate=lambda idx: self._request_tab_switch(int(idx), immediate=False),
            engine_status_provider=lambda: (self.engine_badge_text.value, self.engine_status_dot.bgcolor),
        )
        self.dashboard_view.visible = True
        self.dashboard_view.opacity = 1.0

        # Vistas secundarias en modo diferido + caché persistente en ft.Stack (cero reconstrucciones)
        # Mapa atómico de destinos: 0=Inicio, 1=Texto, 2=PDF, 3=Imagen, 4=Auditoría, 5=Configuración
        self._image_view = None
        self._pdf_view = None
        self._heavy_tabs: set[int] = {2, 5}
        self._view_cache: dict[int, ft.Control] = {
            0: self.dashboard_view,
            1: self.text_view,
            4: self.text_view,
        }
        self._skeleton_label = ft.Text(
            "Cargando módulo...",
            size=12.5,
            weight=ft.FontWeight.W_500,
            color=TEXT_SECONDARY,
        )
        self._skeleton_overlay = ft.Container(
            expand=True,
            bgcolor=BG_MAIN,
            visible=False,
            opacity=0.0,
            animate_opacity=ft.Animation(180, ft.AnimationCurve.EASE_OUT),
            alignment=ft.Alignment(0, 0),
            content=ft.Column(
                spacing=12,
                tight=True,
                horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                controls=[
                    ft.ProgressRing(width=34, height=34, stroke_width=3.0, color=ACCENT_PRIMARY),
                    self._skeleton_label,
                ],
            ),
        )
        self.view_stack = ft.Stack(
            expand=True,
            controls=[
                self.dashboard_view,
                self.text_view,
                self._skeleton_overlay,
            ],
        )
        self.active_view_holder = ft.Container(expand=True, content=self.view_stack)

        # Sidebar lateral colapsable Dark Emerald (PC: 220 px expandido / 68 px colapsado)
        self.sidebar_collapsed: bool = False
        self._nav_specs = [
            (0, "Inicio", ft.Icons.DASHBOARD_OUTLINED, ft.Icons.DASHBOARD_ROUNDED),
            (1, "Texto", ft.Icons.EDIT_NOTE_OUTLINED, ft.Icons.EDIT_NOTE_ROUNDED),
            (2, "PDF", ft.Icons.PICTURE_AS_PDF_OUTLINED, ft.Icons.PICTURE_AS_PDF_ROUNDED),
            (3, "Imagen", ft.Icons.IMAGE_OUTLINED, ft.Icons.IMAGE_ROUNDED),
            (4, "Auditoría", ft.Icons.FACT_CHECK_OUTLINED, ft.Icons.FACT_CHECK_ROUNDED),
            (5, "Configuración", ft.Icons.SETTINGS_OUTLINED, ft.Icons.SETTINGS_ROUNDED),
        ]
        self._sidebar_items: list[dict] = []
        self.sidebar_toggle_btn = ft.IconButton(
            icon=ft.Icons.MENU_OPEN_ROUNDED,
            icon_size=19,
            icon_color=TEXT_SECONDARY,
            tooltip="Colapsar barra lateral",
            on_click=self._on_toggle_sidebar_click,
        )
        self.sidebar_header_label = ft.Text(
            "NAVEGACIÓN",
            size=10.5,
            weight=ft.FontWeight.W_700,
            color=TEXT_MUTED,
        )
        sidebar_nav_controls = [self._create_sidebar_item(*spec) for spec in self._nav_specs]
        self.sidebar_container = ft.Container(
            width=220,
            bgcolor=BG_PANEL,
            border=ft.Border.only(right=ft.BorderSide(1, BORDER_SUBTLE)),
            padding=ft.Padding.symmetric(horizontal=10, vertical=10),
            animate=ft.Animation(200, ft.AnimationCurve.EASE_OUT),
            content=ft.Column(
                expand=True,
                spacing=4,
                controls=[
                    ft.Row(
                        alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                        controls=[
                            self.sidebar_header_label,
                            self.sidebar_toggle_btn,
                        ],
                    ),
                    ft.Divider(height=8, color=BORDER_SUBTLE),
                    *sidebar_nav_controls,
                ],
            ),
        )
        self.rail_wrapper = self.sidebar_container
        self._sync_sidebar_selection(0, do_update=False)

        self.nav_bar = ft.NavigationBar(
            selected_index=0,
            bgcolor=BG_PANEL,
            indicator_color=ACCENT_EMERALD_SOFT,
            on_change=self._on_nav_change,
            visible=False,
            destinations=[
                ft.NavigationBarDestination(
                    icon=ft.Icons.DASHBOARD_OUTLINED,
                    selected_icon=ft.Icons.DASHBOARD_ROUNDED,
                    label="Inicio",
                ),
                ft.NavigationBarDestination(
                    icon=ft.Icons.EDIT_NOTE_OUTLINED,
                    selected_icon=ft.Icons.EDIT_NOTE_ROUNDED,
                    label="Texto",
                ),
                ft.NavigationBarDestination(
                    icon=ft.Icons.PICTURE_AS_PDF_OUTLINED,
                    selected_icon=ft.Icons.PICTURE_AS_PDF_ROUNDED,
                    label="PDF",
                ),
                ft.NavigationBarDestination(
                    icon=ft.Icons.IMAGE_OUTLINED,
                    selected_icon=ft.Icons.IMAGE_ROUNDED,
                    label="Imagen",
                ),
                ft.NavigationBarDestination(
                    icon=ft.Icons.FACT_CHECK_OUTLINED,
                    selected_icon=ft.Icons.FACT_CHECK_ROUNDED,
                    label="Auditoría",
                ),
                ft.NavigationBarDestination(
                    icon=ft.Icons.SETTINGS_OUTLINED,
                    selected_icon=ft.Icons.SETTINGS_ROUNDED,
                    label="Config",
                ),
            ],
        )

        self.history_btn = ft.IconButton(
            icon=ft.Icons.HISTORY_ROUNDED,
            icon_size=18,
            icon_color=TEXT_SECONDARY,
            tooltip="Historial local (últimas 15 humanizaciones)",
            on_click=self._open_history_dialog,
        )

        self.fullscreen_btn = ft.IconButton(
            icon=ft.Icons.FULLSCREEN_ROUNDED,
            icon_size=19,
            icon_color=TEXT_SECONDARY,
            tooltip="Pantalla completa (F11)",
            on_click=self._toggle_fullscreen,
        )

        self.toggle_mobile_btn = ft.IconButton(
            icon=ft.Icons.PHONE_ANDROID_ROUNDED,
            icon_size=18,
            icon_color=TEXT_SECONDARY,
            tooltip="Alternar vista móvil / escritorio",
            on_click=self._toggle_mobile_preview,
        )

        self._build_shell()
        self.app_page.on_resize = self._on_page_resize
        self.app_page.on_keyboard_event = self._on_keyboard_event
        self.sync_responsive_mode()

        # v10.39: Arranque diferido sincronizado con el ciclo de vida de montaje en el loop de UI de Flet
        self._startup_started = False
        self._startup_applied = False
        self._startup_payload: tuple[dict, dict] | None = None

    def did_mount(self):
        """Se ejecuta automáticamente cuando AppShell queda montado en la página Flet."""
        if self.engine_ready and self._startup_payload is not None and not self._startup_applied:
            engine_info, state = self._startup_payload
            self._apply_startup_result_on_ui(engine_info, state)
            return
        self.ensure_lazy_startup()

    def ensure_lazy_startup(self):
        """Dispara exactamente una vez la inicialización diferida en el event loop de Flet."""
        if self._startup_started:
            if self.engine_ready and self._startup_payload is not None and not self._startup_applied:
                engine_info, state = self._startup_payload
                self._apply_startup_result_on_ui(engine_info, state)
            return
        self._startup_started = True
        try:
            self.app_page.run_task(self._run_lazy_startup_async)
        except Exception:
            threading.Thread(target=self._run_lazy_startup, daemon=True).start()

    @staticmethod
    def _query_ollama_tags(timeout_sec: float = 2.5) -> list[str]:
        try:
            r = requests.get("http://127.0.0.1:11434/api/tags", timeout=timeout_sec)
            if r.status_code == 200:
                models = (r.json() or {}).get("models") or []
                return [str(m.get("name") or "").strip() for m in models if str(m.get("name") or "").strip()]
        except Exception:
            pass
        return []

    @staticmethod
    def _find_ollama_executable() -> str | None:
        exe = shutil.which("ollama")
        if exe:
            return exe
        if sys.platform.startswith("win"):
            local_app = os.environ.get("LOCALAPPDATA", "")
            cand = os.path.join(local_app, "Programs", "Ollama", "ollama.exe")
            if cand and os.path.exists(cand):
                return cand
        return None

    def _probe_and_boot_ollama(self) -> dict:
        """
        v10.62: Consulta `/api/tags` una sola vez vía `127.0.0.1` (sin doble latencia IPv6 de `localhost`).
        Si no responde, intenta iniciar `ollama serve` sin ventana, reintenta y persiste el modelo
        fallback válido mediante `LearningManager.set_ollama_model()`.
        """
        tags_info = TextHumanizerEngine.list_installed_ollama_models(timeout=1.5)
        installed_models = list(tags_info.get("raw_models") or [])
        if not tags_info.get("online", False) or not installed_models:
            ollama_exe = self._find_ollama_executable()
            if ollama_exe:
                try:
                    creation_flags = 0x08000000 if sys.platform.startswith("win") else 0  # CREATE_NO_WINDOW
                    subprocess.Popen(
                        [ollama_exe, "serve"],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        creationflags=creation_flags,
                    )
                except Exception:
                    pass
            time.sleep(1.5)
            tags_info = TextHumanizerEngine.list_installed_ollama_models(timeout=2.5)
            installed_models = list(tags_info.get("raw_models") or [])

        engine_info = TextHumanizerEngine.detect_active_engine(tags_info=tags_info)
        if installed_models and not bool(engine_info.get("online", False)):
            # Seleccionar automáticamente el mejor modelo disponible si el configurado no está instalado
            preferred = None
            for cand_pref in ("versa-3b-v2", "versa-3b", "qwen2.5:3b"):
                for m in installed_models:
                    m_norm = TextHumanizerEngine.normalize_ollama_model_name(m)
                    if m_norm.lower() == cand_pref:
                        preferred = m_norm
                        break
                if preferred:
                    break
            chosen = preferred or TextHumanizerEngine.normalize_ollama_model_name(installed_models[0])
            try:
                LearningManager.set_ollama_model(chosen)
            except Exception:
                pass
            engine_info = {
                **engine_info,
                "level": 1,
                "online": True,
                "model": chosen,
                "badge": f"Motor: Local ({chosen})",
            }
        elif bool(engine_info.get("online", False)):
            # Persistir fallback si detect_active_engine resolvió un modelo instalado distinto al configurado ausente
            cfg_m = str(engine_info.get("configured_model") or "")
            act_m = str(engine_info.get("model") or "")
            if cfg_m and act_m and cfg_m.lower() != act_m.lower():
                try:
                    LearningManager.set_ollama_model(act_m)
                except Exception:
                    pass
        return engine_info

    def _on_reconnect_ollama_click(self, e=None):
        """Re-evalúa Ollama en segundo plano (con guardia anti-reentrancia) y reactiva el botón Analizar."""
        with self._reconnect_lock:
            if self._reconnecting_ollama:
                return
            self._reconnecting_ollama = True

        self.engine_status_dot.bgcolor = WARN_AMBER
        self.engine_badge_text.value = "Reconectando Ollama..."
        try:
            self.dashboard_view.refresh_engine_status("Reconectando Ollama...", WARN_AMBER, do_update=False)
        except Exception:
            pass
        try:
            self.app_page.update()
        except Exception:
            pass

        def _worker():
            try:
                eng_info = self._probe_and_boot_ollama()
                st = LearningManager.load_data()
                self._apply_startup_result_on_ui(eng_info, st)
            except Exception:
                pass
            finally:
                with self._reconnect_lock:
                    self._reconnecting_ollama = False

        threading.Thread(target=_worker, daemon=True).start()

    def _collect_lazy_startup_data(self) -> tuple[dict, dict]:
        """Trabajo bloqueante de arranque (ejecutado fuera del hilo de UI, sin escrituras de muestras en disco)."""
        state = LearningManager.load_data()
        try:
            LocalRulesVectorStore.sync_from_learning_state(state)
        except Exception:
            pass
        try:
            SpacyNLPGuard.warmup()
        except Exception:
            pass

        engine_info = self._probe_and_boot_ollama()
        return engine_info, state

    def _apply_startup_result_on_ui(self, engine_info: dict, state: dict):
        """Aplica el estado listo del motor en el hilo de UI y oculta cualquier overlay de carga."""
        self.engine_ready = True
        self._startup_applied = True
        self._startup_payload = (engine_info, state)
        try:
            self._skeleton_overlay.visible = False
            self._skeleton_overlay.opacity = 0.0
        except Exception:
            pass
        self._apply_engine_status_ui(engine_info)
        self.update_points_badge(
            int(state.get("ai_accuracy_points", 100)),
            state.get("current_tier"),
            quality_points=int(state.get("humanization_quality_points", 100)),
        )
        self.text_view.on_lazy_startup_ready(engine_info, state)
        try:
            self.app_page.update()
        except Exception:
            pass

    async def _run_lazy_startup_async(self):
        """Inicialización pesada en segundo plano con actualización garantizada en el loop de UI de Flet."""
        try:
            engine_info, state = await asyncio.to_thread(self._collect_lazy_startup_data)
            self._apply_startup_result_on_ui(engine_info, state)
        except Exception:
            fallback_engine = {
                "level": 4,
                "badge": "Ollama inactivo (versa-3b-v2)",
                "model": "versa-3b-v2",
                "online": False,
            }
            self._apply_startup_result_on_ui(fallback_engine, LearningManager.default_state())

    def _run_lazy_startup(self):
        """Fallback síncrono en hilo secundario si no hay event loop activo (pruebas headless)."""
        try:
            engine_info, state = self._collect_lazy_startup_data()
            self._apply_startup_result_on_ui(engine_info, state)
        except Exception:
            self.engine_ready = True
            self.engine_badge_text.value = "Motor listo (offline)"
            self.engine_status_dot.bgcolor = WARN_AMBER
            try:
                self._skeleton_overlay.visible = False
                self._skeleton_overlay.opacity = 0.0
                self.text_view.on_lazy_startup_ready(
                    {"level": 4, "badge": "Ollama inactivo (versa-3b-v2)", "model": "versa-3b-v2", "online": False},
                    LearningManager.default_state(),
                )
            except Exception:
                pass
            try:
                self.app_page.update()
            except Exception:
                pass

    def _apply_engine_status_ui(self, engine_info: dict):
        is_online = bool(engine_info.get("online", False))
        model_name = TextHumanizerEngine.normalize_ollama_model_name(
            str(engine_info.get("model", "versa-3b-v2"))
        )
        if is_online and engine_info.get("level") == 1:
            self.engine_badge_text.value = f"{model_name} activo"
            self.engine_status_pill.tooltip = f"Motor local Ollama activo con modelo {model_name}"
            self.engine_status_dot.bgcolor = SAFE_HUMAN_GREEN
        elif is_online:
            self.engine_badge_text.value = f"{model_name} conectado"
            self.engine_status_pill.tooltip = f"Motor remoto conectado ({model_name})"
            self.engine_status_dot.bgcolor = SAFE_HUMAN_GREEN
        else:
            self.engine_badge_text.value = f"Ollama inactivo ({model_name})"
            self.engine_status_pill.tooltip = (
                f"Ollama no está instalado o no está activo en http://127.0.0.1:11434. "
                f"Instala Ollama y ejecuta: ollama pull {model_name}"
            )
            self.engine_status_dot.bgcolor = ALERT_AI_RED
        try:
            self.dashboard_view.refresh_engine_status(
                self.engine_badge_text.value,
                self.engine_status_dot.bgcolor,
                do_update=False,
            )
        except Exception:
            pass
        try:
            self.app_page.update()
        except Exception:
            pass

    def update_engine_badge(self, badge_str: str):
        clean_b = str(badge_str or "").replace("Motor: Local (", "").replace(")", "").replace(":latest", "").strip()
        if " vs " in clean_b:
            clean_b = clean_b.split(" vs ")[0].strip()
        if "offline" in clean_b.lower():
            self.engine_status_dot.bgcolor = ALERT_AI_RED
            self.engine_badge_text.value = clean_b
            self.engine_status_pill.tooltip = f"Motor local sin conexión ({clean_b})"
        else:
            self.engine_status_dot.bgcolor = SAFE_HUMAN_GREEN
            label = f"{clean_b} activo" if "activo" not in clean_b.lower() else clean_b
            self.engine_badge_text.value = label
            self.engine_status_pill.tooltip = f"Motor local Ollama: {label}"
        try:
            self.dashboard_view.refresh_engine_status(
                self.engine_badge_text.value,
                self.engine_status_dot.bgcolor,
                do_update=False,
            )
        except Exception:
            pass
        try:
            self.app_page.update()
        except Exception:
            pass

    def update_points_badge(self, points_val: int, tier: dict | None = None, quality_points: int | None = None):
        """Mantiene compatibilidad con `on_learning_updated` sin mostrar métricas técnicas en la cabecera global."""
        t_obj = tier or LearningManager.get_evolution_tier(points_val)
        col = tier_color(t_obj["tier_id"])
        if quality_points is None:
            try:
                quality_points = int(LearningManager.load_data().get("humanization_quality_points", 100))
            except Exception:
                quality_points = 100
        self.top_points_text.value = f"Precisión: {int(points_val)} pts | Calidad: {int(quality_points)} pts"
        self.top_points_dot.bgcolor = col
        try:
            self.dashboard_view.refresh_recent_activity(do_update=False)
        except Exception:
            pass

    def _create_sidebar_item(self, idx: int, label: str, icon_off, icon_on) -> ft.Container:
        icon_ctrl = ft.Icon(icon_off, size=19, color=TEXT_SECONDARY)
        text_ctrl = ft.Text(label, size=13, weight=ft.FontWeight.W_500, color=TEXT_SECONDARY)
        item_box = ft.Container(
            border_radius=10,
            padding=ft.Padding.symmetric(horizontal=11, vertical=9),
            tooltip=label,
            ink=True,
            on_click=lambda _, target_i=idx: self._request_tab_switch(target_i, immediate=False),
            content=ft.Row(
                spacing=11,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                controls=[icon_ctrl, text_ctrl],
            ),
        )

        def _on_hover(e, target_i=idx, box=item_box):
            if self.current_index == target_i:
                return
            box.bgcolor = BG_ELEVATED if e.data == "true" else None
            try:
                box.update()
            except Exception:
                pass

        item_box.on_hover = _on_hover
        self._sidebar_items.append({
            "idx": idx,
            "label": label,
            "icon_off": icon_off,
            "icon_on": icon_on,
            "icon_ctrl": icon_ctrl,
            "text_ctrl": text_ctrl,
            "box": item_box,
        })
        return item_box

    def _sync_sidebar_selection(self, active_idx: int, do_update: bool = True):
        for it in self._sidebar_items:
            is_act = (it["idx"] == active_idx)
            it["icon_ctrl"].name = it["icon_on"] if is_act else it["icon_off"]
            it["icon_ctrl"].color = ACCENT_BRIGHT if is_act else TEXT_SECONDARY
            it["text_ctrl"].color = TEXT_PRIMARY if is_act else TEXT_SECONDARY
            it["text_ctrl"].weight = ft.FontWeight.W_600 if is_act else ft.FontWeight.W_500
            it["box"].bgcolor = ACCENT_EMERALD_SOFT if is_act else None
            it["box"].border = ft.Border.all(1, ACCENT_PRIMARY) if is_act else None
        if do_update:
            try:
                self.sidebar_container.update()
            except Exception:
                pass

    def toggle_sidebar(self, collapsed: bool | None = None):
        self.sidebar_collapsed = (not self.sidebar_collapsed) if collapsed is None else bool(collapsed)
        self.sidebar_container.width = 68 if self.sidebar_collapsed else 220
        self.sidebar_header_label.visible = not self.sidebar_collapsed
        self.sidebar_toggle_btn.icon = (
            ft.Icons.MENU_ROUNDED if self.sidebar_collapsed else ft.Icons.MENU_OPEN_ROUNDED
        )
        self.sidebar_toggle_btn.tooltip = (
            "Expandir barra lateral" if self.sidebar_collapsed else "Colapsar barra lateral"
        )
        for it in self._sidebar_items:
            it["text_ctrl"].visible = not self.sidebar_collapsed
            it["box"].padding = (
                ft.Padding.symmetric(horizontal=10, vertical=9)
                if self.sidebar_collapsed
                else ft.Padding.symmetric(horizontal=11, vertical=9)
            )
        try:
            self.sidebar_container.update()
        except Exception:
            try:
                self.app_page.update()
            except Exception:
                pass

    def _on_toggle_sidebar_click(self, e):
        self.toggle_sidebar()

    def _wrap_paused_module(self, inner_view: ft.Control, module_name: str) -> ft.Container:
        """Agrega una cabecera discreta 'Próximamente' a los módulos pausados (Color, Imagen, PDF / Canva)."""
        badge = ft.Container(
            bgcolor=BG_CARD,
            border=ft.Border.all(1, BORDER_SUBTLE),
            border_radius=BORDER_RADIUS,
            padding=ft.Padding.symmetric(horizontal=14, vertical=8),
            margin=ft.Margin.only(left=14, right=14, top=12),
            content=ft.Row(
                alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                wrap=True,
                controls=[
                    ft.Row(
                        spacing=8,
                        tight=True,
                        controls=[
                            ft.Icon(ft.Icons.SCHEDULE_ROUNDED, size=15, color=TEXT_SECONDARY),
                            ft.Text(
                                f"Módulo {module_name} — Vista previa experimental",
                                size=12,
                                color=TEXT_SECONDARY,
                            ),
                        ],
                    ),
                    ft.Container(
                        bgcolor=BG_INPUT,
                        border=ft.Border.all(1, ACCENT_SLATE),
                        border_radius=12,
                        padding=ft.Padding.symmetric(horizontal=9, vertical=3),
                        content=ft.Text("Próximamente", size=10.5, weight=ft.FontWeight.W_600, color=TEXT_PRIMARY),
                    ),
                ],
            ),
        )
        return ft.Container(
            expand=True,
            visible=False,
            opacity=0.0,
            animate_opacity=ft.Animation(180, ft.AnimationCurve.EASE_OUT),
            content=ft.Column(
                expand=True,
                spacing=0,
                controls=[badge, ft.Container(expand=True, content=inner_view)],
            ),
        )

    async def _fade_in_view(self, target_ctrl: ft.Control, local_token: int, sub_ctrl: ft.Control | None = None):
        """Frame 2 del fade real (180 ms EASE_OUT): tras 1 frame (20 ms) lleva opacity a 1.0."""
        await asyncio.sleep(0.02)
        if local_token != self._nav_token:
            return
        target_ctrl.opacity = 1.0
        if sub_ctrl is not None:
            sub_ctrl.opacity = 1.0
            try:
                sub_ctrl.update()
            except Exception:
                pass
        try:
            target_ctrl.update()
        except Exception:
            if local_token == self._nav_token:
                try:
                    self.app_page.update()
                except Exception:
                    pass

    def _show_view_in_stack(
        self,
        target_ctrl: ft.Control,
        local_token: int,
        sub_ctrl: ft.Control | None = None,
        animate: bool = True,
    ):
        """
        Transición real en 2 frames en `ft.Stack`:
        - Frame 1: oculta pestañas inactivas (`visible=False, opacity=0.0`), muestra la entrante
          con `visible=True, opacity=0.0` y ejecuta `page.update()`.
        - Frame 2: tras 20 ms sin bloquear, sube `opacity=1.0` y llama a `target_ctrl.update()`.
        """
        if local_token != self._nav_token:
            return
        for ctrl in self.view_stack.controls:
            is_target = (ctrl is target_ctrl)
            ctrl.visible = is_target
            ctrl.opacity = 0.0 if (is_target and animate) else (1.0 if is_target else 0.0)
        if sub_ctrl is not None and animate:
            sub_ctrl.opacity = 0.0
        if local_token != self._nav_token:
            return
        try:
            self.app_page.update()
        except Exception:
            pass
        if animate:
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(self._fade_in_view(target_ctrl, local_token, sub_ctrl))
                return
            except RuntimeError:
                pass
            if getattr(self.app_page, "session", None) is not None:
                try:
                    self.app_page.run_task(self._fade_in_view, target_ctrl, local_token, sub_ctrl)
                    return
                except Exception:
                    pass
            # Fallback síncrono seguro si no hay event loop activo (evita RuntimeWarning de corrutina no esperada)
            target_ctrl.opacity = 1.0
            if sub_ctrl is not None:
                sub_ctrl.opacity = 1.0
            try:
                self.app_page.update()
            except Exception:
                pass

    async def _finish_heavy_tab_load(self, idx: int, local_token: int):
        """Construye/hidrata una vista pesada en su primera apertura dentro del event loop principal de Flet."""
        await asyncio.sleep(0)
        if local_token != self._nav_token:
            return
        sub_ctrl = None
        if idx == 5:
            self.text_view.switch_to_subview("laboratorio", do_update=False, refresh_state=True, start_opacity=0.0)
            self._view_cache[5] = self.text_view
            target = self.text_view
            sub_ctrl = self.text_view.laboratorio_wrap
        else:
            target = self._get_paused_view(idx)
            self._view_cache[idx] = target
            if target not in self.view_stack.controls:
                target.visible = False
                target.opacity = 0.0
                self.view_stack.controls.append(target)
        if local_token != self._nav_token:
            return
        self._show_view_in_stack(target, local_token, sub_ctrl=sub_ctrl, animate=True)

    def _execute_tab_transition(self, idx: int, local_token: int):
        if local_token != self._nav_token:
            return
        sub_map = {1: "editor", 4: "auditoria", 5: "laboratorio"}
        if idx in self._view_cache:
            sub_ctrl = None
            if idx == 0:
                self.dashboard_view.refresh_recent_activity(do_update=False)
            elif idx in sub_map:
                # Reutilización instantánea desde caché (sin refresco pesado innecesario en re-aperturas)
                self.text_view.switch_to_subview(
                    sub_map[idx],
                    do_update=False,
                    refresh_state=(idx == 4),
                    start_opacity=0.0,
                )
                sub_ctrl = {
                    1: self.text_view.editor_wrap,
                    4: self.text_view.auditoria_wrap,
                    5: self.text_view.laboratorio_wrap,
                }[idx]
            self._show_view_in_stack(self._view_cache[idx], local_token, sub_ctrl=sub_ctrl, animate=True)
            return

        if idx in self._heavy_tabs:
            self._skeleton_label.value = (
                "Cargando Configuración..." if idx == 5 else "Cargando Estudio PDF..."
            )
            self._show_view_in_stack(self._skeleton_overlay, local_token, animate=False)
            try:
                self.app_page.run_task(self._finish_heavy_tab_load, idx, local_token)
                return
            except Exception:
                # Fallback síncrono seguro si no hay event loop activo (pruebas unitarias headless)
                if idx == 5:
                    self.text_view.switch_to_subview("laboratorio", do_update=False, refresh_state=True)
                    self._view_cache[5] = self.text_view
                    self._show_view_in_stack(self.text_view, local_token, animate=False)
                else:
                    target = self._get_paused_view(idx)
                    self._view_cache[idx] = target
                    if target not in self.view_stack.controls:
                        self.view_stack.controls.append(target)
                    self._show_view_in_stack(target, local_token, animate=False)
                return

        target = self._get_paused_view(idx)
        self._view_cache[idx] = target
        if target not in self.view_stack.controls:
            target.visible = False
            target.opacity = 0.0
            self.view_stack.controls.append(target)
        self._show_view_in_stack(target, local_token, animate=True)

    async def _deferred_nav_transition(self, idx: int, local_token: int):
        """Debounce no bloqueante de 120 ms: descarta clics intermedios obsoletos."""
        await asyncio.sleep(0.12)
        if local_token != self._nav_token:
            return
        self._execute_tab_transition(idx, local_token)

    def _request_tab_switch(self, idx: int, immediate: bool = False):
        self._nav_token += 1
        local_token = self._nav_token

        # 1. Actualizar de inmediato la sidebar / barra inferior para cero desfase visual
        self.current_index = idx
        self._sync_sidebar_selection(idx, do_update=True)
        if idx < len(self.nav_bar.destinations):
            self.nav_bar.selected_index = idx
        try:
            if self.nav_bar.visible:
                self.nav_bar.update()
        except Exception:
            pass

        # 2. Debounce no bloqueante de 120 ms ante clics rápidos consecutivos
        now = time.monotonic()
        elapsed_ms = (now - self._last_nav_click_ts) * 1000.0
        self._last_nav_click_ts = now

        if (not immediate) and elapsed_ms < 120.0:
            try:
                self.app_page.run_task(self._deferred_nav_transition, idx, local_token)
                return
            except Exception:
                pass

        self._execute_tab_transition(idx, local_token)

    def _navigate_to_tab(self, idx: int):
        self._request_tab_switch(int(idx), immediate=True)

    def _get_paused_view(self, idx: int) -> ft.Control:
        if idx == 3:
            if self._image_view is None:
                self._image_view = ImageHumanizerView(
                    self.app_page,
                    self.file_picker,
                    self.sample_image_path,
                )
            return self._image_view
        if self._pdf_view is None:
            self._pdf_view = PDFHumanizerView(
                self.app_page,
                self.file_picker,
                self.sample_pdf_path,
                self.sample_image_path,
                get_style_profile=lambda: self.text_view.current_style_profile,
            )
        return self._pdf_view

    def _on_keyboard_event(self, e: ft.KeyboardEvent):
        key_up = str(e.key or "").upper()
        if key_up == "F11":
            self._toggle_fullscreen(None)
            return
        if e.ctrl and key_up in ("ENTER", "NUMPAD ENTER"):
            if self.current_index == 1:
                self.text_view.trigger_analyze_shortcut()

    def _toggle_fullscreen(self, e):
        """
        Alterna pantalla completa sin mutar `frameless`/`title_bar_hidden` ni reinstanciar vistas:
        mantiene intactos cualquier worker activo de PDF, su barra de progreso y los datos en curso.
        """
        self.is_fullscreen = not self.is_fullscreen
        try:
            self.app_page.window.full_screen = self.is_fullscreen
        except Exception:
            pass
        self.fullscreen_btn.icon = (
            ft.Icons.FULLSCREEN_EXIT_ROUNDED if self.is_fullscreen else ft.Icons.FULLSCREEN_ROUNDED
        )
        self.fullscreen_btn.tooltip = (
            "Salir de pantalla completa (F11)" if self.is_fullscreen else "Pantalla completa (F11)"
        )
        if hasattr(self.text_view, "set_fullscreen_mode"):
            self.text_view.set_fullscreen_mode(self.is_fullscreen)
        try:
            self.app_page.update()
        except Exception:
            pass

    def _close_dialog(self, dlg: ft.AlertDialog):
        try:
            self.app_page.pop_dialog()
        except Exception:
            dlg.open = False
        try:
            self.app_page.update()
        except Exception:
            pass

    def _load_history_entry_into_editor(self, entry: dict, dlg: ft.AlertDialog):
        self._close_dialog(dlg)
        self._request_tab_switch(1, immediate=True)
        self.text_view.load_from_history_entry(entry)
        self._show_toast(f"Entrada del {entry.get('timestamp', '')} cargada en el editor.", SAFE_HUMAN_GREEN)

    def _clear_all_history(self, dlg: ft.AlertDialog):
        HistoryManager.clear_history()
        self._close_dialog(dlg)
        self.dashboard_view.refresh_recent_activity(do_update=True)
        self._show_toast("Historial local borrado.", ACCENT_PRIMARY)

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

    def _open_history_dialog(self, e):
        entries = HistoryManager.load_history()
        items_col = ft.Column(spacing=10, scroll=ft.ScrollMode.AUTO, height=440, width=680)

        dlg = ft.AlertDialog(
            modal=True,
            bgcolor=BG_PANEL,
            title=ft.Row(
                spacing=8,
                controls=[
                    ft.Icon(ft.Icons.HISTORY_ROUNDED, color=ACCENT_PRIMARY, size=20),
                    ft.Text(
                        f"Historial Local ({len(entries)}/15)",
                        size=15.5,
                        weight=ft.FontWeight.BOLD,
                        color=TEXT_PRIMARY,
                    ),
                ],
            ),
            content=items_col,
        )

        if not entries:
            items_col.controls.append(
                ft.Container(
                    bgcolor=BG_CARD,
                    border=ft.Border.all(1, BORDER_SUBTLE),
                    border_radius=BORDER_RADIUS,
                    padding=20,
                    content=ft.Text(
                        "Aún no hay humanizaciones registradas en config/history.json.",
                        size=12.5,
                        color=TEXT_SECONDARY,
                    ),
                )
            )
        else:
            for item in entries:
                ai_pct = float(item.get("ai_probability", 0.0))
                badge_col = SAFE_HUMAN_GREEN if ai_pct <= 25.0 else (WARN_AMBER if ai_pct <= 45.0 else ALERT_AI_RED)
                orig_snip = str(item.get("original_text", "")).replace("\n", " ")[:120]
                hum_snip = str(item.get("humanized_text", "")).replace("\n", " ")[:160]

                items_col.controls.append(
                    ft.Container(
                        bgcolor=BG_CARD,
                        border=ft.Border.all(1, BORDER_SUBTLE),
                        border_radius=BORDER_RADIUS,
                        padding=12,
                        content=ft.Column(
                            spacing=6,
                            controls=[
                                ft.Row(
                                    alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                                    wrap=True,
                                    controls=[
                                        ft.Row(
                                            spacing=8,
                                            wrap=True,
                                            controls=[
                                                ft.Text(
                                                    item.get("timestamp", ""),
                                                    size=11.5,
                                                    weight=ft.FontWeight.BOLD,
                                                    color=ACCENT_PRIMARY,
                                                ),
                                                ft.Container(
                                                    bgcolor=BG_INPUT,
                                                    border_radius=6,
                                                    padding=ft.Padding.symmetric(horizontal=7, vertical=2),
                                                    content=ft.Text(
                                                        f"{item.get('skill', 'Estándar Natural')}",
                                                        size=10.5,
                                                        color=TEXT_PRIMARY,
                                                    ),
                                                ),
                                                ft.Container(
                                                    bgcolor=BG_INPUT,
                                                    border_radius=6,
                                                    padding=ft.Padding.symmetric(horizontal=7, vertical=2),
                                                    content=ft.Text(
                                                        f"{item.get('level', 'Medio')}",
                                                        size=10.5,
                                                        color=TEXT_SECONDARY,
                                                    ),
                                                ),
                                                ft.Container(
                                                    bgcolor=BG_INPUT,
                                                    border=ft.Border.all(1, badge_col),
                                                    border_radius=6,
                                                    padding=ft.Padding.symmetric(horizontal=7, vertical=2),
                                                    content=ft.Text(
                                                        f"{ai_pct:.1f}% IA",
                                                        size=10.5,
                                                        weight=ft.FontWeight.BOLD,
                                                        color=badge_col,
                                                    ),
                                                ),
                                            ],
                                        ),
                                        ft.FilledButton(
                                            content="Cargar",
                                            icon=ft.Icons.INPUT_ROUNDED,
                                            bgcolor=ACCENT_PRIMARY,
                                            color="#FFFFFF",
                                            on_click=lambda _, ent=item: self._load_history_entry_into_editor(ent, dlg),
                                        ),
                                    ],
                                ),
                                ft.Text(
                                    f"Original: {orig_snip}...",
                                    size=11,
                                    color=TEXT_SECONDARY,
                                    italic=True,
                                ),
                                ft.Text(
                                    f"Humanizado: {hum_snip}...",
                                    size=11.5,
                                    color=TEXT_PRIMARY,
                                ),
                            ],
                        ),
                    )
                )

        dlg.actions = [
            ft.OutlinedButton(
                content="Borrar historial",
                icon=ft.Icons.DELETE_SWEEP_OUTLINED,
                on_click=lambda _: self._clear_all_history(dlg),
            ),
            ft.TextButton(
                content="Cerrar",
                on_click=lambda _: self._close_dialog(dlg),
            ),
        ]

        try:
            self.app_page.show_dialog(dlg)
        except Exception:
            self.app_page.overlay.append(dlg)
            dlg.open = True
            self.app_page.update()

    def _on_nav_change(self, e):
        idx = int(e.control.selected_index or 0)
        self._request_tab_switch(idx, immediate=False)

    def _toggle_mobile_preview(self, e):
        self.simulated_mobile = not self.simulated_mobile
        try:
            if self.simulated_mobile:
                self.app_page.window.width = 430
                self.app_page.window.height = 860
                self.toggle_mobile_btn.icon = ft.Icons.DESKTOP_WINDOWS_ROUNDED
            else:
                self.app_page.window.width = 1320
                self.app_page.window.height = 880
                self.toggle_mobile_btn.icon = ft.Icons.PHONE_ANDROID_ROUNDED
        except Exception:
            pass
        self.sync_responsive_mode()

    def _on_page_resize(self, e):
        self.sync_responsive_mode()

    def sync_responsive_mode(self):
        w = float(self.app_page.width or 1320)
        is_mobile = self.simulated_mobile or (w < MOBILE_BREAKPOINT)
        # Evitar tormentas de `page.update()` durante redimensionado/pantalla completa si no cambió el breakpoint
        if self._last_is_mobile is not None and self._last_is_mobile == is_mobile:
            return
        self._last_is_mobile = is_mobile
        self.rail_wrapper.visible = not is_mobile
        self.nav_bar.visible = is_mobile
        if hasattr(self, "text_view") and hasattr(self.text_view, "set_hardware_mobile_mode"):
            self.text_view.set_hardware_mobile_mode(is_mobile)
        try:
            self.app_page.update()
        except Exception:
            pass

    def _build_shell(self):
        if os.path.exists(self.brand_mark_path):
            brand_logo = ft.Image(
                src=self.brand_mark_path,
                width=28,
                height=28,
                fit=ft.BoxFit.CONTAIN,
            )
        else:
            brand_logo = ft.Container(
                bgcolor=ACCENT_PRIMARY,
                border_radius=8,
                padding=5,
                content=ft.Icon(ft.Icons.DRAW_ROUNDED, size=18, color="#FFFFFF"),
            )

        top_bar = ft.Container(
            bgcolor=BG_PANEL,
            border=ft.Border.only(bottom=ft.BorderSide(1, BORDER_SUBTLE)),
            padding=ft.Padding.symmetric(horizontal=18, vertical=9),
            content=ft.Row(
                alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                controls=[
                    ft.Row(
                        spacing=10,
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                        controls=[
                            brand_logo,
                            ft.Row(
                                spacing=6,
                                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                                controls=[
                                    ft.Text(
                                        "VERSA",
                                        size=16.5,
                                        weight=ft.FontWeight.BOLD,
                                        color=TEXT_PRIMARY,
                                    ),
                                    ft.Text(
                                        "(Versa Prose Processor)",
                                        size=12.5,
                                        color=TEXT_SECONDARY,
                                    ),
                                ],
                            ),
                        ],
                    ),
                    ft.Row(
                        spacing=6,
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                        controls=[
                            self.engine_status_pill,
                            self.history_btn,
                            self.fullscreen_btn,
                            self.toggle_mobile_btn,
                        ],
                    ),
                ],
            ),
        )

        middle_body = ft.Row(
            expand=True,
            spacing=0,
            controls=[
                self.rail_wrapper,
                self.active_view_holder,
            ],
        )

        self.content = ft.Column(
            expand=True,
            spacing=0,
            controls=[
                top_bar,
                middle_body,
                self.nav_bar,
            ],
        )
