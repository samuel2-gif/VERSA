import asyncio
import threading
from pathlib import Path
import flet as ft
from .theme import (
    BG_PANEL,
    BG_ELEVATED,
    BG_INPUT,
    BORDER_RADIUS,
    BORDER_SUBTLE,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    TEXT_MUTED,
    ACCENT_PRIMARY,
    ACCENT_BRIGHT,
    SAFE_HUMAN_GREEN,
    SAFE_HUMAN_BG,
    ALERT_AI_RED,
)

VERSA_CHARCOAL = BG_PANEL
COLOR_ORAL_A = ACCENT_PRIMARY
COLOR_TECH_B = ACCENT_BRIGHT


class StickmanLoader(ft.Container):
    """
    v10.51: Reproductor silencioso único de pelea de stickmans en bucle continuo.
    - Usa el bucle visual optimizado `app/assets/animations/stickman_loader_silent.webp`
      (nativo en Flet 1.1.2 vía `ft.Image` sin plugins externos y con 0 pistas de audio),
      y soporta `stickman_loader_silent.mp4` (`autoplay=True, muted=True, volume=0`) si el
      entorno dispone de `flet_video` / `ft.Video`.
    - Mantiene intacta la interfaz pública consumida por `app/ui/text_view.py`
      (`start`, `update_progress`, `trigger_round_verdict`, `finish_approved_and_fade_out`, `stop`),
      el HUD limpio (`Ronda / Párrafo`, barra de progreso, fade-out 400 ms) y el fallback a `ProgressRing`.
    """

    def __init__(self, page: ft.Page):
        self.app_page = page
        self._lock = threading.RLock()
        self._anim_token: int = 0
        self._running: bool = False
        self._generic_mode: bool = False
        self._progress: float = 0.0
        self._initial_ai_pct: float = 75.0
        self._round_number: int = 1
        self._done_paras: int = 0
        self._total_paras: int = 1
        self._last_winner: str = "A"

        self._anim_dir = Path(__file__).resolve().parent.parent / "assets" / "animations"
        self._mp4_path = self._anim_dir / "stickman_loader_silent.mp4"
        self._webp_path = self._anim_dir / "stickman_loader_silent.webp"
        self._loop_bytes: bytes | None = None
        self._active_backend: str = "fallback"
        self._load_silent_media()

        # --- 1. Encabezado HUD superior ---
        self.round_badge_text = ft.Text(
            "RONDA 1 · Párrafo 0 de 1",
            size=11.5,
            weight=ft.FontWeight.W_700,
            color=TEXT_PRIMARY,
        )
        self.round_badge = ft.Container(
            bgcolor=BG_ELEVATED,
            border=ft.Border.all(1, BORDER_SUBTLE),
            border_radius=14,
            padding=ft.Padding.symmetric(horizontal=10, vertical=4),
            content=self.round_badge_text,
        )
        self.init_ai_pill_text = ft.Text(
            "Entrada: --% IA",
            size=11,
            weight=ft.FontWeight.W_600,
            color=TEXT_SECONDARY,
        )
        self.init_ai_pill = ft.Container(
            bgcolor=BG_ELEVATED,
            border=ft.Border.all(1, BORDER_SUBTLE),
            border_radius=14,
            padding=ft.Padding.symmetric(horizontal=9, vertical=4),
            content=self.init_ai_pill_text,
        )
        self.hud_verdict_icon = ft.Icon(ft.Icons.BALANCE_ROUNDED, size=14, color=COLOR_ORAL_A)
        self.hud_verdict_text = ft.Text(
            "Ronda 1 · Ganó Oral A",
            size=11,
            weight=ft.FontWeight.W_700,
            color=COLOR_ORAL_A,
        )
        self.hud_verdict_pill = ft.Container(
            bgcolor=BG_ELEVATED,
            border=ft.Border.all(1.3, COLOR_ORAL_A),
            border_radius=14,
            padding=ft.Padding.symmetric(horizontal=10, vertical=4),
            visible=False,
            opacity=0.0,
            animate_opacity=ft.Animation(200, ft.AnimationCurve.EASE_OUT),
            content=ft.Row(
                spacing=6,
                tight=True,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                controls=[self.hud_verdict_icon, self.hud_verdict_text],
            ),
        )
        self.contenders_row = ft.Row(
            spacing=8,
            tight=True,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
            controls=[
                ft.Row(
                    spacing=5,
                    tight=True,
                    vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    controls=[
                        ft.Container(width=8, height=8, border_radius=4, bgcolor=COLOR_ORAL_A),
                        ft.Text("Oral A", size=11.5, weight=ft.FontWeight.W_600, color=COLOR_ORAL_A),
                    ],
                ),
                ft.Text("VS", size=10.5, weight=ft.FontWeight.W_700, color=TEXT_MUTED),
                ft.Row(
                    spacing=5,
                    tight=True,
                    vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    controls=[
                        ft.Container(width=8, height=8, border_radius=4, bgcolor=COLOR_TECH_B),
                        ft.Text("Técnico B", size=11.5, weight=ft.FontWeight.W_600, color=COLOR_TECH_B),
                    ],
                ),
            ],
        )

        # --- 2. Escenario central (Video/Bucle silencioso continuo + fallback ProgressRing) ---
        self.media_host = ft.Container(
            width=400,
            height=225,
            alignment=ft.Alignment(0, 0),
            border_radius=10,
            clip_behavior=ft.ClipBehavior.ANTI_ALIAS,
            content=self._build_media_control(),
            visible=(self._active_backend != "fallback"),
        )
        self.fallback_ring = ft.Container(
            width=400,
            height=225,
            alignment=ft.Alignment(0, 0),
            visible=(self._active_backend == "fallback"),
            content=ft.ProgressRing(width=36, height=36, stroke_width=3.2, color=ACCENT_PRIMARY),
        )

        # Sello verde final al 100%
        self.approved_seal_text = ft.Text(
            "APROBADO · Versión Final Lista",
            size=12,
            weight=ft.FontWeight.W_700,
            color=SAFE_HUMAN_GREEN,
        )
        self.approved_seal = ft.Container(
            bgcolor=SAFE_HUMAN_BG,
            border=ft.Border.all(1.8, SAFE_HUMAN_GREEN),
            border_radius=10,
            padding=ft.Padding.symmetric(horizontal=16, vertical=7),
            opacity=0.0,
            visible=False,
            animate_opacity=ft.Animation(220, ft.AnimationCurve.EASE_OUT),
            content=ft.Row(
                spacing=8,
                tight=True,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                controls=[
                    ft.Icon(ft.Icons.CHECK_CIRCLE_ROUNDED, size=17, color=SAFE_HUMAN_GREEN),
                    self.approved_seal_text,
                ],
            ),
        )

        self.stage_stack = ft.Stack(
            width=400,
            height=225,
            controls=[
                ft.Container(
                    width=400,
                    height=225,
                    bgcolor=VERSA_CHARCOAL,
                    border_radius=10,
                    alignment=ft.Alignment(0, 0),
                    content=ft.Stack(
                        alignment=ft.Alignment(0, 0),
                        controls=[
                            self.media_host,
                            self.fallback_ring,
                        ],
                    ),
                ),
                ft.Container(
                    width=400,
                    height=225,
                    padding=ft.Padding.only(top=10),
                    alignment=ft.Alignment(0, -1),
                    content=self.approved_seal,
                ),
            ],
        )

        # --- 3. Pie HUD ---
        self.progress_bar = ft.ProgressBar(
            value=0.0,
            width=400,
            height=6,
            color=ACCENT_PRIMARY,
            bgcolor=BG_INPUT,
            border_radius=4,
        )
        self.status_text = ft.Text(
            "Humanizando y auditando texto...",
            size=12,
            weight=ft.FontWeight.W_600,
            color=TEXT_PRIMARY,
            text_align=ft.TextAlign.CENTER,
        )
        self.pct_text = ft.Text(
            "0%",
            size=11,
            weight=ft.FontWeight.W_600,
            color=TEXT_SECONDARY,
            text_align=ft.TextAlign.CENTER,
        )

        super().__init__(
            expand=True,
            bgcolor=VERSA_CHARCOAL,
            border=ft.Border.all(1, BORDER_SUBTLE),
            border_radius=BORDER_RADIUS,
            padding=14,
            visible=False,
            opacity=0.0,
            animate_opacity=ft.Animation(400, ft.AnimationCurve.EASE_OUT),
            alignment=ft.Alignment(0, 0),
            on_click=lambda _: None,
            content=ft.Column(
                spacing=9,
                tight=True,
                horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                controls=[
                    ft.Row(
                        width=440,
                        alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                        wrap=True,
                        spacing=6,
                        controls=[
                            ft.Row(
                                spacing=6,
                                tight=True,
                                controls=[self.round_badge, self.init_ai_pill],
                            ),
                            self.contenders_row,
                        ],
                    ),
                    self.stage_stack,
                    self.hud_verdict_pill,
                    self.progress_bar,
                    ft.Row(
                        width=440,
                        alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                        controls=[
                            self.status_text,
                            self.pct_text,
                        ],
                    ),
                ],
            ),
        )

    # ------------------------------------------------------------------
    # Carga de media silenciosa (WebP animado nativo Flet 1.1.2 / MP4 si existe ft.Video)
    # ------------------------------------------------------------------
    def _load_silent_media(self):
        self._loop_bytes = None
        self._active_backend = "fallback"

        if self._webp_path.exists():
            try:
                self._loop_bytes = self._webp_path.read_bytes()
                if self._loop_bytes:
                    self._active_backend = "webp_native"
                    return
            except Exception:
                self._loop_bytes = None

        if self._mp4_path.exists() and hasattr(ft, "Video"):
            self._active_backend = "ft_video_mp4"

    def _build_media_control(self) -> ft.Control | None:
        if self._active_backend == "webp_native" and self._loop_bytes:
            return ft.Image(
                src=self._loop_bytes,
                width=400,
                height=225,
                fit=ft.BoxFit.CONTAIN,
                gapless_playback=True,
            )
        if self._active_backend == "ft_video_mp4" and hasattr(ft, "Video") and self._mp4_path.exists():
            try:
                media_cls = getattr(ft, "VideoMedia", None)
                playlist = [media_cls(str(self._mp4_path))] if media_cls else [str(self._mp4_path)]
                return ft.Video(
                    playlist=playlist,
                    autoplay=True,
                    muted=True,
                    volume=0,
                    show_controls=False,
                    width=400,
                    height=225,
                )
            except Exception:
                self._active_backend = "fallback"
        return None

    def _safe_update(self):
        try:
            if self.page is not None:
                self.update()
            elif self.app_page is not None:
                self.app_page.update()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Interfaz pública (100% compatible con app/ui/text_view.py + genérica PDF/Imagen)
    # ------------------------------------------------------------------
    def start(
        self,
        initial_ai_pct: float = 75.0,
        status_msg: str = "Analizando estilo e IA...",
        round_number: int = 1,
        total_rounds: int | None = None,
        title: str | None = None,
        subtitle: str | None = None,
        generic_mode: bool = False,
    ):
        with self._lock:
            if self._active_backend == "fallback":
                self._load_silent_media()
                if self._active_backend != "fallback":
                    self.media_host.content = self._build_media_control()
                    self.media_host.visible = True
                    self.fallback_ring.visible = False

            self._anim_token += 1
            self._running = True
            self._progress = 0.0
            self._generic_mode = bool(generic_mode or title is not None or subtitle is not None)
            self._initial_ai_pct = float(initial_ai_pct or 0.0)
            self._round_number = max(1, int(round_number or 1))
            self._done_paras = 0
            self._total_paras = max(1, int(total_rounds or 1))
            self._last_winner = "A"

            if self._generic_mode:
                self.init_ai_pill.visible = False
                self.contenders_row.visible = False
                self.round_badge_text.value = (title or "Procesando...").strip()
                self.status_text.value = (subtitle if subtitle is not None else status_msg) or "Procesando..."
                self.progress_bar.value = None
                self.pct_text.value = "..."
            else:
                self.init_ai_pill.visible = True
                self.contenders_row.visible = True
                ai_col = ALERT_AI_RED if self._initial_ai_pct >= 70.0 else (
                    COLOR_ORAL_A if self._initial_ai_pct >= 45.0 else SAFE_HUMAN_GREEN
                )
                self.init_ai_pill_text.value = f"Entrada: {int(round(self._initial_ai_pct))}% IA"
                self.init_ai_pill_text.color = ai_col
                self.round_badge_text.value = f"RONDA {self._round_number} · Párrafo 0 de {self._total_paras}"
                self.status_text.value = status_msg
                self.progress_bar.value = 0.03
                self.pct_text.value = "0%"

            self.hud_verdict_pill.visible = False
            self.hud_verdict_pill.opacity = 0.0
            self.approved_seal.visible = False
            self.approved_seal.opacity = 0.0
            self.approved_seal_text.value = "APROBADO · Versión Final Lista"
            self.progress_bar.color = ACCENT_PRIMARY

            self.visible = True
            self.opacity = 1.0
        self._safe_update()

    def update_status(
        self,
        title: str,
        subtitle: str = "",
        progress: float | None = None,
    ):
        """Actualiza el HUD en modo genérico (PDF, Imagen, lotes) de forma segura entre hilos."""
        with self._lock:
            if not self._running:
                return
            self._generic_mode = True
            self.init_ai_pill.visible = False
            self.contenders_row.visible = False
            self.hud_verdict_pill.visible = False
            self.hud_verdict_pill.opacity = 0.0
            if title:
                self.round_badge_text.value = str(title)
            if subtitle:
                self.status_text.value = str(subtitle)
            elif title:
                self.status_text.value = str(title)
            if progress is not None:
                clamped = max(0.0, min(1.0, float(progress)))
                self._progress = clamped
                self.progress_bar.value = max(0.03, clamped)
                self.pct_text.value = f"{int(round(clamped * 100.0))}%"
            else:
                self.progress_bar.value = None
                self.pct_text.value = "..."
        self._safe_update()

    def set_progress(self, progress: float, status_msg: str | None = None):
        with self._lock:
            clamped = max(0.0, min(0.99, float(progress or 0.0)))
            self._progress = max(self._progress, clamped)
            self.progress_bar.value = max(0.04, self._progress)
            self.pct_text.value = f"{int(round(self._progress * 100.0))}%"
            if status_msg:
                self.status_text.value = status_msg
        self._safe_update()

    update_progress = set_progress

    def trigger_round_verdict(
        self,
        winner: str = "A",
        round_number: int | None = None,
        total_rounds: int | None = None,
    ):
        if not self._running:
            return
        w = "B" if str(winner or "").upper().startswith("B") else "A"
        self._last_winner = w
        completed_round = int(round_number) if round_number is not None else (self._done_paras + 1)
        self._done_paras = max(self._done_paras, completed_round)
        self._round_number = completed_round + 1
        if total_rounds is not None:
            self._total_paras = max(1, int(total_rounds))

        shown_round = min(self._round_number, max(self._total_paras, self._round_number))
        self.round_badge_text.value = f"RONDA {shown_round} · Párrafo {self._done_paras} de {self._total_paras}"

        win_is_a = (w == "A")
        col = COLOR_ORAL_A if win_is_a else COLOR_TECH_B
        win_name = "Oral A" if win_is_a else "Técnico B"
        self.hud_verdict_icon.color = col
        self.hud_verdict_text.color = col
        self.hud_verdict_text.value = f"Ronda {completed_round} · Ganó {win_name}"
        self.hud_verdict_pill.border = ft.Border.all(1.3, col)
        self.hud_verdict_pill.visible = True
        self.hud_verdict_pill.opacity = 1.0
        self._safe_update()

    async def finish_approved_and_fade_out(
        self,
        status_msg: str = "Texto aprobado",
        winner: str | None = None,
        seal_label: str | None = None,
    ):
        with self._lock:
            token = self._anim_token
            if not self.visible:
                self._running = False
                return
            if winner:
                self._last_winner = "B" if str(winner).upper().startswith("B") else "A"
            self._running = False
            self._progress = 1.0
            self.progress_bar.value = 1.0
            self.progress_bar.color = SAFE_HUMAN_GREEN
            self.status_text.value = status_msg
            self.pct_text.value = "100%"
            if seal_label:
                self.approved_seal_text.value = str(seal_label)
            elif self._generic_mode:
                self.approved_seal_text.value = f"LISTO · {status_msg}"
            else:
                self.approved_seal_text.value = "APROBADO · Versión Final Lista"
            self.approved_seal.visible = True
            self.approved_seal.opacity = 1.0
        self._safe_update()

        try:
            await asyncio.sleep(0.65 if self._generic_mode else 0.85)
            with self._lock:
                if token != self._anim_token:
                    return
                self.opacity = 0.0
            self._safe_update()
            await asyncio.sleep(0.42)
            with self._lock:
                if token != self._anim_token:
                    return
                self.visible = False
            self._safe_update()
        except Exception:
            self.stop_immediate()

    finish_and_celebrate = finish_approved_and_fade_out

    async def stop_and_fade_out(self):
        with self._lock:
            token = self._anim_token
            self._running = False
            if not self.visible:
                return
            self.opacity = 0.0
        self._safe_update()
        try:
            await asyncio.sleep(0.42)
            with self._lock:
                if token != self._anim_token:
                    return
                self.visible = False
            self._safe_update()
        except Exception:
            self.stop_immediate()

    def stop_immediate(self):
        with self._lock:
            self._anim_token += 1
            self._running = False
            self.opacity = 0.0
            self.visible = False
        self._safe_update()

    stop = stop_immediate
