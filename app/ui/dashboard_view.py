import os
import flet as ft
from core import HistoryManager
from .theme import (
    ACCENT_BRIGHT,
    ACCENT_EMERALD_SOFT,
    ACCENT_PRIMARY,
    ALERT_AI_RED,
    BG_CARD,
    BG_ELEVATED,
    BG_INPUT,
    BG_MAIN,
    BORDER_RADIUS,
    BORDER_STRONG,
    BORDER_SUBTLE,
    SAFE_HUMAN_GREEN,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    WARN_AMBER,
)


class DashboardView(ft.Container):
    """
    v10.55 — Dashboard Central de VERSA (jerarquía asimétrica estilo Linear/Raycast).
    - Encabezado limpio + estado real del motor local.
    - Tarjeta protagonista: Humanizador de Textos IA (`on_navigate(1)`).
    - Fila secundaria (2 tarjetas equilibradas): Herramientas PDF (`on_navigate(2)`)
      y Herramientas de Imagen (`on_navigate(3)`).
    - Actividad reciente real desde `app/config/history.json` (estado vacío minimalista en fábrica).
    """

    def __init__(self, page: ft.Page, on_navigate, engine_status_provider=None):
        super().__init__(
            expand=True,
            bgcolor=BG_MAIN,
            padding=ft.Padding.symmetric(horizontal=24, vertical=20),
            opacity=1.0,
            animate_opacity=ft.Animation(180, ft.AnimationCurve.EASE_OUT),
        )
        self.app_page = page
        self.on_navigate = on_navigate
        self.engine_status_provider = engine_status_provider

        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self._brand_mark_path = os.path.join(base_dir, "assets", "brand", "versa_mark_64.png")

        self.engine_dot = ft.Container(width=8, height=8, border_radius=4, bgcolor=WARN_AMBER)
        self.engine_text = ft.Text(
            "Verificando motor local...",
            size=12,
            weight=ft.FontWeight.W_500,
            color=TEXT_PRIMARY,
        )
        self.engine_badge = ft.Container(
            bgcolor=BG_CARD,
            border=ft.Border.all(1, BORDER_SUBTLE),
            border_radius=16,
            padding=ft.Padding.symmetric(horizontal=12, vertical=6),
            content=ft.Row(
                spacing=7,
                tight=True,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                controls=[self.engine_dot, self.engine_text],
            ),
        )

        self.recent_list_col = ft.Column(spacing=8, tight=True)
        self._build_layout()
        self.refresh_recent_activity(do_update=False)

        if callable(self.engine_status_provider):
            try:
                st = self.engine_status_provider()
                if isinstance(st, tuple) and len(st) >= 2:
                    self.refresh_engine_status(st[0], st[1], do_update=False)
            except Exception:
                pass

    def _safe_update(self):
        try:
            if self.page is not None:
                self.update()
            elif self.app_page is not None:
                self.app_page.update()
        except Exception:
            pass

    def refresh_engine_status(self, label: str, dot_color: str = SAFE_HUMAN_GREEN, do_update: bool = True):
        self.engine_text.value = str(label or "Motor local")
        self.engine_dot.bgcolor = dot_color
        if do_update:
            self._safe_update()

    def refresh_recent_activity(self, do_update: bool = True):
        self.recent_list_col.controls.clear()
        try:
            entries = HistoryManager.load_history() or []
        except Exception:
            entries = []

        recent = entries[:4]
        if not recent:
            self.recent_list_col.controls.append(
                ft.Container(
                    bgcolor=BG_CARD,
                    border=ft.Border.all(1, BORDER_SUBTLE),
                    border_radius=BORDER_RADIUS,
                    padding=ft.Padding.symmetric(horizontal=16, vertical=18),
                    content=ft.Row(
                        spacing=12,
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                        controls=[
                            ft.Container(
                                width=34,
                                height=34,
                                border_radius=8,
                                bgcolor=BG_ELEVATED,
                                alignment=ft.Alignment(0, 0),
                                content=ft.Icon(ft.Icons.HISTORY_TOGGLE_OFF_ROUNDED, size=18, color=TEXT_MUTED),
                            ),
                            ft.Column(
                                spacing=2,
                                tight=True,
                                expand=True,
                                controls=[
                                    ft.Text(
                                        "Sin actividad reciente todavía",
                                        size=12.5,
                                        weight=ft.FontWeight.W_600,
                                        color=TEXT_PRIMARY,
                                    ),
                                    ft.Text(
                                        "Tus últimas humanizaciones aparecerán aquí automáticamente para retomarlas en un clic.",
                                        size=11.5,
                                        color=TEXT_MUTED,
                                    ),
                                ],
                            ),
                        ],
                    ),
                )
            )
        else:
            for ent in recent:
                ai_pct = float(ent.get("ai_probability", 0.0))
                ai_col = SAFE_HUMAN_GREEN if ai_pct <= 25.0 else (WARN_AMBER if ai_pct <= 45.0 else ALERT_AI_RED)
                snippet = str(ent.get("humanized_text") or ent.get("original_text") or "").replace("\n", " ").strip()
                snippet = (snippet[:110] + "...") if len(snippet) > 110 else snippet
                ts = str(ent.get("timestamp") or "")
                skill = str(ent.get("skill") or "Estándar Natural")

                self.recent_list_col.controls.append(
                    ft.Container(
                        bgcolor=BG_CARD,
                        border=ft.Border.all(1, BORDER_SUBTLE),
                        border_radius=10,
                        padding=ft.Padding.symmetric(horizontal=14, vertical=10),
                        on_click=lambda _: self._go(1),
                        ink=True,
                        content=ft.Row(
                            alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                            vertical_alignment=ft.CrossAxisAlignment.CENTER,
                            spacing=12,
                            controls=[
                                ft.Column(
                                    spacing=3,
                                    tight=True,
                                    expand=True,
                                    controls=[
                                        ft.Row(
                                            spacing=8,
                                            tight=True,
                                            controls=[
                                                ft.Text(skill, size=11.5, weight=ft.FontWeight.W_600, color=TEXT_PRIMARY),
                                                ft.Text(ts, size=10.5, color=TEXT_MUTED),
                                            ],
                                        ),
                                        ft.Text(
                                            snippet,
                                            size=11.5,
                                            color=TEXT_SECONDARY,
                                            max_lines=1,
                                            overflow=ft.TextOverflow.ELLIPSIS,
                                        ),
                                    ],
                                ),
                                ft.Container(
                                    bgcolor=BG_INPUT,
                                    border=ft.Border.all(1, ai_col),
                                    border_radius=8,
                                    padding=ft.Padding.symmetric(horizontal=8, vertical=3),
                                    content=ft.Text(
                                        f"{ai_pct:.1f}% IA",
                                        size=11,
                                        weight=ft.FontWeight.W_600,
                                        color=ai_col,
                                    ),
                                ),
                            ],
                        ),
                    )
                )

        if do_update:
            self._safe_update()

    def _go(self, tab_idx: int):
        if callable(self.on_navigate):
            self.on_navigate(int(tab_idx))

    def _build_secondary_card(
        self,
        title: str,
        subtitle: str,
        cta_label: str,
        icon,
        tab_idx: int,
        tag_text: str,
    ) -> ft.Container:
        return ft.Container(
            expand=1,
            bgcolor=BG_CARD,
            border=ft.Border.all(1, BORDER_SUBTLE),
            border_radius=BORDER_RADIUS,
            padding=18,
            content=ft.Column(
                spacing=12,
                tight=True,
                controls=[
                    ft.Row(
                        alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                        controls=[
                            ft.Container(
                                width=38,
                                height=38,
                                border_radius=10,
                                bgcolor=BG_ELEVATED,
                                border=ft.Border.all(1, BORDER_SUBTLE),
                                alignment=ft.Alignment(0, 0),
                                content=ft.Icon(icon, size=20, color=ACCENT_BRIGHT),
                            ),
                            ft.Container(
                                bgcolor=BG_INPUT,
                                border=ft.Border.all(1, BORDER_SUBTLE),
                                border_radius=12,
                                padding=ft.Padding.symmetric(horizontal=9, vertical=3),
                                content=ft.Text(tag_text, size=10.5, color=TEXT_SECONDARY),
                            ),
                        ],
                    ),
                    ft.Column(
                        spacing=4,
                        tight=True,
                        controls=[
                            ft.Text(title, size=15, weight=ft.FontWeight.W_700, color=TEXT_PRIMARY),
                            ft.Text(subtitle, size=12, color=TEXT_SECONDARY),
                        ],
                    ),
                    ft.Row(
                        controls=[
                            ft.OutlinedButton(
                                content=cta_label,
                                icon=ft.Icons.ARROW_FORWARD_ROUNDED,
                                style=ft.ButtonStyle(color=TEXT_PRIMARY),
                                on_click=lambda _: self._go(tab_idx),
                            ),
                        ],
                    ),
                ],
            ),
        )

    def _build_layout(self):
        # 1. Encabezado limpio
        brand_icon = (
            ft.Image(src=self._brand_mark_path, width=32, height=32, fit=ft.BoxFit.CONTAIN)
            if os.path.exists(self._brand_mark_path)
            else ft.Icon(ft.Icons.DRAW_ROUNDED, size=26, color=ACCENT_PRIMARY)
        )
        header = ft.Row(
            alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
            spacing=12,
            controls=[
                ft.Row(
                    spacing=12,
                    expand=True,
                    vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    controls=[
                        brand_icon,
                        ft.Column(
                            spacing=2,
                            tight=True,
                            expand=True,
                            controls=[
                                ft.Text(
                                    "Centro de trabajo VERSA",
                                    size=20,
                                    weight=ft.FontWeight.W_700,
                                    color=TEXT_PRIMARY,
                                ),
                                ft.Text(
                                    "Edición local de texto, documentos PDF e imágenes sin salir de tu equipo.",
                                    size=12.5,
                                    color=TEXT_SECONDARY,
                                ),
                            ],
                        ),
                    ],
                ),
                self.engine_badge,
            ],
        )

        # 2. Tarjeta protagonista (ancho completo, flujo limpio sin wrap+expand)
        hero_card = ft.Container(
            bgcolor=BG_CARD,
            border=ft.Border.all(1.3, BORDER_STRONG),
            border_radius=BORDER_RADIUS,
            padding=22,
            content=ft.Row(
                alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                spacing=18,
                controls=[
                    ft.Column(
                        expand=True,
                        spacing=8,
                        tight=True,
                        controls=[
                            ft.Row(
                                spacing=8,
                                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                                controls=[
                                    ft.Container(
                                        bgcolor=ACCENT_EMERALD_SOFT,
                                        border=ft.Border.all(1, ACCENT_PRIMARY),
                                        border_radius=12,
                                        padding=ft.Padding.symmetric(horizontal=9, vertical=3),
                                        content=ft.Text(
                                            "MÓDULO PRINCIPAL",
                                            size=10,
                                            weight=ft.FontWeight.W_700,
                                            color=ACCENT_BRIGHT,
                                        ),
                                    ),
                                    ft.Text(
                                        "Atajo rápido: Ctrl + Enter en el editor",
                                        size=11,
                                        color=TEXT_MUTED,
                                    ),
                                ],
                            ),
                            ft.Text(
                                "Humanizador de Textos IA",
                                size=19,
                                weight=ft.FontWeight.W_700,
                                color=TEXT_PRIMARY,
                            ),
                            ft.Text(
                                "Reescribe párrafos con estilo natural, audita la probabilidad de IA por oración "
                                "con Mapa de Calor, protege términos técnicos y exporta a Word (.docx) limpio.",
                                size=12.5,
                                color=TEXT_SECONDARY,
                            ),
                        ],
                    ),
                    ft.Column(
                        spacing=8,
                        tight=True,
                        horizontal_alignment=ft.CrossAxisAlignment.END,
                        controls=[
                            ft.FilledButton(
                                content="Abrir Humanizador",
                                icon=ft.Icons.EDIT_NOTE_ROUNDED,
                                bgcolor=ACCENT_PRIMARY,
                                color="#FFFFFF",
                                style=ft.ButtonStyle(
                                    padding=ft.Padding.symmetric(horizontal=20, vertical=14),
                                ),
                                on_click=lambda _: self._go(1),
                            ),
                            ft.TextButton(
                                content="Ir a Auditoría de Texto",
                                icon=ft.Icons.FACT_CHECK_OUTLINED,
                                style=ft.ButtonStyle(color=TEXT_SECONDARY),
                                on_click=lambda _: self._go(4),
                            ),
                        ],
                    ),
                ],
            ),
        )

        # 3. Fila secundaria (2 tarjetas equilibradas: altura natural, SIN CrossAxisAlignment.STRETCH en scroll)
        secondary_row = ft.Row(
            spacing=14,
            vertical_alignment=ft.CrossAxisAlignment.START,
            controls=[
                self._build_secondary_card(
                    title="Herramientas PDF",
                    subtitle=(
                        "Edición quirúrgica sobre el diseño original, limpieza de micro-marcas IA, "
                        "escudo científico y reemplazo de imágenes raster por xref."
                    ),
                    cta_label="Abrir Estudio PDF",
                    icon=ft.Icons.PICTURE_AS_PDF_ROUNDED,
                    tab_idx=2,
                    tag_text="Quirúrgico + Canva",
                ),
                self._build_secondary_card(
                    title="Herramientas de Imagen",
                    subtitle=(
                        "Auditoría forense de metadatos, revelado orgánico por intensidad, "
                        "protección de texto/logos, restauración con foto de referencia y lotes."
                    ),
                    cta_label="Abrir Estudio Imagen",
                    icon=ft.Icons.IMAGE_ROUNDED,
                    tab_idx=3,
                    tag_text="Revelado + EXIF",
                ),
            ],
        )

        # 4. Actividad reciente real
        recent_section = ft.Column(
            spacing=8,
            tight=True,
            controls=[
                ft.Row(
                    alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                    vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    controls=[
                        ft.Text(
                            "Actividad reciente",
                            size=13.5,
                            weight=ft.FontWeight.W_700,
                            color=TEXT_PRIMARY,
                        ),
                        ft.Text(
                            "Historial local (app/config/history.json)",
                            size=11,
                            color=TEXT_MUTED,
                        ),
                    ],
                ),
                self.recent_list_col,
            ],
        )

        self.content = ft.Column(
            expand=True,
            spacing=18,
            scroll=ft.ScrollMode.AUTO,
            controls=[
                header,
                hero_card,
                secondary_row,
                recent_section,
            ],
        )
