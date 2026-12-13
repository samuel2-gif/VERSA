import time
import inspect
import flet as ft
from .theme import (
    BG_CARD,
    BG_INPUT,
    BORDER_SUBTLE,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    ACCENT_PRIMARY,
    SAFE_HUMAN_GREEN,
    ALERT_AI_RED,
    score_color,
    score_bg,
)

_IMAGE_HAS_SRC_BASE64 = "src_base64" in inspect.signature(ft.Image.__init__).parameters


def build_base64_image(b64_str: str, height: int = 250) -> ft.Image:
    """
    Construye un control ft.Image desde una cadena Base64 en memoria sin duplicar el payload
    en Flet 1.x (donde `src` acepta base64 directamente) y con clave única para refresco limpio.
    """
    unique_key = f"img_{time.time_ns()}"
    if _IMAGE_HAS_SRC_BASE64:
        return ft.Image(
            src_base64=b64_str,
            fit=ft.BoxFit.CONTAIN,
            height=height,
            border_radius=8,
            gapless_playback=True,
            key=unique_key,
        )
    return ft.Image(
        src=b64_str,
        fit=ft.BoxFit.CONTAIN,
        height=height,
        border_radius=8,
        gapless_playback=True,
        key=unique_key,
    )


def build_score_badge(title: str, ai_prob: float, verdict: str) -> ft.Container:
    """Construye una tarjeta destacada con barra de progreso e indicador de probabilidad IA."""
    col = score_color(ai_prob)
    bg = score_bg(ai_prob)
    return ft.Container(
        bgcolor=bg,
        border=ft.Border.all(1, col),
        border_radius=12,
        padding=14,
        content=ft.Column(
            spacing=6,
            controls=[
                ft.Row(
                    alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                    controls=[
                        ft.Text(title, size=12, weight=ft.FontWeight.W_600, color=TEXT_SECONDARY),
                        ft.Container(
                            bgcolor=col,
                            border_radius=6,
                            padding=ft.Padding.symmetric(horizontal=8, vertical=2),
                            content=ft.Text(
                                f"{ai_prob:.1f}% IA",
                                size=12,
                                weight=ft.FontWeight.BOLD,
                                color="#FFFFFF",
                            ),
                        ),
                    ],
                ),
                ft.ProgressBar(
                    value=min(1.0, max(0.0, ai_prob / 100.0)),
                    color=col,
                    bgcolor=BG_INPUT,
                    height=7,
                    border_radius=4,
                ),
                ft.Text(verdict, size=11, weight=ft.FontWeight.BOLD, color=col),
            ],
        ),
    )


def build_metric_comparison_card(
    label: str,
    val_before: str,
    val_after: str,
    target_hint: str,
    improved: bool = True,
) -> ft.Container:
    """Tarjeta compacta que contrasta el valor Antes vs. Después de una métrica forense."""
    after_col = SAFE_HUMAN_GREEN if improved else ACCENT_PRIMARY
    return ft.Container(
        bgcolor=BG_CARD,
        border=ft.Border.all(1, BORDER_SUBTLE),
        border_radius=10,
        padding=12,
        col={"xs": 6, "sm": 6, "md": 3},
        content=ft.Column(
            spacing=4,
            controls=[
                ft.Text(label, size=11, weight=ft.FontWeight.W_600, color=TEXT_SECONDARY),
                ft.Row(
                    spacing=6,
                    vertical_alignment=ft.CrossAxisAlignment.END,
                    controls=[
                        ft.Text(val_before, size=13, color=ALERT_AI_RED, weight=ft.FontWeight.W_500),
                        ft.Icon(ft.Icons.ARROW_FORWARD_ROUNDED, size=14, color=TEXT_SECONDARY),
                        ft.Text(val_after, size=16, color=after_col, weight=ft.FontWeight.BOLD),
                    ],
                ),
                ft.Text(target_hint, size=10, color=TEXT_SECONDARY, italic=True),
            ],
        ),
    )


def build_palette_strip(title: str, palette_items: list[dict]) -> ft.Container:
    """Renderiza una galería interactiva de muestras cromáticas dominantes con códigos HEX y RGB."""
    swatches = []
    for item in palette_items:
        hex_code = item["hex"]
        r, g, b = item["rgb"]
        pct = item["percentage"]
        sat = item["saturation"]
        swatches.append(
            ft.Container(
                bgcolor=BG_CARD,
                border=ft.Border.all(1, BORDER_SUBTLE),
                border_radius=8,
                padding=8,
                col={"xs": 6, "sm": 4, "md": 2},
                content=ft.Column(
                    spacing=4,
                    horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                    controls=[
                        ft.Container(
                            height=44,
                            border_radius=6,
                            bgcolor=hex_code,
                            border=ft.Border.all(1, BORDER_SUBTLE),
                        ),
                        ft.Text(hex_code, size=12, weight=ft.FontWeight.BOLD, color=TEXT_PRIMARY),
                        ft.Text(f"RGB({r},{g},{b})", size=10, color=TEXT_SECONDARY),
                        ft.Text(f"Área: {pct}% • Sat: {sat}%", size=9.5, color=TEXT_SECONDARY),
                    ],
                ),
            )
        )

    return ft.Container(
        bgcolor=BG_INPUT,
        border=ft.Border.all(1, BORDER_SUBTLE),
        border_radius=10,
        padding=12,
        content=ft.Column(
            spacing=8,
            controls=[
                ft.Text(title, size=13, weight=ft.FontWeight.BOLD, color=TEXT_PRIMARY),
                ft.ResponsiveRow(spacing=8, run_spacing=8, controls=swatches),
            ],
        ),
    )
