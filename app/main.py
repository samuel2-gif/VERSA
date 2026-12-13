import os
import flet as ft
from ui import AppShell
from ui.theme import BG_MAIN, ACCENT_PRIMARY


def main(page: ft.Page):
    base_dir = os.path.dirname(os.path.abspath(__file__))
    icon_path = os.path.join(base_dir, "assets", "brand", "versa_icon.ico")
    sample_image_path = os.path.join(base_dir, "assets", "samples", "muestra_ia_neon.png")

    page.title = "VERSA (Versa Prose Processor)"
    page.theme_mode = ft.ThemeMode.DARK
    page.theme = ft.Theme(color_scheme_seed=ACCENT_PRIMARY)
    page.bgcolor = BG_MAIN
    page.padding = 0
    page.spacing = 0

    try:
        page.window.bgcolor = BG_MAIN
        page.window.width = 1320
        page.window.height = 880
        page.window.min_width = 360
        page.window.min_height = 600
        if os.path.exists(icon_path):
            page.window.icon = icon_path
    except Exception:
        pass

    # Lazy Startup: AppShell pinta la ventana al instante y ejecuta la inicialización pesada en segundo plano
    shell = AppShell(page, sample_image_path=sample_image_path)
    page.add(shell)
    shell.ensure_lazy_startup()


if __name__ == "__main__":
    ft.run(main)
