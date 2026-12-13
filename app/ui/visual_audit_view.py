import os
import flet as ft
from core import PDFVisualAuditor, PDFMetadataSanitizer, VisualAuditReport
from .theme import (
    BORDER_RADIUS,
    BG_CARD,
    BG_INPUT,
    BORDER_SUBTLE,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    TEXT_MUTED,
    ACCENT_PRIMARY,
    ACCENT_SLATE,
    SAFE_HUMAN_GREEN,
    WARN_AMBER,
    ALERT_AI_RED,
)


class VisualAuditPDFPanel(ft.Container):
    """
    Sub-pestaña 'Auditoría Visual (PDF)' dentro de Auditoría:
    - Permite subir un PDF (o cargar el PDF de muestra).
    - Muestra el puntaje de humanidad visual (0-100), veredicto y métricas clave.
    - Muestra los 5 colores dominantes como muestras visuales con código HEX y porcentaje.
    - Lista alertas de cajas Bento/IA, clipping de márgenes, huellas de prompt y metadatos.
    - Incluye botón rápido 'Limpiar Metadatos del PDF' (estándar + XMP + EXIF/C2PA).
    """

    def __init__(self, page: ft.Page, file_picker: ft.FilePicker | None):
        super().__init__(expand=True)
        self.app_page = page
        self.file_picker = file_picker
        self.current_pdf_path: str | None = None
        self.last_report: VisualAuditReport | None = None

        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.sample_pdf_path = os.path.join(base_dir, "assets", "samples", "muestra_canva_ia.pdf")

        self.file_status_text = ft.Text(
            "Sube un archivo PDF para auditar su estética visual, densidad, paleta y metadatos.",
            size=12,
            color=TEXT_SECONDARY,
        )
        self.clean_meta_btn = ft.FilledButton(
            content="Limpiar Metadatos del PDF",
            icon=ft.Icons.CLEANING_SERVICES_ROUNDED,
            bgcolor=ACCENT_SLATE,
            color="#FFFFFF",
            disabled=True,
            on_click=self._on_clean_metadata_click,
        )
        self.clean_status_text = ft.Text("", size=11.5, color=SAFE_HUMAN_GREEN, visible=False)

        self.score_card_holder = ft.Container(visible=False)
        self.metrics_row = ft.ResponsiveRow(spacing=10, run_spacing=10)
        self.palette_row = ft.Row(spacing=10, run_spacing=10, wrap=True)
        self.palette_profile_text = ft.Text("", size=12, weight=ft.FontWeight.W_600, color=TEXT_PRIMARY)
        self.alerts_column = ft.Column(spacing=6)
        self.results_column = ft.Column(spacing=12, visible=False)

        self._build_layout()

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

    async def _on_pick_pdf(self, e):
        if not self.file_picker:
            self._show_toast("Selector de archivos no disponible.", WARN_AMBER)
            return
        files = await self.file_picker.pick_files(
            dialog_title="Seleccionar PDF para Auditoría Visual",
            allowed_extensions=["pdf"],
            allow_multiple=False,
        )
        if files and len(files) > 0 and files[0].path:
            self.audit_pdf_file(files[0].path)

    def _on_load_sample_pdf(self, e):
        if os.path.exists(self.sample_pdf_path):
            self.audit_pdf_file(self.sample_pdf_path)
        else:
            self._show_toast("No se encontró el PDF de muestra en assets/samples.", WARN_AMBER)

    def audit_pdf_file(self, pdf_path: str):
        if not pdf_path or not os.path.exists(pdf_path):
            self._show_toast("El archivo PDF seleccionado no existe.", ALERT_AI_RED)
            return
        try:
            report = PDFVisualAuditor.audit_pdf(pdf_path)
        except Exception as exc:
            self._show_toast(f"Error al auditar PDF: {exc}", ALERT_AI_RED)
            return

        self.current_pdf_path = pdf_path
        self.last_report = report
        self.file_status_text.value = f"PDF auditado: {os.path.basename(pdf_path)} ({report.page_count} pág.)"
        self.file_status_text.color = TEXT_PRIMARY
        self.clean_meta_btn.disabled = False
        self._render_report(report)
        try:
            self.app_page.update()
        except Exception:
            pass

    def _on_clean_metadata_click(self, e):
        if not self.current_pdf_path or not os.path.exists(self.current_pdf_path):
            return
        res = PDFMetadataSanitizer.sanitize_pdf(
            input_path=self.current_pdf_path,
            output_path=None,  # crea <nombre>_sanitized.pdf sin sobrescribir el original del usuario
            clean_embedded_images=True,
            stage="auditoria_visual",
        )
        if not res.get("success"):
            self._show_toast(f"Error al limpiar metadatos: {res.get('error', 'desconocido')}", ALERT_AI_RED)
            return

        out_path = res["output_path"]
        self.clean_status_text.value = f"{res['message']} Guardado en: {out_path}"
        self.clean_status_text.color = SAFE_HUMAN_GREEN
        self.clean_status_text.visible = True
        self._show_toast(f"Metadatos eliminados. PDF limpio: {os.path.basename(out_path)}", SAFE_HUMAN_GREEN)
        # Re-auditar el PDF recién limpiado para confirmar 0 metadatos rastreables
        self.audit_pdf_file(out_path)

    def _build_metric_tile(self, title: str, value: str, subtitle: str, accent_color: str) -> ft.Container:
        return ft.Container(
            col={"xs": 12, "sm": 6, "md": 3},
            bgcolor=BG_INPUT,
            border=ft.Border.all(1, BORDER_SUBTLE),
            border_radius=BORDER_RADIUS,
            padding=12,
            content=ft.Column(
                spacing=3,
                controls=[
                    ft.Text(title, size=11, color=TEXT_SECONDARY),
                    ft.Text(value, size=18, weight=ft.FontWeight.BOLD, color=accent_color),
                    ft.Text(subtitle, size=10.5, color=TEXT_MUTED),
                ],
            ),
        )

    def _render_report(self, report: VisualAuditReport):
        score = report.humanity_score
        if score >= 78.0:
            score_col = SAFE_HUMAN_GREEN
        elif score >= 52.0:
            score_col = WARN_AMBER
        else:
            score_col = ALERT_AI_RED

        self.score_card_holder.visible = True
        self.score_card_holder.content = ft.Container(
            bgcolor=BG_INPUT,
            border=ft.Border.all(1.5, score_col),
            border_radius=BORDER_RADIUS,
            padding=14,
            content=ft.Row(
                alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                wrap=True,
                controls=[
                    ft.Column(
                        spacing=3,
                        controls=[
                            ft.Text("PUNTAJE DE HUMANIDAD VISUAL", size=11, weight=ft.FontWeight.W_600, color=TEXT_SECONDARY),
                            ft.Text(report.verdict, size=15, weight=ft.FontWeight.BOLD, color=TEXT_PRIMARY),
                            ft.Text(
                                f"Páginas: {report.page_count} | Perfil cromático: {report.palette_profile}",
                                size=11.5,
                                color=TEXT_SECONDARY,
                            ),
                        ],
                    ),
                    ft.Container(
                        bgcolor=BG_CARD,
                        border=ft.Border.all(1.5, score_col),
                        border_radius=12,
                        padding=ft.Padding.symmetric(horizontal=18, vertical=10),
                        content=ft.Text(
                            f"{score:.0f} / 100",
                            size=22,
                            weight=ft.FontWeight.BOLD,
                            color=score_col,
                        ),
                    ),
                ],
            ),
        )

        # Métricas concretas
        box_pct = report.box_saturation_ratio * 100.0
        box_col = ALERT_AI_RED if report.box_saturation_alert else (WARN_AMBER if box_pct > 50 else SAFE_HUMAN_GREEN)
        dens_alert = bool(report.density_details.get("monotonous_density_alert", False))
        dens_col = WARN_AMBER if dens_alert else SAFE_HUMAN_GREEN
        clip_col = ALERT_AI_RED if report.clipping_alerts else SAFE_HUMAN_GREEN
        leak_col = ALERT_AI_RED if report.prompt_leaks else SAFE_HUMAN_GREEN

        self.metrics_row.controls = [
            self._build_metric_tile(
                "Saturación de Cajas (Bento)",
                f"{box_pct:.0f}%",
                "Alerta IA si supera 70%" if report.box_saturation_alert else "Dentro de rango editorial",
                box_col,
            ),
            self._build_metric_tile(
                "Burstiness de Densidad",
                f"{report.density_burstiness:.2f}",
                f"Blanco medio: {report.density_details.get('whitespace_mean_pct', 0):.0f}% | Desv. pal: {report.density_details.get('words_std', 0):.1f}",
                dens_col,
            ),
            self._build_metric_tile(
                "Recortes de Margen (Clipping)",
                str(len(report.clipping_alerts)),
                "Bloques tocando bordes" if report.clipping_alerts else "Márgenes limpios",
                clip_col,
            ),
            self._build_metric_tile(
                "Huellas de Prompt / Sin Cierre",
                str(len(report.prompt_leaks)),
                "Etiquetas IA o párrafos cortados" if report.prompt_leaks else "Sin fugas detectadas",
                leak_col,
            ),
        ]

        # 5 colores dominantes con muestras visuales HEX
        self.palette_profile_text.value = f"Clasificación cromática: {report.palette_profile}"
        self.palette_profile_text.color = ALERT_AI_RED if report.palette_is_ai_cliche else SAFE_HUMAN_GREEN
        swatch_controls = []
        for sw in report.dominant_hex[:5]:
            hx = sw.get("hex", "#000000")
            pct = sw.get("ratio_pct", 0.0)
            hsv = sw.get("hsv", [0, 0, 0])
            swatch_controls.append(
                ft.Container(
                    width=138,
                    bgcolor=BG_INPUT,
                    border=ft.Border.all(1, BORDER_SUBTLE),
                    border_radius=BORDER_RADIUS,
                    padding=8,
                    content=ft.Column(
                        spacing=5,
                        controls=[
                            ft.Container(
                                height=42,
                                border_radius=6,
                                bgcolor=hx,
                                border=ft.Border.all(1, BORDER_SUBTLE),
                            ),
                            ft.Text(hx, size=12, weight=ft.FontWeight.BOLD, color=TEXT_PRIMARY),
                            ft.Text(f"{pct:.1f}% • S:{hsv[1]:.0f}% V:{hsv[2]:.0f}%", size=10, color=TEXT_MUTED),
                        ],
                    ),
                )
            )
        self.palette_row.controls = swatch_controls

        # Alertas detalladas
        alert_items: list[ft.Control] = []
        if report.alerts:
            for a_txt in report.alerts:
                alert_items.append(
                    ft.Row(
                        spacing=8,
                        vertical_alignment=ft.CrossAxisAlignment.START,
                        controls=[
                            ft.Icon(ft.Icons.WARNING_AMBER_ROUNDED, size=16, color=WARN_AMBER),
                            ft.Text(a_txt, size=12, color=TEXT_PRIMARY, expand=True),
                        ],
                    )
                )
        else:
            alert_items.append(
                ft.Row(
                    spacing=8,
                    controls=[
                        ft.Icon(ft.Icons.CHECK_CIRCLE_OUTLINE_ROUNDED, size=16, color=SAFE_HUMAN_GREEN),
                        ft.Text("Sin alertas visuales ni metadatos rastreables detectados.", size=12, color=SAFE_HUMAN_GREEN),
                    ],
                )
            )

        for cl in report.clipping_alerts[:4]:
            alert_items.append(
                ft.Text(
                    f"  • Clipping Pág. {cl['page']} (borde {', '.join(cl['sides'])}): «{cl['snippet']}»",
                    size=11,
                    color=TEXT_SECONDARY,
                )
            )
        for lk in report.prompt_leaks[:5]:
            alert_items.append(
                ft.Text(
                    f"  • Huella Pág. {lk['page']} [{lk['match']}]: «{lk['snippet']}»",
                    size=11,
                    color=ALERT_AI_RED,
                )
            )

        self.alerts_column.controls = alert_items
        self.results_column.visible = True

    def _build_layout(self):
        self.results_column.controls = [
            self.score_card_holder,
            self.metrics_row,
            ft.Container(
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
                                ft.Text("5 Colores Dominantes (HEX / HSV)", size=13.5, weight=ft.FontWeight.W_600, color=TEXT_PRIMARY),
                                self.palette_profile_text,
                            ],
                        ),
                        self.palette_row,
                    ],
                ),
            ),
            ft.Container(
                bgcolor=BG_CARD,
                border=ft.Border.all(1, BORDER_SUBTLE),
                border_radius=BORDER_RADIUS,
                padding=14,
                content=ft.Column(
                    spacing=8,
                    controls=[
                        ft.Text("Alertas de Cajas, Recortes, Huellas de Prompt y Metadatos", size=13.5, weight=ft.FontWeight.W_600, color=TEXT_PRIMARY),
                        self.alerts_column,
                    ],
                ),
            ),
        ]

        header_card = ft.Container(
            bgcolor=BG_CARD,
            border=ft.Border.all(1, BORDER_SUBTLE),
            border_radius=BORDER_RADIUS,
            padding=16,
            content=ft.Column(
                spacing=10,
                controls=[
                    ft.Row(
                        spacing=10,
                        wrap=True,
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                        controls=[
                            ft.FilledButton(
                                content="Subir PDF para Auditar",
                                icon=ft.Icons.UPLOAD_FILE_ROUNDED,
                                bgcolor=ACCENT_PRIMARY,
                                color="#FFFFFF",
                                on_click=self._on_pick_pdf,
                            ),
                            self.clean_meta_btn,
                        ],
                    ),
                    self.file_status_text,
                    self.clean_status_text,
                ],
            ),
        )

        self.content = ft.Column(
            spacing=14,
            controls=[
                header_card,
                self.results_column,
            ],
        )
