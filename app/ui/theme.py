"""
Tokens de diseño VERSA (Versa Prose Processor) — Design System Dark Emerald (`v10.55`).
Paleta sobria, editorial y de alto contraste sobre superficies verde-bosque oscuro:
- Fondo base: #090D0B
- Superficie de paneles / sidebar: #0E1511
- Tarjetas: #131C17 / Elevadas: #18231C
- Inputs: #0C120F
- Bordes: #26352C (sutil) / #34483B (fuerte)
- Marca Emerald: #10B981 (primario), #34D399 (brillo), #047857 (oscuro), #064E3B (suave)
"""

MOBILE_BREAKPOINT = 768
BORDER_RADIUS = 12

# Superficies Dark Emerald VERSA
BG_MAIN = "#090D0B"
BG_PANEL = "#0E1511"
BG_CARD = "#131C17"
BG_ELEVATED = "#18231C"
BG_INPUT = "#0C120F"
BORDER_SUBTLE = "#26352C"
BORDER_STRONG = "#34483B"

# Tipografía de alto contraste limpio
TEXT_PRIMARY = "#F0FDF4"
TEXT_SECONDARY = "#A7B7AC"
TEXT_MUTED = "#718278"

# Identidad VERSA — Gama Emerald Green
ACCENT_PRIMARY = "#10B981"
ACCENT_EMERALD = "#10B981"
ACCENT_BRIGHT = "#34D399"
ACCENT_DARK = "#047857"
ACCENT_MUTED = "#064E3B"
ACCENT_EMERALD_SOFT = "#064E3B"
ACCENT_SLATE = "#4B6358"
ACCENT_PURPLE = "#4B6358"  # Alias de compatibilidad para vistas secundarias

# Estados semánticos estrictos (alto contraste sobre #090D0B / #131C17)
ALERT_AI_RED = "#F87171"
ALERT_AI_BG = "#2A1416"
WARN_AMBER = "#FBBF24"
WARN_BG = "#282010"
SAFE_HUMAN_GREEN = "#34D399"
SAFE_HUMAN_BG = "#0B291E"

# Fondos traslúcidos suaves para Mapa de Calor por oración (sin emojis)
HEATMAP_LOW_BG = "#2234D399"
HEATMAP_MED_BG = "#26FBBF24"
HEATMAP_HIGH_BG = "#2EF87171"


def score_color(ai_score: float) -> str:
    """Retorna el color semántico según el porcentaje de probabilidad de IA."""
    if ai_score > 45.0:
        return ALERT_AI_RED
    if ai_score >= 25.0:
        return WARN_AMBER
    return SAFE_HUMAN_GREEN


def score_bg(ai_score: float) -> str:
    """Retorna el fondo suave semántico según el porcentaje de probabilidad de IA."""
    if ai_score > 45.0:
        return ALERT_AI_BG
    if ai_score >= 25.0:
        return WARN_BG
    return SAFE_HUMAN_BG


def heatmap_bg(ai_score: float) -> str:
    """Retorna el fondo traslúcido sutil para resaltar una oración en el Mapa de Calor."""
    if ai_score > 45.0:
        return HEATMAP_HIGH_BG
    if ai_score >= 20.0:
        return HEATMAP_MED_BG
    return HEATMAP_LOW_BG


def tier_color(tier_id: str) -> str:
    """Retorna el color discreto del nivel de calibración."""
    if tier_id == "critico":
        return ALERT_AI_RED
    if tier_id == "maestro":
        return SAFE_HUMAN_GREEN
    return WARN_AMBER
