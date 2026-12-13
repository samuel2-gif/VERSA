import os
import json
import random
import colorsys

CONFIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config")
PERMISSIONS_FILE = os.path.join(CONFIG_DIR, "presentation_permissions.json")


class PresentationStylistEngine:
    """
    Motor de Permisos, Intercepción y Curaduría de Estilos para Presentaciones y Documentos PDF (Parte 2.1):
    - Gestiona permisos persistentes en `config/presentation_permissions.json` para interceptar y editar
      las paletas de colores y tipografías por defecto antes de exportar o generar presentaciones.
    - Bloquea explícitamente los colores típicos de la IA documentados en 'Patrones Visuales de la IA.pdf'
      (degradados neón, azul cian/eléctrico, morados oscuros 'dark mode' genérico y saturación sintética).
    - Incluye un selector aleatorio y curado de paletas orgánicas humanas y combinaciones tipográficas editoriales.
    """

    BANNED_AI_COLOR_SIGNATURES = [
        {"name": "Cian Eléctrico / Neón IA", "hex_examples": ["#00F0FF", "#06B6D4", "#38BDF8", "#22D3EE"]},
        {"name": "Dark Mode Genérico SaaS/IA", "hex_examples": ["#0B0F19", "#0F172A", "#1E1B4B", "#111827"]},
        {"name": "Morado / Violeta Sintético IA", "hex_examples": ["#6366F1", "#8B5CF6", "#A855F7", "#7C3AED"]},
        {"name": "Fucsia / Magenta Neón IA", "hex_examples": ["#D946EF", "#EC4899", "#F43F5E"]},
    ]

    BANNED_AI_FONTS = ["Inter", "Roboto", "Montserrat", "Poppins", "Open Sans", "Arial"]

    CURATED_HUMAN_PALETTES = {
        "terracota_editorial": {
            "id": "terracota_editorial",
            "name": "Editorial Terracota & Papel Antiguo",
            "category": "Cálida / Ensayo / Estrategia",
            "bg_hex": "#FAF6F0",
            "header_bg_hex": "#2B211C",
            "primary_hex": "#C85A32",
            "accent_hex": "#D9A05B",
            "text_hex": "#1E1B18",
            "muted_hex": "#5C6B5E",
            "card_bg_hex": "#F1EAE0",
            "description": "Sustituye el blanco puro y el azul IA por papel marfil cálido, carbón y terracota mineral.",
        },
        "archivo_botanico": {
            "id": "archivo_botanico",
            "name": "Archivo Botánico & Salvia Mineral",
            "category": "Ciencia / Sostenibilidad / Investigación",
            "bg_hex": "#F4F6F0",
            "header_bg_hex": "#1E3024",
            "primary_hex": "#3B5A45",
            "accent_hex": "#B87D4B",
            "text_hex": "#1C241E",
            "muted_hex": "#687865",
            "card_bg_hex": "#E8ECE2",
            "description": "Tonos clorofila desaturados, musgo profundo y tierra siena sin verdes neón.",
        },
        "suizo_marfil": {
            "id": "suizo_marfil",
            "name": "Suizo Cálido Marfil & Grafito",
            "category": "Arquitectura / Finanzas / Reporte Técnico",
            "bg_hex": "#F7F5F0",
            "header_bg_hex": "#22201E",
            "primary_hex": "#A63A2B",
            "accent_hex": "#6E6A63",
            "text_hex": "#181818",
            "muted_hex": "#736E65",
            "card_bg_hex": "#ECE8DF",
            "description": "Rigor tipográfico de la Escuela Suiza sobre papel algodón con acento rojo ladrillo.",
        },
        "prensa_nordica": {
            "id": "prensa_nordica",
            "name": "Prensa Nórdica & Ocre Mineral",
            "category": "Periodismo / Educación / Humanidades",
            "bg_hex": "#F2EFE9",
            "header_bg_hex": "#232C33",
            "primary_hex": "#4A6274",
            "accent_hex": "#C2842F",
            "text_hex": "#222629",
            "muted_hex": "#756F67",
            "card_bg_hex": "#E6E1D8",
            "description": "Azul pizarra apagado (no cian), ocre mineral dorado y gris cálido de imprenta.",
        },
        "estudio_analogico": {
            "id": "estudio_analogico",
            "name": "Estudio Analógico & Pino Profundo",
            "category": "Cultura / Fotografía / Diseño",
            "bg_hex": "#EFECE6",
            "header_bg_hex": "#1B2B23",
            "primary_hex": "#2D4F3E",
            "accent_hex": "#B55D3D",
            "text_hex": "#1A211E",
            "muted_hex": "#6D685F",
            "card_bg_hex": "#E4DFD5",
            "description": "Inspirada en papel fotográfico analógico mate con verde pino profundo y cobre.",
        },
    }

    CURATED_HUMAN_TYPOGRAPHY = {
        "editorial_serif_sans": {
            "id": "editorial_serif_sans",
            "name": "Crónica Editorial (Serif Georgia/Times + Cursiva + Sans Humanista)",
            "title_font": "tibo",
            "subtitle_font": "tiit",
            "body_font": "helv",
            "caption_font": "cour",
            "title_label": "Serif Alto Contraste (Georgia / Times Bold)",
            "body_label": "Sans Humanista Sobria + Notas Monospace",
            "line_height": 1.32,
            "asymmetric_rule": True,
        },
        "monografia_academica": {
            "id": "monografia_academica",
            "name": "Monografía Académica (Garamond/Times Serif + Folio Monospace)",
            "title_font": "tibo",
            "subtitle_font": "tiit",
            "body_font": "tiro",
            "caption_font": "cobo",
            "title_label": "Serif Clásica (Garamond / Times Bold)",
            "body_label": "Cuerpo Serif Editorial (Times Roman) + Cifras Courier",
            "line_height": 1.36,
            "asymmetric_rule": True,
        },
        "ensayo_suizo_calido": {
            "id": "ensayo_suizo_calido",
            "name": "Ensayo Suizo Asimétrico (Titular Arquitectónico + Cuerpo Serif)",
            "title_font": "hebo",
            "subtitle_font": "tiit",
            "body_font": "tiro",
            "caption_font": "cour",
            "title_label": "Titular Suizo Sobrio + Bajada en Cursiva Serif",
            "body_label": "Cuerpo Serif de Lectura Prolongada",
            "line_height": 1.34,
            "asymmetric_rule": True,
        },
    }

    @staticmethod
    def hex_to_rgb01(hex_str: str) -> tuple[float, float, float]:
        clean = (hex_str or "#FAF6F0").strip().lstrip("#")
        if len(clean) != 6:
            return (0.98, 0.96, 0.94)
        try:
            return (
                int(clean[0:2], 16) / 255.0,
                int(clean[2:4], 16) / 255.0,
                int(clean[4:6], 16) / 255.0,
            )
        except Exception:
            return (0.98, 0.96, 0.94)

    @classmethod
    def is_ai_biased_color(cls, hex_str: str) -> tuple[bool, str]:
        """
        Evalúa si un color HEX pertenece a los sesgos visuales típicos de la IA
        (azul cian eléctrico, neón saturado, morado sintético o dark mode genérico).
        """
        r, g, b = cls.hex_to_rgb01(hex_str)
        h, s, v = colorsys.rgb_to_hsv(r, g, b)
        hue_deg = h * 360.0

        if 175.0 <= hue_deg <= 218.0 and s > 0.65 and v > 0.65:
            return True, f"Cian/Azul Eléctrico IA detectado ({hex_str}, Hue={hue_deg:.0f}°, Sat={s*100:.0f}%)"
        if 250.0 <= hue_deg <= 335.0 and s > 0.52:
            return True, f"Morado/Magenta Sintético IA detectado ({hex_str}, Hue={hue_deg:.0f}°, Sat={s*100:.0f}%)"
        if 210.0 <= hue_deg <= 285.0 and v < 0.24 and s > 0.32:
            return True, f"Fondo Dark Mode Genérico IA detectado ({hex_str})"
        if s > 0.85 and v > 0.85:
            return True, f"Saturación Neón Artificial detectada ({hex_str}, Sat={s*100:.0f}%)"
        return False, "Color orgánico dentro de rango humano"

    @classmethod
    def default_permissions_config(cls) -> dict:
        pal = cls.CURATED_HUMAN_PALETTES["terracota_editorial"]
        typ = cls.CURATED_HUMAN_TYPOGRAPHY["editorial_serif_sans"]
        return {
            "allow_palette_interception": True,
            "allow_typography_override": True,
            "block_ai_neon_colors": True,
            "enforce_asymmetric_editorial_layout": True,
            "enforce_real_internet_images_only": True,
            "active_palette_id": pal["id"],
            "active_typography_id": typ["id"],
            "custom_palette": {
                "bg_hex": pal["bg_hex"],
                "header_bg_hex": pal["header_bg_hex"],
                "primary_hex": pal["primary_hex"],
                "accent_hex": pal["accent_hex"],
                "text_hex": pal["text_hex"],
                "muted_hex": pal["muted_hex"],
                "card_bg_hex": pal["card_bg_hex"],
            },
        }

    @classmethod
    def load_permissions(cls) -> dict:
        os.makedirs(CONFIG_DIR, exist_ok=True)
        defaults = cls.default_permissions_config()
        if not os.path.exists(PERMISSIONS_FILE):
            cls.save_permissions(defaults)
            return defaults
        try:
            with open(PERMISSIONS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                merged = {**defaults, **data}
                if "custom_palette" in data and isinstance(data["custom_palette"], dict):
                    merged["custom_palette"] = {**defaults["custom_palette"], **data["custom_palette"]}
                return merged
        except Exception:
            pass
        return defaults

    @classmethod
    def save_permissions(cls, config_data: dict) -> dict:
        os.makedirs(CONFIG_DIR, exist_ok=True)
        # Si el bloqueo de colores IA está activo, sanitizar cualquier HEX personalizado que sea neón/cian/morado
        if config_data.get("block_ai_neon_colors", True) and "custom_palette" in config_data:
            fallback_pal = cls.CURATED_HUMAN_PALETTES.get(
                config_data.get("active_palette_id", "terracota_editorial"),
                cls.CURATED_HUMAN_PALETTES["terracota_editorial"],
            )
            cp = config_data["custom_palette"]
            for key in ("bg_hex", "header_bg_hex", "primary_hex", "accent_hex", "text_hex", "muted_hex"):
                val = cp.get(key, fallback_pal.get(key, "#FAF6F0"))
                is_ai, _ = cls.is_ai_biased_color(val)
                if is_ai:
                    cp[key] = fallback_pal[key]

        try:
            with open(PERMISSIONS_FILE, "w", encoding="utf-8") as f:
                json.dump(config_data, f, ensure_ascii=False, indent=2)
        except Exception:
            pass
        return config_data

    @classmethod
    def pick_random_curated_style(cls, current_palette_id: str | None = None) -> dict:
        """
        Selecciona aleatoriamente una paleta orgánica humana y una combinación tipográfica editorial
        del catálogo curado (evitando repetir la paleta actual si es posible) y guarda la configuración.
        """
        cfg = cls.load_permissions()
        pal_keys = list(cls.CURATED_HUMAN_PALETTES.keys())
        if current_palette_id and len(pal_keys) > 1 and current_palette_id in pal_keys:
            pal_keys = [k for k in pal_keys if k != current_palette_id]
        chosen_pal_key = random.choice(pal_keys)
        chosen_typ_key = random.choice(list(cls.CURATED_HUMAN_TYPOGRAPHY.keys()))

        pal = cls.CURATED_HUMAN_PALETTES[chosen_pal_key]
        typ = cls.CURATED_HUMAN_TYPOGRAPHY[chosen_typ_key]

        cfg["active_palette_id"] = pal["id"]
        cfg["active_typography_id"] = typ["id"]
        cfg["custom_palette"] = {
            "bg_hex": pal["bg_hex"],
            "header_bg_hex": pal["header_bg_hex"],
            "primary_hex": pal["primary_hex"],
            "accent_hex": pal["accent_hex"],
            "text_hex": pal["text_hex"],
            "muted_hex": pal["muted_hex"],
            "card_bg_hex": pal["card_bg_hex"],
        }
        cls.save_permissions(cfg)
        return {
            "permissions": cfg,
            "palette": pal,
            "typography": typ,
        }

    @classmethod
    def apply_palette_by_id(cls, palette_id: str, typography_id: str | None = None) -> dict:
        cfg = cls.load_permissions()
        pal = cls.CURATED_HUMAN_PALETTES.get(palette_id, cls.CURATED_HUMAN_PALETTES["terracota_editorial"])
        cfg["active_palette_id"] = pal["id"]
        cfg["custom_palette"] = {
            "bg_hex": pal["bg_hex"],
            "header_bg_hex": pal["header_bg_hex"],
            "primary_hex": pal["primary_hex"],
            "accent_hex": pal["accent_hex"],
            "text_hex": pal["text_hex"],
            "muted_hex": pal["muted_hex"],
            "card_bg_hex": pal["card_bg_hex"],
        }
        if typography_id and typography_id in cls.CURATED_HUMAN_TYPOGRAPHY:
            cfg["active_typography_id"] = typography_id
        cls.save_permissions(cfg)
        return cfg

    @classmethod
    def get_active_style_bundle(cls) -> dict:
        cfg = cls.load_permissions()
        pal_base = cls.CURATED_HUMAN_PALETTES.get(
            cfg.get("active_palette_id", "terracota_editorial"),
            cls.CURATED_HUMAN_PALETTES["terracota_editorial"],
        )
        typ = cls.CURATED_HUMAN_TYPOGRAPHY.get(
            cfg.get("active_typography_id", "editorial_serif_sans"),
            cls.CURATED_HUMAN_TYPOGRAPHY["editorial_serif_sans"],
        )
        cp = cfg.get("custom_palette", {})
        merged_pal = {**pal_base, **cp}
        return {
            "permissions": cfg,
            "palette": merged_pal,
            "typography": typ,
        }
