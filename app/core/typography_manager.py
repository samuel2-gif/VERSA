import json
import os
from copy import deepcopy


CONFIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config")
TYPOGRAPHY_STATE_FILE = os.path.join(CONFIG_DIR, "typography_state.json")

# Banco curado de tipografías seguras en Windows con soporte completo de español (áéíóúüñ¿¡).
# Regla estricta: dentro de un mismo PDF siempre se usa UNA sola familia tipográfica.
CURATED_WINDOWS_FONTS: list[dict] = [
    {
        "id": "georgia",
        "name": "Georgia",
        "family": "Georgia",
        "category": "Serif Editorial",
        "description": "Clásica, cálida y excelente para lectura prolongada y ensayos.",
        "preview_sample": "Ágil redacción editorial en español: precisión, ritmo y claridad tipográfica.",
        "windows_files": ["georgia.ttf", "georgiab.ttf", "georgiai.ttf"],
    },
    {
        "id": "segoe_ui",
        "name": "Segoe UI",
        "family": "Segoe UI",
        "category": "Sans-Serif Moderna",
        "description": "Limpia, neutra y nativa de Windows; ideal para informes ejecutivos.",
        "preview_sample": "Diseño limpio y contemporáneo con acentos claros: ñ, á, é, í, ó, ú, ü.",
        "windows_files": ["segoeui.ttf", "segoeuib.ttf", "segoeuii.ttf"],
    },
    {
        "id": "constantia",
        "name": "Constantia",
        "family": "Constantia",
        "category": "Serif Académica",
        "description": "Serif nativa (.ttf) de Windows diseñada para lectura técnica y académica equilibrada.",
        "preview_sample": "Análisis riguroso de resultados: consistencia estructural y tono sobrio.",
        "windows_files": ["constan.ttf", "constanb.ttf", "constani.ttf"],
    },
    {
        "id": "trebuchet_ms",
        "name": "Trebuchet MS",
        "family": "Trebuchet MS",
        "category": "Sans-Serif Humanista",
        "description": "Humanista y expresiva, útil para guías visuales e infografías.",
        "preview_sample": "Narrativa visual equilibrada sin caer en plantillas rígidas ni recargadas.",
        "windows_files": ["trebuc.ttf", "trebucbd.ttf", "trebucit.ttf"],
    },
    {
        "id": "garamond",
        "name": "Garamond",
        "family": "Garamond",
        "category": "Serif Literaria",
        "description": "Elegancia de libro impreso con trazo orgánico y alto carácter humano.",
        "preview_sample": "Estética editorial clásica: respiración visual y tipografía unificada.",
        "windows_files": ["gara.ttf", "garabd.ttf", "garait.ttf"],
    },
    {
        "id": "calibri",
        "name": "Calibri",
        "family": "Calibri",
        "category": "Sans-Serif Técnica",
        "description": "Compacta, amigable y universal para documentos corporativos y técnicos.",
        "preview_sample": "Documentación clara y directa en español con una sola familia tipográfica.",
        "windows_files": ["calibri.ttf", "calibrib.ttf", "calibrii.ttf"],
    },
]

_FONTS_BY_ID: dict[str, dict] = {f["id"]: f for f in CURATED_WINDOWS_FONTS}


class TypographyManager:
    """
    Gestor de Tipografía de VERSA:
    - Banco curado de 6 tipografías seguras en Windows con soporte total del español.
    - Regla estricta: 1 sola familia tipográfica por PDF (nunca mezclar fuentes).
    - Modo Automático (`auto`): rota automáticamente evitando repetir la última fuente usada.
    - Modo Manual (`manual`): permite elegir directamente la fuente desde la interfaz.
    """

    @classmethod
    def list_fonts(cls) -> list[dict]:
        return [deepcopy(f) for f in CURATED_WINDOWS_FONTS]

    @classmethod
    def get_font(cls, font_id: str) -> dict:
        key = str(font_id or "").strip().lower()
        if key == "cambria":
            key = "constantia"
        return deepcopy(_FONTS_BY_ID.get(key, CURATED_WINDOWS_FONTS[0]))

    @classmethod
    def default_state(cls) -> dict:
        return {
            "mode": "auto",  # "auto" (rotación) | "manual"
            "manual_font_id": "georgia",
            "last_used_font_id": "",
            "single_family_enforced": True,
        }

    @classmethod
    def load_state(cls) -> dict:
        default = cls.default_state()
        if not os.path.exists(TYPOGRAPHY_STATE_FILE):
            return default
        try:
            with open(TYPOGRAPHY_STATE_FILE, "r", encoding="utf-8") as f:
                raw = json.load(f)
            if not isinstance(raw, dict):
                return default
            mode = str(raw.get("mode") or "auto").strip().lower()
            if mode not in ("auto", "manual"):
                mode = "auto"
            manual_id = str(raw.get("manual_font_id") or "georgia").strip().lower()
            if manual_id == "cambria":
                manual_id = "constantia"
            if manual_id not in _FONTS_BY_ID:
                manual_id = "georgia"
            last_id = str(raw.get("last_used_font_id") or "").strip().lower()
            if last_id == "cambria":
                last_id = "constantia"
            if last_id and last_id not in _FONTS_BY_ID:
                last_id = ""
            return {
                "mode": mode,
                "manual_font_id": manual_id,
                "last_used_font_id": last_id,
                "single_family_enforced": True,
            }
        except Exception:
            return default

    @classmethod
    def save_state(cls, state: dict) -> dict:
        os.makedirs(CONFIG_DIR, exist_ok=True)
        clean = {
            "mode": "manual" if str(state.get("mode", "auto")).lower() == "manual" else "auto",
            "manual_font_id": state.get("manual_font_id") if state.get("manual_font_id") in _FONTS_BY_ID else "georgia",
            "last_used_font_id": state.get("last_used_font_id") if state.get("last_used_font_id") in _FONTS_BY_ID else "",
            "single_family_enforced": True,
        }
        tmp = TYPOGRAPHY_STATE_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(clean, f, ensure_ascii=False, indent=2)
        os.replace(tmp, TYPOGRAPHY_STATE_FILE)
        return clean

    @classmethod
    def set_mode(cls, mode: str) -> dict:
        st = cls.load_state()
        st["mode"] = "manual" if str(mode).strip().lower() == "manual" else "auto"
        return cls.save_state(st)

    @classmethod
    def set_manual_font(cls, font_id: str) -> dict:
        st = cls.load_state()
        if font_id in _FONTS_BY_ID:
            st["manual_font_id"] = font_id
        return cls.save_state(st)

    @classmethod
    def _next_rotated_font_id(cls, last_used_id: str) -> str:
        ids = [f["id"] for f in CURATED_WINDOWS_FONTS]
        if not last_used_id or last_used_id not in ids:
            return ids[0]
        next_idx = (ids.index(last_used_id) + 1) % len(ids)
        return ids[next_idx]

    @classmethod
    def resolve_font_for_pdf(cls, commit_rotation: bool = False) -> dict:
        """
        Resuelve la ÚNICA familia tipográfica a aplicar al siguiente PDF:
        - En modo `manual`: devuelve la fuente seleccionada por el usuario.
        - En modo `auto`: devuelve una fuente distinta a `last_used_font_id`.
        Si `commit_rotation=True`, registra la fuente seleccionada como `last_used_font_id`.
        """
        st = cls.load_state()
        if st["mode"] == "manual":
            chosen_id = st["manual_font_id"]
        else:
            chosen_id = cls._next_rotated_font_id(st["last_used_font_id"])

        font_obj = cls.get_font(chosen_id)
        if commit_rotation:
            st["last_used_font_id"] = chosen_id
            cls.save_state(st)

        return {
            "mode": st["mode"],
            "single_family_enforced": True,
            "last_used_font_id": st["last_used_font_id"],
            "font": font_obj,
        }
