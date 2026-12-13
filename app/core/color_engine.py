import colorsys
import json
import os
import re
from copy import deepcopy
from datetime import datetime


CONFIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config")
COLOR_STATE_FILE = os.path.join(CONFIG_DIR, "color_palette_state.json")
USER_PRESETS_FILE = os.path.join(CONFIG_DIR, "user_presets.json")

HEX_REGEX = re.compile(r"^#?([0-9A-Fa-f]{6})$")

COLOR_ROLES: list[tuple[str, str, str]] = [
    ("fondo", "Fondo del lienzo", "Color base de la página del PDF"),
    ("texto_principal", "Texto principal", "Cuerpo de párrafos y lectura principal (WCAG >= 4.5:1)"),
    ("texto_secundario", "Texto secundario", "Subtítulos, pies de foto y notas (WCAG >= 4.5:1)"),
    ("acento_primario", "Acento primario", "Títulos principales, énfasis y encabezados (WCAG >= 3.0:1)"),
    ("acento_secundario", "Acento secundario", "Detalles complementarios, etiquetas y líneas (WCAG >= 3.0:1)"),
    ("superficie_suave", "Superficie suave", "Tinte ligero para recuadros sutiles o tablas"),
    ("borde", "Borde / Divisor", "Líneas finas de separación y marcos discretos"),
]

BASE_COLOR_PROFILES: dict[str, dict] = {
    "editorial_calido": {
        "id": "editorial_calido",
        "name": "Editorial / Cálido",
        "description": "Fondo crema/hueso, texto carbón y acentos terracota/salvia de revista impresa.",
        "roles": {
            "fondo": "#F7F3EB",
            "texto_principal": "#23211E",
            "texto_secundario": "#575148",
            "acento_primario": "#A94A2A",
            "acento_secundario": "#466952",
            "superficie_suave": "#EFE8DB",
            "borde": "#D8CEBD",
        },
    },
    "tecnico_academico": {
        "id": "tecnico_academico",
        "name": "Técnico / Académico",
        "description": "Blanco puro, grises neutros y un solo acento sobrio para informes y papers.",
        "roles": {
            "fondo": "#FFFFFF",
            "texto_principal": "#1B2028",
            "texto_secundario": "#4F5866",
            "acento_primario": "#2B5682",
            "acento_secundario": "#4F6478",
            "superficie_suave": "#F3F5F8",
            "borde": "#D6DDE6",
        },
    },
    "infografico_visual": {
        "id": "infografico_visual",
        "name": "Infográfico / Visual",
        "description": "Lienzo claro, ancla oscura, acentos equilibrados y tintes suaves al 10%.",
        "roles": {
            "fondo": "#F9FAFB",
            "texto_principal": "#182230",
            "texto_secundario": "#4A5769",
            "acento_primario": "#256665",
            "acento_secundario": "#A66321",
            "superficie_suave": "#E7F0F0",
            "borde": "#D4DEE2",
        },
    },
}


def normalize_hex(hex_str: str, fallback: str = "#000000") -> str:
    raw = str(hex_str or "").strip()
    m = HEX_REGEX.match(raw)
    if not m:
        return fallback.upper()
    return f"#{m.group(1).upper()}"


def is_valid_hex(hex_str: str) -> bool:
    return bool(HEX_REGEX.match(str(hex_str or "").strip()))


def hex_to_rgb(hex_str: str) -> tuple[int, int, int]:
    h = normalize_hex(hex_str).lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    r, g, b = (max(0, min(255, int(round(v)))) for v in rgb)
    return f"#{r:02X}{g:02X}{b:02X}"


def blend_hex(hex_fg: str, hex_bg: str, alpha: float = 0.10) -> str:
    """Mezcla `hex_fg` sobre `hex_bg` con opacidad `alpha` (útil para tintes suaves al 10%)."""
    a = max(0.0, min(1.0, float(alpha)))
    r1, g1, b1 = hex_to_rgb(hex_fg)
    r2, g2, b2 = hex_to_rgb(hex_bg)
    return rgb_to_hex((
        r1 * a + r2 * (1.0 - a),
        g1 * a + g2 * (1.0 - a),
        b1 * a + b2 * (1.0 - a),
    ))


def relative_luminance(hex_str: str) -> float:
    """Luminancia relativa WCAG 2.1 (0.0 = negro puro, 1.0 = blanco puro)."""
    r, g, b = hex_to_rgb(hex_str)

    def _lin(c: int) -> float:
        s = c / 255.0
        return s / 12.92 if s <= 0.03928 else ((s + 0.055) / 1.055) ** 2.4

    return 0.2126 * _lin(r) + 0.7152 * _lin(g) + 0.0722 * _lin(b)


def contrast_ratio(hex_a: str, hex_b: str) -> float:
    """Calcula el ratio de contraste WCAG 2.1 entre dos colores HEX (rango 1.0–21.0)."""
    l1 = relative_luminance(hex_a)
    l2 = relative_luminance(hex_b)
    lighter = max(l1, l2)
    darker = min(l1, l2)
    return round((lighter + 0.05) / (darker + 0.05), 2)


def suggest_accessible_color(fg_hex: str, bg_hex: str, min_ratio: float = 4.5) -> str:
    """
    Ajusta progresivamente el brillo de `fg_hex` (oscureciendo sobre fondos claros o aclarando
    sobre fondos oscuros) conservando su matiz hasta alcanzar `min_ratio` WCAG 2.1.
    """
    fg = normalize_hex(fg_hex)
    bg = normalize_hex(bg_hex)
    if contrast_ratio(fg, bg) >= min_ratio:
        return fg

    bg_lum = relative_luminance(bg)
    should_darken = bg_lum >= 0.42
    r, g, b = hex_to_rgb(fg)
    h, l, s = colorsys.rgb_to_hls(r / 255.0, g / 255.0, b / 255.0)

    best_hex = fg
    best_ratio = contrast_ratio(fg, bg)

    for step in range(1, 55):
        delta = step * 0.018
        new_l = max(0.03, l - delta) if should_darken else min(0.97, l + delta)
        nr, ng, nb = colorsys.hls_to_rgb(h, new_l, s)
        cand = rgb_to_hex((nr * 255.0, ng * 255.0, nb * 255.0))
        ratio = contrast_ratio(cand, bg)
        if ratio > best_ratio:
            best_ratio = ratio
            best_hex = cand
        if ratio >= min_ratio:
            return cand

    # Fallback extremo si el matiz no basta
    return "#16181C" if should_darken else "#F8FAFC"


class ColorEngine:
    """
    Motor de Color con Control Total para VERSA:
    - 3 perfiles curados (Editorial/Cálido, Técnico/Académico, Infográfico/Visual).
    - Validador de contraste WCAG 2.1 (>= 4.5:1 texto normal, >= 3.0:1 títulos/acentos) con auto-ajuste.
    - Extractor de paleta desde imagen de referencia.
    - Edición manual completa de los 7 roles en HEX con persistencia en `config/color_palette_state.json`.
    """

    @classmethod
    def list_profiles(cls) -> list[dict]:
        return [deepcopy(p) for p in BASE_COLOR_PROFILES.values()]

    @classmethod
    def default_state(cls) -> dict:
        base = deepcopy(BASE_COLOR_PROFILES["editorial_calido"])
        return {
            "active_profile_id": base["id"],
            "active_profile_name": base["name"],
            "is_custom": False,
            "roles": base["roles"],
            "reference_image": "",
        }

    @classmethod
    def load_state(cls) -> dict:
        default = cls.default_state()
        if not os.path.exists(COLOR_STATE_FILE):
            return default
        try:
            with open(COLOR_STATE_FILE, "r", encoding="utf-8") as f:
                raw = json.load(f)
            if not isinstance(raw, dict):
                return default
            merged = deepcopy(default)
            merged["active_profile_id"] = str(raw.get("active_profile_id") or default["active_profile_id"])
            merged["active_profile_name"] = str(raw.get("active_profile_name") or default["active_profile_name"])
            merged["is_custom"] = bool(raw.get("is_custom", False))
            merged["reference_image"] = str(raw.get("reference_image") or "")
            raw_roles = raw.get("roles") if isinstance(raw.get("roles"), dict) else {}
            for role_key, _, _ in COLOR_ROLES:
                if role_key in raw_roles and is_valid_hex(raw_roles[role_key]):
                    merged["roles"][role_key] = normalize_hex(raw_roles[role_key])
            return merged
        except Exception:
            return default

    @classmethod
    def save_state(cls, state: dict) -> dict:
        os.makedirs(CONFIG_DIR, exist_ok=True)
        clean_state = {
            "active_profile_id": str(state.get("active_profile_id") or "editorial_calido"),
            "active_profile_name": str(state.get("active_profile_name") or "Personalizado"),
            "is_custom": bool(state.get("is_custom", False)),
            "reference_image": str(state.get("reference_image") or ""),
            "roles": {},
        }
        default_roles = cls.default_state()["roles"]
        src_roles = state.get("roles") if isinstance(state.get("roles"), dict) else {}
        for role_key, _, _ in COLOR_ROLES:
            clean_state["roles"][role_key] = normalize_hex(src_roles.get(role_key, default_roles[role_key]), default_roles[role_key])

        tmp = COLOR_STATE_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(clean_state, f, ensure_ascii=False, indent=2)
        os.replace(tmp, COLOR_STATE_FILE)
        return clean_state

    @classmethod
    def apply_profile(cls, profile_id: str) -> dict:
        prof = BASE_COLOR_PROFILES.get(profile_id) or BASE_COLOR_PROFILES["editorial_calido"]
        state = {
            "active_profile_id": prof["id"],
            "active_profile_name": prof["name"],
            "is_custom": False,
            "reference_image": "",
            "roles": deepcopy(prof["roles"]),
        }
        return cls.save_state(state)

    @classmethod
    def update_roles(cls, updated_roles: dict[str, str], mark_custom: bool = True) -> dict:
        state = cls.load_state()
        for role_key, hex_val in (updated_roles or {}).items():
            if role_key in state["roles"] and is_valid_hex(hex_val):
                state["roles"][role_key] = normalize_hex(hex_val)
        if mark_custom:
            state["is_custom"] = True
            base_name = BASE_COLOR_PROFILES.get(state["active_profile_id"], {}).get("name", "Personalizado")
            state["active_profile_name"] = f"{base_name} (Editado)"
        return cls.save_state(state)

    @classmethod
    def validate_wcag_palette(cls, roles: dict[str, str]) -> dict:
        """
        Valida contraste WCAG 2.1 sobre la paleta activa:
        - texto_principal vs fondo >= 4.5:1 (AA texto normal)
        - texto_secundario vs fondo >= 4.5:1 (AA texto normal)
        - texto_principal vs superficie_suave >= 4.5:1 (AA texto en recuadros)
        - acento_primario vs fondo >= 3.0:1 (AA títulos/gráficos)
        - acento_secundario vs fondo >= 3.0:1 (AA elementos visuales)
        """
        bg = normalize_hex(roles.get("fondo", "#FFFFFF"))
        surf = normalize_hex(roles.get("superficie_suave", "#F3F5F8"))
        checks_spec = [
            ("texto_principal", "fondo", bg, 4.5, "Texto principal sobre fondo"),
            ("texto_secundario", "fondo", bg, 4.5, "Texto secundario sobre fondo"),
            ("texto_principal", "superficie_suave", surf, 4.5, "Texto principal sobre superficie suave"),
            ("acento_primario", "fondo", bg, 3.0, "Acento primario (títulos) sobre fondo"),
            ("acento_secundario", "fondo", bg, 3.0, "Acento secundario sobre fondo"),
        ]
        checks: list[dict] = []
        failed_count = 0
        for fg_role, bg_role, bg_hex, min_r, label in checks_spec:
            fg_hex = normalize_hex(roles.get(fg_role, "#222222"))
            ratio = contrast_ratio(fg_hex, bg_hex)
            passed = ratio >= min_r
            suggested = fg_hex if passed else suggest_accessible_color(fg_hex, bg_hex, min_ratio=min_r)
            if not passed:
                failed_count += 1
            checks.append({
                "fg_role": fg_role,
                "bg_role": bg_role,
                "label": label,
                "fg_hex": fg_hex,
                "bg_hex": bg_hex,
                "ratio": ratio,
                "min_required": min_r,
                "passed": passed,
                "suggested_hex": suggested,
            })

        return {
            "all_passed": failed_count == 0,
            "failed_count": failed_count,
            "passed_count": len(checks) - failed_count,
            "total_checks": len(checks),
            "checks": checks,
        }

    @classmethod
    def auto_fix_wcag(cls, roles: dict[str, str]) -> tuple[dict[str, str], list[str]]:
        """Ajusta automáticamente cualquier rol que no cumpla WCAG 2.1 y devuelve (roles_corregidos, cambios)."""
        fixed = deepcopy(roles)
        changes: list[str] = []
        report = cls.validate_wcag_palette(fixed)
        for chk in report["checks"]:
            if not chk["passed"]:
                role = chk["fg_role"]
                old_hex = fixed[role]
                new_hex = suggest_accessible_color(old_hex, fixed[chk["bg_role"]], min_ratio=chk["min_required"])
                if new_hex != old_hex:
                    fixed[role] = new_hex
                    changes.append(
                        f"{role}: {old_hex} -> {new_hex} (contraste {contrast_ratio(new_hex, fixed[chk['bg_role']]):.2f}:1)"
                    )
        return fixed, changes

    @classmethod
    def extract_palette_from_image(cls, image_path: str, auto_wcag: bool = True) -> dict:
        """
        Extrae una paleta armonizada desde una imagen de referencia usando Pillow + NumPy
        y la asigna a los 7 roles de documento (con validación y ajuste opcional WCAG 2.1).
        """
        if not image_path or not os.path.exists(image_path):
            raise FileNotFoundError(f"Imagen de referencia no encontrada: {image_path}")

        import numpy as np  # lazy import (pesado)
        from PIL import Image  # lazy import (pesado)

        with Image.open(image_path) as img:
            work = img.convert("RGB")
            work.thumbnail((220, 220))
            arr = np.asarray(work, dtype=np.float32).reshape(-1, 3)

        # K-Means determinista de 6 colores en NumPy
        lum = 0.299 * arr[:, 0] + 0.587 * arr[:, 1] + 0.114 * arr[:, 2]
        order = np.argsort(lum)
        k = min(6, max(1, len(arr)))
        centroids = arr[[order[min(len(arr) - 1, int((i + 0.5) * len(arr) / k))] for i in range(k)]].copy()
        labels = np.zeros(len(arr), dtype=np.int32)
        for _ in range(12):
            dists = np.linalg.norm(arr[:, None, :] - centroids[None, :, :], axis=2)
            new_labels = np.argmin(dists, axis=1)
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
            for ci in range(k):
                m = labels == ci
                if np.any(m):
                    centroids[ci] = arr[m].mean(axis=0)

        swatches = []
        for c in centroids:
            hx = rgb_to_hex((c[0], c[1], c[2]))
            h, s, v = colorsys.rgb_to_hsv(c[0] / 255.0, c[1] / 255.0, c[2] / 255.0)
            swatches.append({"hex": hx, "h": h * 360.0, "s": s, "v": v, "lum": relative_luminance(hx)})

        # Elegir fondo claro editorial/infográfico (si la imagen es oscura, crear tinte claro armónico)
        lightest = max(swatches, key=lambda x: x["lum"])
        if lightest["lum"] >= 0.72:
            fondo = lightest["hex"]
        else:
            fondo = blend_hex(lightest["hex"], "#FAF9F6", alpha=0.08)

        # Elegir texto principal oscuro armónico
        darkest = min(swatches, key=lambda x: x["lum"])
        texto_principal = darkest["hex"] if darkest["lum"] <= 0.10 else "#1E2229"
        texto_secundario = blend_hex(texto_principal, fondo, alpha=0.72)

        # Elegir acentos más expresivos (evitando neón puro si S > 0.85, suavizando ligeramente)
        by_sat = sorted(swatches, key=lambda x: (x["s"] * (0.4 + 0.6 * x["v"])), reverse=True)
        accent_1 = by_sat[0]["hex"] if by_sat else "#2B5682"
        accent_2 = by_sat[1]["hex"] if len(by_sat) > 1 else blend_hex(accent_1, texto_principal, alpha=0.65)

        superficie_suave = blend_hex(accent_1, fondo, alpha=0.10)
        borde = blend_hex(texto_secundario, fondo, alpha=0.22)

        roles = {
            "fondo": normalize_hex(fondo),
            "texto_principal": normalize_hex(texto_principal),
            "texto_secundario": normalize_hex(texto_secundario),
            "acento_primario": normalize_hex(accent_1),
            "acento_secundario": normalize_hex(accent_2),
            "superficie_suave": normalize_hex(superficie_suave),
            "borde": normalize_hex(borde),
        }

        fixes = []
        if auto_wcag:
            roles, fixes = cls.auto_fix_wcag(roles)

        state = cls.save_state({
            "active_profile_id": "extracted_image",
            "active_profile_name": f"Extraída de {os.path.basename(image_path)}",
            "is_custom": True,
            "reference_image": os.path.abspath(image_path),
            "roles": roles,
        })
        return {
            "state": state,
            "extracted_swatches": [s["hex"] for s in swatches],
            "wcag_fixes": fixes,
            "wcag": cls.validate_wcag_palette(state["roles"]),
        }

    # =========================================================================
    # PRESETS PERSONALIZADOS ("MIS ESTILOS") EN config/user_presets.json
    # =========================================================================
    @classmethod
    def _read_presets_file(cls) -> list[dict]:
        if not os.path.exists(USER_PRESETS_FILE):
            return []
        try:
            with open(USER_PRESETS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and isinstance(data.get("presets"), list):
                return list(data["presets"])
            if isinstance(data, list):
                return list(data)
        except Exception:
            pass
        return []

    @classmethod
    def _write_presets_file(cls, presets: list[dict]) -> list[dict]:
        os.makedirs(CONFIG_DIR, exist_ok=True)
        payload = {"presets": presets}
        tmp = USER_PRESETS_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        os.replace(tmp, USER_PRESETS_FILE)
        return presets

    @classmethod
    def list_user_presets(cls) -> list[dict]:
        """Devuelve la lista de estilos personalizados guardados en `config/user_presets.json`."""
        return cls._read_presets_file()

    @classmethod
    def save_user_preset(
        cls,
        name: str,
        roles: dict[str, str] | None = None,
        typography: dict | None = None,
    ) -> dict:
        """
        Guarda o actualiza un estilo personalizado ('Mis Estilos') con los 7 roles HEX
        y la configuración tipográfica seleccionada en `config/user_presets.json`.
        """
        clean_name = re.sub(r"\s+", " ", str(name or "")).strip()
        if not clean_name:
            raise ValueError("El nombre del estilo no puede estar vacío.")

        cur_state = cls.load_state()
        src_roles = roles if isinstance(roles, dict) else cur_state["roles"]
        clean_roles = {}
        for rk, _, _ in COLOR_ROLES:
            clean_roles[rk] = normalize_hex(src_roles.get(rk, cur_state["roles"][rk]), cur_state["roles"][rk])

        if typography is None:
            from .typography_manager import TypographyManager  # lazy import (evita ciclo)
            t_state = TypographyManager.load_state()
            t_res = TypographyManager.resolve_font_for_pdf(commit_rotation=False)
            typo_payload = {
                "mode": t_state["mode"],
                "font_id": t_res["font"]["id"],
                "font_name": t_res["font"]["name"],
                "manual_font_id": t_state["manual_font_id"],
            }
        else:
            typo_payload = dict(typography)

        slug = re.sub(r"[^a-z0-9]+", "_", clean_name.lower()).strip("_") or "estilo"
        presets = cls._read_presets_file()
        existing_idx = next((i for i, p in enumerate(presets) if str(p.get("name", "")).strip().lower() == clean_name.lower()), None)

        entry = {
            "id": presets[existing_idx]["id"] if existing_idx is not None else f"preset_{slug}_{int(datetime.now().timestamp())}",
            "name": clean_name,
            "roles": clean_roles,
            "typography": typo_payload,
            "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }

        if existing_idx is not None:
            presets[existing_idx] = entry
        else:
            presets.insert(0, entry)

        cls._write_presets_file(presets)
        return entry

    @classmethod
    def load_user_preset(cls, preset_id: str) -> dict | None:
        """
        Carga un preset de 'Mis Estilos': aplica su paleta completa (7 roles HEX) y restaura
        su tipografía en `TypographyManager`.
        """
        presets = cls._read_presets_file()
        target = next((p for p in presets if str(p.get("id")) == str(preset_id)), None)
        if not target:
            return None

        new_color_state = cls.save_state({
            "active_profile_id": target["id"],
            "active_profile_name": f"Mi Estilo: {target['name']}",
            "is_custom": True,
            "reference_image": "",
            "roles": target.get("roles") or cls.default_state()["roles"],
        })

        typo_info = target.get("typography")
        new_typo_state = None
        if isinstance(typo_info, dict):
            from .typography_manager import TypographyManager  # lazy import (evita ciclo)
            t_mode = str(typo_info.get("mode") or "manual").lower()
            t_font_id = str(typo_info.get("font_id") or typo_info.get("manual_font_id") or "georgia").lower()
            TypographyManager.set_mode(t_mode)
            new_typo_state = TypographyManager.set_manual_font(t_font_id)

        return {
            "preset": target,
            "color_state": new_color_state,
            "typography_state": new_typo_state,
        }

    @classmethod
    def delete_user_preset(cls, preset_id: str) -> bool:
        """Elimina un estilo personalizado de `config/user_presets.json`."""
        presets = cls._read_presets_file()
        filtered = [p for p in presets if str(p.get("id")) != str(preset_id)]
        if len(filtered) == len(presets):
            return False
        cls._write_presets_file(filtered)
        return True
