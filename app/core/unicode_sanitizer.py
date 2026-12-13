import re


class UnicodeSanitizer:
    """
    Limpiador Previo de Marcas Invisibles Unicode y Puntuación Sintética (Tarea 1).
    Se ejecuta automáticamente antes de cualquier análisis o reescritura:
    - Elimina espacios de ancho cero (\u200b, \u200c, \u200d), BOM (\ufeff) y guiones suaves (\u00ad).
    - Convierte espacios duros (\u00a0, \u202f, \u2007) a espacio estándar.
    - Normaliza comillas tipográficas (“ ” ‘ ’) a comillas rectas estándar (" ').
    - Reemplaza los guiones largos típicos de IA (— y –) por pausas naturales con coma (o por un espacio
      simple si está activa una skill sin puntuación como 'Cotidiano / Fluido' o 'Académico / Explicativo').
    """

    INVISIBLE_CHARS = {
        "\u200b": "Espacio de ancho cero (ZWSP \\u200b)",
        "\u200c": "No-unidor de ancho cero (ZWNJ \\u200c)",
        "\u200d": "Unidor de ancho cero (ZWJ \\u200d)",
        "\ufeff": "Marca de orden de bytes (BOM \\ufeff)",
        "\u00ad": "Guion suave invisible (SHY \\u00ad)",
        "\u2060": "Unidor de palabras (WJ \\u2060)",
    }

    HARD_SPACES = ("\u00a0", "\u202f", "\u2007")
    CURLY_DOUBLE = ("“", "”", "„", "«", "»")
    CURLY_SINGLE = ("‘", "’", "‚")
    AI_DASHES = ("—", "–", "―")

    NO_PUNCTUATION_SKILLS = {
        "Cotidiano / Fluido",
        "Académico / Explicativo",
        "escribir-como-yo",
        "escribir-como-yo-academico",
    }

    @classmethod
    def sanitize(cls, text: str, skill_mode: str = "Estándar Natural") -> dict:
        if not text:
            return {
                "cleaned_text": "",
                "invisible_removed_count": 0,
                "hard_spaces_converted": 0,
                "quotes_normalized": 0,
                "dashes_replaced": 0,
                "total_purged": 0,
                "details": [],
                "diff_entry": None,
            }

        working = text
        invisible_count = 0
        details = []

        # 1. Eliminar caracteres invisibles de ancho cero, BOM y guiones suaves
        for ch, label in cls.INVISIBLE_CHARS.items():
            c = working.count(ch)
            if c > 0:
                invisible_count += c
                details.append(f"{c}x {label}")
                working = working.replace(ch, "")

        # 2. Convertir espacios duros (\u00a0) a espacio normal
        hard_space_count = 0
        for hs in cls.HARD_SPACES:
            c = working.count(hs)
            if c > 0:
                hard_space_count += c
                working = working.replace(hs, " ")
        if hard_space_count > 0:
            details.append(f"{hard_space_count}x espacios duros (\\u00a0)")

        # 3. Normalizar comillas tipográficas a comillas rectas estándar
        quotes_count = 0
        for qd in cls.CURLY_DOUBLE:
            c = working.count(qd)
            if c > 0:
                quotes_count += c
                working = working.replace(qd, '"')
        for qs in cls.CURLY_SINGLE:
            c = working.count(qs)
            if c > 0:
                quotes_count += c
                working = working.replace(qs, "'")
        if quotes_count > 0:
            details.append(f"{quotes_count}x comillas tipográficas normalizadas")

        # 4. Reemplazar guiones largos de IA (— y –)
        dashes_count = 0
        is_no_punct_skill = any(k.lower() in (skill_mode or "").lower() for k in cls.NO_PUNCTUATION_SKILLS)
        for d in cls.AI_DASHES:
            c = working.count(d)
            if c > 0:
                dashes_count += c
                if is_no_punct_skill:
                    working = re.sub(rf"\s*{re.escape(d)}\s*", " ", working)
                else:
                    working = re.sub(rf"\s*{re.escape(d)}\s*", ", ", working)
        if dashes_count > 0:
            details.append(
                f"{dashes_count}x guiones largos de IA (—) reemplazados por "
                f"{'espacio fluido' if is_no_punct_skill else 'pausa natural'}"
            )

        # Limpiar posibles comas dobles o espacios múltiples tras el reemplazo
        working = re.sub(r",\s*,+", ",", working)
        working = re.sub(r"[ \t]{2,}", " ", working)

        total_purged = invisible_count + hard_space_count + quotes_count + dashes_count
        diff_entry = None
        if total_purged > 0:
            diff_entry = {
                "index": 0,
                "original_fragment": f"[Marcas Unicode/Tipográficas detectadas: {', '.join(details)}]",
                "modified_fragment": "[Texto saneado en UTF-8 limpio antes de procesar]",
                "reason": (
                    f"Limpieza previa Unicode: Se purgaron {invisible_count + hard_space_count} caracteres "
                    f"invisibles/espacios duros de IA y se normalizaron {quotes_count + dashes_count} marcas tipográficas (— / “”)."
                ),
            }

        return {
            "cleaned_text": working.strip(),
            "invisible_removed_count": invisible_count,
            "hard_spaces_converted": hard_space_count,
            "quotes_normalized": quotes_count,
            "dashes_replaced": dashes_count,
            "total_purged": total_purged,
            "details": details,
            "diff_entry": diff_entry,
        }
