import os
import re
from collections import Counter
import numpy as np
import pymupdf


class StyleProfilerEngine:
    """
    Motor de Clonación y Extracción de Huella Estilística Personal (Tarea 2).
    Analiza muestras de escritura del usuario (mensajes cortos, párrafos largos o archivos .txt / .pdf)
    y extrae:
    - Longitud promedio de oración y dispersión (burstiness propio).
    - Hábitos de puntuación (comas, punto y coma, dos puntos, paréntesis, signos de interrogación/exclamación).
    - Nivel de formalidad y persona gramatical (coloquial, directo, técnico o académico).
    - Conectores e inicios de oración habituales del autor.
    Si el usuario deja la sección vacía, retorna un estado inactivo para operar en modo estándar.
    """

    INFORMAL_MARKERS = {
        "la verdad", "o sea", "básicamente", "literal", "es decir", "al final", "creo que",
        "pienso que", "para mí", "digamos", "bueno", "claro", "obvio", "fíjate", "mira"
    }

    FORMAL_MARKERS = {
        "no obstante", "sin embargo", "por consiguiente", "en consecuencia", "dado que",
        "puesto que", "asimismo", "respecto a", "en relación con", "cabe precisar", "mediante"
    }

    COMMON_CONNECTORS = [
        "sin embargo", "no obstante", "por eso", "así que", "de hecho", "en realidad",
        "ahora bien", "mientras que", "por tanto", "es decir", "al final", "además",
        "también", "aunque", "porque", "ya que", "sobre todo", "en cambio"
    ]

    @staticmethod
    def extract_text_from_file(file_path: str) -> str:
        """Extrae texto limpio desde un archivo .txt o .pdf de referencia del usuario."""
        if not file_path or not os.path.exists(file_path):
            return ""
        ext = os.path.splitext(file_path)[1].lower()
        try:
            if ext == ".pdf":
                doc = pymupdf.open(file_path)
                pages_txt = [page.get_text("text") for page in doc]
                doc.close()
                return "\n".join(pages_txt).strip()
            else:
                with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                    return f.read().strip()
        except Exception:
            return ""

    @classmethod
    def analyze_style(cls, sample_text: str) -> dict:
        """
        Analiza la muestra de texto del usuario y construye su perfil estilístico.
        Si `sample_text` está vacío, devuelve `active=False` (modo estándar).
        """
        if not sample_text or not sample_text.strip() or len(sample_text.strip().split()) < 6:
            return {
                "active": False,
                "avg_sentence_length": 0.0,
                "burstiness_cv": 0.0,
                "formality": "Estándar Natural",
                "punctuation_traits": [],
                "favorite_connectors": [],
                "summary": "Sin muestra de estilo activa (Aplicando humanización natural estándar).",
                "prompt_injection": "",
            }

        cleaned = re.sub(r"\s+", " ", sample_text.strip())
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if len(s.strip().split()) >= 2]
        if not sentences:
            sentences = [cleaned]

        lengths = np.array([len(s.split()) for s in sentences], dtype=np.float64)
        avg_len = float(np.mean(lengths))
        std_len = float(np.std(lengths, ddof=1)) if len(lengths) > 1 else 3.5
        cv = std_len / avg_len if avg_len > 0 else 0.35

        words = re.findall(r"\b[\wáéíóúüñÁÉÍÓÚÜÑ]+\b", cleaned.lower())
        total_words = max(1, len(words))
        lower_txt = cleaned.lower()

        # 1. Hábitos de puntuación por cada 100 palabras
        scale = 100.0 / total_words
        commas_rate = cleaned.count(",") * scale
        semicolons_rate = cleaned.count(";") * scale
        colons_rate = cleaned.count(":") * scale
        questions_rate = (cleaned.count("?") + cleaned.count("¿")) * scale
        exclam_rate = (cleaned.count("!") + cleaned.count("¡")) * scale
        parens_rate = (cleaned.count("(") + cleaned.count("—") + cleaned.count("-")) * scale

        punct_traits = []
        if commas_rate > 6.5:
            punct_traits.append("uso frecuente de pausas con comas")
        elif commas_rate < 3.0:
            punct_traits.append("puntuación directa con pocas comas")
        if semicolons_rate > 0.4:
            punct_traits.append("uso de punto y coma (;)")
        if colons_rate > 0.4:
            punct_traits.append("uso explicativo de dos puntos (:)")
        if questions_rate > 0.4:
            punct_traits.append("inclusión de preguntas retóricas (¿?)")
        if exclam_rate > 0.4:
            punct_traits.append("énfasis expresivo (¡!)")
        if parens_rate > 0.4:
            punct_traits.append("incisos entre paréntesis o guiones")
        if not punct_traits:
            punct_traits.append("puntuación fluida estándar")

        # 2. Nivel de formalidad y voz
        inf_hits = sum(lower_txt.count(m) for m in cls.INFORMAL_MARKERS)
        form_hits = sum(lower_txt.count(m) for m in cls.FORMAL_MARKERS)
        first_person = len(re.findall(r"\b(yo|mi|mis|me|creo|pienso|considero|nosotros|nuestro|vemos)\b", lower_txt))

        if inf_hits > form_hits and first_person > 0:
            formality = "Conversacional / Cercano en 1.ª persona"
        elif inf_hits > form_hits:
            formality = "Directo / Práctico e informal"
        elif form_hits >= inf_hits + 2:
            formality = "Formal / Académico estructurado"
        else:
            formality = "Equilibrado / Explicativo natural"

        # 3. Conectores e inicios habituales del autor
        found_connectors = []
        for conn in cls.COMMON_CONNECTORS:
            c_count = len(re.findall(rf"\b{re.escape(conn)}\b", lower_txt))
            if c_count > 0:
                found_connectors.append((conn, c_count))
        found_connectors.sort(key=lambda x: x[1], reverse=True)
        top_connectors = [c[0] for c in found_connectors[:4]]

        # Inicios de oración frecuentes
        starters = []
        for s in sentences:
            w_s = s.split()
            if len(w_s) >= 2:
                starters.append(" ".join(w_s[:2]).strip(",.:;"))
        top_starters = [k for k, v in Counter(starters).most_common(3) if v >= 1]

        # 4. Construcción del bloque de instrucciones para el prompt del motor híbrido
        conn_str = ", ".join(f"«{c}»" for c in top_connectors) if top_connectors else "transiciones directas sin muletillas"
        punct_str = ", ".join(punct_traits)

        # Fragmento corto real de muestra (máx 300 caracteres) para few-shot in-context cloning
        excerpt = cleaned[:320] + ("..." if len(cleaned) > 320 else "")

        prompt_injection = (
            "\n\n[INSTRUCCIÓN DE CLONACIÓN DE ESTILO DEL USUARIO]:\n"
            f"- Imita el estilo personal del autor: tono {formality}.\n"
            f"- Longitud media objetivo de oración: ~{avg_len:.0f} palabras (con variación σ/μ = {cv:.2f}).\n"
            f"- Rasgos de puntuación del autor: {punct_str}.\n"
            f"- Conectores naturales que sí usa el autor: {conn_str}.\n"
            f"- Muestra real de referencia de cómo escribe el autor: \"{excerpt}\"\n"
        )

        summary = (
            f"Huella activa: Tono {formality} • Media: {avg_len:.1f} pal/oración (CV={cv:.2f}) • "
            f"Puntuación: {punct_str}"
            + (f" • Conectores propios: {conn_str}" if top_connectors else "")
        )

        return {
            "active": True,
            "avg_sentence_length": round(avg_len, 1),
            "burstiness_cv": round(cv, 2),
            "formality": formality,
            "punctuation_traits": punct_traits,
            "favorite_connectors": top_connectors,
            "top_starters": top_starters,
            "summary": summary,
            "prompt_injection": prompt_injection,
        }
