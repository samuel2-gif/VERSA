import base64
import difflib
import os
import re
from collections import Counter

try:
    import pymupdf as fitz
except ImportError:
    import fitz


REFERENCES_HEADER_RE = re.compile(
    r"^\s*(?:\d+(?:\.\d+)*\.?\s*)?(?:bibliograf[ií]a|referencias(?:\s+bibliogr[aá]ficas)?|references|"
    r"fuentes\s+consultadas|obras\s+citadas|works\s+cited)\s*:?\s*$",
    flags=re.IGNORECASE,
)

INDEX_HEADER_RE = re.compile(
    r"^\s*(?:[ií]ndice(?:\s+general)?|tabla\s+de\s+contenidos?|contenidos?|sumario|table\s+of\s+contents)\s*:?\s*$",
    flags=re.IGNORECASE,
)

ANNEX_HEADER_RE = re.compile(
    r"^\s*(?:anexos?|ap[eé]ndices?|glosario)\b",
    flags=re.IGNORECASE,
)

NUMBERED_ITEM_RE = re.compile(r"^\s*(0?\d{1,2})(?:[.)]|\s+(?=[A-ZÁÉÍÓÚÜÑa-záéíóúüñ]))\s*(.+)$")
SEQUENTIAL_NUM_RE = re.compile(r"^\s*(?:0?\d{1,2})\s*(?:[.):\-–—]?\s*(?:\S+\s*){0,5})?$")
AUTHOR_LINE_RE = re.compile(
    r"^\s*(?:[-–—]\s*[A-ZÁÉÍÓÚÜÑ][a-záéíóúüñ]+(?:\s+[A-ZÁÉÍÓÚÜÑ][a-záéíóúüñ]+){0,3}|"
    r"(?:por|autor(?:a)?)\s*:?\s*[A-ZÁÉÍÓÚÜÑ][a-záéíóúüñ]+(?:\s+[A-ZÁÉÍÓÚÜÑ][a-záéíóúüñ]+){0,3})\s*$",
    flags=re.IGNORECASE,
)
DATE_LINE_RE = re.compile(
    r"^\s*(?:\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}|"
    r"(?:enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|octubre|noviembre|diciembre)\s+(?:de\s+)?\d{4}|"
    r"\d{1,2}\s+de\s+(?:enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|octubre|noviembre|diciembre)(?:\s+de\s+\d{4})?|"
    r"(?:19|20)\d{2})\s*$",
    flags=re.IGNORECASE,
)
BULLET_LINE_RE = re.compile(r"^\s*(?:[•▪◦‣●○■□►▸\*]\s*|[-–—]\s+(?![“\"«]))")
GARBAGE_TOKEN_RE = re.compile(r"^\s*(?:[\W_]+|\d{1,4}|1{2,}|0{2,}|[a-zA-Z])\s*$")

DELIMITED_QUOTE_RE = re.compile(
    r"^\s*(?:[-–—]\s*)?(?:“[^”]+”|«[^»]+»|\"[^\"]+\")\s*\.?\s*$"
)
AUTHOR_ATTRIBUTION_PREFIX_RE = re.compile(
    r"^\s*[—–\-]\s*[A-ZÁÉÍÓÚÜÑ][A-Za-zÁÉÍÓÚÜÑáéíóúüñ.\s]{1,55}$"
)
_COMMON_CONJUGATED_VERBS = frozenset({
    "es", "son", "era", "eran", "fue", "fueron", "será", "serán", "está", "están", "estaba",
    "hay", "había", "tiene", "tienen", "tuvo", "hace", "hacen", "hizo", "puede", "pueden",
    "debe", "deben", "permite", "permiten", "significa", "implica", "comienza", "empieza",
    "busca", "buscan", "logra", "logran", "construye", "reflejan", "necesitamos", "decidimos",
})
_SPANISH_PREPOSITIONS = frozenset({
    "a", "ante", "bajo", "con", "contra", "de", "desde", "en", "entre",
    "hacia", "hasta", "para", "por", "según", "segun", "sin", "sobre", "tras",
})

EQUATION_RE = re.compile(
    r"(?:[=≠⇒→Δ±√^≤≥∞∅∑∫≈αβγδεθλμπσωΩ]|"
    r"\\(?:frac|sum|int|sqrt|alpha|beta|gamma|Delta|neq|leq|geq|infty|emptyset|Rightarrow|to)\b|"
    r"\b[A-Za-z]\d*\s*\(\s*[A-Za-z0-9.,;\s\-+]+\s*\)|"
    r"\(\s*[A-Za-z]{1,2}\d?\s*[,;]\s*[A-Za-z0-9]{1,2}\d?\s*\)|"
    r"(?:^|\s)[+\-][a-zA-Z]\b|"
    r"\b\d+\s*/\s*\d+\b)"
)

MATH_DEF_KEYWORDS_RE = re.compile(
    r"\b(?:inc[oó]gnitas?|coeficientes?|constantes?|t[eé]rminos?\s+independientes?|coordenadas?|"
    r"intersecci[oó]n|pendientes?|rectas?|ecuaci[oó]n(?:es)?|variables?|despejar|sustituir|cancelar)\b",
    flags=re.IGNORECASE,
)

MATH_INDEXED_VAR_RE = re.compile(
    r"(?:^\s*[a-zA-Z]\d\s*[.:]|"
    r"\b(?:[abcmxyL]\d|[a-zA-Z]\d+[a-zA-Z])\b|"
    r"\b[A-Za-z]\s*:\s*(?:matriz|vector|cte|constante|recta|ecuaci[oó]n))"
)

STUDENT_META_FOOTER_RE = re.compile(
    r"(?:\b(?:alumno|alumna|nombre\s+impreso|fuentes|bibliograf[ií]a|referencias|profesor|profesora|docente|grupo|matr[ií]cula|asignatura|materia)\s*:|"
    r"\binfograf[ií]a\s+\d+\b)",
    flags=re.IGNORECASE,
)

NUMERIC_TOKEN_RE = re.compile(r"(?:[$€£]?\d+(?:[.,]\d+)?%?)")


def _rects_overlap(a: fitz.Rect, b: fitz.Rect, tol: float = 4.0) -> bool:
    return not (
        a.x1 < b.x0 - tol
        or a.x0 > b.x1 + tol
        or a.y1 < b.y0 - tol
        or a.y0 > b.y1 + tol
    )


def _norm_dup_key(text: str) -> str:
    return re.sub(r"[^a-záéíóúüñ0-9]", "", str(text or "").lower())


def _texts_are_shadow_duplicates(t1: str, t2: str) -> bool:
    k1 = _norm_dup_key(t1)
    k2 = _norm_dup_key(t2)
    if not k1 or not k2:
        return False
    if k1 == k2:
        return True
    if len(k1) >= 4 and len(k2) >= 4:
        if difflib.SequenceMatcher(None, k1, k2).ratio() >= 0.85:
            return True
    return False


def _dedupe_inline_shadow_repeats(line_text: str) -> str:
    s = re.sub(r"[ \t]{2,}", " ", str(line_text or "")).strip()
    if not s or len(s) < 4:
        return s

    for reps in (4, 3, 2):
        words = s.split()
        if len(words) >= reps and len(words) % reps == 0:
            chunk_n = len(words) // reps
            chunks = [" ".join(words[i * chunk_n:(i + 1) * chunk_n]) for i in range(reps)]
            if all(_texts_are_shadow_duplicates(chunks[0], c) for c in chunks[1:]):
                return max(chunks, key=lambda c: (c.count(" "), len(c)))

    m_punct = re.findall(r"[^?!.]+[?!.]", s)
    if len(m_punct) >= 2:
        kept_seg: list[str] = []
        for seg in m_punct:
            seg_c = seg.strip()
            if not seg_c:
                continue
            if kept_seg and _texts_are_shadow_duplicates(kept_seg[-1], seg_c):
                if seg_c.count(" ") > kept_seg[-1].count(" "):
                    kept_seg[-1] = seg_c
            else:
                kept_seg.append(seg_c)
        if len(kept_seg) < len(m_punct):
            return " ".join(kept_seg).strip()

    return re.sub(r"\b([A-Za-zÁÉÍÓÚÜÑáéíóúüñ]{3,})(?:\s+\1){1,4}\b", r"\1", s, flags=re.IGNORECASE)


def _is_garbage_block(text: str) -> bool:
    """Descarta basura suelta como '111', '?' aislados, guiones o símbolos sin contenido."""
    t = str(text or "").strip()
    if not t:
        return True
    if GARBAGE_TOKEN_RE.match(t):
        return True
    alpha_chars = re.findall(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]", t)
    if len(alpha_chars) < 2 and len(t) <= 6:
        return True
    return False


def _is_list_line(line: str) -> bool:
    s = str(line or "").strip()
    if not s:
        return False
    if NUMBERED_ITEM_RE.match(s):
        return True
    if BULLET_LINE_RE.match(s):
        return True
    return False


def _is_numeric_table_text(text: str, raw_lines: list[str]) -> bool:
    if len(raw_lines) < 2:
        return False
    nums = NUMERIC_TOKEN_RE.findall(text)
    words = text.split()
    if not words:
        return False
    num_ratio = len(nums) / float(max(1, len(words)))
    lines_with_nums = sum(1 for ln in raw_lines if len(NUMERIC_TOKEN_RE.findall(ln)) >= 2)
    has_tab_cols = sum(1 for ln in raw_lines if ("\t" in ln or "  " in ln.strip() or "|" in ln)) >= 2
    return (lines_with_nums >= 2 and num_ratio >= 0.28) or (has_tab_cols and len(nums) >= 4)


def _is_equation_text(text: str) -> bool:
    """
    Escudo Matemático blindado: detecta operadores/símbolos matemáticos, LaTeX, fracciones,
    coordenadas P(3, 1), funciones Y1(x), variables indexadas (a1, b1, c2, L1) y definiciones de variables.
    """
    t = str(text or "").strip()
    if not t:
        return False
    if EQUATION_RE.search(t):
        return True
    if MATH_INDEXED_VAR_RE.search(t):
        return True
    var_labels = re.findall(r"\b[A-Za-z]\s*:", t)
    if len(var_labels) >= 2:
        return True
    return False


def _is_student_meta_or_footer(text: str) -> bool:
    """Escudo de Autor, Pie de Página y Fuentes (Alumno:, Nombre impreso:, Fuentes:, Profesor:, Grupo:, Infografía N)."""
    return bool(STUDENT_META_FOOTER_RE.search(str(text or "")))


def _is_delimited_quote(text: str) -> bool:
    """Fallo 2: Detecta citas textuales delimitadas por “...”, «...», \"...\" (con o sin guion inicial)."""
    t = str(text or "").strip()
    if len(t) < 8:
        return False
    return bool(DELIMITED_QUOTE_RE.match(t))


def _is_author_attribution(text: str) -> bool:
    """Fallo 2: Detecta atribuciones tipo '-Carlos Llano' o '— Albert Einstein' (sin verbo conjugado)."""
    t = str(text or "").strip()
    if not t or not AUTHOR_ATTRIBUTION_PREFIX_RE.match(t):
        return False
    words = [w.strip(".,;:—–-").lower() for w in t.split() if w.strip(".,;:—–-")]
    if not (1 <= len(words) <= 8):
        return False
    return not any(w in _COMMON_CONJUGATED_VERBS for w in words)


_MID_SENTENCE_END_WORDS = frozenset({
    "a", "al", "ante", "bajo", "como", "con", "contra", "de", "del", "desde",
    "durante", "e", "el", "en", "entre", "hacia", "hasta", "la", "las", "lo",
    "los", "mediante", "o", "para", "por", "que", "según", "segun", "sin",
    "sobre", "su", "sus", "tras", "u", "un", "una", "unas", "unos", "y",
})
_DOTTED_INDEX_LINE_RE = re.compile(r"\.{3,}\s*\d+\s*$")
_CM_MATH_FONT_PREFIXES = ("cmr", "cmmi", "cmsy", "cmex", "cmb")
_ANOMALOUS_SUBST_CHAR_RE = re.compile(
    r"(?:[A-Za-zÁÉÍÓÚÜÑáéíóúüñ][¶¢\ufffd□■◆◇¤§][A-Za-zÁÉÍÓÚÜÑáéíóúüñ]?|[¶¢\ufffd][A-Za-zÁÉÍÓÚÜÑáéíóúüñ])"
)
_MATH_SPAN_SYMBOLS_RE = re.compile(r"[≠⇒∞∅Δ±≤≥∑∫√¶¢\ufffd]|¡[a-zA-Z]=|\(;\)|\)\s*1\b")

# v10.49: Escudo Científico Multidisciplinario (Química, Física, Biología/Medicina, Computación/Ingeniería)
_CHEM_FORMULA_RE = re.compile(
    r"(?:\b(?:H2O|CO2|H2SO4|NaCl|HCl|NH3|CH4|O2|N2|Fe2O3|CaCO3|NaOH|H2O2|C6H12O6)\b"
    r"|\b(?:[A-Z][a-z]?\d+){2,}\b"
    r"|\b(?:Na|Cl|Ca|Mg|Fe|Cu|Zn|NH4|SO4|NO3|OH)[+-]\b"
    r"|[⇌⇄]|\b(?:pH|pKa|pKb)\b|\b(?:mol/L|kJ/mol|g/mol)\b"
    r"|(?:\b[A-Z][a-z]?\d*\s*\+\s*[A-Z][a-z]?\d*\s*→))"
)
_PHYSICS_UNITS_AND_GREEK_RE = re.compile(
    r"(?:\b\d+(?:[.,]\d+)?\s*(?:m/s[²2]|kg[·.]m/s|N[·.]m|J/K|kPa|MPa|GHz|MHz|kHz|Hz|eV|keV|MeV|Ω|µF|μF|mA|kW)\b"
    r"|\b(?:m/s²|kg·m/s|N·m|J/K|kPa|eV|µF|μF)\b"
    r"|[αβγλμµρσωΦΔΩ])"
)
_BIO_MED_RE = re.compile(
    r"(?:\b(?:ADN|ARN|ATP|ADP|NADH|FADH2|CRISPR|mRNA|tRNA|PCR|ELISA)\b"
    r"|5['′]\s*[→\-]\s*3['′]|3['′]\s*[→\-]\s*5['′]"
    r"|\b\d*(?:[.,]\d+)?\s*(?:mg/dL|mmHg|µm|μm|mmol/L|UI/L)\b)"
)
_BIO_BINOMIAL_RE = re.compile(r"\b[A-Z][a-z]{2,}\s+[a-z]{3,}\b")
_CS_ENG_RE = re.compile(
    r"(?:\bO\s*\(\s*(?:1|n|log\s*n|n\s*log\s*n|n[²2]|n\^2|2\^n|n!)\s*\)"
    r"|\b0x[0-9A-Fa-f]{2,}\b)"
)
_CS_MONO_OPS_RE = re.compile(r"(?:&&|\|\||!=|<=|>=|==|->|::)")


def detect_scientific_notation(
    text: str,
    is_italic: bool = False,
    font_style_class: str = "sans",
) -> tuple[bool, str]:
    """
    v10.49: Escudo Científico Multidisciplinario.
    Detecta notación científica real en Química, Física, Biología/Medicina y Computación/Ingeniería
    sin generar falsos positivos en prosa normal en español.
    Devuelve `(True, dominio)` o `(False, "")`.
    """
    t = str(text or "").strip()
    if not t:
        return False, ""
    if _CHEM_FORMULA_RE.search(t):
        return True, "Química"
    if _PHYSICS_UNITS_AND_GREEK_RE.search(t):
        return True, "Física"
    if _BIO_MED_RE.search(t):
        return True, "Biología / Medicina"
    if is_italic and len(t.split()) <= 6 and _BIO_BINOMIAL_RE.search(t):
        # Evitar falsos positivos en frases cortas en español en cursiva (artículos/preposiciones comunes)
        words = [w.strip(".,;:()\"'") for w in t.split()]
        es_stop = {"el", "la", "los", "las", "un", "una", "de", "del", "en", "con", "por", "para", "que", "es", "son"}
        if len(words) >= 2 and words[0].lower() not in es_stop and words[1].lower() not in es_stop:
            return True, "Biología / Medicina"
    if _CS_ENG_RE.search(t):
        return True, "Computación / Ingeniería"
    if str(font_style_class or "").lower() == "mono" and _CS_MONO_OPS_RE.search(t):
        return True, "Computación / Ingeniería"
    return False, ""


def _is_heading_like_pre_block(pb: dict, body_font_size: float) -> bool:
    txt = str(pb.get("clean_text") or "").strip()
    if not txt:
        return True
    words = txt.split()
    wc = len(words)
    if INDEX_HEADER_RE.match(txt) or REFERENCES_HEADER_RE.match(txt) or ANNEX_HEADER_RE.match(txt):
        return True
    if _DOTTED_INDEX_LINE_RE.search(txt):
        return True
    alpha_only = re.sub(r"[^A-Za-zÁÉÍÓÚÜÑáéíóúüñ]", "", txt)
    if len(alpha_only) >= 4 and txt == txt.upper() and wc >= 2 and wc <= 14:
        return True
    if float(pb.get("max_size") or body_font_size) >= body_font_size * 1.12 and wc <= 18:
        return True
    if bool(pb.get("is_mostly_bold")) and wc <= 14 and txt[-1] not in ",;":
        return True
    return False


def _starts_as_sentence_continuation(prev_txt: str, curr_txt: str, prev_pb: dict | None = None, curr_pb: dict | None = None) -> bool:
    """
    Grupo A: Determina si `curr_txt` continúa la misma oración/párrafo abierto de `prev_txt`,
    evitando cortes indebidos antes de mayúsculas cuando son siglas, acrónimos o nombres propios
    (ej. 'OMS', 'Humanos', 'Cyril'), sin fusionar títulos, encabezados cortos, índices ni viñetas.
    """
    if not prev_txt or not curr_txt:
        return False
    if prev_txt[-1] in ".!?:;”»\"":
        return False
    first_word_raw = curr_txt.split()[0].strip(".,;:¿¡(\"'«“)") if curr_txt.split() else ""
    if not first_word_raw:
        return False
    # 1. Continuación clásica en minúscula o preposición
    if curr_txt[0].islower() or (first_word_raw.lower() in _SPANISH_PREPOSITIONS):
        return True
    # 2. Prev termina en coma, guion de corte o palabra de enlace (artículo/preposición/conjunción)
    last_word_raw = prev_txt.split()[-1].strip(".,;:¿¡(\"'«“)") if prev_txt.split() else ""
    if prev_txt[-1] in ",-(" or last_word_raw.lower() in _MID_SENTENCE_END_WORDS:
        return True
    # 3. Curr comienza con sigla/acrónimo (ej. OMS, ONU, TIC, EE.UU.) o nombre propio a media frase en prosa normal
    alpha_fw = re.sub(r"[^A-Za-zÁÉÍÓÚÜÑáéíóúüñ]", "", first_word_raw)
    is_acronym = len(alpha_fw) >= 2 and alpha_fw.isupper()
    curr_is_body = (
        len(curr_txt.split()) >= 3
        and not (curr_pb and curr_pb.get("is_mostly_bold"))
    )
    prev_is_body = (
        len(prev_txt.split()) >= 2
        and not (prev_pb and prev_pb.get("is_mostly_bold"))
    )
    if is_acronym and curr_is_body:
        return True
    if prev_is_body and curr_is_body and curr_txt[0].isupper():
        return True
    return False


def _join_continuation_text(prev_txt: str, curr_txt: str) -> str:
    """Une dos fragmentos continuos preservando guiones de partición silábica sin inventar puntuación."""
    p = prev_txt.rstrip()
    c = curr_txt.lstrip()
    if p.endswith("-") and not p.endswith(" -") and c and c[0].isalpha():
        return re.sub(r"\s+", " ", f"{p[:-1]}{c}").strip()
    return re.sub(r"\s+", " ", f"{p} {c}").strip()


def _merge_split_sentence_blocks(pre_blocks: list[dict], body_font_size: float) -> list[dict]:
    """
    Grupo A + Fallo 3: Fusiona bloques consecutivos que pertenecen a la misma oración/párrafo cortado
    ANTES de clasificar roles o enviar a Ollama:
    - Conserva intactos títulos, encabezados cortos, índices/numeraciones y viñetas.
    - Une continuaciones incluso antes de siglas, acrónimos o nombres propios (OMS, Humanos, Cyril).
    - No añade puntos finales a fragmentos que quedan a media frase.
    - Actualiza el `bbox` resultante como la unión `fitz.Rect(b1) | fitz.Rect(b2)`.
    """
    if len(pre_blocks) < 2:
        return pre_blocks

    merged: list[dict] = []
    for curr in pre_blocks:
        if not merged:
            merged.append(curr)
            continue

        prev = merged[-1]
        p_txt = prev["clean_text"].strip()
        c_txt = curr["clean_text"].strip()

        can_merge = False
        if (
            p_txt
            and c_txt
            and not prev["is_num_table"]
            and not curr["is_num_table"]
            and not prev["is_list"]
            and not curr["is_list"]
            and not prev.get("is_cm_math_font")
            and not curr.get("is_cm_math_font")
            and not prev.get("has_anomalous_subst_chars")
            and not curr.get("has_anomalous_subst_chars")
            and prev["col_tag"] == curr["col_tag"]
            and not _is_list_line(p_txt)
            and not _is_list_line(c_txt)
            and not NUMBERED_ITEM_RE.match(p_txt)
            and not NUMBERED_ITEM_RE.match(c_txt)
            and not AUTHOR_ATTRIBUTION_PREFIX_RE.match(c_txt)
            and not _is_heading_like_pre_block(prev, body_font_size)
            and not _is_heading_like_pre_block(curr, body_font_size)
        ):
            # 1. Continuación de oración/párrafo (incluyendo siglas/acrónimos/nombres propios)
            continues = _starts_as_sentence_continuation(p_txt, c_txt, prev_pb=prev, curr_pb=curr)
            # 2. Escala tipográfica compatible y cercanía vertical
            sz_diff = abs(prev["avg_size"] - curr["avg_size"])
            same_scale = sz_diff <= max(2.5, prev["avg_size"] * 0.20)
            r_prev = fitz.Rect(prev["bbox"])
            r_curr = fitz.Rect(curr["bbox"])
            v_gap = r_curr.y0 - r_prev.y1
            v_close = (-prev["max_size"] * 3.2) <= v_gap <= max(32.0, prev["max_size"] * 1.65)

            if continues and same_scale and v_close:
                can_merge = True

        if can_merge:
            u_rect = fitz.Rect(prev["bbox"]) | fitz.Rect(curr["bbox"])
            prev["clean_text"] = _join_continuation_text(p_txt, c_txt)
            prev["bbox"] = [round(u_rect.x0, 1), round(u_rect.y0, 1), round(u_rect.x1, 1), round(u_rect.y1, 1)]
            prev["span_sizes"].extend(curr["span_sizes"])
            prev["avg_size"] = round(sum(prev["span_sizes"]) / float(max(1, len(prev["span_sizes"]))), 1)
            prev["max_size"] = round(max(prev["span_sizes"]), 1) if prev["span_sizes"] else body_font_size
            prev["bold_chars"] += curr["bold_chars"]
            prev["total_chars"] += curr["total_chars"]
            prev["is_mostly_bold"] = (prev["bold_chars"] / float(max(1, prev["total_chars"]))) >= 0.65
            prev["original_line_count"] = int(prev.get("original_line_count", 1)) + int(curr.get("original_line_count", 1))
            prev["color_weights"].update(curr["color_weights"])
            dom_c = prev["color_weights"].most_common(1)[0][0] if prev["color_weights"] else 0
            prev["text_color_rgb"] = (
                round(((dom_c >> 16) & 0xFF) / 255.0, 4),
                round(((dom_c >> 8) & 0xFF) / 255.0, 4),
                round((dom_c & 0xFF) / 255.0, 4),
            )
        else:
            merged.append(curr)

    return merged


def _merge_cross_page_paragraphs(pages_summary: list[dict]) -> int:
    """
    Grupo A: Reconstruye párrafos que se cortan en un salto de página (`página N` -> `página N+1`),
    conservando todos los bloques (0 bloques perdidos) y sin alterar portadas, índices, títulos ni viñetas.
    Devuelve la cantidad de uniones entre páginas realizadas.
    """
    if len(pages_summary) < 2:
        return 0
    merges = 0
    for p_i in range(len(pages_summary) - 1):
        p_curr = pages_summary[p_i]
        p_next = pages_summary[p_i + 1]
        blks_curr = p_curr.get("blocks") or []
        blks_next = p_next.get("blocks") or []
        if not blks_curr or not blks_next:
            continue

        # Localizar último bloque de prosa editable de la página N
        last_blk = None
        for b in reversed(blks_curr):
            if (
                not b.get("protected")
                and b.get("role") == "parrafo"
                and not b.get("merged_into_prev_page")
                and len(str(b.get("original") or "").split()) >= 5
            ):
                last_blk = b
                break
        if last_blk is None:
            continue

        # Localizar primer bloque de prosa editable de la página N+1
        first_blk = None
        for b in blks_next:
            if (
                not b.get("protected")
                and b.get("role") == "parrafo"
                and not b.get("merged_into_prev_page")
            ):
                first_blk = b
                break
        if first_blk is None:
            continue

        p_txt = str(last_blk.get("original") or "").strip()
        c_txt = str(first_blk.get("original") or "").strip()
        if not p_txt or not c_txt:
            continue
        if _is_list_line(c_txt) or NUMBERED_ITEM_RE.match(c_txt) or _DOTTED_INDEX_LINE_RE.search(c_txt):
            continue
        if abs(float(last_blk.get("font_size", 11.0)) - float(first_blk.get("font_size", 11.0))) > 2.0:
            continue
        if bool(first_blk.get("is_bold")) and len(c_txt.split()) <= 14:
            continue

        if _starts_as_sentence_continuation(p_txt, c_txt):
            joined = _join_continuation_text(p_txt, c_txt)
            last_blk["original"] = joined
            last_blk["text"] = joined
            last_blk["texto_final"] = joined
            last_blk["word_count"] = len(joined.split())
            last_blk["continues_on_next_page"] = True
            last_blk["continued_block_id"] = first_blk["block_id"]
            last_blk["ends_mid_sentence"] = bool(joined and joined[-1] not in ".!?:;”»\"")

            first_blk["merged_into_prev_page"] = True
            first_blk["merged_parent_id"] = last_blk["block_id"]
            first_blk["protected"] = True
            first_blk["protection_reason"] = "Continuación fusionada en párrafo de página anterior"

            # Actualizar contadores de la página siguiente
            p_next["editable_count"] = max(0, int(p_next.get("editable_count", 0)) - 1)
            p_next["protected_count"] = int(p_next.get("protected_count", 0)) + 1
            merges += 1

    return merges


def _dedupe_page_pre_blocks(pre_blocks: list[dict]) -> list[dict]:
    """
    Elimina bloques duplicados o contenidos entre sí (consecutivos o solapados) en la misma página.
    Conserva siempre la versión más completa para evitar texto repetido.
    """
    if len(pre_blocks) < 2:
        return pre_blocks
    kept: list[dict] = []
    for curr in pre_blocks:
        c_txt = str(curr.get("clean_text") or "").strip()
        k_curr = _norm_dup_key(c_txt)
        if not k_curr:
            continue
        r_curr = fitz.Rect(curr["bbox"])
        dup_handled = False
        for idx_k in range(len(kept) - 1, -1, -1):
            prev = kept[idx_k]
            is_consecutive = (idx_k == len(kept) - 1)
            r_prev = fitz.Rect(prev["bbox"])
            if not is_consecutive and not _rects_overlap(r_curr, r_prev, tol=18.0):
                continue
            p_txt = str(prev.get("clean_text") or "").strip()
            k_prev = _norm_dup_key(p_txt)
            if not k_prev:
                continue
            if k_curr == k_prev or _texts_are_shadow_duplicates(p_txt, c_txt):
                if c_txt.count(" ") > p_txt.count(" ") or len(c_txt) > len(p_txt):
                    kept[idx_k] = curr
                dup_handled = True
                break
            if len(k_curr) >= 12 and len(k_prev) >= 12:
                if k_curr in k_prev:
                    dup_handled = True
                    break
                if k_prev in k_curr:
                    kept[idx_k] = curr
                    dup_handled = True
                    break
        if not dup_handled:
            kept.append(curr)
    return kept


def _merge_lines_preserving_lists(raw_lines: list[str], is_list: bool, is_table: bool) -> str:
    if not raw_lines:
        return ""
    if is_table:
        return "\n".join(ln.strip() for ln in raw_lines if ln.strip())

    has_any_list = is_list or any(_is_list_line(ln) for ln in raw_lines)
    if has_any_list:
        merged_items: list[str] = []
        for ln in raw_lines:
            ln_c = ln.strip()
            if not ln_c:
                continue
            if _is_list_line(ln_c) or not merged_items:
                merged_items.append(ln_c)
            else:
                if merged_items[-1].endswith("-"):
                    merged_items[-1] = merged_items[-1][:-1] + ln_c
                else:
                    merged_items[-1] = merged_items[-1] + " " + ln_c
        return "\n".join(merged_items)

    full_text = re.sub(r"-\s*\n\s*", "", "\n".join(raw_lines))
    clean_text = re.sub(r"\s*\n+\s*", " ", full_text)
    return re.sub(r"[ \t]{2,}", " ", clean_text).strip()


def _split_line_by_horizontal_gap(ln: dict, gap_pt: float = 35.0) -> list[dict]:
    """Divide una línea de PyMuPDF si contiene spans visibles separados por un hueco horizontal > gap_pt."""
    spans = [sp for sp in ln.get("spans", []) if str(sp.get("text") or "").strip()]
    if len(spans) <= 1:
        return [ln]

    spans_sorted = sorted(spans, key=lambda sp: float((sp.get("bbox") or [0, 0, 0, 0])[0]))
    groups: list[list[dict]] = [[spans_sorted[0]]]
    cur_max_x1 = float((spans_sorted[0].get("bbox") or [0, 0, 0, 0])[2])

    for sp in spans_sorted[1:]:
        sb = sp.get("bbox") or [0, 0, 0, 0]
        sx0, sx1 = float(sb[0]), float(sb[2])
        if (sx0 - cur_max_x1) > gap_pt:
            groups.append([sp])
            cur_max_x1 = sx1
        else:
            groups[-1].append(sp)
            if sx1 > cur_max_x1:
                cur_max_x1 = sx1

    if len(groups) == 1:
        return [ln]

    sub_lines: list[dict] = []
    for grp in groups:
        x0 = min(float((sp.get("bbox") or [0, 0, 0, 0])[0]) for sp in grp)
        y0 = min(float((sp.get("bbox") or [0, 0, 0, 0])[1]) for sp in grp)
        x1 = max(float((sp.get("bbox") or [0, 0, 0, 0])[2]) for sp in grp)
        y1 = max(float((sp.get("bbox") or [0, 0, 0, 0])[3]) for sp in grp)
        new_ln = dict(ln)
        new_ln["spans"] = grp
        new_ln["bbox"] = (x0, y0, x1, y1)
        sub_lines.append(new_ln)
    return sub_lines


def _split_wide_blocks_by_horizontal_gap(raw_blocks: list[dict], gap_pt: float = 35.0) -> list[dict]:
    """
    v10.44 Fix 3: Inspecciona las líneas/spans de cada bloque de texto de PyMuPDF.
    Si en una misma franja horizontal (y solapado) existe un hueco vacío horizontal
    `x0_siguiente - x1_anterior > gap_pt` (35.0 pt), divide el bloque en bloques independientes
    con sus respectivos `bbox` recortados a cada columna/lado.
    """
    out_blocks: list[dict] = []
    for blk in raw_blocks:
        raw_lines = blk.get("lines", []) or []
        if not raw_lines:
            out_blocks.append(blk)
            continue

        # 1. Expandir líneas individuales que tengan spans separados horizontalmente > gap_pt
        sub_lines: list[dict] = []
        for ln in raw_lines:
            sub_lines.extend(_split_line_by_horizontal_gap(ln, gap_pt=gap_pt))

        if len(sub_lines) <= 1:
            out_blocks.append(blk)
            continue

        # 2. Verificar si existe al menos un par de sub-líneas con y solapado y hueco horizontal > gap_pt
        has_horizontal_split = False
        n_sl = len(sub_lines)
        for i in range(n_sl):
            b1 = sub_lines[i].get("bbox") or [0, 0, 0, 0]
            x0_1, y0_1, x1_1, y1_1 = float(b1[0]), float(b1[1]), float(b1[2]), float(b1[3])
            for j in range(i + 1, n_sl):
                b2 = sub_lines[j].get("bbox") or [0, 0, 0, 0]
                x0_2, y0_2, x1_2, y1_2 = float(b2[0]), float(b2[1]), float(b2[2]), float(b2[3])
                y_overlap = min(y1_1, y1_2) - max(y0_1, y0_2)
                if y_overlap > 1.0:
                    h_gap = max(x0_2 - x1_1, x0_1 - x1_2)
                    if h_gap > gap_pt:
                        has_horizontal_split = True
                        break
            if has_horizontal_split:
                break

        if not has_horizontal_split:
            out_blocks.append(blk)
            continue

        # 3. Agrupar por clústeres horizontales (proyección X con hueco > gap_pt)
        sl_sorted_x = sorted(sub_lines, key=lambda ln: float((ln.get("bbox") or [0, 0, 0, 0])[0]))
        x_clusters: list[list[dict]] = [[sl_sorted_x[0]]]
        cur_max_x1 = float((sl_sorted_x[0].get("bbox") or [0, 0, 0, 0])[2])
        for ln in sl_sorted_x[1:]:
            lb = ln.get("bbox") or [0, 0, 0, 0]
            lx0, lx1 = float(lb[0]), float(lb[2])
            if (lx0 - cur_max_x1) > gap_pt:
                x_clusters.append([ln])
                cur_max_x1 = lx1
            else:
                x_clusters[-1].append(ln)
                if lx1 > cur_max_x1:
                    cur_max_x1 = lx1

        if len(x_clusters) >= 2:
            for cl in x_clusters:
                cl_sorted = sorted(
                    cl,
                    key=lambda ln: (
                        float((ln.get("bbox") or [0, 0, 0, 0])[1]),
                        float((ln.get("bbox") or [0, 0, 0, 0])[0]),
                    ),
                )
                cx0 = min(float((ln.get("bbox") or [0, 0, 0, 0])[0]) for ln in cl_sorted)
                cy0 = min(float((ln.get("bbox") or [0, 0, 0, 0])[1]) for ln in cl_sorted)
                cx1 = max(float((ln.get("bbox") or [0, 0, 0, 0])[2]) for ln in cl_sorted)
                cy1 = max(float((ln.get("bbox") or [0, 0, 0, 0])[3]) for ln in cl_sorted)
                new_blk = dict(blk)
                new_blk["lines"] = cl_sorted
                new_blk["bbox"] = (cx0, cy0, cx1, cy1)
                out_blocks.append(new_blk)
        else:
            # Caso mixto: una línea ancha cubre el hueco que sí existe en otra banda vertical -> separar por bandas Y
            sl_sorted_y = sorted(sub_lines, key=lambda ln: float((ln.get("bbox") or [0, 0, 0, 0])[1]))
            y_bands: list[list[dict]] = [[sl_sorted_y[0]]]
            cur_max_y1 = float((sl_sorted_y[0].get("bbox") or [0, 0, 0, 0])[3])
            for ln in sl_sorted_y[1:]:
                lb = ln.get("bbox") or [0, 0, 0, 0]
                ly0, ly1 = float(lb[1]), float(lb[3])
                if ly0 < cur_max_y1 - 1.0:
                    y_bands[-1].append(ln)
                    if ly1 > cur_max_y1:
                        cur_max_y1 = ly1
                else:
                    y_bands.append([ln])
                    cur_max_y1 = ly1

            for band in y_bands:
                b_sorted_x = sorted(band, key=lambda ln: float((ln.get("bbox") or [0, 0, 0, 0])[0]))
                b_clusters: list[list[dict]] = [[b_sorted_x[0]]]
                b_max_x1 = float((b_sorted_x[0].get("bbox") or [0, 0, 0, 0])[2])
                for ln in b_sorted_x[1:]:
                    lb = ln.get("bbox") or [0, 0, 0, 0]
                    lx0, lx1 = float(lb[0]), float(lb[2])
                    if (lx0 - b_max_x1) > gap_pt:
                        b_clusters.append([ln])
                        b_max_x1 = lx1
                    else:
                        b_clusters[-1].append(ln)
                        if lx1 > b_max_x1:
                            b_max_x1 = lx1
                for cl in b_clusters:
                    cx0 = min(float((ln.get("bbox") or [0, 0, 0, 0])[0]) for ln in cl)
                    cy0 = min(float((ln.get("bbox") or [0, 0, 0, 0])[1]) for ln in cl)
                    cx1 = max(float((ln.get("bbox") or [0, 0, 0, 0])[2]) for ln in cl)
                    cy1 = max(float((ln.get("bbox") or [0, 0, 0, 0])[3]) for ln in cl)
                    new_blk = dict(blk)
                    new_blk["lines"] = cl
                    new_blk["bbox"] = (cx0, cy0, cx1, cy1)
                    out_blocks.append(new_blk)

    return out_blocks


def _sort_blocks_by_columns(
    p_blocks_raw: list[dict],
    page_width: float,
) -> tuple[list[tuple[dict, str]], int, float]:
    """
    Fase 2: Detección real de columnas por proyección en X (evita mezclar columnas
    izquierda/derecha en diapositivas o documentos de 2 columnas).
    Devuelve `(lista_ordenada_de_(blk, col_tag), layout_columns, column_split_ratio)`.
    """
    if not p_blocks_raw:
        return [], 1, 0.5

    w = max(1.0, float(page_width or 612.0))
    spanning: list[dict] = []
    candidates: list[dict] = []

    for b in p_blocks_raw:
        x0, y0, x1, y1 = [float(v) for v in b.get("bbox", [0, 0, 0, 0])]
        bw = max(0.0, x1 - x0)
        if bw >= w * 0.62 or (x0 < w * 0.34 and x1 > w * 0.66):
            spanning.append(b)
        else:
            candidates.append(b)

    best_split = None
    best_gutter = -1.0
    best_left: list[dict] = []
    best_right: list[dict] = []

    if len(candidates) >= 2:
        for pct in range(38, 63, 2):
            x_split = w * (pct / 100.0)
            left_g: list[dict] = []
            right_g: list[dict] = []
            crossing = 0
            for b in candidates:
                x0, _, x1, _ = [float(v) for v in b.get("bbox", [0, 0, 0, 0])]
                if x1 <= x_split + 8.0:
                    left_g.append(b)
                elif x0 >= x_split - 8.0:
                    right_g.append(b)
                else:
                    crossing += 1
            if not left_g or not right_g or crossing > 0:
                continue
            l_y0 = min(float(b["bbox"][1]) for b in left_g)
            l_y1 = max(float(b["bbox"][3]) for b in left_g)
            r_y0 = min(float(b["bbox"][1]) for b in right_g)
            r_y1 = max(float(b["bbox"][3]) for b in right_g)
            v_overlap = min(l_y1, r_y1) - max(l_y0, r_y0)
            if v_overlap < -18.0:
                continue
            max_l_x1 = max(float(b["bbox"][2]) for b in left_g)
            min_r_x0 = min(float(b["bbox"][0]) for b in right_g)
            gutter = min_r_x0 - max_l_x1
            if gutter > best_gutter:
                best_gutter = gutter
                best_split = x_split
                best_left = left_g
                best_right = right_g

    if best_split is not None and best_left and best_right:
        col_top_y = min(float(b["bbox"][1]) for b in (best_left + best_right))
        top_span = [b for b in spanning if float(b["bbox"][1]) < col_top_y + 10.0]
        bot_span = [b for b in spanning if float(b["bbox"][1]) >= col_top_y + 10.0]

        _by_y = lambda b: (round(float(b["bbox"][1]), 1), round(float(b["bbox"][0]), 1))
        ordered: list[tuple[dict, str]] = []
        for b in sorted(top_span, key=_by_y):
            ordered.append((b, "full"))
        for b in sorted(best_left, key=_by_y):
            ordered.append((b, "left"))
        for b in sorted(best_right, key=_by_y):
            ordered.append((b, "right"))
        for b in sorted(bot_span, key=_by_y):
            ordered.append((b, "full"))
        return ordered, 2, round(best_split / w, 3)

    _by_yx = lambda b: (round(float(b["bbox"][1]), 1), round(float(b["bbox"][0]), 1))
    return [(b, "full") for b in sorted(p_blocks_raw, key=_by_yx)], 1, 0.5


class PDFStructuralExtractor:
    """
    Extractor Estructural en 1 sola pasada con PyMuPDF (`fitz`):
    - Extrae bloques de texto e inventario ligero de xrefs de imágenes sin decodificar imágenes
      hasta el momento de exportar.
    - Deduplica sombras/negritas falsas de Canva a nivel de línea en toda la página ANTES de
      armar bloques (elimina 'ESTRATEGIAS PARA LOGRAR / LA CALIDAD PERSONAL ESTRATEGIAS PARA LOGRAR').
    - Descarta basura suelta ('111', '?' aislados).
    - Detecta automáticamente `doc_type`: 'presentacion' vs 'documento'.
    - Cada bloque incluye `id`, `text` (original) y `texto_final` (para reemplazo atómico 1 a 1).
    """

    @classmethod
    def extract_structured_pdf(
        cls,
        pdf_path: str | None = None,
        structural_shield: bool = True,
        doc: fitz.Document | None = None,
    ) -> dict:
        owns_doc = doc is None
        if owns_doc:
            if not pdf_path or not os.path.exists(pdf_path):
                raise FileNotFoundError(f"PDF no encontrado: {pdf_path}")
            doc = fitz.open(pdf_path)
        try:
            page_count = len(doc)
            size_weights: Counter[float] = Counter()
            raw_page_dicts: list[dict] = []
            page_dims: list[tuple[float, float]] = []
            page_word_counts: list[int] = []
            image_xrefs_by_page: dict[int, list[int]] = {}
            landscape_pages = 0

            # ÚNICA PASADA con fitz: texto (sin copiar bytes de imágenes) + orientación + inventario ligero de xrefs
            text_only_flags = fitz.TEXTFLAGS_DICT & ~getattr(fitz, "TEXT_PRESERVE_IMAGES", 0)
            for p_idx in range(page_count):
                page = doc[p_idx]
                p_num = p_idx + 1
                pw = round(float(page.rect.width or 612.0), 1)
                ph = round(float(page.rect.height or 792.0), 1)
                page_dims.append((pw, ph))
                if pw > ph:
                    landscape_pages += 1

                p_dict = page.get_text("dict", flags=text_only_flags) or {"blocks": []}
                raw_page_dicts.append(p_dict)

                # Inventario de imágenes por página sin extraer ni decodificar píxeles (0 ms)
                seen_p_xrefs: list[int] = []
                for im_inf in page.get_images(full=False):
                    xr = int(im_inf[0])
                    if xr not in seen_p_xrefs:
                        seen_p_xrefs.append(xr)
                if seen_p_xrefs:
                    image_xrefs_by_page[p_num] = seen_p_xrefs

                p_words = 0
                for blk in p_dict.get("blocks", []):
                    if blk.get("type", 0) != 0:
                        continue
                    for ln in blk.get("lines", []):
                        for sp in ln.get("spans", []):
                            stxt = str(sp.get("text") or "").strip()
                            if stxt:
                                sz = round(float(sp.get("size") or 11.0), 1)
                                size_weights[sz] += len(stxt)
                                p_words += len(stxt.split())
                page_word_counts.append(p_words)

            body_font_size = size_weights.most_common(1)[0][0] if size_weights else 11.0
            avg_words_per_page = sum(page_word_counts) / float(max(1, page_count))
            is_landscape_doc = landscape_pages >= max(1, (page_count + 1) // 2)
            doc_type = "presentacion" if (is_landscape_doc or avg_words_per_page <= 75.0) else "documento"
            page1_is_cover = (page_count >= 2) and (page_word_counts[0] <= 55)

            all_blocks: list[dict] = []
            bloques: dict[str, dict] = {}
            pages_summary: list[dict] = []
            hierarchy_counts = {"titulo": 0, "subtitulo": 0, "parrafo": 0, "lista": 0, "tabla": 0}
            in_references_section = False

            for p_idx, p_dict in enumerate(raw_page_dicts):
                page_num = p_idx + 1
                p_width, p_height = page_dims[p_idx]
                p_blocks_raw = [b for b in p_dict.get("blocks", []) if b.get("type", 0) == 0]
                p_blocks_raw = _split_wide_blocks_by_horizontal_gap(p_blocks_raw, gap_pt=35.0)
                p_blocks_ordered, layout_columns, col_split_ratio = _sort_blocks_by_columns(p_blocks_raw, p_width)

                # Deduplicación global de líneas en la página (mata sombras Canva que cruzan bloques)
                page_seen_lines: list[tuple[fitz.Rect, str]] = []
                pre_blocks: list[dict] = []
                pre_block_rects: list[fitz.Rect] = []
                p_editable = 0
                p_protected = 0
                p_items: list[dict] = []
                page_is_index = False

                for b_idx, (blk, col_tag) in enumerate(p_blocks_ordered):
                    bbox = [round(float(v), 1) for v in blk.get("bbox", [0, 0, 0, 0])]
                    b_rect = fitz.Rect(bbox)

                    raw_lines: list[str] = []
                    line_rects: list[fitz.Rect] = []
                    span_sizes: list[float] = []
                    color_weights: Counter[int] = Counter()
                    font_class_weights: Counter[str] = Counter()
                    bold_chars = 0
                    italic_chars = 0
                    cm_math_chars = 0
                    total_chars = 0
                    is_rotated_block = False
                    first_line_spans_meta: list[tuple[str, bool]] = []

                    for ln_i, ln in enumerate(blk.get("lines", [])):
                        ln_dir = ln.get("dir")
                        if isinstance(ln_dir, (tuple, list)) and len(ln_dir) >= 2:
                            try:
                                dx_d, dy_d = float(ln_dir[0]), float(ln_dir[1])
                                if abs(dy_d) > 0.15 or dx_d < 0.85:
                                    is_rotated_block = True
                            except Exception:
                                pass
                        ln_bbox = ln.get("bbox", bbox)
                        ln_rect = fitz.Rect([float(v) for v in ln_bbox])
                        ln_parts = []
                        ln_sizes = []
                        ln_colors: list[tuple[int, int]] = []
                        ln_bold = 0
                        ln_italic = 0
                        ln_cm_math = 0
                        ln_chars = 0
                        for sp in ln.get("spans", []):
                            s_txt = str(sp.get("text") or "")
                            if s_txt.strip():
                                ln_parts.append(s_txt)
                                sz = float(sp.get("size") or body_font_size)
                                ln_sizes.append(sz)
                                n_c = len(s_txt.strip())
                                ln_chars += n_c
                                c_int = int(sp.get("color", 0) or 0)
                                ln_colors.append((c_int, n_c))
                                flags = int(sp.get("flags") or 0)
                                fname = str(sp.get("font") or "").lower()
                                clean_fname = fname.split("+", 1)[-1].strip()
                                if any(clean_fname.startswith(pfx) or (pfx in clean_fname) for pfx in _CM_MATH_FONT_PREFIXES):
                                    ln_cm_math += n_c
                                sp_is_bold = bool((flags & 16) or ("bold" in fname) or ("black" in fname) or ("heavy" in fname))
                                sp_is_italic = bool((flags & 2) or ("italic" in fname) or ("oblique" in fname))
                                if sp_is_bold:
                                    ln_bold += n_c
                                if sp_is_italic:
                                    ln_italic += n_c
                                # Clasificar familia tipográfica real (sans / serif / mono)
                                if any(k in fname for k in ("mono", "consola", "courier", "menlo", "code", "typewriter")):
                                    f_cls = "mono"
                                elif any(k in fname for k in ("serif", "georgia", "times", "constantia", "cambria", "garamond", "palatino", "cmr", "roman")):
                                    f_cls = "serif"
                                else:
                                    f_cls = "sans"
                                font_class_weights[f_cls] += n_c
                                if ln_i == 0:
                                    first_line_spans_meta.append((s_txt, sp_is_bold))

                        ln_joined = _dedupe_inline_shadow_repeats("".join(ln_parts).strip())
                        if not ln_joined or _is_garbage_block(ln_joined):
                            continue

                        # Verificar duplicado contra TODAS las líneas previas de esta página (tol=18 px)
                        is_page_line_dup = False
                        for prev_r, prev_t in page_seen_lines:
                            if _rects_overlap(ln_rect, prev_r, tol=18.0) and _texts_are_shadow_duplicates(prev_t, ln_joined):
                                is_page_line_dup = True
                                break
                        if is_page_line_dup:
                            continue

                        page_seen_lines.append((ln_rect, ln_joined))
                        raw_lines.append(ln_joined)
                        line_rects.append(ln_rect)
                        span_sizes.extend(ln_sizes)
                        for c_val, c_w in ln_colors:
                            color_weights[c_val] += c_w
                        bold_chars += ln_bold
                        italic_chars += ln_italic
                        cm_math_chars += ln_cm_math
                        total_chars += ln_chars

                    if not raw_lines:
                        continue

                    dom_color_int = color_weights.most_common(1)[0][0] if color_weights else 0
                    text_color_rgb = (
                        round(((dom_color_int >> 16) & 0xFF) / 255.0, 4),
                        round(((dom_color_int >> 8) & 0xFF) / 255.0, 4),
                        round((dom_color_int & 0xFF) / 255.0, 4),
                    )

                    block_align = "left"
                    if len(line_rects) >= 2:
                        left_spread = max(r.x0 for r in line_rects) - min(r.x0 for r in line_rects)
                        right_spread = max(r.x1 for r in line_rects) - min(r.x1 for r in line_rects)
                        centers = [(r.x0 + r.x1) * 0.5 for r in line_rects]
                        center_spread = max(centers) - min(centers)
                        non_last_rects = line_rects[:-1] if len(line_rects) >= 3 else line_rects
                        nl_left_spread = max(r.x0 for r in non_last_rects) - min(r.x0 for r in non_last_rects)
                        nl_right_spread = max(r.x1 for r in non_last_rects) - min(r.x1 for r in non_last_rects)
                        if len(line_rects) >= 3 and nl_left_spread <= 5.0 and nl_right_spread <= 6.0:
                            block_align = "justify"
                        elif center_spread <= 6.0 and center_spread < left_spread - 3.0:
                            block_align = "center"
                        elif right_spread <= 6.0 and right_spread < left_spread - 3.0:
                            block_align = "right"
                    elif len(line_rects) == 1 and p_width > 0:
                        r0 = line_rects[0]
                        bw0 = r0.x1 - r0.x0
                        bc0 = (r0.x0 + r0.x1) * 0.5
                        if bw0 < p_width * 0.72 and abs(bc0 - p_width * 0.5) <= p_width * 0.06:
                            block_align = "center"

                    avg_size = round(sum(span_sizes) / float(max(1, len(span_sizes))), 1)
                    max_size = round(max(span_sizes), 1) if span_sizes else body_font_size
                    is_mostly_bold = (bold_chars / float(max(1, total_chars))) >= 0.65
                    is_mostly_italic = (italic_chars / float(max(1, total_chars))) >= 0.60
                    font_style_class = font_class_weights.most_common(1)[0][0] if font_class_weights else "sans"

                    # Detectar prefijo inicial en negrita seguido de cuerpo regular (ej. "Incógnitas (x, y): ...")
                    has_mixed_lead_bold = False
                    lead_bold_prefix = ""
                    if (not is_mostly_bold) and first_line_spans_meta and first_line_spans_meta[0][1]:
                        lead_parts: list[str] = []
                        saw_regular_after = False
                        for sp_t, sp_b in first_line_spans_meta:
                            if sp_b and not saw_regular_after:
                                lead_parts.append(sp_t)
                            elif not sp_b and sp_t.strip():
                                saw_regular_after = True
                        cand_lead = "".join(lead_parts).strip()
                        if cand_lead and (saw_regular_after or len(raw_lines) >= 2) and len(cand_lead) <= 65:
                            has_mixed_lead_bold = True
                            lead_bold_prefix = cand_lead

                    # v10.41: Geometría real de interlineado y conteo de líneas del bloque
                    original_line_count = max(1, len(line_rects) if line_rects else len(raw_lines))
                    line_height_ratio = 1.15
                    if len(line_rects) >= 2 and avg_size > 0:
                        sorted_lr = sorted(line_rects, key=lambda r: r.y0)
                        steps = [
                            max(0.0, sorted_lr[k + 1].y0 - sorted_lr[k].y0)
                            for k in range(len(sorted_lr) - 1)
                            if (sorted_lr[k + 1].y0 - sorted_lr[k].y0) > 1.0
                        ]
                        if steps:
                            avg_step = sum(steps) / float(len(steps))
                            line_height_ratio = round(max(0.95, min(2.20, avg_step / max(6.0, avg_size))), 2)

                    probe_text = " ".join(raw_lines)
                    is_num_table = _is_numeric_table_text(probe_text, raw_lines)
                    list_lines = sum(1 for ln in raw_lines if _is_list_line(ln))
                    is_list = (list_lines >= 2) or (len(raw_lines) == 1 and bool(NUMBERED_ITEM_RE.match(raw_lines[0])))

                    clean_text = _merge_lines_preserving_lists(raw_lines, is_list=is_list, is_table=is_num_table)
                    if not clean_text or _is_garbage_block(clean_text):
                        continue
                    is_cm_math_font = (cm_math_chars / float(max(1, total_chars))) >= 0.50
                    has_anomalous_subst_chars = bool(_ANOMALOUS_SUBST_CHAR_RE.search(clean_text))
                    has_math_spans = (cm_math_chars > 0) or has_anomalous_subst_chars or bool(_MATH_SPAN_SYMBOLS_RE.search(clean_text))

                    # Deduplicación adicional a nivel de bloque en la misma página
                    is_block_dup = False
                    for prev_pb, prev_rect in zip(pre_blocks, pre_block_rects):
                        if _rects_overlap(b_rect, prev_rect, tol=18.0) and _texts_are_shadow_duplicates(prev_pb["clean_text"], clean_text):
                            if clean_text.count(" ") > prev_pb["clean_text"].count(" "):
                                prev_pb["clean_text"] = clean_text
                            is_block_dup = True
                            break
                    if is_block_dup:
                        continue

                    pre_blocks.append({
                        "clean_text": clean_text,
                        "bbox": bbox,
                        "col_tag": col_tag,
                        "span_sizes": span_sizes,
                        "avg_size": avg_size,
                        "max_size": max_size,
                        "bold_chars": bold_chars,
                        "total_chars": total_chars,
                        "is_mostly_bold": is_mostly_bold,
                        "is_mostly_italic": is_mostly_italic,
                        "font_style_class": font_style_class,
                        "has_mixed_lead_bold": has_mixed_lead_bold,
                        "lead_bold_prefix": lead_bold_prefix,
                        "is_rotated": is_rotated_block,
                        "is_cm_math_font": is_cm_math_font,
                        "has_anomalous_subst_chars": has_anomalous_subst_chars,
                        "has_math_spans": has_math_spans,
                        "color_weights": color_weights,
                        "text_color_rgb": text_color_rgb,
                        "block_align": block_align,
                        "is_num_table": is_num_table,
                        "is_list": is_list,
                        "line_height_ratio": line_height_ratio,
                        "original_line_count": original_line_count,
                    })
                    pre_block_rects.append(b_rect)

                # Fallo 3: Fusión de frases cortadas en bloques consecutivos ANTES de clasificar/proteger
                merged_pre_blocks = _merge_split_sentence_blocks(pre_blocks, body_font_size)
                # Deduplicación de texto repetido o contenido entre bloques consecutivos/solapados
                merged_pre_blocks = _dedupe_page_pre_blocks(merged_pre_blocks)
                prev_was_math_block = False

                for pb in merged_pre_blocks:
                    clean_text = pb["clean_text"]
                    bbox = pb["bbox"]
                    col_tag = pb["col_tag"]
                    avg_size = pb["avg_size"]
                    max_size = pb["max_size"]
                    is_mostly_bold = pb["is_mostly_bold"]
                    text_color_rgb = pb["text_color_rgb"]
                    block_align = pb["block_align"]
                    is_num_table = pb["is_num_table"]
                    is_list = pb["is_list"]
                    word_count = len(clean_text.split())

                    is_delim_quote = _is_delimited_quote(clean_text)
                    is_author_attr = _is_author_attribution(clean_text)

                    if is_delim_quote:
                        b_role = "cita_textual"
                    elif is_num_table:
                        b_role = "tabla"
                    elif is_list:
                        b_role = "lista"
                    elif (max_size >= body_font_size * 1.32) and word_count <= 22:
                        b_role = "titulo"
                    elif ((max_size >= body_font_size * 1.12) or (is_mostly_bold and max_size >= body_font_size * 0.98)) and word_count <= 18:
                        b_role = "subtitulo"
                    else:
                        b_role = "parrafo"

                    hierarchy_counts[b_role] = hierarchy_counts.get(b_role, 0) + 1

                    if REFERENCES_HEADER_RE.match(clean_text):
                        in_references_section = True
                    elif ANNEX_HEADER_RE.match(clean_text):
                        in_references_section = False
                    if INDEX_HEADER_RE.match(clean_text):
                        page_is_index = True

                    protection_reason = ""
                    alpha_only = re.sub(r"[^A-Za-zÁÉÍÓÚÜÑáéíóúüñ]", "", clean_text)
                    is_all_caps_heading = len(alpha_only) >= 3 and clean_text == clean_text.upper()
                    is_larger_heading = (max_size >= body_font_size * 1.18 and word_count <= 14) or (b_role == "titulo")
                    is_seq_num = bool(SEQUENTIAL_NUM_RE.match(clean_text)) and word_count <= 6
                    is_author_or_date = bool(AUTHOR_LINE_RE.match(clean_text)) or bool(DATE_LINE_RE.match(clean_text))

                    # Fase 2 + Blindaje + Grupo A: Protección de texto rotado, fuentes Computer Modern y sustitución anómala
                    is_math_expr = _is_equation_text(clean_text)
                    is_rotated_pb = bool(pb.get("is_rotated", False))
                    is_cm_pb = bool(pb.get("is_cm_math_font", False))
                    has_subst_pb = bool(pb.get("has_anomalous_subst_chars", False))
                    has_math_spans_pb = bool(pb.get("has_math_spans", False))
                    is_sci_pb, sci_domain_pb = detect_scientific_notation(
                        clean_text,
                        is_italic=bool(pb.get("is_mostly_italic", False)),
                        font_style_class=str(pb.get("font_style_class") or "sans"),
                    )
                    if is_rotated_pb:
                        protection_reason = "Texto rotado / etiqueta de gráfica"
                    elif has_subst_pb:
                        protection_reason = "Caracteres de sustitución anómalos"
                    elif is_cm_pb or has_math_spans_pb:
                        protection_reason = "Fuente matemática Computer Modern"
                    elif is_sci_pb:
                        protection_reason = f"Notación científica ({sci_domain_pb})"
                    elif structural_shield:
                        if is_delim_quote:
                            protection_reason = "Cita textual"
                        elif is_author_attr:
                            protection_reason = "Atribución de autor"
                        elif _is_student_meta_or_footer(clean_text):
                            protection_reason = "Autor / Pie de página / Fuentes"
                        elif is_math_expr:
                            protection_reason = "Fórmula / Expresión matemática"
                        elif max_size < 7.0:
                            protection_reason = "Microformato (< 7 pt)"
                        elif word_count < 4:
                            protection_reason = "Bloque corto (< 4 palabras)"
                        elif word_count <= 10 and (
                            prev_was_math_block or bool(MATH_DEF_KEYWORDS_RE.search(clean_text))
                        ):
                            protection_reason = "Definición corta matemática"
                        elif is_seq_num:
                            protection_reason = "Numeración secuencial"
                        elif is_author_or_date:
                            protection_reason = "Autor / Fecha"
                        elif is_all_caps_heading or is_larger_heading:
                            protection_reason = "Título / Encabezado"
                        elif in_references_section:
                            protection_reason = "Bibliografía / Referencias"
                        elif page_num == 1 and page1_is_cover:
                            protection_reason = "Portada"
                        elif page_is_index:
                            protection_reason = "Índice / Contenido"
                        elif b_role == "tabla":
                            protection_reason = "Tabla numérica"

                    prev_was_math_block = bool(is_math_expr)

                    is_protected = bool(protection_reason)
                    if is_protected:
                        p_protected += 1
                    else:
                        p_editable += 1

                    block_id = f"p{page_num}_b{len(p_items) + 1}"
                    item = {
                        "block_id": block_id,
                        "id": block_id,
                        "page": page_num,
                        "role": b_role,
                        "original": clean_text,
                        "humanized": None,
                        "text": clean_text,
                        "texto_final": clean_text,
                        "word_count": word_count,
                        "font_size": avg_size,
                        "max_font_size": max_size,
                        "is_bold": is_mostly_bold,
                        "is_italic": bool(pb.get("is_mostly_italic", False)),
                        "font_style_class": str(pb.get("font_style_class") or "sans"),
                        "has_mixed_lead_bold": bool(pb.get("has_mixed_lead_bold", False)),
                        "lead_bold_prefix": str(pb.get("lead_bold_prefix") or ""),
                        "is_rotated": is_rotated_pb,
                        "is_cm_math_font": is_cm_pb,
                        "has_anomalous_subst_chars": has_subst_pb,
                        "has_math_spans": has_math_spans_pb,
                        "is_math_encoding": bool(is_cm_pb or has_subst_pb or has_math_spans_pb),
                        "is_scientific_notation": is_sci_pb,
                        "scientific_domain": sci_domain_pb,
                        "ends_mid_sentence": bool(clean_text and clean_text[-1] not in ".!?:;”»\""),
                        "text_color_rgb": text_color_rgb,
                        "align": block_align,
                        "bbox": bbox,
                        "column": col_tag,
                        "line_height_ratio": float(pb.get("line_height_ratio", 1.15)),
                        "original_line_count": int(pb.get("original_line_count", 1)),
                        "protected": is_protected,
                        "protection_reason": protection_reason,
                    }
                    bloques[block_id] = item
                    all_blocks.append(item)
                    p_items.append(item)

                pages_summary.append({
                    "page": page_num,
                    "page_width": p_width,
                    "page_height": p_height,
                    "layout_columns": layout_columns,
                    "column_split_ratio": col_split_ratio,
                    "body_font_size": body_font_size,
                    "word_count": sum(b["word_count"] for b in p_items),
                    "editable_count": p_editable,
                    "protected_count": p_protected,
                    "image_xrefs": image_xrefs_by_page.get(page_num, []),
                    "block_ids": [b["block_id"] for b in p_items],
                    "blocks": p_items,
                })
            # Grupo A: Reconstrucción de párrafos cortados entre páginas (0 bloques perdidos)
            cross_page_merges = _merge_cross_page_paragraphs(pages_summary)
            raw_page_dicts.clear()
        finally:
            if owns_doc and doc is not None:
                doc.close()

        editable_blocks = [b for b in all_blocks if not b["protected"]]
        protected_blocks = [b for b in all_blocks if b["protected"]]
        editable_text = "\n\n".join(b["text"] for b in editable_blocks if b["word_count"] >= 2)
        total_selectable_chars = sum(len(str(b.get("original") or "").strip()) for b in all_blocks)
        is_scanned_or_outlined = (len(all_blocks) == 0) or (total_selectable_chars < 15)

        resolved_path = os.path.abspath(pdf_path) if pdf_path else str(getattr(doc, "name", "") or "")

        return {
            "pdf_path": resolved_path,
            "page_count": page_count,
            "doc_type": doc_type,
            "is_scanned_or_outlined": is_scanned_or_outlined,
            "avg_words_per_page": round(avg_words_per_page, 1),
            "body_font_size": body_font_size,
            "structural_shield": bool(structural_shield),
            "image_xrefs_by_page": image_xrefs_by_page,
            "total_blocks": len(all_blocks),
            "editable_count": len(editable_blocks),
            "protected_count": len(protected_blocks),
            "hierarchy_counts": hierarchy_counts,
            "bloques": bloques,
            "blocks": all_blocks,
            "editable_blocks": editable_blocks,
            "protected_blocks": protected_blocks,
            "pages": pages_summary,
            "editable_text": editable_text,
            "editable_word_count": len(editable_text.split()),
        }

    @classmethod
    def render_pdf_thumbnails_b64(
        cls,
        pdf_path: str,
        max_pages: int = 12,
        zoom: float = 0.28,
    ) -> list[dict]:
        if not pdf_path or not os.path.exists(pdf_path):
            return []

        thumbs: list[dict] = []
        doc = fitz.open(pdf_path)
        try:
            limit = min(len(doc), max(1, int(max_pages)))
            mat = fitz.Matrix(zoom, zoom)
            for idx in range(limit):
                page = doc[idx]
                pix = page.get_pixmap(matrix=mat, alpha=False)
                w, h = pix.width, pix.height
                png_bytes = pix.tobytes("png")
                b64_str = base64.b64encode(png_bytes).decode("ascii")
                del png_bytes
                del pix
                thumbs.append({"page": idx + 1, "width": w, "height": h, "b64_png": b64_str})
        finally:
            doc.close()
        return thumbs

    @classmethod
    def render_pdf_page_b64(
        cls,
        pdf_path: str | None = None,
        page_index: int = 0,
        zoom: float = 1.5,
        doc: fitz.Document | None = None,
    ) -> dict | None:
        owns_doc = doc is None
        if owns_doc:
            if not pdf_path or not os.path.exists(pdf_path):
                return None
            doc = fitz.open(pdf_path)
        try:
            if len(doc) == 0:
                return None
            safe_idx = max(0, min(len(doc) - 1, int(page_index)))
            page = doc[safe_idx]
            pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
            w, h = pix.width, pix.height
            png_bytes = pix.tobytes("png")
            b64_str = base64.b64encode(png_bytes).decode("ascii")
            del png_bytes
            del pix
            return {
                "page": safe_idx + 1,
                "page_count": len(doc),
                "width": w,
                "height": h,
                "b64_png": b64_str,
            }
        finally:
            if owns_doc and doc is not None:
                doc.close()


def extract_structured_pdf(
    pdf_path: str | None = None,
    structural_shield: bool = True,
    doc: fitz.Document | None = None,
) -> dict:
    return PDFStructuralExtractor.extract_structured_pdf(pdf_path, structural_shield=structural_shield, doc=doc)


def render_pdf_thumbnails_b64(pdf_path: str, max_pages: int = 12, zoom: float = 0.28) -> list[dict]:
    return PDFStructuralExtractor.render_pdf_thumbnails_b64(pdf_path, max_pages=max_pages, zoom=zoom)


def render_pdf_page_b64(
    pdf_path: str | None = None,
    page_index: int = 0,
    zoom: float = 1.5,
    doc: fitz.Document | None = None,
) -> dict | None:
    return PDFStructuralExtractor.render_pdf_page_b64(pdf_path, page_index=page_index, zoom=zoom, doc=doc)


def scan_pdf_ai_micro_marks(pages_data: list[dict]) -> dict:
    """Re-exporta el escáner forense de micro-marcas de IA de `pdf_builder`."""
    from .pdf_builder import scan_pdf_ai_micro_marks as _scan
    return _scan(pages_data)


_LATEX_FONT_TOKENS = (
    "cmr", "cmmi", "cmsy", "cmex", "cmb", "cmtt", "cmss", "cmsl", "cmti",
    "latin modern", "lmroman", "lmsans", "lmmmono", "texgyre",
)
_CANVA_FONT_TOKENS = (
    "nunito", "poppins", "lato", "montserrat", "open sans", "raleway",
    "quicksand", "canva", "playfair", "oswald", "merriweather", "bebas",
)
_OFFICE_FONT_TOKENS = (
    "times", "calibri", "arial", "georgia", "cambria", "constantia",
    "segoe", "helvetica", "verdana", "tahoma", "garamond",
)

_DOC_TYPE_METADATA: dict[str, dict[str, str]] = {
    "academico_texto": {
        "code": "Tipo A",
        "label": "Tipo A · Documento Académico / Texto",
        "action": "Edición quirúrgica optimizada activa",
    },
    "presentacion_diseno": {
        "code": "Tipo B",
        "label": "Tipo B · Presentación / Diapositivas",
        "action": "Edición quirúrgica optimizada activa",
    },
    "infografia_latex": {
        "code": "Tipo C",
        "label": "Tipo C · Infografía LaTeX/TikZ",
        "action": "Gráficas y fórmulas detectadas · Listo para limpieza quirúrgica rápida (reconstrucción editorial en v10.45–v10.46)",
    },
    "infografia_canva": {
        "code": "Tipo D",
        "label": "Tipo D · Infografía Canva / Diseño",
        "action": "Diseño gráfico denso detectado · Limpieza quirúrgica selectiva recomendada",
    },
}


def _clean_pdf_font_name(raw_name: str) -> str:
    """Elimina el prefijo de subconjunto (ej. 'ABCDE+CMR10' -> 'CMR10')."""
    s = str(raw_name or "").strip()
    if "+" in s:
        s = s.split("+", 1)[1].strip()
    return s


def classify_pdf_document(doc: fitz.Document, pages_data: list[dict]) -> dict:
    """
    v10.44 Bloque 2: Clasificador determinista ultrarrápido (< 500 ms) de tipo de PDF (A/B/C/D).
    Reutiliza el `doc` ya abierto en memoria sin reabrir disco y evalúa 5 señales:
      1. Fuentes embebidas limpias (LaTeX, Canva, Office).
      2. Densidad de `drawings` vectoriales por página.
      3. Proporción de bloques editables vs. protegidos.
      4. Conteo de imágenes raster por página.
      5. Relación de aspecto de página (height / width).
    """
    import time as _time
    t0 = _time.perf_counter()

    page_count = len(doc) if doc is not None else 0
    if page_count == 0:
        meta = _DOC_TYPE_METADATA["academico_texto"]
        return {
            "doc_type": "academico_texto",
            "doc_type_code": meta["code"],
            "doc_type_label": meta["label"],
            "recommended_action": meta["action"],
            "confidence": 0.5,
            "signals_summary": {
                "fonts_clean": [],
                "latex_fonts": [],
                "canva_fonts": [],
                "office_fonts": [],
                "avg_drawings_per_page": 0.0,
                "drawings_level": "baja",
                "editable_ratio": 0.0,
                "avg_images_per_page": 0.0,
                "avg_aspect_ratio": 1.29,
                "aspect_category": "carta_a4_vertical",
                "elapsed_ms": round((_time.perf_counter() - t0) * 1000.0, 2),
            },
            "per_page_types": [],
        }

    pages_by_num: dict[int, dict] = {}
    for p in (pages_data or []):
        try:
            pages_by_num[int(p.get("page", 0))] = p
        except Exception:
            pass

    all_fonts_clean: set[str] = set()
    all_latex_fonts: set[str] = set()
    all_canva_fonts: set[str] = set()
    all_office_fonts: set[str] = set()

    total_drawings = 0
    total_images = 0
    total_aspect = 0.0
    total_editable = 0
    total_blocks = 0

    per_page_types: list[dict] = []
    type_votes: Counter[str] = Counter()

    for p_idx in range(page_count):
        page = doc[p_idx]
        p_num = p_idx + 1
        pw = max(1.0, float(page.rect.width or 612.0))
        ph = max(1.0, float(page.rect.height or 792.0))
        aspect_ratio = round(ph / pw, 3)
        total_aspect += aspect_ratio

        # Señal 1: Fuentes embebidas limpias
        p_latex: set[str] = set()
        p_canva: set[str] = set()
        p_office: set[str] = set()
        try:
            for f_info in page.get_fonts(full=False):
                raw_fn = f_info[3] if len(f_info) > 3 else ""
                clean_fn = _clean_pdf_font_name(raw_fn)
                if not clean_fn:
                    continue
                all_fonts_clean.add(clean_fn)
                low_fn = clean_fn.lower()
                if any(tok in low_fn for tok in _LATEX_FONT_TOKENS):
                    p_latex.add(clean_fn)
                    all_latex_fonts.add(clean_fn)
                elif any(tok in low_fn for tok in _CANVA_FONT_TOKENS):
                    p_canva.add(clean_fn)
                    all_canva_fonts.add(clean_fn)
                elif any(tok in low_fn for tok in _OFFICE_FONT_TOKENS):
                    p_office.add(clean_fn)
                    all_office_fonts.add(clean_fn)
        except Exception:
            pass

        # Señal 2: Densidad de drawings vectoriales
        try:
            p_drawings = len(page.get_drawings())
        except Exception:
            p_drawings = 0
        total_drawings += p_drawings

        # Señal 4: Imágenes raster
        try:
            p_images = len(page.get_images(full=False))
        except Exception:
            p_images = 0
        total_images += p_images

        # Señal 3: Proporción de bloques editables vs protegidos
        p_info = pages_by_num.get(p_num) or {}
        p_ed = int(p_info.get("editable_count", 0) or 0)
        p_pr = int(p_info.get("protected_count", 0) or 0)
        p_tot = p_ed + p_pr
        if p_tot == 0 and isinstance(p_info.get("blocks"), list):
            p_tot = len(p_info["blocks"])
            p_ed = sum(1 for b in p_info["blocks"] if not b.get("protected"))
            p_pr = p_tot - p_ed
        p_ed_ratio = round(p_ed / float(max(1, p_tot)), 3)
        total_editable += p_ed
        total_blocks += p_tot

        # Clasificación por página
        has_latex = len(p_latex) >= 1
        has_canva = len(p_canva) >= 1
        if has_latex and (p_drawings >= 20 or aspect_ratio > 1.50 or p_ed_ratio < 0.65):
            p_type = "infografia_latex"
        elif aspect_ratio > 1.50:
            p_type = "infografia_latex" if has_latex else "infografia_canva"
        elif p_drawings > 40 and (has_canva or p_images >= 2 or p_ed_ratio < 0.55):
            p_type = "infografia_latex" if has_latex else "infografia_canva"
        elif aspect_ratio < 0.85:
            p_type = "presentacion_diseno"
        elif has_canva and (p_drawings >= 10 or p_images >= 1):
            p_type = "presentacion_diseno"
        else:
            p_type = "academico_texto"

        type_votes[p_type] += 1
        per_page_types.append({
            "page": p_num,
            "doc_type": p_type,
            "doc_type_code": _DOC_TYPE_METADATA[p_type]["code"],
            "drawings": p_drawings,
            "images": p_images,
            "aspect_ratio": aspect_ratio,
            "editable_ratio": p_ed_ratio,
        })

    avg_drawings = round(total_drawings / float(page_count), 1)
    avg_images = round(total_images / float(page_count), 1)
    avg_aspect = round(total_aspect / float(page_count), 3)
    editable_ratio = round(total_editable / float(max(1, total_blocks)), 3)

    if avg_drawings < 10.0:
        drawings_level = "baja"
    elif avg_drawings <= 40.0:
        drawings_level = "moderada"
    else:
        drawings_level = "alta"

    if avg_aspect < 0.85:
        aspect_category = "horizontal_16_9"
    elif avg_aspect <= 1.50:
        aspect_category = "carta_a4_vertical"
    else:
        aspect_category = "infografia_vertical"

    # Tipo dominante del documento
    dominant_type, dominant_votes = type_votes.most_common(1)[0]
    vote_ratio = dominant_votes / float(page_count)

    # Cálculo de confianza determinista según convergencia de señales
    conf = 0.65 + (0.20 * vote_ratio)
    if dominant_type == "infografia_latex":
        if all_latex_fonts:
            conf += 0.08
        if avg_drawings > 40.0 or avg_aspect > 1.50:
            conf += 0.05
    elif dominant_type == "infografia_canva":
        if all_canva_fonts or avg_images >= 1.0:
            conf += 0.07
        if avg_aspect > 1.50 or avg_drawings > 40.0:
            conf += 0.05
    elif dominant_type == "presentacion_diseno":
        if avg_aspect < 0.85:
            conf += 0.10
    elif dominant_type == "academico_texto":
        if editable_ratio >= 0.70 and avg_drawings < 10.0:
            conf += 0.10
    confidence = round(min(0.99, max(0.55, conf)), 2)

    meta = _DOC_TYPE_METADATA[dominant_type]
    elapsed_ms = round((_time.perf_counter() - t0) * 1000.0, 2)

    return {
        "doc_type": dominant_type,
        "doc_type_code": meta["code"],
        "doc_type_label": meta["label"],
        "recommended_action": meta["action"],
        "confidence": confidence,
        "signals_summary": {
            "fonts_clean": sorted(all_fonts_clean),
            "latex_fonts": sorted(all_latex_fonts),
            "canva_fonts": sorted(all_canva_fonts),
            "office_fonts": sorted(all_office_fonts),
            "avg_drawings_per_page": avg_drawings,
            "drawings_level": drawings_level,
            "editable_ratio": editable_ratio,
            "avg_images_per_page": avg_images,
            "avg_aspect_ratio": avg_aspect,
            "aspect_category": aspect_category,
            "elapsed_ms": elapsed_ms,
        },
        "per_page_types": per_page_types,
    }


def _cluster_rects_by_proximity(rects: list[fitz.Rect], margin: float = 24.0) -> list[tuple[fitz.Rect, int]]:
    """Agrupa rectángulos cuya distancia espacial sea <= margin (pt) y devuelve [(union_rect, count), ...]."""
    if not rects:
        return []
    n = len(rects)
    parent = list(range(n))

    def _find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def _union(a: int, b: int):
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    expanded = [fitz.Rect(r.x0 - margin, r.y0 - margin, r.x1 + margin, r.y1 + margin) for r in rects]
    for i in range(n):
        ei = expanded[i]
        for j in range(i + 1, n):
            if ei.intersects(rects[j]):
                _union(i, j)

    groups: dict[int, list[fitz.Rect]] = {}
    for i in range(n):
        groups.setdefault(_find(i), []).append(rects[i])

    out: list[tuple[fitz.Rect, int]] = []
    for grp in groups.values():
        u = fitz.Rect(grp[0])
        for r in grp[1:]:
            u |= r
        out.append((u, len(grp)))
    out.sort(key=lambda item: (round(item[0].y0, 1), round(item[0].x0, 1)))
    return out


def _safe_expand_region_rect(
    rect: fitz.Rect,
    page_rect: fitz.Rect,
    prose_rects: list[fitz.Rect],
    pad: float = 6.0,
) -> fitz.Rect:
    """Expande `+pad` pt evitando invadir columnas de texto editable vecinas."""
    x0 = max(page_rect.x0, rect.x0 - pad)
    y0 = max(page_rect.y0, rect.y0 - pad)
    x1 = min(page_rect.x1, rect.x1 + pad)
    y1 = min(page_rect.y1, rect.y1 + pad)
    cand = fitz.Rect(x0, y0, x1, y1)
    for pr in prose_rects:
        if pr.intersects(cand) and not pr.intersects(rect):
            if pr.x1 <= rect.x0 + 1.0:
                x0 = max(x0, pr.x1 + 1.0)
            elif pr.x0 >= rect.x1 - 1.0:
                x1 = min(x1, pr.x0 - 1.0)
            elif pr.y1 <= rect.y0 + 1.0:
                y0 = max(y0, pr.y1 + 1.0)
            elif pr.y0 >= rect.y1 - 1.0:
                y1 = min(y1, pr.y0 - 1.0)
    return fitz.Rect(x0, y0, max(x0 + 2.0, x1), max(y0 + 2.0, y1)) & page_rect


_PROSE_EXCLUDE_FROM_FORMULA_RE = re.compile(
    r"(?i)^\s*(?:ZONA\s+\d+|REGLA\s+DE\s+ORO|PARTE\s+\d+|P[ÁA]GINA\s+\d+|BLOQUE\s+\d+|Fuentes?\s*:|Alumno\s*:|Estudiante\s*:|Nombre\s+Impreso\s*:|Paso\s+\d+\s*:)"
)
_REAL_EQUATION_OP_RE = re.compile(r"(?:[=±≤≥≠∑∫√×÷]|(?:\b[a-zA-Z]\s*[\+\-]\s*[a-zA-Z0-9])|(?:\([\-+]?\d+\s*,\s*[\-+]?\d+\)))")


def _is_standalone_equation_block(blk: dict) -> bool:
    """Devuelve True solo si el bloque es una ecuación/fórmula real suelta y NO una tarjeta Bento de prosa."""
    txt = str(blk.get("original") or blk.get("text") or "").strip()
    if not txt or _PROSE_EXCLUDE_FROM_FORMULA_RE.search(txt):
        return False
    if not _REAL_EQUATION_OP_RE.search(txt):
        return False
    # Contar palabras largas puramente alfabéticas en español (prosa explicativa)
    es_words = re.findall(r"\b[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]{4,}\b", txt)
    if len(es_words) >= 6:
        return False
    if len(txt.split()) > 14:
        return False
    return True


def _trim_region_against_external_blocks(
    cand: fitz.Rect,
    page_rect: fitz.Rect,
    external_rects: list[fitz.Rect],
    min_w: float = 32.0,
    min_h: float = 12.0,
) -> fitz.Rect | None:
    """
    Ajusta `cand` para garantizar que NINGÚN bloque de texto exterior quede intersectado a medias.
    Si el recorte hace perder tamaño mínimo útil, devuelve None (excluye la región).
    """
    r = fitz.Rect(cand) & page_rect
    for ext in external_rects:
        if not r.intersects(ext):
            continue
        inter = r & ext
        ext_area = max(1.0, float(ext.width * ext.height))
        # Si el bloque exterior está contenido casi completo (>85%), no es corte a medias
        if (inter.width * inter.height) / ext_area >= 0.85:
            continue
        # Recortar por el lado de menor invasión para no cortar el bloque exterior a medias
        opts: list[tuple[float, fitz.Rect]] = []
        if ext.y1 <= r.y1 and ext.y1 > r.y0:
            opts.append((ext.y1 - r.y0, fitz.Rect(r.x0, ext.y1 + 1.0, r.x1, r.y1)))
        if ext.y0 >= r.y0 and ext.y0 < r.y1:
            opts.append((r.y1 - ext.y0, fitz.Rect(r.x0, r.y0, r.x1, ext.y0 - 1.0)))
        if ext.x1 <= r.x1 and ext.x1 > r.x0:
            opts.append((ext.x1 - r.x0, fitz.Rect(ext.x1 + 1.0, r.y0, r.x1, r.y1)))
        if ext.x0 >= r.x0 and ext.x0 < r.x1:
            opts.append((r.x1 - ext.x0, fitz.Rect(r.x0, r.y0, ext.x0 - 1.0, r.y1)))
        valid_opts = [(loss, nr) for loss, nr in opts if not nr.is_empty and nr.width >= min_w and nr.height >= min_h]
        if not valid_opts:
            return None
        valid_opts.sort(key=lambda item: item[0])
        r = valid_opts[0][1] & page_rect
    if r.is_empty or r.width < min_w or r.height < min_h:
        return None
    return r


def extract_preservable_regions(doc: fitz.Document, pages_data: list[dict]) -> dict:
    """
    v10.45 + Reconstrucción Real: Aísla únicamente regiones preservables reales (`chart`, `formula_zone`, `image`)
    descartando tarjetas Bento con prosa normal y validando que ningún bloque de texto exterior quede cortado a medias.
    """
    import time as _time
    t0 = _time.perf_counter()

    pages_out: dict[int, list[dict]] = {}
    by_kind = {"chart": 0, "formula_zone": 0, "image": 0}
    total_regions = 0

    if doc is None or len(doc) == 0:
        return {
            "pages": pages_out,
            "total_regions": 0,
            "by_kind": by_kind,
            "elapsed_ms": round((_time.perf_counter() - t0) * 1000.0, 2),
        }

    pages_by_num: dict[int, dict] = {}
    for p in (pages_data or []):
        try:
            pages_by_num[int(p.get("page", 0))] = p
        except Exception:
            pass

    for p_idx in range(len(doc)):
        page = doc[p_idx]
        p_num = p_idx + 1
        page_r = page.rect
        pw = max(1.0, float(page_r.width))
        ph = max(1.0, float(page_r.height))

        p_info = pages_by_num.get(p_num) or {}
        p_blocks = p_info.get("blocks") or []

        all_block_rects: list[tuple[dict, fitz.Rect]] = []
        prose_rects: list[fitz.Rect] = []
        equation_blocks: list[tuple[dict, fitz.Rect]] = []
        for blk in p_blocks:
            bb = blk.get("bbox")
            if not isinstance(bb, (list, tuple)) or len(bb) != 4:
                continue
            br = fitz.Rect([float(v) for v in bb]) & page_r
            if br.is_empty:
                continue
            all_block_rects.append((blk, br))
            if _is_standalone_equation_block(blk):
                equation_blocks.append((blk, br))
            else:
                prose_rects.append(br)

        # 1. Filtrar trazos vectoriales candidatos a gráficas (anti-Bento estricto)
        chart_primitives: list[fitz.Rect] = []
        bento_card_rects: list[fitz.Rect] = []
        try:
            drawings = page.get_drawings() or []
        except Exception:
            drawings = []

        for d in drawings:
            r = d.get("rect")
            if r is None:
                continue
            dr = fitz.Rect(r) & page_r
            w, h = float(dr.width), float(dr.height)
            items = d.get("items") or []
            n_items = len(items)
            has_fill = d.get("fill") is not None
            has_stroke = d.get("color") is not None

            # Excluir fondo de página completo
            if w >= pw * 0.90 and h >= ph * 0.90:
                continue
            # Identificar y descartar tarjetas Bento / contenedores redondeados (items == 8 con relleno/borde)
            if n_items == 8 and (has_fill or has_stroke):
                if w < pw * 0.48 and h < ph * 0.16:
                    bento_card_rects.append(dr)
                continue
            # Excluir barras decorativas superiores o divisores horizontales de ancho completo
            if h <= 10.0 and w >= pw * 0.38:
                continue
            # Excluir micro-barras de fracción aisladas
            if w <= 14.0 and h <= 3.0:
                continue
            if w < 1.0 and h < 1.0:
                continue
            chart_primitives.append(dr)

        # Agrupar trazos de gráficas por cercanía (~24 pt)
        page_regions: list[dict] = []
        reg_seq = 0
        chart_rects_final: list[fitz.Rect] = []

        for u_rect, count in _cluster_rects_by_proximity(chart_primitives, margin=24.0):
            if count < 5:
                continue
            if u_rect.width < 65.0 or u_rect.height < 55.0:
                continue
            if u_rect.width >= pw * 0.92 and u_rect.height >= ph * 0.65:
                continue

            # Absorber únicamente etiquetas internas de la gráfica (ej. Eje X, Eje Y, P(3,1)), nunca encabezados externos
            internal_block_ids: set[str] = set()
            probe_area = fitz.Rect(u_rect.x0 - 4.0, u_rect.y0 - 4.0, u_rect.x1 + 4.0, u_rect.y1 + 4.0)
            for blk, br in all_block_rects:
                txt_b = str(blk.get("original") or blk.get("text") or "").strip()
                if _PROSE_EXCLUDE_FROM_FORMULA_RE.search(txt_b):
                    continue
                if probe_area.intersects(br) and (br.y0 >= u_rect.y0 - 8.0) and len(txt_b.split()) <= 6:
                    u_rect |= br
                    internal_block_ids.add(str(blk.get("block_id") or ""))

            external_rects = [
                br for blk, br in all_block_rects
                if str(blk.get("block_id") or "") not in internal_block_ids
            ]
            cand_r = _safe_expand_region_rect(u_rect, page_r, external_rects, pad=4.0)
            final_r = _trim_region_against_external_blocks(cand_r, page_r, external_rects, min_w=60.0, min_h=50.0)
            if final_r is None:
                continue

            reg_seq += 1
            chart_rects_final.append(final_r)
            page_regions.append({
                "id": f"p{p_num}_reg{reg_seq}",
                "kind": "chart",
                "rect": (round(final_r.x0, 1), round(final_r.y0, 1), round(final_r.x1, 1), round(final_r.y1, 1)),
                "width": round(float(final_r.width), 1),
                "height": round(float(final_r.height), 1),
            })
            by_kind["chart"] += 1
            total_regions += 1

        # 2. Únicamente bloques de ecuaciones reales sueltas (Anti-Bento: nunca tarjetas con prosa)
        remaining_eq: list[tuple[dict, fitz.Rect]] = []
        for blk, br in equation_blocks:
            cx = (br.x0 + br.x1) * 0.5
            cy = (br.y0 + br.y1) * 0.5
            if any(cr.contains(fitz.Point(cx, cy)) for cr in chart_rects_final):
                continue
            # Verificar si está dentro de una tarjeta Bento que contiene prosa normal -> descartar Bento
            in_prose_bento = False
            for bento_r in bento_card_rects:
                if bento_r.contains(fitz.Point(cx, cy)):
                    prose_inside = sum(
                        1 for pr in prose_rects
                        if bento_r.contains(fitz.Point((pr.x0 + pr.x1) * 0.5, (pr.y0 + pr.y1) * 0.5))
                    )
                    if prose_inside >= 1:
                        in_prose_bento = True
                        break
            if in_prose_bento:
                continue
            remaining_eq.append((blk, br))

        eq_rects_only = [br for _, br in remaining_eq]
        for u_rect, count in _cluster_rects_by_proximity(eq_rects_only, margin=10.0):
            if u_rect.width < 28.0 or u_rect.height < 12.0:
                continue
            member_ids = {
                str(blk.get("block_id") or "")
                for blk, br in remaining_eq
                if u_rect.intersects(br)
            }
            external_rects = [
                br for blk, br in all_block_rects
                if str(blk.get("block_id") or "") not in member_ids
            ]
            cand_r = _safe_expand_region_rect(u_rect, page_r, external_rects, pad=4.0)
            final_r = _trim_region_against_external_blocks(cand_r, page_r, external_rects, min_w=28.0, min_h=12.0)
            if final_r is None:
                continue

            reg_seq += 1
            page_regions.append({
                "id": f"p{p_num}_reg{reg_seq}",
                "kind": "formula_zone",
                "rect": (round(final_r.x0, 1), round(final_r.y0, 1), round(final_r.x1, 1), round(final_r.y1, 1)),
                "width": round(float(final_r.width), 1),
                "height": round(float(final_r.height), 1),
            })
            by_kind["formula_zone"] += 1
            total_regions += 1

        # 3. Imágenes raster preservables (excluyendo fondos de página)
        try:
            img_infos = page.get_image_info(xrefs=True) or []
        except Exception:
            img_infos = []
        for im in img_infos:
            ibb = im.get("bbox")
            if not ibb or len(ibb) != 4:
                continue
            ir = fitz.Rect([float(v) for v in ibb]) & page_r
            if ir.width < 36.0 or ir.height < 36.0:
                continue
            if ir.width >= pw * 0.90 and ir.height >= ph * 0.90:
                continue
            reg_seq += 1
            page_regions.append({
                "id": f"p{p_num}_reg{reg_seq}",
                "kind": "image",
                "rect": (round(ir.x0, 1), round(ir.y0, 1), round(ir.x1, 1), round(ir.y1, 1)),
                "width": round(float(ir.width), 1),
                "height": round(float(ir.height), 1),
            })
            by_kind["image"] += 1
            total_regions += 1

        page_regions.sort(key=lambda reg: (reg["rect"][1], reg["rect"][0]))
        pages_out[p_num] = page_regions

    return {
        "pages": pages_out,
        "total_regions": total_regions,
        "by_kind": by_kind,
        "elapsed_ms": round((_time.perf_counter() - t0) * 1000.0, 2),
    }


def render_clipped_region_png_b64(
    doc: fitz.Document,
    page_num: int,
    rect: tuple[float, float, float, float] | list[float],
    zoom: float = 2.0,
) -> str:
    """
    v10.45 Bloque 3: Recorta una región exacta (`clip=fitz.Rect(rect)`) de la página `page_num` (1-based)
    a alta resolución (`zoom=2.0`) y devuelve su PNG en base64, liberando `pix` siempre en `finally`.
    """
    if doc is None or len(doc) == 0:
        return ""
    p_idx = max(0, min(len(doc) - 1, int(page_num) - 1))
    page = doc[p_idx]
    clip_r = fitz.Rect([float(v) for v in rect]) & page.rect
    if clip_r.is_empty or clip_r.width < 2.0 or clip_r.height < 2.0:
        return ""
    pix = None
    try:
        pix = page.get_pixmap(
            clip=clip_r,
            matrix=fitz.Matrix(float(zoom), float(zoom)),
            alpha=False,
        )
        png_bytes = pix.tobytes("png")
        return base64.b64encode(png_bytes).decode("ascii")
    finally:
        if pix is not None:
            del pix
