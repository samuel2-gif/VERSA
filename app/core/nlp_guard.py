import re
import threading
from typing import Any


class SpacyNLPGuard:
    """
    Módulo NLP ligero y seguro con spaCy (`es_core_news_sm`, `disable=["ner"]`) bajo patrón Singleton:
    - Carga diferida en segundo plano dentro del hilo de Lazy Startup (sin bloquear el arranque de Flet).
    - Fallback silencioso a Regex/heurísticas si spaCy o `es_core_news_sm` no están disponibles.
    - Escudo de placeholders alfanuméricos sin guiones bajos (`XCITA1X`, `XTERM1X`) compatibles con spaCy.
    - 4 funciones obligatorias:
      a) Corte seguro de oraciones (> 30 palabras) validando >= 6 palabras y `VerbForm=Fin` en ambas mitades.
      b) Guardián de concordancia directa (`DET + NOUN`) respetando excepciones de 'a' tónica inicial.
      c) Detector real de gerundios de cola (`VerbForm=Ger` tras coma) y oraciones sin verbo conjugado.
      d) Diversidad sintáctica de aperturas (`pos_` del primer token; alerta si >= 3 consecutivos iguales).
    """

    _nlp: Any = None
    _loaded: bool = False
    _available: bool = False
    _load_error: str = ""
    _lock = threading.Lock()

    # Lista blanca de sustantivos femeninos con "a" tónica inicial (el agua, el área, el alma, etc.)
    STRESSED_A_FEM_WHITELIST = {
        "agua", "área", "arma", "alma", "aula", "águila", "hambre", "hacha", "hada",
        "ala", "alba", "alza", "ama", "ancla", "ansia", "arca", "arpa", "arte",
        "asa", "asma", "asta", "ave", "habla", "agua.", "área.",
    }

    # Mapa de determinantes españoles por (familia, género, número)
    _DET_FORMS = {
        "def": {("Masc", "Sing"): "el", ("Fem", "Sing"): "la", ("Masc", "Plur"): "los", ("Fem", "Plur"): "las"},
        "indef": {("Masc", "Sing"): "un", ("Fem", "Sing"): "una", ("Masc", "Plur"): "unos", ("Fem", "Plur"): "unas"},
        "este": {("Masc", "Sing"): "este", ("Fem", "Sing"): "esta", ("Masc", "Plur"): "estos", ("Fem", "Plur"): "estas"},
        "ese": {("Masc", "Sing"): "ese", ("Fem", "Sing"): "esa", ("Masc", "Plur"): "esos", ("Fem", "Plur"): "esas"},
        "aquel": {("Masc", "Sing"): "aquel", ("Fem", "Sing"): "aquella", ("Masc", "Plur"): "aquellos", ("Fem", "Plur"): "aquellas"},
        "todo": {("Masc", "Sing"): "todo", ("Fem", "Sing"): "toda", ("Masc", "Plur"): "todos", ("Fem", "Plur"): "todas"},
        "otro": {("Masc", "Sing"): "otro", ("Fem", "Sing"): "otra", ("Masc", "Plur"): "otros", ("Fem", "Plur"): "otras"},
        "mucho": {("Masc", "Sing"): "mucho", ("Fem", "Sing"): "mucha", ("Masc", "Plur"): "muchos", ("Fem", "Plur"): "muchas"},
        "varios": {("Masc", "Plur"): "varios", ("Fem", "Plur"): "varias"},
        "alguno": {("Masc", "Sing"): "algún", ("Fem", "Sing"): "alguna", ("Masc", "Plur"): "algunos", ("Fem", "Plur"): "algunas"},
        "ninguno": {("Masc", "Sing"): "ningún", ("Fem", "Sing"): "ninguna", ("Masc", "Plur"): "ningunos", ("Fem", "Plur"): "ningunas"},
    }
    _DET_LOOKUP: dict[str, tuple[str, str, str]] = {}
    for _fam, _fmap in _DET_FORMS.items():
        for (_g, _n), _w in _fmap.items():
            _DET_LOOKUP[_w] = (_fam, _g, _n)

    _ACADEMIC_CITATION_RE = re.compile(
        r"(?:\(\s*[A-ZÁÉÍÓÚÜÑ][A-Za-zÁÉÍÓÚÜÑáéíóúüñ\s&.,;-]{0,48}?(?:et\s+al\.?,?\s*)?(?:19|20)\d{2}[a-z]?(?:\s*,\s*p{1,2}\.?\s*\d+(?:-\d+)?)?\s*\)|\[\s*\d+(?:\s*[-,]\s*\d+)*\s*\])"
    )
    _FORBIDDEN_SPLIT_STARTERS = frozenset({
        "donde", "que", "cual", "cuales", "quien", "quienes",
        "cuyo", "cuya", "cuyos", "cuyas", "pero", "aunque",
        "porque", "pues", "sino", "mientras",
    })
    _FORBIDDEN_SPLIT_PREFIXES = (
        "lo que ", "lo cual ", "el cual ", "la cual ", "los cuales ", "las cuales ",
        "ya que ", "mientras que ", "en donde ", "por lo que ", "de modo que ",
    )
    _BROKEN_SUBORDINATE_PERIOD_RE = re.compile(
        r"\.\s+(Donde|Que|Cual(?:es)?|Quien(?:es)?|Cuy[oa]s?|Pero|Aunque|Porque)\b"
    )
    _SPLIT_NEXUS_RE = re.compile(
        r"(?:;\s+|,\s+y\s+eso\s+|,\s+y\s+|,\s+)",
        flags=re.IGNORECASE,
    )
    _FALLBACK_FINITE_VERB_RE = re.compile(
        r"\b(?:es|son|era|eran|fue|fueron|ser[aá]n?|está[n]?|estaba[n]?|estuvo|hay|había|tiene[n]?|tenía[n]?|tuvo|"
        r"hace[n]?|hacía[n]?|hizo|puede[n]?|podía[n]?|pudo|debe[n]?|debía[n]?|permite[n]?|permiti[oó]|"
        r"permite|logra[n]?|logr[oó]|genera[n]?|gener[oó]|ayuda[n]?|ayud[oó]|crea[n]?|cre[oó]|"
        r"exige[n]?|requiere[n]?|reduce[n]?|aumenta[n]?|mejora[n]?|cambia[n]?|funciona[n]?|muestra[n]?|"
        r"indica[n]?|explica[n]?|busca[n]?|usa[n]?|utiliza[n]?|mantiene[n]?|ofrece[n]?|evita[n]?|"
        r"alcanza[n]?|trabaja[n]?|llega[n]?|pasa[n]?|resulta[n]?|suele[n]?|gana[n]?|pierde[n]?|"
        r"[a-záéíóúüñ]{3,}(?:aban|ían|aron|ieron|amos|emos|imos|aste|iste|arán|erán|irán|aría|ería|iría))\b",
        flags=re.IGNORECASE,
    )
    _FALLBACK_TAIL_GERUND_RE = re.compile(
        r",\s*([a-záéíóúüñ]{4,}(?:ando|iendo|yendo)(?:se|lo|la|los|las|le|les)?)\b",
        flags=re.IGNORECASE,
    )
    _NON_GERUNDS = {"cuando", "mando", "bando", "blando", "comando", "contrabando"}
    _FALLBACK_DET_NOUN_RE = [
        (re.compile(r"\b(los)\s+(cuestiones|diferencias|razones|opciones|funciones|decisiones|soluciones|condiciones|acciones|relaciones|versiones|regiones|estaciones|emociones|presiones|inversiones|dimensiones|expresiones|situaciones|organizaciones|instituciones|operaciones|aplicaciones|comunicaciones|investigaciones|personas|empresas|tareas|metas|etapas|formas|partes|ideas|palabras|frases|reglas|pruebas|clases|bases|fases|redes|leyes|claves)\b", re.IGNORECASE), "las"),
        (re.compile(r"\b(estos)\s+(cuestiones|diferencias|razones|opciones|funciones|decisiones|soluciones|condiciones|acciones|relaciones|versiones|personas|empresas|tareas|metas|etapas|formas|partes|ideas|palabras|frases|reglas|pruebas|claves)\b", re.IGNORECASE), "estas"),
        (re.compile(r"\b(esos)\s+(cuestiones|diferencias|razones|opciones|funciones|decisiones|soluciones|condiciones|acciones|relaciones|versiones|personas|empresas|tareas|metas|etapas|formas|partes|ideas|palabras|frases|reglas|pruebas|claves)\b", re.IGNORECASE), "esas"),
        (re.compile(r"\b(las)\s+(problemas|sistemas|temas|programas|procesos|proyectos|equipos|datos|cambios|resultados|objetivos|recursos|efectos|factores|niveles|modelos|métodos|servicios|sectores|mercados|entornos|escenarios|espacios|criterios|riesgos|casos|pasos|tipos|usos|modos)\b", re.IGNORECASE), "los"),
        (re.compile(r"\b(estas)\s+(problemas|sistemas|temas|programas|procesos|proyectos|equipos|datos|cambios|resultados|objetivos|recursos|efectos|factores|niveles|modelos|métodos|servicios|sectores|mercados|entornos|escenarios|espacios|criterios|riesgos|casos|pasos|tipos|usos|modos)\b", re.IGNORECASE), "estos"),
        (re.compile(r"\b(la)\s+(problema|sistema|tema|programa|proceso|proyecto|equipo|cambio|resultado|objetivo|recurso|efecto|factor|nivel|modelo|método|servicio|sector|mercado|entorno|escenario|espacio|criterio|riesgo|caso|paso|tipo|uso|modo|mapa|clima|día|planeta|idioma)\b", re.IGNORECASE), "el"),
        (re.compile(r"\b(un)\s+(diferencia|cuestión|razón|opción|función|decisión|solución|condición|acción|relación|versión|persona|empresa|tarea|meta|etapa|forma|parte|idea|palabra|frase|regla|prueba|base|fase|red|ley|clave|ventaja|herramienta|estrategia)\b", re.IGNORECASE), "una"),
        (re.compile(r"\b(una)\s+(problema|sistema|tema|programa|proceso|proyecto|equipo|cambio|resultado|objetivo|recurso|efecto|factor|nivel|modelo|método|servicio|sector|mercado|entorno|escenario|espacio|criterio|riesgo|caso|paso|tipo|uso|modo)\b", re.IGNORECASE), "un"),
    ]

    # =========================================================================
    # SINGLETON LAZY STARTUP
    # =========================================================================
    @classmethod
    def warmup(cls) -> bool:
        """Carga `es_core_news_sm` (disable=['ner']) una sola vez en segundo plano."""
        if cls._loaded:
            return cls._available
        with cls._lock:
            if cls._loaded:
                return cls._available
            try:
                import spacy  # lazy import (pesado, se carga en segundo plano)
                cls._nlp = spacy.load("es_core_news_sm", disable=["ner"])
                cls._available = True
                cls._load_error = ""
            except Exception as exc:
                cls._nlp = None
                cls._available = False
                cls._load_error = f"{type(exc).__name__}: {exc}"
            finally:
                cls._loaded = True
            return cls._available

    @classmethod
    def get_nlp(cls):
        if not cls._loaded:
            cls.warmup()
        return cls._nlp

    @classmethod
    def is_available(cls) -> bool:
        if not cls._loaded:
            cls.warmup()
        return cls._available

    @classmethod
    def get_status(cls) -> dict:
        return {
            "loaded": cls._loaded,
            "available": cls._available,
            "model": "es_core_news_sm" if cls._available else "fallback_regex",
            "disabled_pipes": ["ner"] if cls._available else [],
            "error": cls._load_error,
        }

    # =========================================================================
    # ESCUDO DE PLACEHOLDERS ALFANUMÉRICOS SIN GUIONES BAJOS (XCITA1X / XTERM1X)
    # =========================================================================
    @classmethod
    def shield_placeholders(
        cls,
        text: str,
        protected_terms: list[str] | None = None,
    ) -> tuple[str, dict[str, str]]:
        """
        Reemplaza citas APA/IEEE y términos protegidos por tokens alfanuméricos sin guiones bajos
        (`XCITA1X`, `XTERM1X`) para que spaCy y los Regex no los dividan ni alteren.
        """
        if not text:
            return "", {}
        working = text
        pmap: dict[str, str] = {}

        # 1. Blindar citas APA / IEEE
        c_idx = 1
        def _repl_cit(match: re.Match) -> str:
            nonlocal c_idx
            tok = f"XCITA{c_idx}X"
            c_idx += 1
            pmap[tok] = match.group(0)
            return tok

        working = cls._ACADEMIC_CITATION_RE.sub(_repl_cit, working)

        # 2. Blindar términos técnicos protegidos (de mayor a menor longitud)
        if protected_terms:
            clean_terms = sorted(
                {str(t).strip() for t in protected_terms if str(t).strip() and len(str(t).strip()) >= 2},
                key=len,
                reverse=True,
            )
            t_idx = 1
            for term in clean_terms:
                pat = re.compile(rf"(?<!\w){re.escape(term)}(?!\w)", flags=re.IGNORECASE)
                if pat.search(working):
                    def _repl_term(match: re.Match) -> str:
                        nonlocal t_idx
                        tok = f"XTERM{t_idx}X"
                        t_idx += 1
                        pmap[tok] = match.group(0)
                        return tok
                    working = pat.sub(_repl_term, working)

        return working, pmap

    @staticmethod
    def restore_placeholders(text: str, placeholder_map: dict[str, str] | None) -> str:
        if not text or not placeholder_map:
            return text or ""
        out = text
        # Restaurar en orden inverso por si algún placeholder contuviera referencias anidadas
        for tok, orig_val in reversed(list(placeholder_map.items())):
            out = re.sub(rf"\b{re.escape(tok)}\b", lambda _m, v=orig_val: v, out, flags=re.IGNORECASE)
        return out

    # =========================================================================
    # FUNCIÓN A: CORTE SEGURO DE ORACIONES (> 30 PALABRAS)
    # =========================================================================
    @classmethod
    def _has_finite_verb(cls, clause: str) -> bool:
        c = (clause or "").strip()
        if not c or len(c.split()) < 4:
            return False
        nlp = cls.get_nlp()
        if nlp is not None:
            doc = nlp(c)
            for tok in doc:
                if tok.pos_ in ("VERB", "AUX") and ("Fin" in tok.morph.get("VerbForm") or not tok.morph.get("VerbForm")):
                    return True
            return False
        return bool(cls._FALLBACK_FINITE_VERB_RE.search(c))

    @classmethod
    def repair_broken_subordinate_periods(cls, text: str) -> tuple[str, int]:
        """
        Repara cortes ilegales con punto antes de pronombres relativos o nexos subordinantes
        (ej. '. Donde ' -> ', donde ', '. Que ' -> ', que ', '. Pero ' -> ', pero ', etc.).
        """
        if not text or not text.strip():
            return text or "", 0
        repairs = 0

        def _repl(match: re.Match) -> str:
            nonlocal repairs
            repairs += 1
            return f", {match.group(1).lower()}"

        fixed = cls._BROKEN_SUBORDINATE_PERIOD_RE.sub(_repl, text)
        return fixed, repairs

    @classmethod
    def safe_split_long_sentences(cls, text: str, max_words: int = 30) -> tuple[str, int]:
        """
        Divide oraciones > `max_words` palabras buscando nexos o comas SOLO si ambas mitades
        resultantes tienen >= 6 palabras, al menos un verbo conjugado (`VerbForm=Fin`), y la
        segunda oración NO comienza con un pronombre relativo ni conector subordinante
        (Donde, Que, Cual, Quienes, Cuyo, Pero, Aunque, Porque, etc.).
        """
        if not text or not text.strip():
            return "", 0
        # Primero reparar cualquier corte ilegal previo (ej. '. Donde ', '. Que ')
        text, _ = cls.repair_broken_subordinate_periods(text)
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
        out_sents: list[str] = []
        splits_applied = 0

        for sent in sents:
            if len(sent.split()) <= max_words:
                out_sents.append(sent)
                continue

            # Buscar mejor punto de corte cerca de la mitad donde ambas cláusulas tengan >= 6 pal. y VerbForm=Fin
            mid_char = len(sent) // 2
            candidates = list(cls._SPLIT_NEXUS_RE.finditer(sent))
            candidates.sort(key=lambda m: abs(m.start() - mid_char))

            did_split = False
            for m in candidates:
                left = sent[:m.start()].strip(" ,;:")
                right_raw = sent[m.end():].strip(" ,;:")
                if not right_raw:
                    continue

                right_low = right_raw.lower()
                first_tok = re.sub(r"^[^\wáéíóúüñÁÉÍÓÚÜÑ]+|[^\wáéíóúüñÁÉÍÓÚÜÑ]+$", "", right_low.split()[0])
                if (
                    first_tok in cls._FORBIDDEN_SPLIT_STARTERS
                    or any(right_low.startswith(pref) for pref in cls._FORBIDDEN_SPLIT_PREFIXES)
                ):
                    continue

                right = right_raw
                if len(left.split()) < 6 or len(right.split()) < 6:
                    continue
                if not cls._has_finite_verb(left) or not cls._has_finite_verb(right):
                    continue

                if left[-1] not in ".!?":
                    left += "."
                if right and right[0].islower():
                    right = right[0].upper() + right[1:]
                if right and right[-1] not in ".!?":
                    right += "."
                out_sents.append(left)
                out_sents.append(right)
                splits_applied += 1
                did_split = True
                break

            if not did_split:
                out_sents.append(sent)

        joined, _ = cls.repair_broken_subordinate_periods(" ".join(out_sents))
        return joined, splits_applied

    # =========================================================================
    # FUNCIÓN B: GUARDIÁN DE CONCORDANCIA DIRECTA (DET + NOUN)
    # =========================================================================
    @staticmethod
    def _match_case(original_tok: str, replacement_low: str) -> str:
        if not original_tok or not replacement_low:
            return replacement_low
        if original_tok.isupper() and len(original_tok) > 1:
            return replacement_low.upper()
        if original_tok[0].isupper():
            return replacement_low[0].upper() + replacement_low[1:]
        return replacement_low

    @classmethod
    def fix_det_noun_agreement(cls, text: str) -> tuple[str, int, list[str]]:
        """
        Detecta y corrige errores de género/número entre determinante y sustantivo inmediato
        (`DET + NOUN`), respetando estrictamente la lista blanca de 'a' tónica inicial
        (el agua, el área, el alma, el aula, etc.).
        """
        if not text or not text.strip():
            return "", 0, []

        nlp = cls.get_nlp()
        details: list[str] = []
        if nlp is not None:
            doc = nlp(text)
            replacements: list[tuple[int, int, str]] = []
            for i in range(len(doc) - 1):
                t_det = doc[i]
                t_noun = doc[i + 1]
                if t_det.pos_ != "DET" or t_noun.pos_ != "NOUN":
                    continue
                det_low = t_det.text.lower()
                noun_low = t_noun.text.lower()
                # Ignorar placeholders XCITA1X / XTERM1X
                if noun_low.startswith(("xcita", "xterm")):
                    continue
                if det_low not in cls._DET_LOOKUP:
                    continue

                noun_gen = t_noun.morph.get("Gender")
                noun_num = t_noun.morph.get("Number")
                if not noun_gen or not noun_num:
                    continue
                n_g = noun_gen[0]
                n_n = noun_num[0]

                # Excepción obligatoria del español: sustantivos femeninos singulares con 'a' tónica inicial
                if n_g == "Fem" and n_n == "Sing" and noun_low in cls.STRESSED_A_FEM_WHITELIST:
                    if det_low in ("el", "un", "algún", "ningún"):
                        continue

                fam, d_g, d_n = cls._DET_LOOKUP[det_low]
                if d_g == n_g and d_n == n_n:
                    continue

                # Buscar forma correcta en la misma familia de determinante
                target_form = cls._DET_FORMS.get(fam, {}).get((n_g, n_n))
                if not target_form or target_form == det_low:
                    continue

                # Doble protección para 'a' tónica si el determinante resultante fuera 'la'/'una'
                if target_form in ("la", "una") and noun_low in cls.STRESSED_A_FEM_WHITELIST:
                    continue

                cased = cls._match_case(t_det.text, target_form)
                replacements.append((t_det.idx, t_det.idx + len(t_det.text), cased))
                details.append(f"«{t_det.text} {t_noun.text}» -> «{cased} {t_noun.text}»")

            if not replacements:
                return text, 0, []
            fixed = text
            for start, end, repl in reversed(replacements):
                fixed = fixed[:start] + repl + fixed[end:]
            return fixed, len(replacements), details

        # Fallback determinista por Regex si spaCy no está instalado
        working = text
        total_fixes = 0
        for rx, repl_det in cls._FALLBACK_DET_NOUN_RE:
            def _sub_fn(m: re.Match, target_d=repl_det) -> str:
                nonlocal total_fixes
                orig_d, noun_w = m.group(1), m.group(2)
                if noun_w.lower() in cls.STRESSED_A_FEM_WHITELIST and target_d in ("la", "una"):
                    return m.group(0)
                cased = cls._match_case(orig_d, target_d)
                total_fixes += 1
                details.append(f"«{orig_d} {noun_w}» -> «{cased} {noun_w}»")
                return f"{cased} {noun_w}"
            working = rx.sub(_sub_fn, working)
        return working, total_fixes, details

    # =========================================================================
    # FUNCIÓN C: DETECTOR REAL DE GERUNDIOS DE COLA Y ORACIONES SIN VERBO
    # =========================================================================
    @classmethod
    def detect_tail_gerunds_and_verbless_sentences(cls, text: str) -> dict:
        """
        Detecta:
        1) Gerundios de cola reales (`VerbForm=Ger` tras coma en cierre de oración, sin falsos positivos).
        2) Oraciones (>= 4 palabras) sin ningún verbo conjugado (`VERB` o `AUX`), atrapando listas telegráficas.
        """
        if not text or not text.strip():
            return {
                "tail_gerunds": [],
                "tail_gerunds_count": 0,
                "verbless_sentences": [],
                "verbless_count": 0,
                "used_spacy": False,
            }

        nlp = cls.get_nlp()
        tail_gerunds: list[str] = []
        verbless_sentences: list[str] = []

        if nlp is not None:
            doc = nlp(text)
            for sent in doc.sents:
                s_str = sent.text.strip()
                words_only = [t for t in sent if not t.is_punct and not t.is_space]
                if len(words_only) < 4:
                    continue

                # 1. Verificar presencia de al menos un VERB o AUX conjugado
                has_conj_verb = any(
                    t.pos_ in ("VERB", "AUX")
                    and (
                        "Fin" in t.morph.get("VerbForm")
                        or (not t.morph.get("VerbForm") and t.text.lower() not in cls._NON_GERUNDS)
                    )
                    for t in sent
                )
                if not has_conj_verb:
                    verbless_sentences.append(s_str[:110])

                # 2. Detectar gerundio de cola real: coma seguida de token VerbForm=Ger
                toks = list(sent)
                for idx_t in range(1, len(toks)):
                    tok = toks[idx_t]
                    if "Ger" in tok.morph.get("VerbForm") and tok.text.lower() not in cls._NON_GERUNDS:
                        # Revisar si viene inmediatamente tras coma (o coma + 1 adverbio corto como 'así')
                        prev_window = toks[max(0, idx_t - 2):idx_t]
                        if any(pt.text == "," for pt in prev_window):
                            tail_gerunds.append(tok.text)

            return {
                "tail_gerunds": tail_gerunds,
                "tail_gerunds_count": len(tail_gerunds),
                "verbless_sentences": verbless_sentences,
                "verbless_count": len(verbless_sentences),
                "used_spacy": True,
            }

        # Fallback por Regex si spaCy no está instalado
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
        for s in sents:
            if len(s.split()) < 4:
                continue
            if not cls._FALLBACK_FINITE_VERB_RE.search(s):
                verbless_sentences.append(s[:110])
            for m in cls._FALLBACK_TAIL_GERUND_RE.finditer(s):
                gw = m.group(1)
                if gw.lower() not in cls._NON_GERUNDS:
                    tail_gerunds.append(gw)
        return {
            "tail_gerunds": tail_gerunds,
            "tail_gerunds_count": len(tail_gerunds),
            "verbless_sentences": verbless_sentences,
            "verbless_count": len(verbless_sentences),
            "used_spacy": False,
        }

    # =========================================================================
    # FUNCIÓN D: DIVERSIDAD SINTÁCTICA DE APERTURAS (POS DEL PRIMER TOKEN)
    # =========================================================================
    @classmethod
    def analyze_opening_syntactic_diversity(cls, text: str) -> dict:
        """
        Clasifica el `pos_` del primer token de cada oración (`DET`, `ADP`, `ADV`, `SCONJ`, `VERB`, etc.)
        y alerta si 3 o más oraciones consecutivas repiten la misma estructura gramatical de inicio.
        """
        if not text or not text.strip():
            return {
                "opening_pos_sequence": [],
                "repeated_streaks": [],
                "low_diversity": False,
                "max_consecutive_same_pos": 0,
                "used_spacy": False,
            }

        nlp = cls.get_nlp()
        pos_seq: list[str] = []
        used_spacy = False

        if nlp is not None:
            used_spacy = True
            doc = nlp(text)
            for sent in doc.sents:
                first_tok = next((t for t in sent if not t.is_punct and not t.is_space), None)
                if first_tok is not None:
                    pos_seq.append(first_tok.pos_)
        else:
            sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
            det_set = {"el", "la", "los", "las", "un", "una", "unos", "unas", "este", "esta", "estos", "estas", "ese", "esa", "su", "sus"}
            adp_set = {"en", "con", "por", "para", "de", "desde", "sobre", "entre", "ante", "bajo", "hacia", "sin"}
            sconj_set = {"cuando", "aunque", "si", "mientras", "porque", "como"}
            adv_set = {"hoy", "además", "ahora", "aquí", "así", "también", "luego", "después", "antes", "siempre"}
            for s in sents:
                m_w = re.search(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]+", s)
                if not m_w:
                    continue
                w0 = m_w.group(0).lower()
                if w0 in det_set:
                    pos_seq.append("DET")
                elif w0 in adp_set:
                    pos_seq.append("ADP")
                elif w0 in sconj_set:
                    pos_seq.append("SCONJ")
                elif w0 in adv_set or w0.endswith("mente"):
                    pos_seq.append("ADV")
                else:
                    pos_seq.append("OTHER")

        repeated_streaks: list[dict] = []
        max_streak = 0
        if pos_seq:
            cur_pos = pos_seq[0]
            cur_len = 1
            start_i = 0
            for i in range(1, len(pos_seq)):
                if pos_seq[i] == cur_pos:
                    cur_len += 1
                else:
                    if cur_len >= 3:
                        repeated_streaks.append({"pos": cur_pos, "length": cur_len, "start_sentence": start_i + 1})
                    max_streak = max(max_streak, cur_len)
                    cur_pos = pos_seq[i]
                    cur_len = 1
                    start_i = i
            if cur_len >= 3:
                repeated_streaks.append({"pos": cur_pos, "length": cur_len, "start_sentence": start_i + 1})
            max_streak = max(max_streak, cur_len)

        return {
            "opening_pos_sequence": pos_seq,
            "repeated_streaks": repeated_streaks,
            "low_diversity": len(repeated_streaks) > 0,
            "max_consecutive_same_pos": max_streak,
            "used_spacy": used_spacy,
        }

    @classmethod
    def inflect_replacement_for_word(cls, original_word: str, masc_sing_base: str) -> str:
        """Ajusta género/número de un adjetivo de reemplazo (terminado en -o) según la palabra original."""
        orig = (original_word or "").strip()
        base = (masc_sing_base or "").strip()
        if not orig or not base:
            return base
        orig_low = orig.lower()
        is_plur = orig_low.endswith(("s", "es")) and len(orig_low) > 3
        is_fem = orig_low.endswith(("a", "as"))

        # Si hay una frase de varias palabras, ajustar solo la primera palabra si termina en -o
        parts = base.split()
        first = parts[0]
        if first.endswith("o") and len(first) > 3:
            if is_fem and is_plur:
                first = first[:-1] + "as"
            elif is_fem:
                first = first[:-1] + "a"
            elif is_plur:
                first = first + "s"
        elif is_plur and not first.endswith("s"):
            if first[-1] in "aeiouáéíóú":
                first = first + "s"
            else:
                first = first + "es"
        parts[0] = first
        out = " ".join(parts)
        return cls._match_case(orig, out)
