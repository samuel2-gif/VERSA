import os
import re
import copy
import time
import glob
import hashlib
import threading
from collections import OrderedDict
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable, Optional
import requests
from requests.adapters import HTTPAdapter
from .ai_detector import StrictAdversarialAuditor
from .unicode_sanitizer import UnicodeSanitizer
from .history_manager import HistoryManager
from .learning_manager import LearningManager, LOGS_DIR
from .post_processor import TextPostProcessor
from .evaluator_service import HybridEvaluatorAssemblerService
from .nlp_guard import SpacyNLPGuard

ENGINE_ERRORS_LOG_FILE = os.path.join(LOGS_DIR, "engine_errors.log")
_ENGINE_LOG_LOCK = threading.Lock()
_LAST_CALL_ERROR = threading.local()


class EmbeddedGGUFConnector:
    """Nivel 3 — Conector opcional para modelo embebido (.gguf) mediante `llama-cpp-python`."""
    _instance = None
    _model_path = None

    @classmethod
    def find_gguf_model(cls) -> str | None:
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        models_dir = os.path.join(base_dir, "assets", "models")
        if os.path.isdir(models_dir):
            ggufs = glob.glob(os.path.join(models_dir, "*.gguf"))
            if ggufs:
                return ggufs[0]
        return None

    @classmethod
    def is_available(cls) -> bool:
        try:
            import llama_cpp  # lazy import (opcional pesado)  # noqa: F401
            return cls.find_gguf_model() is not None
        except ImportError:
            return False

    @classmethod
    def generate(
        cls,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.76,
        top_p: float = 0.90,
        repeat_penalty: float = 1.15,
    ) -> str | None:
        model_file = cls.find_gguf_model()
        if not model_file:
            return None
        try:
            from llama_cpp import Llama  # lazy import (opcional pesado)
            if cls._instance is None or cls._model_path != model_file:
                cls._instance = Llama(model_path=model_file, n_ctx=4096, verbose=False)
                cls._model_path = model_file
            resp = cls._instance.create_chat_completion(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                top_p=top_p,
                repeat_penalty=repeat_penalty,
                max_tokens=1024,
            )
            return resp["choices"][0]["message"]["content"].strip()
        except Exception:
            return None


class TextHumanizerEngine:
    """
    Motor Neuronal de Humanización con Micro-Bloques (2–3 Oraciones), Diversidad Estructural (A/B/C/D/E),
    Ensamblado Antes de Puntuar, Pasada Final de Burstiness y Separación Híbrida Cliente-Servidor:
    1. Micro-bloques de contexto (2 a 3 oraciones): divide párrafos largos internamente en sub-bloques de
       2 a 3 oraciones antes de enviarlos a `qwen2.5:3b` y los reensambla conservando `\\n\\n`.
    2. Diversidad por enfoque estructural:
       - Candidata A (Directa): Oraciones cortas y contundentes (máximo 10–12 palabras por frase).
       - Candidata B (Reorganizada): Invierte el orden lógico de las ideas (consecuencia antes que causa).
       - Candidata C (Perspectiva): Cambia el enfoque gramatical o sujeto de la acción en voz activa.
       - Candidatas D y E (Modo Fuerte): Variación de ritmo contrastado y simplificación cotidiana.
    3. Ensamblado antes de puntuar (`HybridEvaluatorAssemblerService`):
       - Suave (Móvil / Textos cortos): 1 pasada, 2 candidatas, sin ensamblado múltiple (1 texto).
       - Medio (Uso normal): 2 pasadas, 3 candidatas, 3 textos ensamblados.
       - Fuerte (Solo Escritorio): 2 pasadas, 5 candidatas, 5 textos ensamblados.
    4. Pasada final de Burstiness (Post-elección): detecta si hay 3 o más oraciones seguidas con longitud
       similar (diferencia < 4 palabras) y fuerza una variación irregular de longitud antes de entregar.
    """

    OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
    OLLAMA_PRIMARY_MODEL = os.environ.get("OLLAMA_MODEL", "versa-3b-v2")
    MODELO_DESTILACION = os.environ.get("HUMANIZER_DISTILLATION_MODEL", "versa-3b-v2")
    OLLAMA_HTTP_TIMEOUT = (10, 110)  # (connect_timeout, read_timeout) seguro para inferencia local
    OLLAMA_NUM_CTX = 4096
    OLLAMA_KEEP_ALIVE = "10m"

    # Semáforo global para evitar saturación de cola en Ollama (máximo 2 peticiones simultáneas)
    _OLLAMA_SEMAPHORE = threading.Semaphore(2)
    _HTTP_SESSION: requests.Session | None = None
    _HTTP_SESSION_LOCK = threading.Lock()

    # Caché LRU ligera en RAM por (hash_parrafo, intensidad, modalidad, perfil_voz)
    _PARAGRAPH_LRU_CACHE: OrderedDict[tuple, dict] = OrderedDict()
    _PARAGRAPH_CACHE_LOCK = threading.RLock()
    PARAGRAPH_CACHE_MAXSIZE = 128

    API_URL = os.environ.get("HUMANIZER_API_URL", "https://api.groq.com/openai/v1/chat/completions")
    API_KEY = os.environ.get("HUMANIZER_API_KEY", "")
    CLOUD_MODEL = os.environ.get("HUMANIZER_CLOUD_MODEL", "llama-3.1-8b-instant")

    TRIAGE_AI_THRESHOLD = 45.0
    REALISTIC_AI_TARGET_THRESHOLD = 45.0
    MAX_PARAGRAPH_CORRECTION_ATTEMPTS = 3
    EARLY_STOPPING_MIN_DELTA = 4.0
    MAX_PARALLEL_WORKERS = 2

    # Punto 1.2 — Diversidad por enfoque estructural (no solo temperatura)
    SAMPLING_PROFILES = [
        {
            "id": "candidata_a_directa",
            "name": "Candidata A (Directa)",
            "temperature": 0.72,
            "repeat_penalty": 1.10,
            "top_p": 0.90,
            "structural_mission": (
                "ENFOQUE ESTRUCTURAL A (DIRECTA): Prioriza oraciones cortas, claras y contundentes "
                "(máximo 10 a 12 palabras por frase), eliminando rodeos y palabras de relleno."
            ),
            "focus_hint": "Prioriza oraciones cortas y contundentes (máximo 10–12 palabras por frase).",
        },
        {
            "id": "candidata_b_reorganizada",
            "name": "Candidata B (Reorganizada)",
            "temperature": 0.82,
            "repeat_penalty": 1.15,
            "top_p": 0.90,
            "structural_mission": (
                "ENFOQUE ESTRUCTURAL B (REORGANIZADA): Invierte el orden lógico de las ideas dentro del bloque "
                "(presenta primero la consecuencia, el efecto práctico o el resultado final y explica después la causa o antecedente)."
            ),
            "focus_hint": "Invierte el orden lógico de las ideas dentro del bloque (consecuencia antes que causa).",
        },
        {
            "id": "candidata_c_perspectiva",
            "name": "Candidata C (Perspectiva)",
            "temperature": 0.90,
            "repeat_penalty": 1.18,
            "top_p": 0.85,
            "structural_mission": (
                "ENFOQUE ESTRUCTURAL C (PERSPECTIVA): Cambia el enfoque gramatical o el sujeto principal de la acción "
                "(pasa construcciones pasivas o abstractas a sujetos concretos en voz activa) manteniendo el significado exacto."
            ),
            "focus_hint": "Cambia el enfoque gramatical o sujeto de la acción manteniendo el significado exacto.",
        },
        {
            "id": "candidata_d_ritmo",
            "name": "Candidata D (Ritmo Contrastado)",
            "temperature": 0.80,
            "repeat_penalty": 1.14,
            "top_p": 0.88,
            "structural_mission": (
                "ENFOQUE ESTRUCTURAL D (RITMO CONTRASTADO): Abre el bloque con una afirmación breve de 5 a 7 palabras "
                "y desarróllala enseguida con una oración explicativa fluida de 18 a 24 palabras."
            ),
            "focus_hint": "Combina una apertura muy breve (5–7 palabras) con una explicación fluida (18–24 palabras).",
        },
        {
            "id": "candidata_e_cotidiana",
            "name": "Candidata E (Simplificación Cotidiana)",
            "temperature": 0.86,
            "repeat_penalty": 1.16,
            "top_p": 0.86,
            "structural_mission": (
                "ENFOQUE ESTRUCTURAL E (SIMPLIFICACIÓN COTIDIANA): Traduce cualquier giro académico o enciclopédico "
                "a español hablado cotidiano y directo, enlazando las ideas con pronombres y verbos sencillos."
            ),
            "focus_hint": "Simplifica el léxico a español cotidiano directo con ritmo natural variado.",
        },
    ]

    # Paso 9 — Selector de intensidad actualizado para el nuevo flujo de tres llamadas (destilacion -> narracion_A / narracion_B)
    REWRITE_LEVELS = {
        "Suave": {
            "passes": 1,
            "candidates": 1,
            "assembled_texts": 1,
            "multi_assembly": False,
            "desktop_only": False,
            "hardware_target": "Textos cortos / Velocidad prioritaria",
            "few_shot_count": 2,
            "temperature": 0.75,
            "top_p": 0.90,
            "repeat_penalty": 1.12,
            "description": "Suave: corre destilación seguida únicamente de narración_A sin segunda pasada (prioridad en velocidad).",
        },
        "Medio": {
            "passes": 1,
            "candidates": 2,
            "assembled_texts": 3,
            "multi_assembly": True,
            "desktop_only": False,
            "hardware_target": "Modo estándar (1 pasada paralela A+B)",
            "few_shot_count": 2,
            "temperature": 0.80,
            "top_p": 0.90,
            "repeat_penalty": 1.15,
            "description": "Medio: corre destilación seguida de narración_A y narración_B en paralelo, el juez elige la ganadora en 1 sola pasada.",
        },
        "Fuerte": {
            "passes": 2,
            "candidates": 2,
            "assembled_texts": 3,
            "multi_assembly": True,
            "desktop_only": True,
            "hardware_target": "Escritorio (Máx. 2 pasadas sobre párrafos > umbral)",
            "few_shot_count": 3,
            "temperature": 0.85,
            "top_p": 0.88,
            "repeat_penalty": 1.16,
            "description": "Fuerte: destilación + narración_A y narración_B en paralelo + 2ª pasada solo en párrafos que sigan sobre el umbral (máx. 2 pasadas).",
        },
        # Alias de compatibilidad
        "Leve": {
            "passes": 1,
            "candidates": 1,
            "assembled_texts": 1,
            "multi_assembly": False,
            "desktop_only": False,
            "hardware_target": "Textos cortos / Velocidad prioritaria",
            "few_shot_count": 2,
            "temperature": 0.75,
            "top_p": 0.90,
            "repeat_penalty": 1.12,
            "description": "Suave: corre destilación seguida únicamente de narración_A sin segunda pasada.",
        },
        "Moderada": {
            "passes": 1,
            "candidates": 2,
            "assembled_texts": 2,
            "multi_assembly": True,
            "desktop_only": False,
            "hardware_target": "Modo estándar (1 pasada paralela A+B)",
            "few_shot_count": 2,
            "temperature": 0.80,
            "top_p": 0.90,
            "repeat_penalty": 1.15,
            "description": "Medio: corre destilación seguida de narración_A y narración_B en paralelo en 1 sola pasada.",
        },
        "Profunda": {
            "passes": 2,
            "candidates": 2,
            "assembled_texts": 2,
            "multi_assembly": True,
            "desktop_only": True,
            "hardware_target": "Escritorio (Máx. 2 pasadas sobre párrafos > umbral)",
            "few_shot_count": 3,
            "temperature": 0.85,
            "top_p": 0.88,
            "repeat_penalty": 1.16,
            "description": "Fuerte: destilación + narración_A y narración_B en paralelo + 2ª pasada sobre párrafos sobre el umbral.",
        },
    }

    LENGTH_MODES = {
        "Más corto (-20%)": 0.80,
        "Igual (100%)": 1.00,
        "Más detallado (+20%)": 1.20,
    }

    @staticmethod
    def estimate_tokens(text: str) -> int:
        if not text or not text.strip():
            return 0
        return max(1, int(round(len(text) / 4.0)))

    @staticmethod
    def parse_protected_words(raw_glossary: str | list[str] | None) -> list[str]:
        if not raw_glossary:
            return []
        if isinstance(raw_glossary, str):
            items = [w.strip() for w in raw_glossary.split(",") if w.strip()]
        else:
            items = [str(w).strip() for w in raw_glossary if str(w).strip()]
        unique = []
        seen_low = set()
        for it in sorted(items, key=len, reverse=True):
            if it.lower() not in seen_low:
                seen_low.add(it.lower())
                unique.append(it)
        return unique

    @classmethod
    def _shield_protected_words(cls, text: str, protected_list: list[str]) -> tuple[str, dict[str, str]]:
        if not protected_list or not text:
            return text, {}
        lock_map = {}
        working = text
        for idx, term in enumerate(protected_list):
            token = f"[[LOCK_{idx}]]"
            pattern = re.compile(rf"(?<!\w){re.escape(term)}(?!\w)", flags=re.IGNORECASE)
            if pattern.search(working):
                lock_map[token] = term
                working = pattern.sub(token, working)
        return working, lock_map

    @classmethod
    def _restore_and_verify_protected_words(
        cls,
        text: str,
        lock_map: dict[str, str],
        protected_list: list[str],
        original_text: str,
    ) -> str:
        if not text:
            return text
        out = text
        for token, exact_term in lock_map.items():
            idx_num = token.replace("[[LOCK_", "").replace("]]", "")
            flex_pat = re.compile(rf"\[*\bLOCK[_\s]*{re.escape(idx_num)}\b\]*", flags=re.IGNORECASE)
            out = flex_pat.sub(exact_term, out)

        for exact_term in protected_list:
            pat_case = re.compile(rf"(?<!\w){re.escape(exact_term)}(?!\w)", flags=re.IGNORECASE)
            if pat_case.search(out):
                out = pat_case.sub(exact_term, out)
        return out

    @classmethod
    def _apply_skill_formatting(cls, text: str, skill_mode: str, lock_map: dict[str, str]) -> str:
        if not skill_mode or skill_mode == "Estándar Natural":
            return text
        s_low = skill_mode.lower()
        if "cotidiano" not in s_low and "académico" not in s_low and "explicativo" not in s_low:
            return text

        working = text.replace("\n\n", " ").replace("\n", " ")
        if "cotidiano" in s_low:
            if not working.lower().startswith(("bueno ", "oye ")):
                working = "Bueno " + (working[0].lower() + working[1:] if len(working) > 1 else working.lower())
            working = re.sub(r"[.;:]\s+", " además de que ", working, count=1)
            working = re.sub(r"[.;:]\s+", " porque ", working, count=1)
            working = re.sub(r"[.;:]\s+", " y también ", working, count=1)
        else:
            working = re.sub(r"[.;:]\s+", " mientras que ", working, count=1)
            working = re.sub(r"[.;:]\s+", " es decir ", working, count=1)
            working = re.sub(r"[.;:]\s+", " además de eso ", working, count=1)

        working = re.sub(r'[.,;:¿?¡!"\'“”‘’—–\-()]', " ", working)
        working = re.sub(r"\s+", " ", working).strip()
        if working:
            working = working[0].upper() + working[1:]
        return working

    @classmethod
    def split_sentences(cls, text: str) -> list[str]:
        return StrictAdversarialAuditor.split_sentences(text)

    @staticmethod
    def _merge_orphan_line_breaks(raw_text: str) -> str:
        """
        Parte 6 (Punto 13) — Corrección de saltos de línea huérfanos copiados desde PDF o Word:
        Antes de dividir párrafos, detecta líneas/bloques que terminan sin puntuación terminal
        (. ! ? : ; … » " ”) y cuya siguiente línea no vacía empieza con minúscula o con coma/paréntesis
        (ej. 'el manejo del\\n\\nestrés, la administración...'), uniéndolas con un solo espacio.
        """
        normalized = (raw_text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
        if not normalized:
            return ""
        # 1. Reparar saltos dobles o simples huérfanos donde la línea anterior no cierra oración
        #    y la siguiente comienza con minúscula, coma, punto y coma o cierre de paréntesis.
        terminal_chars = (".", "!", "?", ":", ";", "…", "»", "\"", "”", "'")
        lines = normalized.split("\n")
        merged_lines: list[str] = []
        i = 0
        n_lines = len(lines)
        while i < n_lines:
            cur = lines[i].strip()
            if not cur:
                # Verificar si es un salto doble huérfano entre dos fragmentos de la misma oración
                if merged_lines and merged_lines[-1] != "":
                    prev_txt = merged_lines[-1].rstrip()
                    # Buscar la siguiente línea no vacía
                    j = i + 1
                    while j < n_lines and not lines[j].strip():
                        j += 1
                    if j < n_lines:
                        next_txt = lines[j].lstrip()
                        ends_terminal = prev_txt.endswith(terminal_chars)
                        starts_continuation = bool(
                            next_txt and (next_txt[0].islower() or next_txt[0] in (",", ";", ")", "]"))
                        )
                        if not ends_terminal and starts_continuation:
                            merged_lines[-1] = f"{prev_txt} {next_txt}"
                            i = j + 1
                            continue
                if merged_lines and merged_lines[-1] != "":
                    merged_lines.append("")
                i += 1
                continue

            if merged_lines and merged_lines[-1] != "":
                prev_txt = merged_lines[-1].rstrip()
                ends_terminal = prev_txt.endswith(terminal_chars)
                starts_continuation = bool(cur and (cur[0].islower() or cur[0] in (",", ";", ")", "]")))
                if not ends_terminal and starts_continuation:
                    merged_lines[-1] = f"{prev_txt} {cur}"
                    i += 1
                    continue

            merged_lines.append(cur)
            i += 1
        return "\n".join(merged_lines).strip()

    @classmethod
    def split_paragraphs_strict(cls, text: str) -> list[str]:
        if not text or not text.strip():
            return []
        repaired = cls._merge_orphan_line_breaks(text)
        if "\n\n" in repaired:
            paras = [re.sub(r"\s*\n+\s*", " ", p).strip() for p in re.split(r"\n\s*\n+", repaired) if p.strip()]
        else:
            paras = [p.strip() for p in repaired.split("\n") if p.strip()]
        return paras if paras else [repaired]

    @classmethod
    def analyze_text(cls, text: str, reference_original: str | None = None) -> dict:
        return StrictAdversarialAuditor.audit_text(text, reference_original=reference_original)

    @classmethod
    def _cargar_datos(cls, raw_override: dict | None = None) -> dict:
        return LearningManager._cargar_datos(raw_override=raw_override)

    @classmethod
    def cargar_datos(cls) -> dict:
        return LearningManager._cargar_datos()

    @classmethod
    def get_fast_sample_preview(cls) -> str:
        return SAMPLE_HUMANIZED_PREVIEW

    @classmethod
    def _get_http_session(cls) -> requests.Session:
        """Retorna una instancia reutilizable de `requests.Session` con connection pooling."""
        if cls._HTTP_SESSION is None:
            with cls._HTTP_SESSION_LOCK:
                if cls._HTTP_SESSION is None:
                    sess = requests.Session()
                    adapter = HTTPAdapter(pool_connections=4, pool_maxsize=4)
                    sess.mount("http://", adapter)
                    sess.mount("https://", adapter)
                    cls._HTTP_SESSION = sess
        return cls._HTTP_SESSION

    @classmethod
    def _log_engine_error(
        cls,
        context: str,
        exc_or_msg: Exception | str,
        paragraph_idx: int | None = None,
    ) -> str:
        """Registra cualquier excepción o fallo real en `logs/engine_errors.log` y en `_LAST_CALL_ERROR`."""
        if isinstance(exc_or_msg, requests.exceptions.Timeout):
            reason = f"Timeout Ollama ({cls.OLLAMA_HTTP_TIMEOUT[1]}s) en {context}"
        elif isinstance(exc_or_msg, requests.exceptions.ConnectionError):
            reason = f"Error de conexión con Ollama en {context}"
        elif isinstance(exc_or_msg, Exception):
            reason = f"{type(exc_or_msg).__name__} en {context}: {str(exc_or_msg)[:180]}"
        else:
            reason = f"{context}: {str(exc_or_msg)[:180]}"

        _LAST_CALL_ERROR.reason = reason
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        p_tag = f"[P#{paragraph_idx + 1}] " if paragraph_idx is not None else ""
        line = f"[{ts}] {p_tag}{reason}\n"
        try:
            os.makedirs(LOGS_DIR, exist_ok=True)
            with _ENGINE_LOG_LOCK:
                with open(ENGINE_ERRORS_LOG_FILE, "a", encoding="utf-8") as fh:
                    fh.write(line)
        except Exception:
            pass
        return reason

    @classmethod
    def _make_paragraph_cache_key(
        cls,
        paragraph_text: str,
        level: str,
        skill_mode: str,
        style_profile: dict | None = None,
    ) -> tuple:
        p_hash = hashlib.sha256((paragraph_text or "").strip().encode("utf-8")).hexdigest()[:24]
        mod_k = LearningManager.normalize_modality_key(skill_mode)
        sp_sig = ""
        if isinstance(style_profile, dict) and style_profile.get("has_sample"):
            sp_sig = f"{style_profile.get('avg_sentence_len', 0)}:{style_profile.get('tone', '')}"
        active_model_sig = LearningManager.get_ollama_model() or cls.OLLAMA_PRIMARY_MODEL
        duel_sig = "duel" if LearningManager.get_multi_model_duel_enabled() else "single"
        return (p_hash, str(level or "Medio"), mod_k, sp_sig, active_model_sig, duel_sig)

    @classmethod
    def _get_cached_paragraph_slot(cls, cache_key: tuple) -> dict | None:
        with cls._PARAGRAPH_CACHE_LOCK:
            cached = cls._PARAGRAPH_LRU_CACHE.get(cache_key)
            if cached is not None:
                cls._PARAGRAPH_LRU_CACHE.move_to_end(cache_key)
                return copy.deepcopy(cached)
        return None

    @classmethod
    def _put_cached_paragraph_slot(cls, cache_key: tuple, slot_obj: dict) -> None:
        if not isinstance(slot_obj, dict) or slot_obj.get("fallback_failed", False):
            return
        with cls._PARAGRAPH_CACHE_LOCK:
            cls._PARAGRAPH_LRU_CACHE[cache_key] = copy.deepcopy(slot_obj)
            cls._PARAGRAPH_LRU_CACHE.move_to_end(cache_key)
            while len(cls._PARAGRAPH_LRU_CACHE) > cls.PARAGRAPH_CACHE_MAXSIZE:
                cls._PARAGRAPH_LRU_CACHE.popitem(last=False)

    @classmethod
    def invalidate_paragraph_cache(cls, cache_key: tuple | None = None) -> None:
        with cls._PARAGRAPH_CACHE_LOCK:
            if cache_key is None:
                cls._PARAGRAPH_LRU_CACHE.clear()
            else:
                cls._PARAGRAPH_LRU_CACHE.pop(cache_key, None)

    @classmethod
    def normalize_ollama_model_name(cls, model_name: str) -> str:
        """Normaliza nombres de Ollama quitando el sufijo ':latest' para visualización limpia."""
        name = str(model_name or "").strip()
        if name.lower().endswith(":latest"):
            return name[:-7]
        return name

    @classmethod
    def resolve_smart_duel_defaults(cls, installed_models: list[str]) -> tuple[str, str]:
        """
        Valor por defecto inteligente para el Modo Duelo:
        - Si existen `versa-3b-v2` y `versa-3b`, elige automáticamente A: `versa-3b-v2` vs B: `versa-3b`.
        - Si falta alguno, hace fallback automático a `qwen2.5:3b` (o al siguiente modelo disponible).
        """
        norm_list = [cls.normalize_ollama_model_name(m) for m in (installed_models or []) if str(m).strip()]
        low_map = {m.lower(): m for m in norm_list}

        has_v2 = "versa-3b-v2" in low_map
        has_v1 = "versa-3b" in low_map
        has_qwen = "qwen2.5:3b" in low_map

        if has_v2 and has_v1:
            return low_map["versa-3b-v2"], low_map["versa-3b"]
        if has_v2 and has_qwen:
            return low_map["versa-3b-v2"], low_map["qwen2.5:3b"]
        if has_v1 and has_qwen:
            return low_map["versa-3b"], low_map["qwen2.5:3b"]
        if len(norm_list) >= 2:
            return norm_list[0], norm_list[1]
        if len(norm_list) == 1:
            return norm_list[0], "qwen2.5:3b"
        return "qwen2.5:3b", "qwen2.5:3b"

    @classmethod
    def list_installed_ollama_models(cls, timeout: float = 1.5) -> dict:
        """
        Consulta `/api/tags` en Ollama local y detecta todos los modelos instalados,
        priorizando `versa-3b-v2` si está disponible y calculando la pareja inteligente
        por defecto para el Modo Duelo (`versa-3b-v2` vs `versa-3b`, fallback `qwen2.5:3b`).
        """
        try:
            resp = cls._get_http_session().get(f"{cls.OLLAMA_URL}/api/tags", timeout=timeout)
            if resp.status_code == 200:
                raw_models = [str(m.get("name", "")).strip() for m in resp.json().get("models", []) if m.get("name")]
                display_models: list[str] = []
                seen_norm: set[str] = set()
                versa_v2_model: str | None = None
                versa_model: str | None = None
                qwen_model: str | None = None

                for raw_m in raw_models:
                    norm = cls.normalize_ollama_model_name(raw_m)
                    norm_l = norm.lower()
                    if norm_l not in seen_norm:
                        seen_norm.add(norm_l)
                        display_models.append(norm)
                    if versa_v2_model is None and (norm_l == "versa-3b-v2" or norm_l.startswith("versa-3b-v2:")):
                        versa_v2_model = norm
                    if versa_model is None and (norm_l == "versa-3b" or norm_l.startswith("versa-3b:")):
                        versa_model = norm
                    if qwen_model is None and (norm_l == "qwen2.5:3b" or raw_m.lower() == "qwen2.5:3b"):
                        qwen_model = norm

                # v10.59b: Priorizar versa-3b-v2 (default), seguido de versa-3b (v1) y qwen2.5:3b sin filtrar versa-3b
                priority_order = [m for m in (versa_v2_model, versa_model, qwen_model) if m]
                ordered_models = list(priority_order) + [
                    m for m in display_models
                    if m not in priority_order
                ]
                primary_m = versa_v2_model or versa_model or qwen_model or (ordered_models[0] if ordered_models else "versa-3b-v2")

                return {
                    "online": True,
                    "raw_models": raw_models,
                    "display_models": ordered_models,
                    "has_versa_v2": versa_v2_model is not None,
                    "has_versa": versa_model is not None,
                    "has_qwen": qwen_model is not None,
                    "versa_v2_model": versa_v2_model,
                    "versa_model": versa_model,
                    "qwen_model": qwen_model,
                    "smart_duel_defaults": (primary_m, primary_m),
                    "can_multi_model_duel": False,
                }
        except Exception:
            pass

        return {
            "online": False,
            "raw_models": [],
            "display_models": [],
            "has_versa_v2": False,
            "has_versa": False,
            "has_qwen": False,
            "versa_v2_model": None,
            "versa_model": None,
            "qwen_model": None,
            "smart_duel_defaults": ("versa-3b-v2", "versa-3b-v2"),
            "can_multi_model_duel": False,
        }

    @classmethod
    def detect_active_engine(cls, tags_info: dict | None = None) -> dict:
        configured_model = cls.normalize_ollama_model_name(LearningManager.get_ollama_model() or cls.OLLAMA_PRIMARY_MODEL)
        duel_requested = LearningManager.get_multi_model_duel_enabled()
        saved_duel_a, saved_duel_b = LearningManager.get_duel_contenders()
        if tags_info is None:
            tags_info = cls.list_installed_ollama_models(timeout=1.5)

        if tags_info["online"]:
            models = tags_info["display_models"]
            raw_models = tags_info["raw_models"]
            chosen = configured_model

            if models:
                # Coincidencia exacta por nombre normalizado o nombre crudo en Ollama
                exact = [m for m in models if m.lower() == configured_model.lower()]
                if exact:
                    chosen = exact[0]
                elif configured_model in raw_models:
                    chosen = cls.normalize_ollama_model_name(configured_model)
                elif tags_info.get("versa_v2_model"):
                    chosen = tags_info["versa_v2_model"]
                else:
                    partial = [m for m in models if configured_model.split(":")[0].lower() in m.lower()]
                    qwen_matches = [m for m in models if "qwen" in m.lower()]
                    chosen = partial[0] if partial else (qwen_matches[0] if qwen_matches else models[0])

            # Modelo único activo (versa-3b-v2): Modo Duelo obsoleto eliminado
            resolved_distill = chosen
            badge_label = f"Motor: Local ({chosen})"

            return {
                "level": 1,
                "badge": badge_label,
                "model": chosen,
                "distillation_model": resolved_distill,
                "configured_model": configured_model,
                "installed_models": models,
                "has_versa_v2": tags_info["has_versa_v2"],
                "has_versa": tags_info["has_versa"],
                "has_qwen": tags_info["has_qwen"],
                "can_multi_model_duel": False,
                "multi_model_duel": False,
                "duel_contender_a": chosen,
                "duel_contender_b": chosen,
                "duel_models": None,
                "online": True,
            }

        if cls.API_KEY and cls.API_URL:
            return {
                "level": 2,
                "badge": "Motor: Nube",
                "model": cls.CLOUD_MODEL,
                "distillation_model": cls.CLOUD_MODEL,
                "installed_models": [],
                "has_versa": False,
                "has_qwen": False,
                "can_multi_model_duel": False,
                "multi_model_duel": False,
                "duel_models": None,
                "online": True,
            }

        if EmbeddedGGUFConnector.is_available():
            return {
                "level": 3,
                "badge": "Motor: Embebido",
                "model": "local.gguf",
                "distillation_model": "local.gguf",
                "installed_models": [],
                "has_versa": False,
                "has_qwen": False,
                "can_multi_model_duel": False,
                "multi_model_duel": False,
                "duel_models": None,
                "online": False,
            }

        return {
            "level": 4,
            "badge": "Motor: Offline",
            "model": configured_model,
            "distillation_model": configured_model,
            "installed_models": [],
            "has_versa": False,
            "has_qwen": False,
            "can_multi_model_duel": False,
            "multi_model_duel": False,
            "duel_models": None,
            "online": False,
        }

    @classmethod
    def resolve_distillation_model(cls, engine_info: dict | None = None) -> str:
        """
        Optimización de rendimiento (Modelo Único):
        Usa siempre el mismo modelo principal activo (`qwen2.5:3b`) tanto para destilación
        como para narración, evitando recargas constantes de pesos en RAM/VRAM de Ollama.
        """
        if engine_info and engine_info.get("model"):
            return str(engine_info["model"])
        return LearningManager.get_ollama_model() or cls.OLLAMA_PRIMARY_MODEL

    # =========================================================================
    # MÓDULO 1: EXTRACCIÓN Y PROTECCIÓN DE GLOSARIO TÉCNICO, CIFRAS Y ENTIDADES
    # =========================================================================
    STOP_COMPOUND_PHRASES = {
        "punto de vista", "lugar a dudas", "fin de que", "través de la", "través de los",
        "medio de la", "medio de los", "parte de los", "parte de las", "pesar de que",
        "objetivo de lograr", "importancia de adoptar", "desarrollo de las", "implementación de estas",
        "adopción de soluciones", "optimización de los", "automatización de los",
    }

    @classmethod
    def extract_technical_glossary_and_entities(
        cls,
        paragraph_text: str,
        user_protected_words: list[str] | None = None,
    ) -> dict:
        """
        Módulo 1 (Paso A & Paso B — Protección estricta de glosario técnico y validación de cobertura):
        Detecta en Python todos los términos científicos/técnicos compuestos (ej. 'electrones de valencia',
        'dióxido de carbono', 'aprendizaje profundo'), nombres propios, siglas, fechas y cifras del párrafo original
        para exigir su presencia en las viñetas destiladas y protegerlos como palabras inalterables en la narración.
        """
        text_clean = (paragraph_text or "").strip()
        if not text_clean:
            return {
                "technical_terms": list(user_protected_words or []),
                "proper_nouns_and_figures": [],
                "all_critical_terms": list(user_protected_words or []),
            }

        technical_terms = []
        proper_and_figures = []
        seen_low = set()

        def _add_term(target_list: list[str], item: str):
            it_c = re.sub(r"\s+", " ", item).strip(" .,;:()\"'«»[]")
            if len(it_c) < 2:
                return
            low = it_c.lower()
            if low in cls.STOP_COMPOUND_PHRASES or low in seen_low:
                return
            seen_low.add(low)
            target_list.append(it_c)

        # 1. Glosario explícito del usuario
        for uw in (user_protected_words or []):
            _add_term(technical_terms, uw)

        # 2. Compuestos científicos/técnicos tipo "<sustantivo técnico> de <sustantivo>" (ej. "electrones de valencia")
        comp_de_matches = re.findall(
            r"\b([a-záéíóúüñ]{4,18}(?:es|os|as|ón|ia|ma|mo|do|to|ad|or|id)\s+de\s+[a-záéíóúüñ]{4,18})\b",
            text_clean,
            flags=re.IGNORECASE,
        )
        non_tech_heads = {
            "importancia", "objetivo", "capacidad", "necesidad", "posibilidad", "cantidad",
            "mayoría", "conjunto", "serie", "través", "dentro", "fuera", "antes", "después",
            "implementación", "adopción", "manera", "forma",
        }
        for cm in comp_de_matches:
            head_w = cm.split()[0].lower()
            tail_w = cm.split()[-1].lower()
            if head_w not in non_tech_heads and tail_w not in {"ellas", "ellos", "estos", "estas", "todos", "todas", "hoy", "ayer"}:
                _add_term(technical_terms, cm)

        # 3. Bigramas técnicos frecuentes (<sustantivo técnico> + <adjetivo especializado>)
        tech_bigrams = re.findall(
            r"\b((?:electrones|protones|neutrones|átomos|moléculas|células|redes|algoritmos|sistemas|sensores|modelos|energía|campo|ácido|frecuencia|aprendizaje|inteligencia|fibra|memoria|código|base)\s+[a-záéíóúüñ]{4,18})\b",
            text_clean,
            flags=re.IGNORECASE,
        )
        for tb in tech_bigrams:
            if not any(tb.lower() in existing.lower() for existing in technical_terms):
                _add_term(technical_terms, tb)

        # 4. Siglas (ADN, ARN, ATP, PIB, GPU, CPU, OMS, etc.) y cifras/porcentajes/años
        for acr in re.findall(r"\b[A-ZÁÉÍÓÚÑ]{2,8}(?:-\d+)?\b", text_clean):
            _add_term(proper_and_figures, acr)

        for num_m in re.findall(
            r"\b\d+(?:[.,]\d+)?(?:\s*%|\s*(?:km|mg|ml|kg|hz|ghz|ms|años|meses|días|horas|segundos|grados|nm|mm|cm)\b)?",
            text_clean,
            flags=re.IGNORECASE,
        ):
            _add_term(proper_and_figures, num_m)

        # 5. Nombres propios internos a las oraciones (palabras con mayúscula inicial que no sean inicio de oración)
        for sent in cls.split_sentences(text_clean):
            tokens = sent.split()
            for tok in tokens[1:]:
                clean_tok = tok.strip(".,;:()\"'«»!?¿¡")
                if re.match(r"^[A-ZÁÉÍÓÚÑ][a-záéíóúüñ]{2,}$", clean_tok):
                    _add_term(proper_and_figures, clean_tok)

        all_critical = list(technical_terms) + [x for x in proper_and_figures if x.lower() not in {t.lower() for t in technical_terms}]
        return {
            "technical_terms": technical_terms[:10],
            "proper_nouns_and_figures": proper_and_figures[:10],
            "all_critical_terms": all_critical[:14],
        }

    @classmethod
    def _repair_deformed_technical_terms(cls, narrated_text: str, technical_glossary: list[str]) -> str:
        """
        Módulo 1 (Paso B — Protección estricta de glosario técnico):
        Si el modelo 3B deformó un término compuesto técnico (ej. convirtió 'electrones de valencia'
        en 'electrones valiosos' o 'electrones de valor'), lo detecta por su raíz principal y restaura
        el término científico exacto.
        """
        if not narrated_text or not technical_glossary:
            return narrated_text
        out = narrated_text
        for term in technical_glossary:
            t_words = term.split()
            if len(t_words) >= 2:
                # Si el término exacto ya está presente, normalizar su casing
                exact_pat = re.compile(rf"(?<!\w){re.escape(term)}(?!\w)", flags=re.IGNORECASE)
                if exact_pat.search(out):
                    continue
                head_word = t_words[0]
                # Detectar si la palabra cabeza va seguida de una deformación (ej. "electrones valiosos" o "electrones de valor")
                deform_pat = re.compile(
                    rf"\b{re.escape(head_word)}(?:\s+de)?\s+[a-záéíóúüñ]{{4,16}}\b",
                    flags=re.IGNORECASE,
                )
                if deform_pat.search(out):
                    out = deform_pat.sub(term, out, count=1)
        return out

    # =========================================================================
    # MÓDULO 1 (PASO A): DESTILACIÓN EN VIÑETAS + VALIDACIÓN INTERMEDIA DE COBERTURA
    # =========================================================================
    @classmethod
    def _deterministic_telegraphic_distillation(cls, paragraph_text: str, critical_terms: list[str]) -> list[str]:
        """
        Extractor telegráfico determinista en Python (usado como base rápida o fallback offline):
        Convierte el párrafo en 3 o 4 viñetas telegráficas eliminando conectores de IA y conservando
        el 100% de los términos técnicos, cifras y nombres propios.
        """
        strip_prefixes = re.compile(
            r"^(?:en\s+el\s+(?:vertiginoso\s+)?mundo\s+actual,?\s*|en\s+la\s+era\s+digital,?\s*|"
            r"adem[aá]s,?\s*|por\s+otro\s+lado,?\s*|asimismo,?\s*|en\s+conclusi[oó]n,?\s*|"
            r"cabe\s+(?:destacar|se[ñn]alar|mencionar)\s+que\s*|es\s+(?:importante|fundamental)\s+(?:destacar|mencionar)\s+que\s*|"
            r"sin\s+embargo,?\s*|no\s+obstante,?\s*)+",
            flags=re.IGNORECASE,
        )
        sents = [s.strip() for s in cls.split_sentences(paragraph_text) if s.strip()]
        bullets = []
        for s in sents:
            # Dividir oraciones largas por gerundios de cola o conjunciones para obtener hechos atómicos
            clauses = re.split(
                r",\s*(?:destacando|permitiendo|garantizando|fomentando|impulsando|logrando|facilitando|mientras\s+que|lo\s+que)\s+|\s+;\s+",
                s,
                flags=re.IGNORECASE,
            )
            for cl in clauses:
                c_clean = strip_prefixes.sub("", cl.strip()).strip(" .,;:")
                if len(c_clean.split()) >= 3:
                    bullets.append(c_clean[0].upper() + c_clean[1:])

        if not bullets:
            bullets = [paragraph_text.strip()]

        # Ajustar a 3 o 4 viñetas telegráficas
        if len(bullets) > 4:
            merged_tail = "; ".join(bullets[3:])
            bullets = bullets[:3] + [merged_tail]
        elif len(bullets) < 3 and len(bullets[0].split()) >= 12:
            words = bullets[0].split()
            mid = len(words) // 2
            bullets = [" ".join(words[:mid]), " ".join(words[mid:])] + bullets[1:]

        # Garantizar que todos los términos críticos aparezcan
        joined_low = " ".join(bullets).lower()
        missing = [t for t in critical_terms if t.lower() not in joined_low]
        if missing:
            bullets[-1] = f"{bullets[-1]} (Términos clave: {', '.join(missing)})"
        return bullets[:4]

    @classmethod
    def validate_and_repair_bullet_coverage(
        cls,
        bullets_list: list[str],
        original_paragraph: str,
        critical_terms: list[str],
        para_idx: int = 0,
        text_type: str = "academico",
        elapsed_sec: float = 0.2,
    ) -> dict:
        """
        Módulo 1 (Paso A — Validación intermedia de cobertura):
        Antes de pasar al Paso B, el Juez Interno verifica en Python que las viñetas conserven
        los términos técnicos, nombres propios, cifras y entidades clave del párrafo original.
        Si falta un término técnico crítico, lo registra en telemetría (si está activa) y lo inyecta/repara.
        """
        clean_bullets = [
            re.sub(r"^[\-\*•\d\.\)\s]+", "", b.strip()).strip()
            for b in (bullets_list or [])
            if b and len(b.strip()) >= 3
        ]
        if not clean_bullets:
            clean_bullets = cls._deterministic_telegraphic_distillation(original_paragraph, critical_terms)

        joined_low = " ".join(clean_bullets).lower()
        missing_terms = [t for t in critical_terms if t.lower() not in joined_low]
        total_crit = max(1, len(critical_terms))
        coverage_before = round((total_crit - len(missing_terms)) / float(total_crit), 2) if critical_terms else 1.0

        repaired = False
        if missing_terms:
            repaired = True
            # Registrar en Telemetría Ligera de Rechazos si está activo el Switch de Debug
            LearningManager.log_rejection_telemetry(
                tipo_texto=text_type,
                numero_parrafo=para_idx + 1,
                patron_o_razon_rechazo=f"Falta término técnico en destilación: {', '.join(missing_terms[:3])}",
                puntaje_antes_penalizacion=round(coverage_before * 100.0, 1),
                puntaje_despues_penalizacion=100.0,
                tiempo_segundos=elapsed_sec,
            )
            # Inyectar únicamente los términos técnicos, nombres o cifras faltantes de forma telegráfica
            # sin arrastrar la sintaxis ni los conectores de la oración original de ChatGPT (Olvido Sintáctico)
            if len(clean_bullets) < 4:
                clean_bullets.append(f"Datos técnicos y entidades clave del bloque: {', '.join(missing_terms)}")
            else:
                clean_bullets[-1] = f"{clean_bullets[-1]} (Términos y datos clave: {', '.join(missing_terms)})"

        bullets_formatted = "\n".join(f"- {b}" for b in clean_bullets[:4])
        return {
            "validated_bullets": clean_bullets[:4],
            "bullets_formatted": bullets_formatted,
            "coverage_before_repair": coverage_before,
            "coverage_after_repair": 1.0,
            "missing_terms_recovered": missing_terms,
            "was_repaired": repaired,
        }

    @classmethod
    def distill_paragraph_to_bullets(
        cls,
        paragraph_text: str,
        engine_info: dict,
        critical_terms: list[str],
        para_idx: int = 0,
        text_type: str = "academico",
    ) -> dict:
        """
        Módulo 1 (Paso A — Destilación en Viñetas con `MODELO_DESTILACION`):
        Usa `qwen2.5:1.5b` (con fallback automático a `qwen2.5:3b`) para extraer los hechos clave
        del párrafo en 3 o 4 viñetas telegráficas sin conectores ni adornos retóricos, provocando
        el Olvido Sintáctico antes del Paso B.
        """
        t0 = time.perf_counter()
        distill_model = cls.resolve_distillation_model(engine_info)
        distill_engine = {**engine_info, "model": distill_model}

        terms_req = (
            f"\nConserva obligatoriamente estos términos técnicos, nombres y cifras exactos: {', '.join(critical_terms)}."
            if critical_terms
            else ""
        )
        sys_distill = (
            "Eres un extractor telegráfico de hechos científicos y técnicos. "
            "Extrae únicamente los hechos clave del párrafo en 3 o 4 viñetas telegráficas cortas (iniciando con '- '). "
            "Elimina por completo conectores de relleno, adjetivos grandilocuentes y giros retóricos."
            f"{terms_req}"
        )
        usr_distill = f"Extrae de 3 a 4 viñetas telegráficas de hechos puros:\n{paragraph_text}"
        distill_profile = {"temperature": 0.25, "top_p": 0.85, "repeat_penalty": 1.08}

        raw_bullets_out, u_info = cls._call_model_candidate(
            engine_info=distill_engine,
            system_prompt=sys_distill,
            user_prompt=usr_distill,
            sampling_profile=distill_profile,
        )

        parsed_bullets = []
        if raw_bullets_out:
            # Separar viñetas por guiones o puntos
            cand_lines = re.split(r"(?:\n+|(?<=[.!?])\s+-\s+|^\s*-\s+|\s+•\s+)", raw_bullets_out)
            for ln in cand_lines:
                c_ln = ln.strip(" -*•\t\r\n")
                if len(c_ln.split()) >= 3:
                    parsed_bullets.append(c_ln)

        # Si faltó algún término crítico y el motor está online, reintentar 1 vez o reparar en Python
        joined_check = " ".join(parsed_bullets).lower()
        missing_initial = [t for t in critical_terms if t.lower() not in joined_check]
        retried = False
        if missing_initial and engine_info.get("level") in (1, 2) and raw_bullets_out:
            retried = True
            retry_usr = (
                f"{usr_distill}\n\nATENCIÓN: En tu extracción anterior omitiste estos términos técnicos obligatorios: "
                f"{', '.join(missing_initial)}. Incorpóralos literalmente en las 3 o 4 viñetas."
            )
            retry_out, retry_u = cls._call_model_candidate(
                engine_info=distill_engine,
                system_prompt=sys_distill,
                user_prompt=retry_usr,
                sampling_profile=distill_profile,
            )
            if retry_u and u_info:
                u_info["prompt_tokens"] += retry_u.get("prompt_tokens", 0)
                u_info["completion_tokens"] += retry_u.get("completion_tokens", 0)
                u_info["total_tokens"] += retry_u.get("total_tokens", 0)
            if retry_out:
                retry_lines = [
                    ln.strip(" -*•\t\r\n")
                    for ln in re.split(r"(?:\n+|(?<=[.!?])\s+-\s+|^\s*-\s+|\s+•\s+)", retry_out)
                    if len(ln.strip(" -*•\t\r\n").split()) >= 3
                ]
                if retry_lines:
                    parsed_bullets = retry_lines

        if len(parsed_bullets) < 2:
            parsed_bullets = cls._deterministic_telegraphic_distillation(paragraph_text, critical_terms)

        elapsed_distill = round(time.perf_counter() - t0, 2)
        cov_res = cls.validate_and_repair_bullet_coverage(
            bullets_list=parsed_bullets,
            original_paragraph=paragraph_text,
            critical_terms=critical_terms,
            para_idx=para_idx,
            text_type=text_type,
            elapsed_sec=elapsed_distill,
        )
        return {
            **cov_res,
            "distillation_model_used": distill_model,
            "retried_extraction": retried,
            "token_usage": u_info,
            "distillation_seconds": elapsed_distill,
        }

    # =========================================================================
    # MÓDULO 1 (PASO B) & MÓDULO 3: NARRACIÓN HUMANA DESDE VIÑETAS (OLVIDO SINTÁCTICO)
    # =========================================================================
    @classmethod
    def build_narration_prompts_from_bullets(
        cls,
        validated_bullets_text: str,
        dynamic_rules_bundle: dict,
        few_shot_examples: list[str],
        sampling_profile: dict,
        technical_glossary: list[str] | None = None,
        target_word_count: int = 45,
        pass_number: int = 1,
        copied_phrases_to_avoid: list[str] | None = None,
    ) -> tuple[str, str]:
        """
        Módulo 1 (Paso B — Narración Humana con Olvido Sintáctico) y Módulo 3 (Rol Preventivo):
        - El modelo `qwen2.5:3b` redacta el párrafo desde cero viendo ÚNICAMENTE las viñetas validadas
          (NUNCA recibe el párrafo original de ChatGPT).
        - Pasa explícitamente el glosario científico/técnico como palabras inalterables.
        - Inyecta el bloque preventivo de `config/patrones_ia.json` (Familia A, B y C).
        """
        pos_lines = "\n".join(f"+ {r.get('rule', '')}" for r in dynamic_rules_bundle.get("positive_rules", [])[:3])
        neg_lines = "\n".join(f"- {r.get('rule', '')}" for r in dynamic_rules_bundle.get("negative_rules", [])[:3])
        sbx_rule = dynamic_rules_bundle.get("sandbox_rule")
        sbx_line = f"\nREGLA EXPERIMENTAL SANDBOX A/B:\n* {sbx_rule.get('rule', '')}" if sbx_rule else ""

        examples_block = ""
        if few_shot_examples:
            ex_lines = "\n".join(f"Ejemplo Humano #{i+1}: «{ex}»" for i, ex in enumerate(few_shot_examples))
            examples_block = (
                "\nEJEMPLOS HUMANOS REALES VALIDADOS (Imita su fluidez, vocabulario cotidiano y variación de longitud):\n"
                f"{ex_lines}\n"
            )

        glossary_line = ""
        if technical_glossary:
            glossary_line = (
                "\nGLOSARIO TÉCNICO Y ENTIDADES INALTERABLES (PROHIBIDO DEFORMAR O CAMBIAR POR SINÓNIMOS): "
                f"{', '.join(technical_glossary)}. "
                "Usa estos términos exactamente como están escritos (por ejemplo, nunca conviertas "
                "«electrones de valencia» en «electrones valiosos»).\n"
            )

        preventive_block = LearningManager.get_preventive_prompt_block()
        min_w = max(12, int(round(target_word_count * 0.80)))
        max_w = max(22, int(round(target_word_count * 1.25)))

        system_prompt = (
            "Eres un redactor humano experto en español cotidiano, directo y natural. "
            "Tu misión es redactar un único párrafo fluido desde cero a partir de las viñetas de hechos, "
            f"con una extensión aproximada de {min_w} a {max_w} palabras.\n\n"
            f"{preventive_block}\n"
            f"{glossary_line}\n"
            "LOTE DE REGLAS 3 POSITIVAS + 3 NEGATIVAS:\n"
            f"{pos_lines}\n"
            f"{neg_lines}"
            f"{sbx_line}"
            f"{examples_block}\n"
            "Entrega únicamente el párrafo redactado en texto corrido (sin viñetas, sin asteriscos *, sin listas y sin saludos)."
        )

        structural_mission = sampling_profile.get(
            "structural_mission",
            sampling_profile.get("focus_hint", "Explica los hechos con vocabulario cotidiano claro."),
        )
        avoid_note = ""
        if copied_phrases_to_avoid:
            avoid_note = f" (Prohibido usar estas frases: {', '.join(f'«{c}»' for c in copied_phrases_to_avoid[:3])})"
        if pass_number >= 2:
            structural_mission += " Combina una oración muy breve (5 a 8 palabras) con otra desarrollada (16 a 24 palabras)."

        user_prompt = (
            f"{structural_mission}{avoid_note}\n\n"
            "HECHOS DESTILADOS EN VIÑETAS (Redacta el párrafo fluido únicamente a partir de estos puntos):\n"
            f"{validated_bullets_text}"
        )
        return system_prompt, user_prompt

    # =========================================================================
    # CACHÉ DE PROMPT (KV CACHE) + ENFOQUES ESTRUCTURALES (A / B / C / D / E)
    # =========================================================================
    @classmethod
    def build_kv_cached_prompts(
        cls,
        variable_paragraph: str,
        dynamic_rules_bundle: dict,
        few_shot_examples: list[str],
        sampling_profile: dict,
        protected_words: list[str] | None = None,
        pass_number: int = 1,
        copied_phrases_to_avoid: list[str] | None = None,
    ) -> tuple[str, str]:
        """
        Coloca siempre al inicio las instrucciones fijas, el lote 3+3 y los ejemplos humanos reales
        (KV Cache), y asigna a cada candidata su misión estructural específica:
        - Candidata A (Directa): Oraciones cortas y contundentes (máx. 10–12 palabras).
        - Candidata B (Reorganizada): Invierte el orden lógico (consecuencia antes que causa).
        - Candidata C (Perspectiva): Cambia el enfoque gramatical o sujeto de la acción en voz activa.
        """
        pos_lines = "\n".join(f"+ {r.get('rule', '')}" for r in dynamic_rules_bundle.get("positive_rules", [])[:3])
        neg_lines = "\n".join(f"- {r.get('rule', '')}" for r in dynamic_rules_bundle.get("negative_rules", [])[:3])
        sbx_rule = dynamic_rules_bundle.get("sandbox_rule")
        sbx_line = f"\nREGLA EXPERIMENTAL SANDBOX A/B:\n* {sbx_rule.get('rule', '')}" if sbx_rule else ""

        examples_block = ""
        if few_shot_examples:
            ex_lines = "\n".join(f"Ejemplo Humano #{i+1}: «{ex}»" for i, ex in enumerate(few_shot_examples))
            examples_block = (
                "\nEJEMPLOS HUMANOS REALES VALIDADOS (Imita su fluidez, vocabulario cotidiano y variación de longitud):\n"
                f"{ex_lines}\n"
            )

        lock_line = ""
        if protected_words:
            lock_line = f"\nCONSERVA INTACTOS ESTOS TÉRMINOS Y NOMBRES PROPIOS: {', '.join(protected_words)}."

        system_prompt = (
            "Eres un redactor humano experto en español cotidiano y claro. "
            "Tu misión es reescribir el micro-bloque final con tus propias palabras manteniendo entre el 75% y 130% "
            "de su extensión original y conservando todos los nombres propios, fechas, cifras y conceptos clave.\n\n"
            "LOTE DE REGLAS 3 POSITIVAS + 3 NEGATIVAS:\n"
            f"{pos_lines}\n"
            f"{neg_lines}"
            f"{sbx_line}"
            f"{examples_block}"
            f"{lock_line}\n"
            "Entrega únicamente el bloque reescrito en texto plano (sin asteriscos *, sin listas y sin saludos)."
        )

        structural_mission = sampling_profile.get(
            "structural_mission",
            sampling_profile.get("focus_hint", "Explica las ideas con vocabulario cotidiano claro."),
        )
        avoid_note = ""
        if copied_phrases_to_avoid:
            avoid_note = f" (No repitas literalmente: {', '.join(f'«{c}»' for c in copied_phrases_to_avoid[:3])})"
        if pass_number >= 2:
            structural_mission += " Varía la longitud entre oraciones para que ninguna terna seguida tenga tamaño parecido."

        user_prompt = (
            f"{structural_mission}{avoid_note}\n\n"
            f"MICRO-BLOQUE A REESCRIBIR:\n{variable_paragraph}"
        )
        return system_prompt, user_prompt

    @classmethod
    def _call_model_candidate(
        cls,
        engine_info: dict,
        system_prompt: str,
        user_prompt: str,
        sampling_profile: dict,
    ) -> tuple[str | None, dict | None]:
        temp = float(sampling_profile.get("temperature", 0.78))
        rep_pen = float(sampling_profile.get("repeat_penalty", 1.15))
        top_p = float(sampling_profile.get("top_p", 0.90))

        if engine_info["level"] == 1:
            ollama_opts = {
                "num_ctx": cls.OLLAMA_NUM_CTX,
                "temperature": round(temp, 3),
                "top_p": round(top_p, 3),
                "repeat_penalty": round(rep_pen, 3),
                "num_predict": max(110, int(len(user_prompt.split()) * 1.8) + 45),
            }
            if sampling_profile.get("min_p") is not None:
                ollama_opts["min_p"] = round(float(sampling_profile["min_p"]), 3)
            payload = {
                "model": engine_info["model"],
                "system": system_prompt,
                "prompt": user_prompt,
                "stream": False,
                "keep_alive": cls.OLLAMA_KEEP_ALIVE,
                "options": ollama_opts,
            }
            try:
                with cls._OLLAMA_SEMAPHORE:
                    resp = cls._get_http_session().post(
                        f"{cls.OLLAMA_URL}/api/generate",
                        json=payload,
                        timeout=cls.OLLAMA_HTTP_TIMEOUT,
                    )
                if resp.status_code == 200:
                    data = resp.json()
                    out = data.get("response", "").strip().strip("\"'«»")
                    out = re.sub(r"\s*\n+\s*", " ", out).strip()
                    p_tokens = int(data.get("prompt_eval_count") or cls.estimate_tokens(system_prompt + "\n" + user_prompt))
                    c_tokens = int(data.get("eval_count") or cls.estimate_tokens(out))
                    usage = {
                        "prompt_tokens": p_tokens,
                        "completion_tokens": c_tokens,
                        "total_tokens": p_tokens + c_tokens,
                        "source": "ollama",
                    }
                    if len(out.split()) >= 4:
                        return out, usage
                    cls._log_engine_error("_call_model_candidate", f"Respuesta vacía o muy corta ({len(out.split())} pal.)")
                else:
                    cls._log_engine_error("_call_model_candidate", f"HTTP {resp.status_code}: {resp.text[:140]}")
            except Exception as exc:
                cls._log_engine_error("_call_model_candidate", exc)
            return None, None

        elif engine_info["level"] == 2 and cls.API_KEY and cls.API_URL:
            headers = {"Authorization": f"Bearer {cls.API_KEY}", "Content-Type": "application/json"}
            payload = {
                "model": cls.CLOUD_MODEL,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": round(temp, 3),
                "top_p": round(top_p, 3),
            }
            try:
                resp = requests.post(cls.API_URL, headers=headers, json=payload, timeout=20)
                if resp.status_code == 200:
                    data = resp.json()
                    out = data["choices"][0]["message"]["content"].strip()
                    out = re.sub(r"\s*\n+\s*", " ", out).strip()
                    u = data.get("usage", {})
                    p_tok = int(u.get("prompt_tokens") or cls.estimate_tokens(system_prompt + "\n" + user_prompt))
                    c_tok = int(u.get("completion_tokens") or cls.estimate_tokens(out))
                    return out, {
                        "prompt_tokens": p_tok,
                        "completion_tokens": c_tok,
                        "total_tokens": p_tok + c_tok,
                        "source": "cloud",
                    }
            except Exception:
                pass
            return None, None

        elif engine_info["level"] == 3:
            out = EmbeddedGGUFConnector.generate(
                system_prompt,
                user_prompt,
                temperature=temp,
                top_p=top_p,
                repeat_penalty=rep_pen,
            )
            if out:
                p_tok = cls.estimate_tokens(system_prompt + "\n" + user_prompt)
                c_tok = cls.estimate_tokens(out)
                return out, {
                    "prompt_tokens": p_tok,
                    "completion_tokens": c_tok,
                    "total_tokens": p_tok + c_tok,
                    "source": "gguf",
                }
        return None, None

    # =========================================================================
    # PASO 3: EXTRACCIÓN AUTOMÁTICA DE TÉRMINOS TÉCNICOS (>3 SÍLABAS REPETIDOS + QUÍMICOS/NÚMEROS)
    # =========================================================================
    NON_NOUN_POLYSYLLABIC_EXCLUDE = {
        "asimismo", "igualmente", "actualmente", "anteriormente", "posteriormente",
        "finalmente", "generalmente", "especialmente", "principalmente", "recientemente",
        "completamente", "directamente", "exactamente", "practicamente", "prácticamente",
        "lamentablemente", "afortunadamente", "evidentemente", "indudablemente",
        "importante", "importantes", "fundamental", "fundamentales", "diferente", "diferentes",
        "diferenciando", "destacando", "permitiendo", "garantizando", "fomentando",
        "impulsando", "facilitando", "asegurando", "promoviendo", "estableciendo",
        "convirtiendo", "utilizando", "considerando", "representa", "representan",
    }

    @classmethod
    def contar_silabas_es(cls, palabra: str) -> int:
        """
        Cuenta el número de sílabas en español para detectar sustantivos de más de 3 sílabas:
        Agrupa núcleos vocálicos y separa hiatos (dos vocales fuertes a/e/o o vocal débil acentuada í/ú).
        """
        w = re.sub(r"[^a-záéíóúüñ]", "", (palabra or "").lower())
        if not w:
            return 0
        # Eliminar 'u' muda en que/qui/gue/gui
        w = re.sub(r"([qg])u([eiéí])", r"\1\2", w)
        strong = set("aeoáéóíú")
        syllables = 0
        prev_was_vowel = False
        prev_char = ""
        for ch in w:
            if ch in "aeiouáéíóúü":
                if not prev_was_vowel:
                    syllables += 1
                else:
                    # Hiato si ambas son vocales fuertes (o débil acentuada í/ú) o iguales
                    if (ch in strong and prev_char in strong) or (ch == prev_char):
                        syllables += 1
                prev_was_vowel = True
                prev_char = ch
            else:
                prev_was_vowel = False
                prev_char = ch
        return max(1, syllables)

    @classmethod
    def extraer_terminos_tecnicos(
        cls,
        parrafo_original: str,
        glosario_usuario: list[str] | str | None = None,
    ) -> list[str]:
        """
        Paso 3 — Agregar la extracción automática de términos técnicos antes de llamar a `destilacion`:
        Analiza el párrafo original y construye la lista `{terminos_tecnicos}` bajo dos criterios exactos:
        1) Sustantivos de más de tres sílabas (> 3 sílabas) que aparezcan más de una vez (>= 2) en el párrafo.
        2) Cualquier palabra que contenga números o símbolos químicos o científicos como CO2, H2O, ATP o similares.
        También incorpora términos técnicos compuestos y el glosario del usuario si se especificó.
        """
        texto_limpio = TextPostProcessor.strip_markdown_clean(parrafo_original or "", keep_bullets=False)
        if not texto_limpio:
            return cls.parse_protected_words(glosario_usuario)

        terminos: list[str] = []
        seen_low: set[str] = set()

        def _push(t: str):
            tc = re.sub(r"\s+", " ", (t or "")).strip(" .,;:()\"'«»[]!?¿¡")
            if len(tc) < 2:
                return
            low = tc.lower()
            if low not in seen_low and low not in cls.STOP_COMPOUND_PHRASES:
                seen_low.add(low)
                terminos.append(tc)

        # 0. Glosario explícito del usuario
        for uw in cls.parse_protected_words(glosario_usuario):
            _push(uw)

        # Criterio 1: Sustantivos de más de tres sílabas (> 3 sílabas) que aparezcan más de una vez en el párrafo
        raw_words = re.findall(r"\b[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]{5,}\b", texto_limpio)
        freq_map: dict[str, int] = {}
        surface_map: dict[str, str] = {}
        for rw in raw_words:
            w_low = rw.lower()
            if w_low in TextPostProcessor.STOPWORDS_ES or w_low in cls.NON_NOUN_POLYSYLLABIC_EXCLUDE:
                continue
            if w_low.endswith("mente") or w_low.endswith(("ando", "iendo", "yendo")):
                continue
            freq_map[w_low] = freq_map.get(w_low, 0) + 1
            if w_low not in surface_map:
                surface_map[w_low] = rw

        for w_low, count in freq_map.items():
            if count > 1 and cls.contar_silabas_es(w_low) > 3:
                _push(surface_map[w_low])

        # Criterio 2: Cualquier palabra que contenga números o símbolos químicos/científicos como CO2, H2O, ATP o similares
        for token in re.findall(r"\b[A-Za-zÁÉÍÓÚÑáéíóúñ0-9]+(?:[-.,][A-Za-z0-9%]+)*%?", texto_limpio):
            tok_clean = token.strip(".,;:()\"'«»[]")
            if not tok_clean:
                continue
            # Palabras alfanuméricas o fórmulas químicas con dígitos (ej. CO2, H2O, CH4, O2, H2SO4, 98.5%, 5G)
            if re.search(r"\d", tok_clean):
                _push(tok_clean)
            # Siglas científicas / químicas en mayúsculas (ej. ATP, ADN, ARN, NADH, OMS, PIB, GPU, CPU, pH)
            elif re.match(r"^(?:[A-ZÁÉÍÓÚÑ]{2,8}|pH|NaCl|Fe|Cu|Zn|Ca|Mg|K|Na)$", tok_clean):
                _push(tok_clean)

        # Incorporar compuestos científicos críticos tipo "<sustantivo> de <sustantivo>" (ej. "electrones de valencia", "dióxido de carbono")
        for cm in re.findall(
            r"\b([a-záéíóúüñ]{4,18}(?:es|os|as|ón|ia|ma|mo|do|to|ad|or|id)\s+de\s+[a-záéíóúüñ]{4,18})\b",
            texto_limpio,
            flags=re.IGNORECASE,
        ):
            head_w = cm.split()[0].lower()
            tail_w = cm.split()[-1].lower()
            if head_w not in {
                "importancia", "objetivo", "capacidad", "necesidad", "posibilidad", "cantidad",
                "mayoría", "conjunto", "serie", "través", "dentro", "fuera", "antes", "después",
                "implementación", "adopción", "manera", "forma",
            } and tail_w not in {"ellas", "ellos", "estos", "estas", "todos", "todas", "hoy", "ayer"}:
                _push(cm)

        # Bloque 3.12: Incorporar citas académicas APA/IEEE ((Autor, 2024), (Autor et al., 2023), [1])
        for cit in TextPostProcessor.extract_academic_citations(parrafo_original or ""):
            if cit.lower() not in seen_low:
                seen_low.add(cit.lower())
                terminos.append(cit)

        return terminos

    # =========================================================================
    # PUNTO 1, PUNTO 4 Y PUNTO 8: DOBLE FILTRO DE CLICHÉS, MEMORIA DE TRANSICIÓN Y ROTACIÓN DE APERTURAS
    # =========================================================================
    # Blindaje total anti-fugas: instrucciones puras sin etiquetas técnicas ni numeradas
    ROTATING_OPENING_DIRECTIVES = {
        0: "Empieza directamente con un hecho o dato concreto.",
        1: "Empieza con un contexto temporal o causal breve.",
        2: "Empieza con un sujeto concreto en voz activa distinto al del párrafo anterior.",
        3: "Empieza con un contraste o matiz práctico directo.",
    }

    @classmethod
    def get_rotating_opening_directive(cls, para_idx: int = 0) -> str:
        """
        Punto 8 — Rotación forzada de aperturas de párrafo según `para_idx % 4`:
        - 0: Abre con un hecho o dato concreto directo.
        - 1: Abre con contexto temporal o causal breve.
        - 2: Abre con un sujeto concreto en voz activa distinto al del párrafo anterior.
        - 3: Abre con un contraste o matiz práctico.
        """
        return cls.ROTATING_OPENING_DIRECTIVES.get(int(para_idx) % 4, cls.ROTATING_OPENING_DIRECTIVES[0])

    @classmethod
    def extract_transition_context(cls, prev_paragraph: str | None) -> tuple[str, str]:
        """
        Memoria de transición entre párrafos:
        Extrae las primeras 3 palabras (`inicio_anterior`) y las últimas 2 oraciones (`cierre_anterior`)
        del párrafo N-1 ya aprobado para evitar aperturas repetidas y re-explicación de hechos ya cubiertos.
        """
        clean_prev = TextPostProcessor.strip_markdown_clean(prev_paragraph or "", keep_bullets=False)
        clean_prev = clean_prev.replace("[NO HUMANIZADO - FALLO DE MOTOR]", "").strip()
        if not clean_prev:
            return "", ""
        words = clean_prev.split()
        inicio_anterior = " ".join(words[:3]).strip(".,;:")
        sents = StrictAdversarialAuditor.split_sentences(clean_prev)
        last_two = " ".join(sents[-2:]) if len(sents) >= 2 else (sents[-1] if sents else clean_prev)
        cierre_anterior = last_two[:260].strip()
        return inicio_anterior, cierre_anterior

    @classmethod
    def clean_ai_cliches_and_banned(
        cls,
        texto: str,
        banned_phrases: list[str] | None = None,
        protected_terms: list[str] | None = None,
    ) -> str:
        """
        Punto 1 — Doble filtro de palabras y clichés prohibidos (Entrada y Salida):
        Elimina o neutraliza muletillas de IA, cierres cliché y `banned_custom_phrases` de
        `config/learning_data.json` respetando `COMMON_THEMATIC_NOUNS_WHITELIST` y términos técnicos.
        """
        if banned_phrases is None:
            try:
                banned_phrases = LearningManager.load_data().get("banned_custom_phrases", [])
            except Exception:
                banned_phrases = []
        return TextPostProcessor.clean_ai_cliches_and_banned(
            texto=texto,
            banned_phrases=banned_phrases,
            thematic_whitelist=LearningManager.COMMON_THEMATIC_NOUNS_WHITELIST,
            protected_terms=protected_terms,
        )

    # =========================================================================
    # PASO 1: TRES FUNCIONES INDEPENDIENTES SIN ESTADO COMPARTIDO
    # (destilacion, narracion_A, narracion_B)
    # =========================================================================
    @classmethod
    def destilacion(cls, parrafo_original: str, engine_info: dict | None = None) -> str:
        """
        Paso 1.1 — `destilacion(parrafo_original, engine_info=None)`:
        Función independiente sin estado compartido.
        - Recibe `engine_info` opcional para evitar llamadas repetidas a `/api/tags`.
        - Ejecuta el filtro `clean_ai_cliches_and_banned` AL INICIO (Punto 1.1) y limpia símbolos Markdown
          (*, **, #, viñetas y prefijos de chat) ANTES de llamar a Ollama.
        - Si Ollama falla o da timeout, reintenta automáticamente 1 vez (Punto 3).
        - Limpia símbolos Markdown (*, **, #, prefijos de chat) DESPUÉS de llamar a Ollama
          y devuelve únicamente las viñetas limpias.
        """
        parrafo_limpio = TextPostProcessor.strip_markdown_clean(parrafo_original or "", keep_bullets=False)
        if not parrafo_limpio:
            return ""
        auto_terms = cls.extraer_terminos_tecnicos(parrafo_limpio)
        parrafo_limpio = cls.clean_ai_cliches_and_banned(parrafo_limpio, protected_terms=auto_terms)

        prompt_destilacion = (
            "Lee este texto y extrae solo los datos importantes.\n"
            "Escríbelos como lista de viñetas muy cortas y simples.\n"
            "Sin conectores, sin adornos, sin opiniones.\n"
            "Solo los hechos en el orden que quieras.\n\n"
            "Texto:\n"
            f"{parrafo_limpio}"
        )

        if engine_info is None:
            engine_info = cls.detect_active_engine()
        distill_model = cls.resolve_distillation_model(engine_info)
        distill_engine = {**engine_info, "model": distill_model}
        distill_profile = {"temperature": 0.25, "top_p": 0.85, "repeat_penalty": 1.08}

        raw_out = None
        if distill_engine.get("level") == 1:
            payload = {
                "model": distill_engine["model"],
                "prompt": prompt_destilacion,
                "stream": False,
                "keep_alive": cls.OLLAMA_KEEP_ALIVE,
                "options": {
                    "num_ctx": cls.OLLAMA_NUM_CTX,
                    "temperature": 0.25,
                    "top_p": 0.85,
                    "repeat_penalty": 1.08,
                    "num_predict": max(110, int(len(parrafo_limpio.split()) * 1.6) + 40),
                },
            }
            for _attempt in range(2):
                try:
                    with cls._OLLAMA_SEMAPHORE:
                        resp = cls._get_http_session().post(
                            f"{cls.OLLAMA_URL}/api/generate",
                            json=payload,
                            timeout=cls.OLLAMA_HTTP_TIMEOUT,
                        )
                    if resp.status_code == 200:
                        raw_out = (resp.json().get("response") or "").strip()
                        if raw_out and len(raw_out.split()) >= 3:
                            break
                        cls._log_engine_error("destilacion", "Respuesta vacía o muy corta en destilación")
                    else:
                        cls._log_engine_error("destilacion", f"HTTP {resp.status_code}: {resp.text[:140]}")
                except Exception as exc:
                    cls._log_engine_error("destilacion", exc)
                    raw_out = None
        else:
            for _attempt in range(2):
                raw_out, _ = cls._call_model_candidate(
                    engine_info=distill_engine,
                    system_prompt="",
                    user_prompt=prompt_destilacion,
                    sampling_profile=distill_profile,
                )
                if raw_out and len(raw_out.split()) >= 3:
                    break

        if raw_out and len(raw_out.split()) >= 3:
            vinetas_limpias = TextPostProcessor.strip_markdown_clean(raw_out, keep_bullets=True)
            if vinetas_limpias:
                return vinetas_limpias

        # Fallback determinista limpio si Ollama está offline
        fallback_bullets = cls._deterministic_telegraphic_distillation(parrafo_limpio, auto_terms)
        return TextPostProcessor.strip_markdown_clean("\n".join(f"- {b}" for b in fallback_bullets), keep_bullets=True)

    @classmethod
    def _enforce_citation_and_sentence_length_safety(
        cls,
        candidate_text: str,
        original_paragraph: str,
        citation_map: dict[str, str] | None = None,
        academic_citations: list[str] | None = None,
    ) -> str:
        """
        Bloque 3 (Puntos 7 y 12):
        1. Restaura cualquier token [[CIT_k]] y verifica que el 100% de las citas académicas APA/IEEE
           ((Autor, 2024), (Autor et al., 2023), [1]) del párrafo original sigan intactas.
        2. Si alguna oración individual supera las 30 palabras (oración interminable), la divide
           limpiamente en un límite clausal natural (coma o conjunción intermedia) en 2 oraciones fluidas.
        """
        if not candidate_text:
            return candidate_text
        out = TextPostProcessor.restore_academic_citations(candidate_text, citation_map or {})
        cits = academic_citations if academic_citations is not None else TextPostProcessor.extract_academic_citations(original_paragraph or "")
        for cit in cits:
            if cit not in out:
                out_str = out.rstrip()
                if out_str.endswith((".", "!", "?")):
                    punct = out_str[-1]
                    out = f"{out_str[:-1].rstrip()} {cit}{punct}"
                else:
                    out = f"{out_str} {cit}."

        # Verificar si alguna oración supera 30 palabras y dividirla de forma segura con spaCy/NLPGuard
        # (PROHIBIDO cortar antes de pronombres relativos o subordinantes: Donde, Que, Cual, Quienes, Cuyo, Pero, Aunque, Porque)
        out, _ = SpacyNLPGuard.safe_split_long_sentences(out, max_words=30)
        out, _ = SpacyNLPGuard.repair_broken_subordinate_periods(out)
        return out.strip()

    @staticmethod
    def _detect_closing_or_long_enumeration(paragraph_text: str, is_last_paragraph: bool = False) -> bool:
        """
        Detecta si un párrafo es el último del texto o si combina una enumeración larga
        (3+ elementos separados por comas) con tono conclusivo, para activar reescritura profunda.
        """
        if is_last_paragraph:
            return True
        txt = (paragraph_text or "").strip()
        if not txt:
            return False
        low = txt.lower()
        has_long_enum = (
            txt.count(",") >= 3
            or bool(re.search(r"[^.,;:]{3,},\s+[^.,;:]{3,},\s+[^.,;:]{3,}(?:,\s*|\s+y\s+)[^.,;:]{3,}", txt))
        )
        conclusive_markers = (
            "en conclusión", "en resumen", "por lo tanto", "en definitiva", "finalmente",
            "en síntesis", "así pues", "de este modo", "por esta razón", "por todo ello",
            "en suma", "en última instancia", "adquiere una relevancia", "resulta fundamental",
            "es esencial", "juega un papel", "desempeña un papel", "se vuelve indispensable",
            "representa un paso", "permite consolidar", "constituye la base",
        )
        has_conclusive_tone = any(m in low for m in conclusive_markers)
        return bool(has_long_enum and has_conclusive_tone)

    @staticmethod
    def _translate_failures_to_style_instructions(
        previous_judge_failures: list[str] | None,
        skill_mode: str = "Estándar Natural",
        original_is_third_person: bool = False,
        needs_deep_closing_restructure: bool = False,
        used_openings: list[str] | None = None,
    ) -> str:
        """
        Blindaje anti-fugas del Juez (Capa 1) + Candado de Persona Gramatical + Reescritura Profunda de Cierres:
        Traduce cualquier diagnóstico interno a instrucciones cortas y positivas de estilo para el
        bloque `system_prompt`. NUNCA menciona al "juez", "rechazó", "penalización", "error" ni
        copia textos literales de diagnóstico para impedir que el modelo los filtre en el párrafo.
        """
        parts = [
            "Eres un redactor experto en español natural. "
            "PROHIBIDO mencionar al juez, correcciones, errores o instrucciones dentro del párrafo; "
            "escribe únicamente el contenido del tema en texto corrido."
        ]

        mod_low = str(skill_mode or "").strip().lower()
        is_locked_mod = (
            mod_low in ("estandar", "estándar", "estándar natural", "academico", "académico", "académico / explicativo")
            or "estándar" in mod_low
            or "estandar" in mod_low
            or "académic" in mod_low
            or "academic" in mod_low
        )
        if is_locked_mod and original_is_third_person:
            parts.append(
                "CANDADO DE PERSONA GRAMATICAL: El párrafo original está escrito en tercera persona o forma impersonal. "
                "Queda ESTRICTAMENTE PROHIBIDO cambiar a primera persona: nunca uses 'me preocupa', 'me parece', "
                "'creo que', 'pienso que', 'en mi opinión', 'personalmente', 'yo' ni 'nosotros'; mantén siempre tercera persona o forma impersonal."
            )

        if needs_deep_closing_restructure:
            parts.append(
                "REESTRUCTURACIÓN PROFUNDA DE CIERRE/ENUMERACIÓN: Este párrafo es un cierre o contiene una enumeración larga con tono conclusivo. "
                "No te limites a cambiar sinónimos: reorganiza por completo el orden de las oraciones, desarma la enumeración rígida en ideas naturales "
                "con ritmo variado y evita remates grandilocuentes o formularios."
            )

        if previous_judge_failures:
            joined = " ".join(str(x or "").lower() for x in previous_judge_failures)
            tips: list[str] = []
            if any(k in joined for k in ("1ª persona", "primera persona", "fuga de 1")):
                tips.append("Elimina por completo cualquier expresión en primera persona ('me preocupa', 'creo que', 'en mi opinión', 'nosotros') y redacta en tercera persona o forma impersonal.")
            if any(k in joined for k in ("larga", "interminable", "30", "ritmo", "uniforme", "burstiness", "hamburguesa")):
                tips.append("Divide en oraciones más cortas alternando una frase de 6 a 9 palabras con otra de 15 a 22 palabras; ninguna frase puede superar las 26 palabras.")
            if any(k in joined for k in ("gerundio", "-ando", "-iendo")):
                tips.append("Usa sujeto concreto y verbo conjugado en voz activa; evita gerundios al principio de frase o después de coma.")
            if any(k in joined for k in ("conector", "clich", "capa 3", "trigram", "calco", "muletilla", "robót")):
                tips.append("Emplea vocabulario cotidiano y directo sin conectores formales ni cierres grandilocuentes.")
            if any(k in joined for k in ("similitud", "copia", "repetic", "inicio")):
                tips.append("Reorganiza las ideas con palabras completamente distintas y evita repetir el mismo inicio entre frases.")
            if not tips:
                tips.append("Divide en oraciones más cortas, varía el ritmo entre frases y usa un tono cotidiano directo.")
            parts.append(f"Estilo requerido: {' '.join(tips[:2])}")

        return " ".join(parts)

    @staticmethod
    def _build_human_style_reference_block(
        skill_mode: str,
        framing: str,
        para_idx: int,
        max_count: int = 1,
    ) -> tuple[str, list[str]]:
        """
        Recupera 1–2 ejemplos humanos curados de la modalidad activa (rotándolos por `para_idx`
        y priorizando coincidencia con `framing`) y construye un bloque compacto anti-contaminación.
        """
        refs = LearningManager.get_human_reference_examples_for_modality(
            modality=skill_mode,
            framing=framing,
            para_idx=para_idx,
            max_count=max_count,
        )
        if not refs:
            return "", []
        ref_texts = [str(r.get("text", "")).strip() for r in refs if str(r.get("text", "")).strip()]
        if not ref_texts:
            return "", []
        lines = [
            "REFERENCIA DE ESTILO HUMANO (imita únicamente el ritmo, la variedad de longitud de oraciones y la naturalidad; "
            "PROHIBIDO copiar el tema, nombres o datos de esta referencia):"
        ]
        for idx_r, rt in enumerate(ref_texts, start=1):
            lines.append(f"[Ejemplo {idx_r}]: «{rt}»")
        return "\n" + "\n".join(lines) + "\n", ref_texts

    @classmethod
    def _is_lazy_copy_variant(cls, variant: dict, threshold: float = 72.0) -> bool:
        """
        v10.38: Devuelve True si la candidata copia >= 72.0% del texto original
        (sin alterar el valor de `ai_probability` mostrado al usuario).
        """
        if not isinstance(variant, dict):
            return False
        aud = variant.get("audit") if isinstance(variant.get("audit"), dict) else {}
        sim_pct = float(aud.get("copy_similarity_pct", variant.get("copy_similarity_pct", 0.0)) or 0.0)
        return sim_pct >= float(threshold)

    @classmethod
    def _variant_ranking_key(
        cls,
        v: dict,
        repeats_prev: bool = False,
        target_words: int = 0,
    ) -> tuple:
        """
        v10.38: Clave lexicográfica de `variants.sort()` para elegir entre `narracion_A` y `narracion_B`.
        Penaliza copias perezosas (`copy_similarity_pct >= 72.0%`) antes de desempatar por `ai_probability`,
        sin sumar `copy_penalty` al `% IA`.
        """
        aud = v.get("audit") if isinstance(v.get("audit"), dict) else {}
        integrity = v.get("integrity") if isinstance(v.get("integrity"), dict) else {}
        is_valid = bool(integrity.get("is_valid", True))
        return (
            1 if v.get("fallback_failed", False) else 0,
            1 if bool(aud.get("extreme_copy_literal", False)) else 0,
            1 if repeats_prev else 0,
            1 if v.get("coherence_vetoed", False) else 0,
            int(v.get("coherence_issues_count", 0) or 0),
            len(v.get("layer3_matches", []) or []),
            0 if is_valid else 1,
            1 if cls._is_lazy_copy_variant(v, threshold=72.0) else 0,
            float(v.get("ai_probability", 100.0)),
            -float(v.get("human_probability", 0.0)),
            abs(len(str(v.get("text", "")).split()) - int(target_words)),
        )

    @classmethod
    def narracion_A(
        cls,
        vinetas: str,
        terminos_tecnicos: list[str] | str,
        longitud_objetivo: int,
        engine_info: dict | None = None,
        inicio_anterior: str = "",
        cierre_anterior: str = "",
        para_idx: int = 0,
        allow_offline_fallback: bool = True,
        previous_judge_failures: list[str] | None = None,
        skill_mode: str = "Estándar Natural",
        original_is_third_person: bool = False,
        needs_deep_closing_restructure: bool = False,
        used_openings: list[str] | None = None,
        temperature_delta: float = 0.0,
    ) -> str:
        """
        Paso 1.2 + Puntos 1, 3, 4, 5 y 8 — `narracion_A(...)`:
        Función independiente sin estado compartido con encuadre oral/conversacional.
        - Abre con 'Datos clave sobre el tema:' y prohíbe explícitamente saludar, responder al usuario
          o decir 'sí, acabo de leer'.
        - Inyecta memoria de transición de 1 línea del párrafo anterior (Punto 4) y rotación forzada de
          apertura según `para_idx % 4` (Punto 8).
        - Si viene de un reintento del bucle <= 45% IA, inyecta el fallo exacto detectado por el Juez.
        - Reintenta 1 vez si Ollama falla (Punto 3).
        - Aplica reparación automática de gerundios de cola (Punto 5) y filtro final de clichés/prohibidas (Punto 1.2).
        """
        parrafo_orig_limpio = TextPostProcessor.strip_markdown_clean(vinetas or "", keep_bullets=False)
        if isinstance(terminos_tecnicos, list):
            terminos_lista = [str(t).strip() for t in terminos_tecnicos if str(t).strip()]
        else:
            terminos_str = str(terminos_tecnicos or "").strip() or "ninguno"
            terminos_lista = [t.strip() for t in terminos_str.split(",") if t.strip() and t.strip().lower() != "ninguno"]

        u_clean = [str(u).strip() for u in (used_openings or []) if str(u).strip()]
        used_openings_str = ", ".join(u_clean) if (para_idx > 0 and u_clean) else "ninguno"

        sys_style_prompt = cls._translate_failures_to_style_instructions(
            previous_judge_failures,
            skill_mode=skill_mode,
            original_is_third_person=original_is_third_person,
            needs_deep_closing_restructure=needs_deep_closing_restructure,
        )

        prompt_narracion_a = (
            "Texto original:\n"
            f"{parrafo_orig_limpio}\n\n"
            "Reescribe este párrafo en español natural y directo, cambiando el orden de las frases y usando tus propias palabras para que suene explicado por una persona. "
            "Conserva los mismos datos, cifras y siglas del texto original sin inventar significados ni agregar ejemplos nuevos. "
            f"Evita empezar igual que estos inicios ya usados: {used_openings_str}. "
            "Devuelve únicamente el párrafo en texto corrido."
        )

        if engine_info is None:
            engine_info = cls.detect_active_engine()
        # Plan A: muestreo en Ollama para narracion_A (temp base=0.70, tope seguro=0.90)
        temp_a = round(min(0.90, max(0.20, 0.70 + float(temperature_delta or 0.0))), 3)
        prof_a = {"temperature": temp_a, "min_p": 0.06, "top_p": 0.90, "repeat_penalty": 1.15}

        cand_raw, _ = cls._call_model_candidate(
            engine_info=engine_info,
            system_prompt=sys_style_prompt,
            user_prompt=prompt_narracion_a,
            sampling_profile=prof_a,
        )
        raw_out = cand_raw if (cand_raw and len(cand_raw.split()) >= 4) else None

        if not raw_out:
            if not allow_offline_fallback:
                return ""
            raw_out = parrafo_orig_limpio

        # Limpiador Regex + Reparación de gerundios de cola (Punto 5) + Filtro final de clichés/prohibidas (Punto 1.2)
        cleaned = TextPostProcessor.strip_markdown_clean(raw_out, keep_bullets=False)
        cleaned = TextPostProcessor.clean_format_and_punctuation(
            generated_text=cleaned,
            original_paragraph=cleaned,
            protected_words=terminos_lista,
        )["cleaned_text"]
        cleaned = TextPostProcessor.repair_tail_gerunds(cleaned)["text"]
        cleaned = cls.clean_ai_cliches_and_banned(cleaned, protected_terms=terminos_lista)
        cleaned = cls._repair_deformed_technical_terms(cleaned, terminos_lista)
        return TextPostProcessor.strip_markdown_clean(cleaned, keep_bullets=False)

    @classmethod
    def narracion_B(
        cls,
        vinetas: str,
        terminos_tecnicos: list[str] | str,
        longitud_objetivo: int,
        engine_info: dict | None = None,
        inicio_anterior: str = "",
        cierre_anterior: str = "",
        para_idx: int = 0,
        allow_offline_fallback: bool = True,
        previous_judge_failures: list[str] | None = None,
        skill_mode: str = "Estándar Natural",
        original_is_third_person: bool = False,
        needs_deep_closing_restructure: bool = False,
        used_openings: list[str] | None = None,
        temperature_delta: float = 0.0,
    ) -> str:
        """
        Paso 1.3 + Puntos 1, 3, 4, 5 y 8 — `narracion_B(...)`:
        Función independiente sin estado compartido con encuadre de nota técnica corta y directa.
        - Exige redactar un párrafo natural y fluido con conectores cotidianos y todos sus artículos
          (el, la, los, un, una) sin estilo telegrama.
        - Inyecta memoria de transición de 1 línea del párrafo anterior (Punto 4) y rotación forzada de
          apertura según `para_idx % 4` (Punto 8).
        - Si viene de un reintento del bucle <= 45% IA, inyecta el fallo exacto detectado por el Juez.
        - Reintenta 1 vez si Ollama falla (Punto 3).
        - Aplica reparación automática de gerundios de cola (Punto 5) y filtro final de clichés/prohibidas (Punto 1.2).
        """
        parrafo_orig_limpio = TextPostProcessor.strip_markdown_clean(vinetas or "", keep_bullets=False)
        if isinstance(terminos_tecnicos, list):
            terminos_lista = [str(t).strip() for t in terminos_tecnicos if str(t).strip()]
        else:
            terminos_str = str(terminos_tecnicos or "").strip() or "ninguno"
            terminos_lista = [t.strip() for t in terminos_str.split(",") if t.strip() and t.strip().lower() != "ninguno"]

        u_clean = [str(u).strip() for u in (used_openings or []) if str(u).strip()]
        used_openings_str = ", ".join(u_clean) if (para_idx > 0 and u_clean) else "ninguno"

        sys_style_prompt = cls._translate_failures_to_style_instructions(
            previous_judge_failures,
            skill_mode=skill_mode,
            original_is_third_person=original_is_third_person,
            needs_deep_closing_restructure=needs_deep_closing_restructure,
        )

        prompt_narracion_b = (
            "Texto original:\n"
            f"{parrafo_orig_limpio}\n\n"
            "Redacta de nuevo este párrafo con un estilo claro, ágil y distinto al original, variando la estructura de las oraciones. "
            "Mantén intactos todos los datos, números y siglas que aparecen en el texto sin añadir información externa ni explicar siglas por tu cuenta. "
            f"Evita empezar igual que estos inicios ya usados: {used_openings_str}. "
            "Devuelve únicamente el párrafo en texto corrido."
        )

        if engine_info is None:
            engine_info = cls.detect_active_engine()
        # Plan A: muestreo en Ollama para narracion_B (temp base=0.78, tope seguro=0.90)
        temp_b = round(min(0.90, max(0.20, 0.78 + float(temperature_delta or 0.0))), 3)
        prof_b = {"temperature": temp_b, "min_p": 0.08, "top_p": 0.90, "repeat_penalty": 1.20}

        cand_raw, _ = cls._call_model_candidate(
            engine_info=engine_info,
            system_prompt=sys_style_prompt,
            user_prompt=prompt_narracion_b,
            sampling_profile=prof_b,
        )
        raw_out = cand_raw if (cand_raw and len(cand_raw.split()) >= 4) else None

        if not raw_out:
            if not allow_offline_fallback:
                return ""
            raw_out = parrafo_orig_limpio

        # Limpiador Regex + Reparación de gerundios de cola (Punto 5) + Filtro final de clichés/prohibidas (Punto 1.2)
        cleaned = TextPostProcessor.strip_markdown_clean(raw_out, keep_bullets=False)
        cleaned = TextPostProcessor.clean_format_and_punctuation(
            generated_text=cleaned,
            original_paragraph=cleaned,
            protected_words=terminos_lista,
        )["cleaned_text"]
        cleaned = TextPostProcessor.repair_tail_gerunds(cleaned)["text"]
        cleaned = cls.clean_ai_cliches_and_banned(cleaned, protected_terms=terminos_lista)
        cleaned = cls._repair_deformed_technical_terms(cleaned, terminos_lista)
        return TextPostProcessor.strip_markdown_clean(cleaned, keep_bullets=False)

    # =========================================================================
    # PASO 2, PASO 4 Y PASO 9: ORDEN SECUENCIAL DE DESTILACIÓN + PARALELISMO A||B + TOLERANCIA A FALLOS
    # =========================================================================
    @classmethod
    def _generate_paragraph_variants_by_micro_blocks(
        cls,
        raw_paragraph: str,
        para_idx: int,
        profiles_to_use: list[dict],
        dyn_bundle: dict,
        few_shot_examples: list[str],
        skill_mode: str,
        prot_list: list[str],
        engine_info: dict,
        pass_number: int = 1,
        copied_phrases_to_avoid: list[str] | None = None,
        level_mode: str = "Medio",
        prev_paragraph_text: str | None = None,
        previous_judge_failures: list[str] | None = None,
        attempt_number: int = 1,
        recent_openings: list[str] | None = None,
        recent_connectors: list[str] | None = None,
        is_last_paragraph: bool = False,
        used_paragraphs: list[str] | None = None,
        temperature_delta: float = 0.0,
    ) -> dict:
        """
        Ejecuta el flujo de tres llamadas con los Puntos 1, 3, 4, 5, 8 y Bloques 1 y 3:
        1. Punto 1 (Entrada) + Punto 12 (Protección de citas APA/IEEE): Limpia símbolos Markdown, extrae y blinda
           citas académicas `((Autor, 2024), [1])` y ejecuta `clean_ai_cliches_and_banned` AL INICIO.
        2. Paso 3: Extrae `terminos_tecnicos` (> 3 sílabas repetidos > 1 vez + químicos/números CO2, H2O, ATP + citas).
        3. Paso 4: Calcula `longitud_objetivo = int(palabras_original * 0.90)` (reintenta al 95% si queda < 85%).
        4. Paso 2: Ejecuta `destilacion(parrafo_original, engine_info=engine_info)` primero, sola y en secuencia.
        5. Puntos 4 y 8: Extrae `inicio_anterior` (primeras 3 palabras) y `cierre_anterior` (última oración)
           del párrafo N-1 y rota la directiva de apertura según `(para_idx + attempt_number - 1) % 4`.
        6. Punto 1 (Salida), Punto 5, Punto 7 y Punto 12: En cada candidata ejecuta `repair_tail_gerunds`,
           `clean_ai_cliches_and_banned`, restauración 100% de citas APA/IEEE y división de oraciones > 30 palabras.
        7. Punto 15: Guarda tanto `candidate_a_text` como `candidate_b_text` en memoria para el mezclador manual instantáneo.
        """
        t0_para = time.perf_counter()
        text_type = dyn_bundle.get("text_type", "academico")
        try:
            banned_phrases_cfg = LearningManager.load_data().get("banned_custom_phrases", [])
        except Exception:
            banned_phrases_cfg = []

        # 0. Limpieza Regex previa + Protección de citas APA/IEEE (Punto 12) + Filtro clean_ai_cliches_and_banned AL INICIO
        parrafo_base = TextPostProcessor.strip_markdown_clean(raw_paragraph or "", keep_bullets=False)
        academic_citations = TextPostProcessor.extract_academic_citations(parrafo_base)
        _, citation_map = TextPostProcessor.shield_academic_citations(parrafo_base)
        palabras_original = max(1, len(parrafo_base.split()))
        terminos_tecnicos = cls.extraer_terminos_tecnicos(parrafo_base, glosario_usuario=prot_list)
        parrafo_limpio = cls.clean_ai_cliches_and_banned(
            parrafo_base,
            banned_phrases=banned_phrases_cfg,
            protected_terms=terminos_tecnicos,
        )
        if not parrafo_limpio:
            parrafo_limpio = parrafo_base

        # Arquitectura Híbrida (Pre-procesador determinista + spaCy antes de enviar a Ollama):
        # 1) Blinda citas/términos (XCITA1X/XTERM1X), 2) rotación semántica Capa 2/Capa 3, 3) corte seguro >30 pal.
        pre_hybrid = TextPostProcessor.preprocess_hybrid_deterministic(
            parrafo_limpio,
            protected_terms=terminos_tecnicos,
        )
        parrafo_pre = SpacyNLPGuard.restore_placeholders(pre_hybrid["text"], pre_hybrid["placeholder_map"]) or parrafo_limpio

        # Punto 4: Memoria de transición de 1 línea del párrafo N-1
        inicio_ant, cierre_ant = ("", "")
        if para_idx > 0 and prev_paragraph_text:
            inicio_ant, cierre_ant = cls.extract_transition_context(prev_paragraph_text)

        # Paso 4: Calcular el 90% de la cantidad de palabras del párrafo original
        longitud_objetivo_90 = max(5, int(palabras_original * 0.90))
        longitud_objetivo_95 = max(6, int(palabras_original * 0.95))
        min_palabras_85 = int(palabras_original * 0.85)

        # Plan A: reescritura directa pasando el párrafo original sin llamada a destilacion()
        vinetas = ""
        validated_bullets = [parrafo_base]
        cov_res = {"coverage_after_repair": 1.0}

        _, lock_map = cls._shield_protected_words(parrafo_limpio, terminos_tecnicos)
        is_offline_engine = engine_info.get("level", 0) == 0
        rotated_para_idx = para_idx + max(0, int(attempt_number) - 1)
        orig_is_third_person = len(TextPostProcessor.detect_first_person_markers(parrafo_base)) == 0
        needs_deep_closing = cls._detect_closing_or_long_enumeration(parrafo_base, is_last_paragraph=is_last_paragraph)

        def _run_narration_task(
            fn_narr,
            label_name: str,
            prof_id: str,
            model_override: str | None = None,
        ) -> dict | None:
            task_engine_info = (
                {**engine_info, "model": model_override}
                if (model_override and isinstance(engine_info, dict))
                else engine_info
            )
            try:
                cand_txt = fn_narr(
                    parrafo_base,
                    terminos_tecnicos,
                    longitud_objetivo_90,
                    engine_info=task_engine_info,
                    inicio_anterior="",
                    cierre_anterior="",
                    para_idx=rotated_para_idx,
                    allow_offline_fallback=is_offline_engine,
                    previous_judge_failures=previous_judge_failures,
                    skill_mode=skill_mode,
                    original_is_third_person=orig_is_third_person,
                    needs_deep_closing_restructure=needs_deep_closing,
                    used_openings=recent_openings if para_idx > 0 else None,
                    temperature_delta=temperature_delta,
                )
                if not cand_txt or len(cand_txt.split()) < 3:
                    return None

                cand_txt = cls._restore_and_verify_protected_words(
                    cand_txt,
                    lock_map=lock_map,
                    protected_list=terminos_tecnicos,
                    original_text=parrafo_limpio,
                )
                cand_txt = cls._apply_skill_formatting(cand_txt, skill_mode=skill_mode, lock_map=lock_map)
                cand_txt = TextPostProcessor.strip_markdown_clean(cand_txt, keep_bullets=False)

                # Punto 5: Reparación automática de gerundios de cola tras coma
                ger_rep = TextPostProcessor.repair_tail_gerunds(cand_txt)
                cand_txt = ger_rep["text"]

                # Arquitectura Híbrida (Post-procesador determinista + spaCy después de Ollama):
                # Doble limpieza clichés/Capa 2/Capa 3, palabras comodín rotadas, memoria anti-repetición,
                # Guardián DET+NOUN, corte seguro >30 pal., Anti-Resumen (moraleja), patch_count y restauración XCITA/XTERM.
                pp_hybrid = TextPostProcessor.postprocess_hybrid_deterministic(
                    text=cand_txt,
                    original_paragraph=parrafo_base,
                    protected_terms=terminos_tecnicos,
                    banned_phrases=banned_phrases_cfg,
                    distillation_terms=terminos_tecnicos,
                    recent_openings=recent_openings,
                    recent_connectors=recent_connectors,
                )
                cand_txt = pp_hybrid["text"]

                # Bloque 3 (Puntos 7 y 12): Restaurar 100% citas académicas APA/IEEE y dividir oraciones > 30 palabras
                cand_txt = cls._enforce_citation_and_sentence_length_safety(
                    candidate_text=cand_txt,
                    original_paragraph=parrafo_base,
                    citation_map=citation_map,
                    academic_citations=academic_citations,
                )
                cand_txt = cls._repair_deformed_technical_terms(cand_txt, terminos_tecnicos)

                audit_c = StrictAdversarialAuditor.audit_text(
                    cand_txt,
                    reference_original=parrafo_limpio,
                    modality=skill_mode,
                    postprocess_meta=pp_hybrid,
                )
                # Punto 5: Si la candidata aún presenta penalización por gerundios de cola, aplicar limpieza/micro-pasada dirigida sobre esa oración
                if audit_c.get("layer2_simple_connectors", {}).get("gerund_hits", 0) > 0:
                    ger_rep2 = TextPostProcessor.repair_tail_gerunds(cand_txt)
                    if ger_rep2["repaired_count"] > 0:
                        cand_txt = ger_rep2["text"]
                        audit_c = StrictAdversarialAuditor.audit_text(cand_txt, reference_original=parrafo_limpio, modality=skill_mode)
                    if level_mode == "Fuerte" and audit_c.get("layer2_simple_connectors", {}).get("gerund_hits", 0) > 0 and not is_offline_engine:
                        rebuilt_s = []
                        changed_micro = False
                        for s_aud in audit_c.get("sentence_audits", []):
                            s_txt = s_aud.get("text", "")
                            if any("Gerundio" in r for r in s_aud.get("reasons", [])):
                                micro_p = (
                                    "Reescribe esta oración eliminando el gerundio (-ando/-iendo): "
                                    "corta la coma en punto y usa un verbo conjugado directo.\n"
                                    f"Oración: {s_txt}"
                                )
                                m_out, _ = cls._call_model_candidate(
                                    engine_info=task_engine_info,
                                    system_prompt="",
                                    user_prompt=micro_p,
                                    sampling_profile={"temperature": 0.45, "top_p": 0.85, "repeat_penalty": 1.12},
                                )
                                if m_out and len(m_out.split()) >= 3:
                                    m_clean = TextPostProcessor.repair_tail_gerunds(
                                        TextPostProcessor.strip_markdown_clean(m_out, keep_bullets=False)
                                    )["text"]
                                    rebuilt_s.append(m_clean)
                                    changed_micro = True
                                else:
                                    rebuilt_s.append(TextPostProcessor.repair_tail_gerunds(s_txt)["text"])
                            else:
                                rebuilt_s.append(s_txt)
                        if changed_micro and rebuilt_s:
                            cand_txt = " ".join(rebuilt_s)
                            cand_txt = cls._enforce_citation_and_sentence_length_safety(
                                candidate_text=cand_txt,
                                original_paragraph=parrafo_base,
                                citation_map=citation_map,
                                academic_citations=academic_citations,
                            )
                            audit_c = StrictAdversarialAuditor.audit_text(cand_txt, reference_original=parrafo_limpio, modality=skill_mode)

                integrity = TextPostProcessor.validate_candidate_integrity(
                    candidate_text=cand_txt,
                    original_paragraph=parrafo_limpio,
                    raw_before_clean=cand_txt,
                    protected_words=terminos_tecnicos,
                    min_word_ratio=0.80,
                    max_word_ratio=1.22,
                )
                l3_cand = audit_c.get("layer3_compound_patterns", {"matches": [], "matches_count": 0, "total_humanity_penalty": 0.0})
                if l3_cand["matches_count"] > 0:
                    for m_c3 in l3_cand["matches"]:
                        integrity["is_valid"] = False
                        integrity["reasons"].append(m_c3["label"])

                return {
                    "profile_id": prof_id,
                    "profile_name": label_name,
                    "text": cand_txt,
                    "fallback_failed": False,
                    "gerunds_repaired": ger_rep["repaired_count"],
                    "integrity": integrity,
                    "audit": audit_c,
                    "ai_probability": audit_c["ai_probability"],
                    "human_probability": audit_c["human_probability"],
                    "puntaje_antes_penalizacion": audit_c.get("puntaje_antes_penalizacion", audit_c["human_probability"]),
                    "puntaje_despues_penalizacion": audit_c.get("puntaje_despues_penalizacion", audit_c["human_probability"]),
                    "layer3_matches": l3_cand["matches"],
                    "bullets_count": len(validated_bullets),
                    "micro_blocks_count": len(validated_bullets),
                }
            except Exception as exc:
                cls._log_engine_error(f"_run_narration_task({prof_id})", exc, paragraph_idx=para_idx)
                return None

        variants: list[dict] = []
        is_suave = (level_mode in ("Suave", "Leve")) or (len(profiles_to_use) == 1)
        _LAST_CALL_ERROR.reason = ""

        # Modo Duelo Multi-Modelo opcional (Narración A: versa-3b vs. Narración B: qwen2.5:3b)
        duel_models = engine_info.get("duel_models") if isinstance(engine_info, dict) and engine_info.get("multi_model_duel") else None
        model_a_override = duel_models.get("narracion_a") if isinstance(duel_models, dict) else None
        model_b_override = duel_models.get("narracion_b") if isinstance(duel_models, dict) else None
        label_a = f"Narración A ({model_a_override})" if model_a_override else "Narración A (Oral)"
        label_b = f"Narración B ({model_b_override})" if model_b_override else "Narración B (Nota Técnica)"

        if is_suave:
            res_a = _run_narration_task(cls.narracion_A, label_a, "narracion_a", model_override=model_a_override)
            if res_a:
                variants.append(res_a)
        else:
            with ThreadPoolExecutor(max_workers=2) as sub_exec:
                fut_a = sub_exec.submit(_run_narration_task, cls.narracion_A, label_a, "narracion_a", model_a_override)
                fut_b = sub_exec.submit(_run_narration_task, cls.narracion_B, label_b, "narracion_b", model_b_override)
                for fut in as_completed([fut_a, fut_b]):
                    try:
                        r_cand = fut.result()
                        if r_cand:
                            variants.append(r_cand)
                    except Exception as exc:
                        cls._log_engine_error("_generate_paragraph_variants", exc, paragraph_idx=para_idx)
            if not variants:
                retry_a = _run_narration_task(cls.narracion_A, label_a, "narracion_a", model_override=model_a_override)
                if retry_a:
                    variants.append(retry_a)

        # Punto 3 — Si falla realmente tras reintentos, registrar motivo técnico real en logs y judge_decisions_log
        fallback_failed = False
        engine_error_reason = ""
        if not variants:
            fallback_failed = True
            engine_error_reason = str(getattr(_LAST_CALL_ERROR, "reason", "") or "Timeout Ollama o respuesta vacía tras reintento")
            cls._log_engine_error("fallback_failed", engine_error_reason, paragraph_idx=para_idx)
            failed_text = f"[NO HUMANIZADO - FALLO DE MOTOR] {parrafo_base}"
            aud_fb = StrictAdversarialAuditor.audit_text(parrafo_base, reference_original=parrafo_base)
            variants.append({
                "profile_id": "fallback_failed",
                "profile_name": "[NO HUMANIZADO - FALLO DE MOTOR]",
                "text": failed_text,
                "fallback_failed": True,
                "engine_error_reason": engine_error_reason,
                "integrity": {
                    "is_valid": False,
                    "reasons": [f"[NO HUMANIZADO - FALLO DE MOTOR] {engine_error_reason}"],
                    "word_ratio": 1.0,
                },
                "audit": aud_fb,
                "ai_probability": max(85.0, float(aud_fb["ai_probability"])),
                "human_probability": min(15.0, float(aud_fb["human_probability"])),
                "puntaje_antes_penalizacion": aud_fb.get("puntaje_antes_penalizacion", aud_fb["human_probability"]),
                "puntaje_despues_penalizacion": aud_fb.get("puntaje_despues_penalizacion", aud_fb["human_probability"]),
                "layer3_matches": [],
                "bullets_count": len(validated_bullets),
                "micro_blocks_count": len(validated_bullets),
            })

        elapsed_para_sec = round(time.perf_counter() - t0_para, 2)

        # Extraer textos de Narración A y Narración B para el mezclador manual en memoria (Punto 15)
        cand_a_text = ""
        cand_b_text = ""
        for v_item in variants:
            pid = str(v_item.get("profile_id", "")).lower()
            pname = str(v_item.get("profile_name", "")).lower()
            if pid == "narracion_a" or "narración a" in pname or "narracion a" in pname:
                cand_a_text = v_item.get("text", "")
            elif pid == "narracion_b" or "narración b" in pname or "narracion b" in pname:
                cand_b_text = v_item.get("text", "")
        if not cand_a_text and variants:
            cand_a_text = variants[0].get("text", "")
        if not cand_b_text and variants:
            cand_b_text = variants[-1].get("text", cand_a_text)

        # Verificación de repetición de aperturas (2-3 palabras) o alta superposición (>= 0.55) con párrafos previos
        prev_open_2: set[str] = set()
        prev_open_3: set[str] = set()
        for op_u in (recent_openings or []):
            toks_u = re.findall(r"[a-záéíóúüñ0-9]+", str(op_u or "").lower())
            if len(toks_u) >= 2:
                prev_open_2.add(" ".join(toks_u[:2]))
            if len(toks_u) >= 3:
                prev_open_3.add(" ".join(toks_u[:3]))
        prev_para_token_sets: list[set[str]] = []
        prev_para_sents: set[str] = set()
        for up_txt in (used_paragraphs or []):
            up_low = str(up_txt or "").strip().lower()
            if not up_low:
                continue
            up_toks_all = re.findall(r"[a-záéíóúüñ0-9]+", up_low)
            if len(up_toks_all) >= 2:
                prev_open_2.add(" ".join(up_toks_all[:2]))
            if len(up_toks_all) >= 3:
                prev_open_3.add(" ".join(up_toks_all[:3]))
            prev_para_token_sets.append({w for w in up_toks_all if len(w) >= 4 and w not in TextPostProcessor.STOPWORDS_ES})
            for s_up in re.split(r"(?<=[.!?])\s+", up_low):
                s_norm = re.sub(r"\s+", " ", s_up).strip(" .!?")
                if len(s_norm.split()) >= 5:
                    prev_para_sents.add(s_norm)

        def _repeats_previous_paragraph(cand_txt_check: str) -> bool:
            if para_idx <= 0 or (not prev_open_2 and not prev_para_token_sets):
                return False
            c_low = str(cand_txt_check or "").strip().lower()
            if not c_low:
                return False
            c_toks = re.findall(r"[a-záéíóúüñ0-9]+", c_low)
            if len(c_toks) >= 2 and " ".join(c_toks[:2]) in prev_open_2:
                return True
            if len(c_toks) >= 3 and " ".join(c_toks[:3]) in prev_open_3:
                return True
            for s_c in re.split(r"(?<=[.!?])\s+", c_low):
                s_norm_c = re.sub(r"\s+", " ", s_c).strip(" .!?")
                if len(s_norm_c.split()) >= 5 and s_norm_c in prev_para_sents:
                    return True
            c_content = {w for w in c_toks if len(w) >= 4 and w not in TextPostProcessor.STOPWORDS_ES}
            if len(c_content) >= 5:
                for p_set in prev_para_token_sets:
                    if len(p_set) >= 5:
                        jac = len(c_content & p_set) / float(max(1, len(c_content | p_set)))
                        if jac >= 0.55:
                            return True
            return False

        # Evaluar coherencia (audit_coherence_and_leaks) sobre cada candidata antes de desempatar A vs B
        for v_coh in variants:
            coh_res_v = StrictAdversarialAuditor.audit_coherence_and_leaks(
                v_coh.get("text", ""),
                parrafo_base,
                prev_paragraph=prev_paragraph_text or "",
            )
            v_coh["coherence_vetoed"] = bool(coh_res_v.get("vetoed", False))
            v_coh["coherence_issues_count"] = len(coh_res_v.get("issues", []))

        # El Juez Interno elige la ganadora entre narracion_A y narracion_B
        # (rechazando copia literal >=85%, priorizando coherencia e integridad, y penalizando copias perezosas >=72% antes de % IA)
        variants.sort(
            key=lambda v: cls._variant_ranking_key(
                v,
                repeats_prev=_repeats_previous_paragraph(v.get("text", "")),
                target_words=longitud_objetivo_90,
            )
        )
        if len(variants) >= 2:
            v0, v1 = variants[0], variants[1]
            same_tier = (
                v0.get("fallback_failed", False) == v1.get("fallback_failed", False)
                and bool((v0.get("audit") or {}).get("extreme_copy_literal", False)) == bool((v1.get("audit") or {}).get("extreme_copy_literal", False))
                and _repeats_previous_paragraph(v0.get("text", "")) == _repeats_previous_paragraph(v1.get("text", ""))
                and v0.get("coherence_vetoed", False) == v1.get("coherence_vetoed", False)
                and int(v0.get("coherence_issues_count", 0)) == int(v1.get("coherence_issues_count", 0))
                and len(v0.get("layer3_matches", [])) == len(v1.get("layer3_matches", []))
                and v0["integrity"]["is_valid"] == v1["integrity"]["is_valid"]
                and cls._is_lazy_copy_variant(v0, threshold=72.0) == cls._is_lazy_copy_variant(v1, threshold=72.0)
            )
            if same_tier and abs(v0.get("ai_probability", 100.0) - v1.get("ai_probability", 100.0)) <= 3.0:
                dist0 = abs(len(v0.get("text", "").split()) - longitud_objetivo_90)
                dist1 = abs(len(v1.get("text", "").split()) - longitud_objetivo_90)
                if dist1 < dist0 or (dist1 == dist0 and len(v1.get("text", "").split()) < len(v0.get("text", "").split())):
                    variants[0], variants[1] = v1, v0

        if LearningManager.get_debug_telemetry_enabled():
            for idx_v, v_item in enumerate(variants):
                for m_l3 in v_item.get("layer3_matches", []):
                    LearningManager.log_rejection_telemetry(
                        tipo_texto=text_type,
                        numero_parrafo=para_idx + 1,
                        patron_o_razon_rechazo=m_l3.get("label", "Patrón Sintáctico Capa 3"),
                        puntaje_antes_penalizacion=v_item.get("puntaje_antes_penalizacion", 0.0),
                        puntaje_despues_penalizacion=v_item.get("puntaje_despues_penalizacion", 0.0),
                        tiempo_segundos=elapsed_para_sec,
                        fragmento_exacto=m_l3.get("matched_text", v_item["text"][:140]),
                    )

        p_tok_est = cls.estimate_tokens(parrafo_base) * max(1, len(variants))
        c_tok_est = sum(cls.estimate_tokens(v["text"]) for v in variants)
        token_usage = {
            "prompt_tokens": p_tok_est,
            "completion_tokens": c_tok_est,
            "total_tokens": p_tok_est + c_tok_est,
            "source": "ollama" if engine_info["level"] == 1 else "estimated",
        }

        return {
            "para_idx": para_idx,
            "original_paragraph": parrafo_base,
            "cleaned_input_paragraph": parrafo_limpio,
            "triaged_skip": False,
            "fallback_failed": fallback_failed,
            "engine_error_reason": engine_error_reason,
            "winning_profile_name": variants[0].get("profile_name", "Narración A (Oral)"),
            "candidate_a_text": cand_a_text,
            "candidate_b_text": cand_b_text,
            "attempt_number": attempt_number,
            "distillation_used": False,
            "distillation_model": cls.resolve_distillation_model(engine_info),
            "validated_bullets": validated_bullets,
            "vinetas_texto": vinetas,
            "critical_terms_protected": terminos_tecnicos,
            "academic_citations_protected": academic_citations,
            "longitud_objetivo": longitud_objetivo_90,
            "coverage_after_repair": cov_res["coverage_after_repair"],
            "micro_blocks_count": len(validated_bullets),
            "tiempo_segundos": elapsed_para_sec,
            "variants": variants,
            "candidates_generated": 0 if fallback_failed else len(variants),
            "applied_tags": dyn_bundle["applied_tags"],
            "sandbox_rule_id": dyn_bundle["sandbox_rule"]["id"] if dyn_bundle.get("sandbox_rule") else None,
            "token_usage": token_usage,
        }

    @classmethod
    def surgical_repair_coherence_and_leaks(
        cls,
        candidate_text: str,
        original_text: str,
        engine_info: dict | None = None,
    ) -> dict:
        """
        Segunda pasada de Reparación Quirúrgica (sin rehacer todo el texto):
        - Evalúa cada párrafo con `StrictAdversarialAuditor.audit_coherence_and_leaks`.
        - Si hay veto (fuga de meta-texto, autoría/nombre inventado, palabra inventada,
          sintaxis rota o redundancia con el párrafo previo), envía ÚNICAMENTE ese párrafo
          a una corrección quirúrgica indicando exactamente qué error arreglar y conservando
          intacto el resto del texto.
        - Aplica sanitización final de micro-marcas de IA como último paso obligatorio.
        """
        cand_full = str(candidate_text or "").strip()
        orig_full = str(original_text or "").strip()
        if not cand_full:
            return {"text": "", "veto_triggered": False, "repaired_paragraphs": 0, "issues_found": []}

        cand_paras = [p.strip() for p in re.split(r"\n\s*\n+", cand_full) if p.strip()]
        orig_paras = [p.strip() for p in re.split(r"\n\s*\n+", orig_full) if p.strip()]
        eng = engine_info or cls.detect_active_engine()

        repaired_paras: list[str] = []
        all_issues: list[str] = []
        repaired_count = 0

        for idx_p, cp in enumerate(cand_paras):
            op = orig_paras[idx_p] if idx_p < len(orig_paras) else orig_full
            prev_p = repaired_paras[-1] if repaired_paras else ""
            chk = StrictAdversarialAuditor.audit_coherence_and_leaks(cp, op, prev_paragraph=prev_p)

            if not chk["vetoed"]:
                repaired_paras.append(TextPostProcessor.sanitize_final_ai_micro_marks(cp, preserve_quotes=False))
                continue

            all_issues.extend(chk["issues"])
            fixed_p = cp

            # 1. Pasada corta de Reparación Quirúrgica con versa-3b-v2 (sin regenerar todo)
            if eng.get("online") and eng.get("level") == 1:
                issues_bullets = "\n".join(f"- {iss}" for iss in chk["issues"][:5])
                sys_p = (
                    "Editor quirúrgico en español. Corrige ÚNICAMENTE los errores señalados "
                    "(elimina fugas de meta-texto, autoría inventada, nombres que no existían, "
                    "palabras inventadas o errores de concordancia) y conserva INTACTO el resto del texto. "
                    "Devuelve solo el párrafo corregido."
                )
                user_p = f"Errores exactos a corregir:\n{issues_bullets}\n\nTexto a reparar:\n{cp}"
                out_fix, _ = cls._call_model_candidate(
                    eng,
                    sys_p,
                    user_p,
                    {"temperature": 0.30, "top_p": 0.85, "repeat_penalty": 1.12},
                )
                if out_fix and len(out_fix.split()) >= 4:
                    out_fix_clean = TextPostProcessor.strip_markdown_clean(out_fix, keep_bullets=False)
                    recheck = StrictAdversarialAuditor.audit_coherence_and_leaks(out_fix_clean, op, prev_paragraph=prev_p)
                    if len(recheck["issues"]) < len(chk["issues"]) or not recheck["vetoed"]:
                        fixed_p = out_fix_clean

            # 2. Red de seguridad determinista si aún quedó alguna oración con fuga de meta-texto o palabra inventada
            post_chk = StrictAdversarialAuditor.audit_coherence_and_leaks(fixed_p, op, prev_paragraph=prev_p)
            if post_chk["vetoed"]:
                kept_sents = []
                for s in [x.strip() for x in re.split(r"(?<=[.!?])\s+", fixed_p) if x.strip()]:
                    if StrictAdversarialAuditor._COMPILED_META_LEAK_SENT.search(s):
                        continue
                    s_rep = re.sub(r"\bexpansionable\b", "ampliable", s, flags=re.IGNORECASE)
                    s_rep = re.sub(r"\bmundoides\b", "mundos", s_rep, flags=re.IGNORECASE)
                    s_rep = re.sub(r"\briesga\b", "arriesga", s_rep, flags=re.IGNORECASE)
                    kept_sents.append(s_rep)
                if kept_sents:
                    fixed_p = " ".join(kept_sents).strip()

            fixed_p = TextPostProcessor.sanitize_final_ai_micro_marks(fixed_p, preserve_quotes=False)
            if fixed_p:
                repaired_paras.append(fixed_p)
                repaired_count += 1

        final_txt = "\n\n".join(repaired_paras)
        final_txt = TextPostProcessor.sanitize_final_ai_micro_marks(final_txt, preserve_quotes=False)
        return {
            "text": final_txt,
            "veto_triggered": len(all_issues) > 0,
            "repaired_paragraphs": repaired_count,
            "issues_found": all_issues,
        }

    @classmethod
    def build_final_audit_report_card(
        cls,
        original_text: str,
        humanized_text: str,
        audit_after: dict,
        protected_words: list[str] | None = None,
    ) -> dict:
        """
        Bloque 4 (Puntos 16 y 18) — Tarjeta de "Reporte de Auditoría" final y lista de clichés eliminados:
        Resume en un checklist compacto antes de copiar:
          1. 0 clichés IA (y lista de clichés eliminados respecto al original)
          2. 100% términos técnicos y citas intactas
          3. 0 gerundios de cola
          4. Voz consistente
          5. MAD bajo (<= 10.0% y diferencia promedio vs. global <= 10.0 pts)
          6. Puntaje <= 45% IA (global y por párrafo)
        """
        orig_clean = (original_text or "").strip()
        hum_clean = (humanized_text or "").strip()

        # Detectar clichés presentes en el original que fueron eliminados en el texto humanizado
        removed_cliches: list[str] = []
        remaining_cliches: list[str] = []
        all_cliche_patterns = []
        for item_p in StrictAdversarialAuditor.HIGH_SEVERITY_PATTERNS:
            if isinstance(item_p, tuple):
                all_cliche_patterns.append(item_p)
            else:
                all_cliche_patterns.append((str(item_p), str(item_p)))
        for item_c in TextPostProcessor.ENGLISH_SYNTACTIC_CALQUES:
            if isinstance(item_c, tuple):
                all_cliche_patterns.append(item_c)
            else:
                all_cliche_patterns.append((str(item_c), str(item_c)))
        for trig in TextPostProcessor.AI_STATISTICAL_TRIGRAMS:
            all_cliche_patterns.append((rf"\b{re.escape(str(trig))}\b", str(trig)))

        seen_rem = set()
        for pat, lbl in all_cliche_patterns:
            for m_orig in re.finditer(pat, orig_clean, flags=re.IGNORECASE):
                matched_str = m_orig.group(0).strip()
                m_low = matched_str.lower()
                if m_low and m_low not in seen_rem:
                    if not re.search(re.escape(matched_str), hum_clean, flags=re.IGNORECASE):
                        seen_rem.add(m_low)
                        removed_cliches.append(matched_str)
            for m_hum in re.finditer(pat, hum_clean, flags=re.IGNORECASE):
                mh_str = m_hum.group(0).strip()
                if mh_str and mh_str.lower() not in {x.lower() for x in remaining_cliches}:
                    remaining_cliches.append(mh_str)

        for pat_c, _rep_c in getattr(TextPostProcessor, "AI_CLICHE_REPLACEMENTS", []):
            for m_orig in re.finditer(pat_c, orig_clean, flags=re.IGNORECASE):
                ms = m_orig.group(0).strip()
                if ms and ms.lower() not in seen_rem and not re.search(pat_c, hum_clean, flags=re.IGNORECASE):
                    seen_rem.add(ms.lower())
                    removed_cliches.append(ms)

        l3_hits = int(audit_after.get("layer3_compound_patterns", {}).get("matches_count", 0))
        zero_cliches = (len(remaining_cliches) == 0 and l3_hits == 0)

        # Verificar términos técnicos, citas APA/IEEE y fidelidad semántica
        cits_orig = TextPostProcessor.extract_academic_citations(orig_clean)
        cits_missing = [c for c in cits_orig if c not in hum_clean]
        prot_list = cls.parse_protected_words(protected_words)
        prot_missing = [
            pw for pw in prot_list
            if not re.search(rf"(?<!\w){re.escape(pw)}(?!\w)", hum_clean, flags=re.IGNORECASE)
        ]
        sem_fid = audit_after.get("semantic_fidelity") or TextPostProcessor.audit_semantic_fidelity(orig_clean, hum_clean)
        terms_and_citations_intact = (
            len(cits_missing) == 0
            and len(prot_missing) == 0
            and bool(sem_fid.get("passed", True))
        )

        gerund_hits = int(audit_after.get("layer2_simple_connectors", {}).get("gerund_hits", 0))
        zero_tail_gerunds = (gerund_hits == 0)

        voice_consistent = bool(audit_after.get("voice_consistency", {}).get("consistent", True))
        mad_val = float(audit_after.get("mad_ai", 0.0))
        avg_global_diff = float(
            audit_after.get(
                "avg_global_diff",
                abs(float(audit_after.get("ai_probability", 0.0)) - float(audit_after.get("simple_average_ai", audit_after.get("ai_probability", 0.0)))),
            )
        )
        low_mad = (mad_val <= 10.0 and avg_global_diff <= 10.0)

        ai_prob = float(audit_after.get("ai_probability", 100.0))
        paras_above_45 = audit_after.get("paragraphs_above_45", [])
        under_45_ceiling = (ai_prob <= 45.0 and len(paras_above_45) == 0 and not audit_after.get("vetoed", False))

        checklist_items = [
            {
                "id": "zero_cliches",
                "label": "0 clichés IA",
                "passed": zero_cliches,
                "detail": f"{len(removed_cliches)} cliché(s) eliminado(s), 0 activos" if zero_cliches else f"{len(remaining_cliches)} cliché(s) detectado(s)",
            },
            {
                "id": "terms_and_citations",
                "label": "100% términos técnicos y citas intactas",
                "passed": terms_and_citations_intact,
                "detail": f"Citas: {len(cits_orig)}/{len(cits_orig)} • Fidelidad semántica OK" if terms_and_citations_intact else "Revisar cifras/citas/negaciones",
            },
            {
                "id": "zero_tail_gerunds",
                "label": "0 gerundios de cola",
                "passed": zero_tail_gerunds,
                "detail": "0 gerundios tras coma" if zero_tail_gerunds else f"{gerund_hits} gerundio(s) detectado(s)",
            },
            {
                "id": "voice_consistent",
                "label": "Voz consistente",
                "passed": voice_consistent,
                "detail": "Registro homogéneo inicio-fin" if voice_consistent else "Deriva de registro detectada",
            },
            {
                "id": "low_mad",
                "label": "MAD bajo y promedio coherente",
                "passed": low_mad,
                "detail": f"MAD: ±{mad_val:.1f}% • Dif. Prom/Global: {avg_global_diff:.1f} pts (≤10)",
            },
            {
                "id": "under_45_ceiling",
                "label": "Puntaje ≤ 45% IA",
                "passed": under_45_ceiling,
                "detail": f"{ai_prob:.1f}% IA (APROBADO ≤45%)" if under_45_ceiling else f"{ai_prob:.1f}% IA (Supera techo 45%)",
            },
        ]

        return {
            "zero_cliches": zero_cliches,
            "removed_cliches_list": removed_cliches,
            "remaining_cliches_list": remaining_cliches,
            "terms_and_citations_intact": terms_and_citations_intact,
            "citations_preserved_count": len(cits_orig) - len(cits_missing),
            "citations_total_count": len(cits_orig),
            "zero_tail_gerunds": zero_tail_gerunds,
            "voice_consistent": voice_consistent,
            "low_mad": low_mad,
            "mad_ai": mad_val,
            "avg_global_diff": round(avg_global_diff, 1),
            "under_45_ceiling": under_45_ceiling,
            "ai_probability": ai_prob,
            "all_checks_passed": all(item["passed"] for item in checklist_items),
            "checklist_items": checklist_items,
        }

    @classmethod
    def build_diff_breakdown_difflib(
        cls,
        orig_text: str,
        human_text: str,
        level: str,
        engine_badge: str,
        style_profile: dict | None = None,
        unicode_diff_entry: dict | None = None,
        protected_words: list[str] | None = None,
        step_trace_by_para: list[list[str]] | None = None,
        paragraph_scores: list[dict] | None = None,
        voice_consistency: dict | None = None,
        consecutive_structure_check: dict | None = None,
        winning_profiles_by_para: list[str] | None = None,
        fallback_flags_by_para: list[bool] | None = None,
        paragraph_slots: list[dict | None] | None = None,
        pass_1_paragraphs: list[str] | None = None,
        attempts_by_para: dict[int, int] | None = None,
        failed_to_reach_45_by_para: dict[int, bool] | None = None,
    ) -> list[dict]:
        orig_paras = cls.split_paragraphs_strict(orig_text)
        human_paras = cls.split_paragraphs_strict(human_text)
        breakdown = []

        if unicode_diff_entry:
            breakdown.append(unicode_diff_entry)

        if not orig_paras:
            return breakdown

        scores_by_idx = {
            int(ps.get("idx", ps.get("paragraph_index", i))): ps
            for i, ps in enumerate(paragraph_scores or [])
        }
        struct_bad_indices = set()
        if consecutive_structure_check and not consecutive_structure_check.get("consistent", True):
            for pair in consecutive_structure_check.get("repeated_pairs", []):
                for p_i in pair.get("paragraph_indices", []):
                    struct_bad_indices.add(int(p_i))

        voice_alert_msg = ""
        if voice_consistency and not voice_consistency.get("consistent", True):
            voice_alert_msg = str(voice_consistency.get("reason", "Deriva de voz detectada entre inicio y cierre."))

        for idx, o_para in enumerate(orig_paras):
            m_para = human_paras[idx] if idx < len(human_paras) else (human_paras[-1] if human_paras else human_text)
            is_fallback_failed = (
                bool(fallback_flags_by_para[idx])
                if (fallback_flags_by_para and idx < len(fallback_flags_by_para))
                else ("[NO HUMANIZADO - FALLO DE MOTOR]" in m_para)
            )
            if is_fallback_failed and not m_para.startswith("[NO HUMANIZADO - FALLO DE MOTOR]"):
                m_para = f"[NO HUMANIZADO - FALLO DE MOTOR] {m_para}"

            win_frame = (
                winning_profiles_by_para[idx]
                if (winning_profiles_by_para and idx < len(winning_profiles_by_para))
                else ("[NO HUMANIZADO - FALLO DE MOTOR]" if is_fallback_failed else "Narración A (Oral)")
            )

            sim_info = TextPostProcessor.compute_lexical_similarity(o_para, m_para, protected_words=protected_words)
            sim_pct = sim_info["similarity_pct"]
            w_orig = max(1, len(o_para.split()))
            w_mod = len(m_para.split())
            ext_pct = int(round((w_mod / float(w_orig)) * 100))
            trace_steps = (
                " → ".join(step_trace_by_para[idx])
                if step_trace_by_para and idx < len(step_trace_by_para)
                else f"Micro-bloques [{level}] → Ensamblado → Juez Interno"
            )
            ps_item = scores_by_idx.get(idx)
            if not ps_item:
                p_aud_fallback = StrictAdversarialAuditor.audit_text(m_para, reference_original=o_para)
                p_ai_prob = float(p_aud_fallback.get("ai_probability", 35.0))
                p_hum_prob = float(p_aud_fallback.get("human_probability", 65.0))
                p_vetoed = p_ai_prob > 45.0
                p_l3 = int(p_aud_fallback.get("layer3_compound_patterns", {}).get("matches_count", 0))
            else:
                p_ai_prob = float(ps_item.get("ai_probability", 35.0))
                p_hum_prob = float(ps_item.get("human_probability", 65.0))
                p_vetoed = bool(ps_item.get("vetoed", p_ai_prob > 45.0))
                p_l3 = int(ps_item.get("layer3_matches", 0))

            if is_fallback_failed:
                p_ai_prob = max(85.0, p_ai_prob)
                p_hum_prob = min(15.0, p_hum_prob)

            slot_obj = paragraph_slots[idx] if (paragraph_slots and idx < len(paragraph_slots)) else None
            cand_a_txt = (slot_obj.get("candidate_a_text") if isinstance(slot_obj, dict) else None) or m_para
            cand_b_txt = (slot_obj.get("candidate_b_text") if isinstance(slot_obj, dict) else None) or m_para
            p1_frag = pass_1_paragraphs[idx] if (pass_1_paragraphs and idx < len(pass_1_paragraphs)) else m_para
            attempts_used = int((attempts_by_para or {}).get(idx, 1))
            failed_45 = bool((failed_to_reach_45_by_para or {}).get(idx, p_ai_prob > 45.0))
            alert_no_45 = "No alcanzó <45%" if failed_45 else ""

            has_voice_alert = bool(voice_alert_msg and (idx == 0 or idx == len(orig_paras) - 1))
            has_struct_alert = idx in struct_bad_indices
            struct_alert_msg = (
                str(consecutive_structure_check.get("reason", "Estructura inicial repetida en párrafos consecutivos."))
                if has_struct_alert and consecutive_structure_check
                else ""
            )

            breakdown.append({
                "index": idx + 1,
                "paragraph_index": idx,
                "original_fragment": o_para,
                "modified_fragment": m_para,
                "candidate_a_text": cand_a_txt,
                "candidate_b_text": cand_b_txt,
                "pass1_fragment": p1_frag,
                "winning_frame": win_frame,
                "fallback_failed": is_fallback_failed,
                "ai_probability": p_ai_prob,
                "human_probability": p_hum_prob,
                "vetoed": p_vetoed,
                "failed_to_reach_45": failed_45,
                "alert_no_45": alert_no_45,
                "attempts_used": attempts_used,
                "layer3_matches": p_l3,
                "voice_alert": voice_alert_msg if has_voice_alert else "",
                "structure_alert": struct_alert_msg,
                "reason": (
                    f"Párrafo #{idx+1} — {p_ai_prob:.0f}% IA / {p_hum_prob:.0f}% Humano [{win_frame}]"
                    f"{' [VETO >45%]' if p_vetoed else ''}"
                    f"{' [⚠️ No alcanzó <45%]' if failed_45 else ''}"
                    f"{' [NO HUMANIZADO - FALLO DE MOTOR]' if is_fallback_failed else ''} • "
                    f"Intento(s): {attempts_used} • Extensión: {ext_pct}% • Similitud: {sim_pct:.1f}%"
                ),
            })

        return breakdown

    @classmethod
    def swap_paragraph_candidate_in_memory(
        cls,
        full_original_text: str,
        full_current_humanized_text: str,
        paragraph_index: int,
        new_paragraph_text: str,
        chosen_frame_label: str = "Narración A (Oral)",
        existing_diff_breakdown: list[dict] | None = None,
        protected_words: str | list[str] | None = None,
    ) -> dict:
        """
        Bloque 4 (Puntos 15 y 17) — Mezclador manual de candidatas por párrafo y Deshacer ("Volver a Pasada 1"):
        Alterna al instante en memoria entre "Oral (A)", "Nota Técnica (B)" o "Pasada 1" sin volver a llamar a Ollama,
        actualizando el texto final, el puntaje global con MAD y el Reporte de Auditoría en vivo.
        """
        orig_paras = cls.split_paragraphs_strict(full_original_text)
        curr_paras = cls.split_paragraphs_strict(full_current_humanized_text)
        while len(curr_paras) < len(orig_paras):
            curr_paras.append(orig_paras[len(curr_paras)])

        p_idx = max(0, min(max(0, len(curr_paras) - 1), int(paragraph_index)))
        if curr_paras and new_paragraph_text and new_paragraph_text.strip():
            curr_paras[p_idx] = new_paragraph_text.strip()

        updated_full_text = "\n\n".join(curr_paras)
        prot_list = cls.parse_protected_words(protected_words)
        veto_thr = min(45.0, float(LearningManager.get_per_paragraph_veto_threshold()))
        audit_after = StrictAdversarialAuditor.audit_paragraphs_with_veto(
            updated_full_text,
            reference_original=full_original_text,
            per_paragraph_veto_threshold=veto_thr,
        )
        sim_info = TextPostProcessor.compute_lexical_similarity(
            full_original_text,
            updated_full_text,
            protected_words=prot_list,
        )
        audit_after["lexical_similarity"] = sim_info["similarity_pct"]
        audit_report_card = cls.build_final_audit_report_card(
            original_text=full_original_text,
            humanized_text=updated_full_text,
            audit_after=audit_after,
            protected_words=prot_list,
        )

        # Actualizar diff_breakdown conservando candidate_a_text, candidate_b_text y pass1_fragment en memoria
        scores_by_idx = {
            int(ps.get("idx", ps.get("paragraph_index", i))): ps
            for i, ps in enumerate(audit_after.get("paragraph_scores", []))
        }
        updated_breakdown = []
        for item in (existing_diff_breakdown or []):
            it_copy = dict(item)
            it_p_idx = it_copy.get("paragraph_index")
            if it_p_idx is not None and int(it_p_idx) < len(curr_paras):
                idx_num = int(it_p_idx)
                it_copy["modified_fragment"] = curr_paras[idx_num]
                if idx_num == p_idx:
                    it_copy["winning_frame"] = chosen_frame_label
                ps_it = scores_by_idx.get(idx_num)
                if ps_it:
                    it_copy["ai_probability"] = float(ps_it.get("ai_probability", 35.0))
                    it_copy["human_probability"] = float(ps_it.get("human_probability", 65.0))
                    it_copy["vetoed"] = bool(ps_it.get("vetoed", it_copy["ai_probability"] > 45.0))
                    it_copy["failed_to_reach_45"] = bool(it_copy["ai_probability"] > 45.0)
                    it_copy["alert_no_45"] = "No alcanzó <45%" if it_copy["ai_probability"] > 45.0 else ""
            updated_breakdown.append(it_copy)

        return {
            "humanized_text": updated_full_text,
            "metrics_after": audit_after,
            "audit_report_card": audit_report_card,
            "diff_breakdown": updated_breakdown,
            "swapped_paragraph_index": p_idx,
            "chosen_frame_label": chosen_frame_label,
        }

    _NON_SENTENCE_ABBREVS: set[str] = {
        "al", "ej", "etc", "dr", "dra", "sr", "sra", "prof", "fig", "tab",
        "vol", "no", "núm", "num", "art", "cap", "pág", "pag", "pp", "vs",
        "aprox", "ing", "lic", "edo", "av", "tel", "cía", "cia",
    }

    @classmethod
    def split_long_paragraph_in_two(cls, paragraph: str, max_words: int = 85) -> list[str]:
        """
        v10.37 (1B): Divide un párrafo largo (> max_words palabras) en 2 mitades naturales
        buscando el punto seguido ('. ') más cercano al centro sin romper decimales
        (ej. 93.75, 62.5), siglas/iniciales ni abreviaturas comunes.
        Si tiene <= max_words o no existe un punto válido, devuelve [paragraph] intacto.
        """
        text = (paragraph or "").strip()
        if not text:
            return []
        if len(text.split()) <= max_words:
            return [text]

        mid = len(text) // 2
        best_split: tuple[int, int, int] | None = None  # (dist_to_mid, end_of_half1, start_of_half2)

        for m in re.finditer(r"(?<!\d)\.(?!\d)\s+", text):
            dot_idx = m.start()
            # Evitar puntos suspensivos (...)
            if dot_idx > 0 and text[dot_idx - 1] == ".":
                continue
            before = text[:dot_idx]
            after = text[m.end():]
            if not before.strip() or not after.strip():
                continue
            last_word_m = re.search(r"([A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9]+)$", before)
            if last_word_m:
                lw = last_word_m.group(1)
                # No cortar tras una sola letra (iniciales/siglas tipo "p. ej.", "J. K.") o abreviaturas conocidas
                if len(lw) == 1 and lw.isalpha():
                    continue
                if lw.lower() in cls._NON_SENTENCE_ABBREVS:
                    continue
            dist = abs(m.end() - mid)
            if best_split is None or dist < best_split[0]:
                best_split = (dist, dot_idx + 1, m.end())

        if best_split is None:
            return [text]

        _, end_h1, start_h2 = best_split
        half1 = text[:end_h1].strip()
        half2 = text[start_h2:].strip()
        if not half1 or not half2:
            return [text]
        return [half1, half2]

    @classmethod
    def regenerate_single_paragraph_real(
        cls,
        original_paragraph: str,
        used_openings: list[str] | None = None,
        para_idx: int = 0,
        level: str = "Medio",
        skill_mode: str = "Estándar Natural",
        protected_words: str | list[str] | None = None,
        style_profile: dict | None = None,
        prev_paragraph_text: str | None = None,
        current_displayed_text: str | None = None,
        max_words_before_split: int = 85,
        temperature_boost: float = 0.08,
    ) -> dict:
        """
        v10.38 — Rehacer Real (sin corte en mitades):
        Regenera siempre el párrafo original completo en una sola pasada (`narracion_A` + `narracion_B`
        + Juez, máximo 2 intentos), aplicando un ligero incremento de temperatura (+0.08, respetando
        el tope seguro del motor de 0.90) para fomentar una reformulación distinta sin perder contexto
        ni datos técnicos.
        """
        orig_clean = (original_paragraph or "").strip()
        prot_list = cls.parse_protected_words(protected_words)
        engine_info = cls.detect_active_engine()
        doc_dyn_bundle = LearningManager.select_dynamic_3plus3_rules(
            orig_clean,
            force_sandbox=False,
            consume_daily_quota=False,
        )
        doc_few_shot = LearningManager.get_real_human_examples(
            text_type=doc_dyn_bundle["text_type"],
            count=2,
        )
        level_cfg = cls.REWRITE_LEVELS.get(level, cls.REWRITE_LEVELS["Medio"])
        profiles_to_use = cls.SAMPLING_PROFILES[: int(level_cfg.get("candidates", 2))]
        safe_temp_boost = max(0.0, min(0.15, float(temperature_boost or 0.08)))
        base_openings = [str(u).strip().lower() for u in (used_openings or []) if str(u).strip()]

        def _candidate_rank(v: dict) -> tuple:
            return cls._variant_ranking_key(
                v,
                repeats_prev=False,
                target_words=int(len(orig_clean.split()) * 0.90),
            )

        best_var: dict | None = None
        best_slot: dict = {}
        prev_failures: list[str] | None = None

        for attempt_num in (1, 2):
            slot_res = cls._generate_paragraph_variants_by_micro_blocks(
                raw_paragraph=orig_clean,
                para_idx=para_idx,
                profiles_to_use=profiles_to_use,
                dyn_bundle=doc_dyn_bundle,
                few_shot_examples=doc_few_shot,
                skill_mode=skill_mode,
                prot_list=prot_list,
                engine_info=engine_info,
                pass_number=attempt_num,
                copied_phrases_to_avoid=None,
                level_mode=level,
                prev_paragraph_text=prev_paragraph_text,
                previous_judge_failures=prev_failures,
                attempt_number=attempt_num,
                recent_openings=base_openings if (para_idx > 0 and base_openings) else None,
                temperature_delta=safe_temp_boost,
            )
            variants = slot_res.get("variants") or []
            cand = variants[0] if variants else {
                "profile_name": "[NO HUMANIZADO - FALLO DE MOTOR]",
                "text": f"[NO HUMANIZADO - FALLO DE MOTOR] {orig_clean}",
                "fallback_failed": True,
                "ai_probability": 100.0,
            }
            if (
                current_displayed_text
                and len(variants) >= 2
                and not variants[1].get("fallback_failed", False)
                and cand.get("text", "").strip() == current_displayed_text.strip()
            ):
                cand = variants[1]

            if best_var is None or _candidate_rank(cand) < _candidate_rank(best_var):
                best_var = cand
                best_slot = slot_res

            cand_aud = cand.get("audit") if isinstance(cand.get("audit"), dict) else {}
            cand_ai = float(cand.get("ai_probability", 100.0))
            cand_ok = (
                not cand.get("fallback_failed", False)
                and not bool(cand_aud.get("extreme_copy_literal", False))
                and not cls._is_lazy_copy_variant(cand, threshold=72.0)
                and not bool(cand.get("coherence_vetoed", False))
                and cand_ai <= 45.0
            )
            if cand_ok:
                break
            prev_failures = list(cand.get("layer3_matches") or [])[:4] or None

        chosen_var = best_var or {
            "profile_name": "[NO HUMANIZADO - FALLO DE MOTOR]",
            "text": f"[NO HUMANIZADO - FALLO DE MOTOR] {orig_clean}",
            "fallback_failed": True,
            "ai_probability": 100.0,
        }
        final_text = str(chosen_var.get("text") or "").strip()
        fallback_failed = bool(chosen_var.get("fallback_failed", False))
        if not fallback_failed and final_text:
            final_text = TextPostProcessor.sanitize_final_ai_micro_marks(final_text, preserve_quotes=False)
        final_audit = StrictAdversarialAuditor.audit_text(
            final_text,
            reference_original=orig_clean,
            modality=skill_mode,
        )
        return {
            "text": final_text,
            "audit": final_audit,
            "ai_probability": float(final_audit.get("ai_probability", chosen_var.get("ai_probability", 0.0))),
            "profile_name": chosen_var.get("profile_name", "Narración A (Oral)"),
            "fallback_failed": fallback_failed,
            "was_split": False,
            "chunks_count": 1,
            "slot_res": best_slot,
        }

    @classmethod
    def rehumanize_single_paragraph(
        cls,
        full_original_text: str,
        full_current_humanized_text: str,
        paragraph_index: int,
        level: str = "Medio",
        skill_mode: str = "Estándar Natural",
        protected_words: str | list[str] | None = None,
        style_profile: dict | None = None,
    ) -> dict:
        """
        v10.37 (1B) — Botón [Rehacer párrafo]:
        Regenera únicamente el párrafo indicado partiendo SIEMPRE del párrafo original
        (con corte automático en 2 mitades si supera 85 palabras y máx. 2 intentos por bloque),
        reemplaza ese párrafo en el documento y recalcula al instante el puntaje global + MAD.
        """
        orig_paras = cls.split_paragraphs_strict(full_original_text)
        curr_paras = cls.split_paragraphs_strict(full_current_humanized_text)
        if not orig_paras:
            return cls.humanize_text(full_original_text, level=level, skill_mode=skill_mode, protected_words=protected_words)

        while len(curr_paras) < len(orig_paras):
            curr_paras.append(orig_paras[len(curr_paras)])

        p_idx = max(0, min(len(orig_paras) - 1, int(paragraph_index)))
        target_orig = orig_paras[p_idx]
        # Respetar "Rehacer párrafo": invalidar caché LRU para forzar recálculo real
        cls.invalidate_paragraph_cache(
            cls._make_paragraph_cache_key(target_orig, level, skill_mode, style_profile)
        )
        prev_para_txt = curr_paras[p_idx - 1] if p_idx > 0 else None

        # Recolectar inicios de los demás párrafos para evitar arranques repetidos
        other_openings: list[str] = []
        for idx_o, cp_txt in enumerate(curr_paras):
            if idx_o == p_idx:
                continue
            w_o = re.findall(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9]+", cp_txt or "")
            if len(w_o) >= 2:
                op_o = " ".join(w_o[:2]).lower()
                if op_o not in other_openings:
                    other_openings.append(op_o)

        prot_list = cls.parse_protected_words(protected_words)
        engine_info = cls.detect_active_engine()
        active_badge = engine_info["badge"]

        regen_res = cls.regenerate_single_paragraph_real(
            original_paragraph=target_orig,
            used_openings=other_openings[-4:] if other_openings else None,
            para_idx=p_idx,
            level=level,
            skill_mode=skill_mode,
            protected_words=prot_list,
            style_profile=style_profile,
            prev_paragraph_text=prev_para_txt,
            current_displayed_text=curr_paras[p_idx],
        )
        slot_res = regen_res.get("slot_res") or {}
        chosen_var = {
            "profile_name": regen_res.get("profile_name", "Narración A (Oral)"),
            "text": regen_res.get("text", ""),
            "fallback_failed": bool(regen_res.get("fallback_failed", False)),
        }

        curr_paras[p_idx] = chosen_var["text"]
        updated_full_text = "\n\n".join(curr_paras)

        veto_thr = min(45.0, float(LearningManager.get_per_paragraph_veto_threshold()))
        metrics_before = StrictAdversarialAuditor.audit_text(full_original_text)
        audit_after = StrictAdversarialAuditor.audit_paragraphs_with_veto(
            updated_full_text,
            reference_original=full_original_text,
            per_paragraph_veto_threshold=veto_thr,
        )
        sim_info = TextPostProcessor.compute_lexical_similarity(
            full_original_text,
            updated_full_text,
            protected_words=prot_list,
        )
        audit_after["lexical_similarity"] = sim_info["similarity_pct"]

        winning_profiles_by_para = []
        fallback_flags_by_para = []
        slots_for_breakdown: list[dict | None] = [None] * len(curr_paras)
        slots_for_breakdown[p_idx] = slot_res
        for idx_i, p_txt in enumerate(curr_paras):
            is_fb = "[NO HUMANIZADO - FALLO DE MOTOR]" in p_txt
            fallback_flags_by_para.append(is_fb)
            if idx_i == p_idx:
                winning_profiles_by_para.append(chosen_var.get("profile_name", "Narración A (Oral)"))
            else:
                winning_profiles_by_para.append("[NO HUMANIZADO - FALLO DE MOTOR]" if is_fb else "Narración A/B")

        diff_breakdown = cls.build_diff_breakdown_difflib(
            orig_text=full_original_text,
            human_text=updated_full_text,
            level=level,
            engine_badge=active_badge,
            style_profile=style_profile,
            protected_words=prot_list,
            paragraph_scores=audit_after.get("paragraph_scores", []),
            voice_consistency=audit_after.get("voice_consistency"),
            consecutive_structure_check=audit_after.get("consecutive_structure_check"),
            winning_profiles_by_para=winning_profiles_by_para,
            fallback_flags_by_para=fallback_flags_by_para,
            paragraph_slots=slots_for_breakdown,
        )

        audit_report_card = cls.build_final_audit_report_card(
            original_text=full_original_text,
            humanized_text=updated_full_text,
            audit_after=audit_after,
            protected_words=prot_list,
        )

        learning_state = LearningManager.load_data()
        current_tier = learning_state.get(
            "current_tier",
            LearningManager.get_evolution_tier(learning_state.get("ai_accuracy_points", 100)),
        )
        realistic_target_ai = min(45.0, float(learning_state.get("realistic_ai_target_threshold", cls.REALISTIC_AI_TARGET_THRESHOLD)))
        p_est = cls.estimate_tokens(full_original_text)
        c_est = cls.estimate_tokens(updated_full_text)
        w_in = metrics_before["word_count"]
        w_out = len(updated_full_text.split())

        return {
            "original_text": full_original_text,
            "sanitized_input": full_original_text,
            "humanized_text": updated_full_text,
            "rehumanized_paragraph_index": p_idx,
            "rehumanized_paragraph_text": chosen_var["text"],
            "rehumanized_paragraph_profile": chosen_var.get("profile_name", "Narración A (Oral)"),
            "candidate_a_text": slot_res.get("candidate_a_text", chosen_var["text"]),
            "candidate_b_text": slot_res.get("candidate_b_text", chosen_var["text"]),
            "metrics_before": metrics_before,
            "metrics_after": audit_after,
            "audit_report_card": audit_report_card,
            "changes_log": [
                f"Párrafo #{p_idx + 1} rehecho individualmente ({chosen_var.get('profile_name', 'Narración')}) "
                f"en {slot_res.get('tiempo_segundos', 0.2):.2f}s → Global Realista (con MAD): "
                f"{audit_after['human_probability']:.1f}% Humano / {audit_after['ai_probability']:.1f}% IA."
            ],
            "diff_breakdown": diff_breakdown,
            "engine_used": active_badge,
            "engine_info": {**engine_info, "badge": active_badge},
            "winning_profile": chosen_var.get("profile_name", "Narración A (Oral)"),
            "iterations_used": 1,
            "gatekeeper_passed": not audit_after.get("vetoed", False) and audit_after["ai_probability"] <= realistic_target_ai,
            "gatekeeper_threshold": realistic_target_ai,
            "lexical_similarity": sim_info["similarity_pct"],
            "triaged_paragraphs_count": 0,
            "candidates_generated_total": len(variants),
            "evolution_tier": current_tier,
            "applied_rules_tags": doc_dyn_bundle["applied_tags"],
            "similar_case_label": f"Rehacer Párrafo #{p_idx + 1} ({chosen_var.get('profile_name', 'Narración')})",
            "paragraph_count_in": len(orig_paras),
            "paragraph_count_out": len(curr_paras),
            "level_used": level,
            "skill_mode": skill_mode,
            "protected_terms": prot_list,
            "token_usage": {
                "prompt_tokens": p_est,
                "completion_tokens": c_est,
                "total_tokens": p_est + c_est,
                "formatted": (
                    f"Párrafo #{p_idx + 1} rehecho ({chosen_var.get('profile_name', 'Narración')}) | "
                    f"Global + MAD: {audit_after['ai_probability']:.1f}% IA (Prom: {audit_after.get('simple_average_ai', 0):.1f}% • MAD: ±{audit_after.get('mad_ai', 0):.1f}%) | "
                    f"Entrada: {w_in} → Salida: {w_out} pal."
                ),
            },
        }

    @classmethod
    def humanize_text(
        cls,
        text: str,
        profile: str = "Académico Natural",
        level: str = "Medio",
        intensity: float = 0.85,
        style_profile: dict | None = None,
        on_progress: Optional[Callable[[str], None]] = None,
        protected_words: str | list[str] | None = None,
        length_mode: str = "Igual (100%)",
        skill_mode: str = "Estándar Natural",
        save_to_history: bool = True,
        on_paragraph_progress: Optional[Callable[[int, int, str], None]] = None,
        force_sandbox: bool = False,
        cancel_event: Optional[threading.Event] = None,
        on_paragraph_ready: Optional[Callable[[int, int, str, list[str]], None]] = None,
    ) -> dict:
        progress_lock = threading.Lock()
        was_cancelled = False

        def _is_cancelled() -> bool:
            return bool(cancel_event is not None and cancel_event.is_set())

        def _notify(msg: str, completed_p: int | None = None, total_p: int | None = None):
            with progress_lock:
                if on_progress:
                    try:
                        on_progress(msg)
                    except Exception:
                        pass
                if on_paragraph_progress and completed_p is not None and total_p is not None:
                    try:
                        on_paragraph_progress(completed_p, total_p, msg)
                    except Exception:
                        pass

        if not text or not text.strip():
            empty = cls.analyze_text("")
            return {
                "original_text": "",
                "humanized_text": "",
                "metrics_before": empty,
                "metrics_after": empty,
                "audit_report_card": cls.build_final_audit_report_card("", "", empty),
                "pass_1_snapshot": {"text": "", "profile": "Base", "audit": empty, "paragraphs": []},
                "changes_log": [],
                "diff_breakdown": [],
                "engine_used": "Motor: Offline",
                "engine_info": cls.detect_active_engine(),
                "iterations_used": 0,
                "gatekeeper_auto_rejections": 0,
                "gatekeeper_passed": True,
                "paragraph_count_in": 0,
                "paragraph_count_out": 0,
                "triaged_paragraphs_count": 0,
                "candidates_generated_total": 0,
                "assembled_texts_evaluated": 0,
                "early_stopped_count": 0,
                "level_used": level,
                "length_mode": length_mode,
                "skill_mode": skill_mode,
                "protected_terms": [],
                "unicode_report": UnicodeSanitizer.sanitize(""),
                "token_usage": {
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                    "formatted": "Entrada: 0 palabras → Salida: 0 palabras | Tokens: 0 entrada / 0 salida (Total: 0)",
                },
                "semantic_similarity": 100.0,
            }

        if level not in cls.REWRITE_LEVELS:
            level = "Medio"
        level_cfg = cls.REWRITE_LEVELS[level]
        max_passes = min(2, int(level_cfg.get("passes", 2)))
        num_candidates = int(level_cfg.get("candidates", 3))
        num_assembled_to_eval = int(level_cfg.get("assembled_texts", 1 if not level_cfg.get("multi_assembly", True) else num_candidates))
        few_shot_count = int(level_cfg.get("few_shot_count", 2))
        profiles_to_use = cls.SAMPLING_PROFILES[:num_candidates]

        # PASO 0: Limpieza previa de marcas invisibles Unicode (preservando párrafos \n\n)
        raw_paragraphs_uncleaned = cls.split_paragraphs_strict(text)
        total_paras = len(raw_paragraphs_uncleaned)
        _notify(
            f"Párrafos completados: 0 de {total_paras} • Limpieza Unicode y Triaje Rápido Local (< 45% IA)...",
            0,
            total_paras,
        )

        cleaned_paragraphs = []
        agg_invisible = 0
        agg_hard = 0
        agg_quotes = 0
        agg_dashes = 0
        agg_details = []

        for rp in raw_paragraphs_uncleaned:
            urep = UnicodeSanitizer.sanitize(rp, skill_mode=skill_mode)
            cleaned_paragraphs.append(urep["cleaned_text"])
            agg_invisible += urep["invisible_removed_count"]
            agg_hard += urep["hard_spaces_converted"]
            agg_quotes += urep["quotes_normalized"]
            agg_dashes += urep["dashes_replaced"]
            for d in urep["details"]:
                if d not in agg_details:
                    agg_details.append(d)

        sanitized_input = "\n\n".join(cleaned_paragraphs)
        total_purged = agg_invisible + agg_hard + agg_quotes + agg_dashes
        unicode_diff_entry = None
        if total_purged > 0:
            unicode_diff_entry = {
                "index": 0,
                "original_fragment": f"[Marcas Unicode/Tipográficas detectadas: {', '.join(agg_details)}]",
                "modified_fragment": "[Texto saneado en UTF-8 limpio antes de procesar]",
                "reason": (
                    f"Limpieza previa Unicode: Se purgaron {agg_invisible + agg_hard} caracteres invisibles "
                    f"y se normalizaron {agg_quotes + agg_dashes} marcas tipográficas."
                ),
            }
        unicode_rep = {
            "cleaned_text": sanitized_input,
            "invisible_removed_count": agg_invisible,
            "hard_spaces_converted": agg_hard,
            "quotes_normalized": agg_quotes,
            "dashes_replaced": agg_dashes,
            "total_purged": total_purged,
            "details": agg_details,
            "diff_entry": unicode_diff_entry,
        }

        prot_list = cls.parse_protected_words(protected_words)
        learning_state = LearningManager.load_data()
        current_tier = learning_state.get(
            "current_tier",
            LearningManager.get_evolution_tier(learning_state.get("ai_accuracy_points", 100)),
        )
        learned_params = learning_state.get("learned_parameters", {})
        gatekeeper_threshold = float(current_tier.get("gatekeeper_threshold", 8.5))
        triage_threshold = float(learned_params.get("triage_skip_threshold", cls.TRIAGE_AI_THRESHOLD))
        remote_endpoint = str(learning_state.get("evaluator_endpoint_url") or "")
        max_paragraph_attempts = max(
            1,
            min(3, int(learned_params.get("max_paragraph_correction_attempts", learning_state.get("max_paragraph_correction_attempts", cls.MAX_PARAGRAPH_CORRECTION_ATTEMPTS)))),
        )
        early_stop_min_delta = float(learned_params.get("early_stopping_min_delta", cls.EARLY_STOPPING_MIN_DELTA))

        metrics_before = StrictAdversarialAuditor.audit_text(sanitized_input)
        engine_info = cls.detect_active_engine()
        active_badge = engine_info["badge"]
        smart_memory = LearningManager.retrieve_smart_memory_context(sanitized_input)

        # Seleccionar reglas dinámicas 3+3 y verificar cupo fijo diario de Sandbox (1 sola vez por documento)
        doc_dyn_bundle = LearningManager.select_dynamic_3plus3_rules(
            sanitized_input,
            force_sandbox=force_sandbox,
            consume_daily_quota=True,
        )
        doc_few_shot = LearningManager.get_real_human_examples(
            text_type=doc_dyn_bundle["text_type"],
            count=few_shot_count,
        )

        changes_log = [
            f"Modo [{level} — {level_cfg['hardware_target']}]: {max_passes} pasada(s) base + Bucle estricto ≤45% IA (máx. {max_paragraph_attempts} intentos/párrafo) "
            f"× {num_candidates} candidatas (A: Oral / B: Nota Técnica) → {num_assembled_to_eval} texto(s) ensamblado(s).",
        ]

        # =====================================================================
        # PASO 1: TRIAJE RÁPIDO LOCAL POR PÁRRAFO (< 45% IA QUEDA INTACTO EN MODO SUAVE)
        # =====================================================================
        paragraph_slots: list[dict | None] = [None] * total_paras
        indices_to_rewrite = []
        triaged_count = 0
        completed_count = 0
        paragraph_times_sec: dict[int, float] = {}
        attempts_by_para: dict[int, int] = {i: 0 for i in range(total_paras)}
        failed_to_reach_45_by_para: dict[int, bool] = {i: False for i in range(total_paras)}
        realistic_target_ai = min(
            45.0,
            float(learning_state.get("realistic_ai_target_threshold", cls.REALISTIC_AI_TARGET_THRESHOLD)),
        )

        # Punto 3 — En modos Medio y Fuerte se desactiva el triaje (<45% IA) para procesar SIEMPRE todos los párrafos;
        # el triaje queda reservado únicamente para el modo Suave.
        allow_triage = (level in ("Suave", "Leve")) and not force_sandbox

        progressive_paras: list[str] = [""] * total_paras

        def _emit_progressive_paragraph(idx_done: int, slot_obj: dict):
            if not on_paragraph_ready:
                return
            try:
                vars_list = slot_obj.get("variants") or []
                best_txt = str(vars_list[0].get("text", "") if vars_list else slot_obj.get("original_paragraph", ""))
                with progress_lock:
                    if 0 <= idx_done < len(progressive_paras):
                        progressive_paras[idx_done] = best_txt
                    snapshot_list = list(progressive_paras)
                on_paragraph_ready(idx_done, total_paras, best_txt, snapshot_list)
            except Exception:
                pass

        for p_idx, c_para in enumerate(cleaned_paragraphs):
            if _is_cancelled():
                was_cancelled = True
                break

            # Caché LRU en RAM por (hash_parrafo, intensidad, modalidad, perfil_voz)
            if not force_sandbox:
                c_key = cls._make_paragraph_cache_key(c_para, level, skill_mode, style_profile)
                cached_slot = cls._get_cached_paragraph_slot(c_key)
                if cached_slot is not None:
                    cached_slot["para_idx"] = p_idx
                    cached_slot["cache_hit"] = True
                    cached_slot["tiempo_segundos"] = 0.0
                    paragraph_slots[p_idx] = cached_slot
                    completed_count += 1
                    paragraph_times_sec[p_idx] = 0.0
                    _emit_progressive_paragraph(p_idx, cached_slot)
                    _notify(
                        f"Procesando párrafo {completed_count} de {total_paras} • Párrafo #{p_idx+1}: Reutilizado desde caché RAM",
                        completed_count,
                        total_paras,
                    )
                    continue

            if allow_triage:
                t0_triage = time.perf_counter()
                p_aud = StrictAdversarialAuditor.audit_text(c_para)
                p_ai = p_aud["ai_probability"]
                t_triage = round(time.perf_counter() - t0_triage, 2)
                if p_ai < triage_threshold:
                    triaged_count += 1
                    completed_count += 1
                    paragraph_times_sec[p_idx] = t_triage
                    paragraph_slots[p_idx] = {
                        "para_idx": p_idx,
                        "original_paragraph": c_para,
                        "triaged_skip": True,
                        "fallback_failed": False,
                        "triage_ai": p_ai,
                        "candidate_a_text": c_para,
                        "candidate_b_text": c_para,
                        "tiempo_segundos": t_triage,
                        "micro_blocks_count": 1,
                        "variants": [{"profile_name": "Triaje Intacto (<45% IA)", "text": c_para, "ai_probability": p_ai, "integrity": {"is_valid": True, "reasons": []}}],
                        "candidates_generated": 0,
                        "applied_tags": [f"Triaje Intacto ({p_ai:.1f}% IA)"],
                        "sandbox_rule_id": None,
                        "token_usage": None,
                    }
                    _emit_progressive_paragraph(p_idx, paragraph_slots[p_idx])
                    changes_log.append(
                        f"Párrafo #{p_idx+1}: Triaje rápido aprobado en modo Suave ({p_ai:.1f}% IA < {triage_threshold:.0f}% en {t_triage:.2f}s) → Conservado intacto."
                    )
                    _notify(
                        f"Procesando párrafo {completed_count} de {total_paras} • Párrafo #{p_idx+1}: Triaje intacto ({p_ai:.1f}% IA • {t_triage:.2f}s)",
                        completed_count,
                        total_paras,
                    )
                    continue
            indices_to_rewrite.append(p_idx)

        # =====================================================================
        # PASO 2: DESTILACIÓN EN VIÑETAS + NARRACIÓN SELECTIVA (OLVIDO SINTÁCTICO)
        # =====================================================================
        sum_prompt_tokens = 0
        sum_completion_tokens = 0
        has_real_tokens = False
        total_candidates_gen = 0
        active_sandbox_rule_id = doc_dyn_bundle["sandbox_rule"]["id"] if doc_dyn_bundle.get("sandbox_rule") else None

        # Memoria anti-repetición a nivel documento (primeras 3 palabras, conectores y párrafos aprobados en RAM)
        doc_recent_openings: list[str] = []
        doc_recent_connectors: list[str] = []
        doc_approved_paragraphs: list[str] = []
        doc_mem_lock = threading.Lock()
        _tracked_conns = (
            "además", "sin embargo", "por otro lado", "asimismo", "por lo tanto",
            "no obstante", "también", "en cambio", "por eso", "finalmente", "por último",
        )

        def _record_doc_opening_and_connector(para_txt: str):
            low_p = (para_txt or "").strip().lower()
            if not low_p:
                return
            w3 = " ".join(re.findall(r"[a-záéíóúüñ0-9]+", low_p)[:3])
            lead_conn = next((c for c in _tracked_conns if re.match(rf"^{re.escape(c)}\b", low_p)), "")
            with doc_mem_lock:
                if w3 and w3 not in doc_recent_openings:
                    doc_recent_openings.append(w3)
                if para_txt.strip() and para_txt.strip() not in doc_approved_paragraphs:
                    doc_approved_paragraphs.append(para_txt.strip())
                if lead_conn and lead_conn not in doc_recent_connectors:
                    doc_recent_connectors.append(lead_conn)
                    if len(doc_recent_connectors) > 4:
                        doc_recent_connectors.pop(0)

        def _run_parallel_generation(
            pass_num: int,
            source_paragraphs_by_idx: dict[int, str],
            copied_to_avoid: list[str] | None = None,
            reference_prev_paragraphs: list[str] | None = None,
            failures_by_idx: dict[int, list[str]] | None = None,
        ) -> dict[int, dict]:
            nonlocal completed_count, sum_prompt_tokens, sum_completion_tokens, has_real_tokens, total_candidates_gen, was_cancelled
            generated_map: dict[int, dict] = {}
            if not source_paragraphs_by_idx or _is_cancelled():
                if _is_cancelled():
                    was_cancelled = True
                return generated_map
            ref_list = reference_prev_paragraphs if reference_prev_paragraphs else cleaned_paragraphs
            fail_map = failures_by_idx or {}
            workers_n = min(cls.MAX_PARALLEL_WORKERS, max(1, len(source_paragraphs_by_idx)))
            with ThreadPoolExecutor(max_workers=workers_n) as executor:
                fut_map = {}
                for idx_p, src_txt in source_paragraphs_by_idx.items():
                    if _is_cancelled():
                        was_cancelled = True
                        break
                    with doc_mem_lock:
                        snap_open = list(doc_recent_openings)
                        snap_conn = list(doc_recent_connectors)
                        snap_paras = list(doc_approved_paragraphs)
                    fut = executor.submit(
                        cls._generate_paragraph_variants_by_micro_blocks,
                        src_txt,
                        idx_p,
                        profiles_to_use,
                        doc_dyn_bundle,
                        doc_few_shot,
                        skill_mode,
                        prot_list,
                        engine_info,
                        pass_num,
                        copied_to_avoid,
                        level,
                        ref_list[idx_p - 1] if (idx_p > 0 and idx_p - 1 < len(ref_list)) else None,
                        fail_map.get(idx_p),
                        pass_num,
                        snap_open,
                        snap_conn,
                        idx_p == total_paras - 1,
                        snap_paras,
                    )
                    fut_map[fut] = idx_p

                for fut in as_completed(fut_map):
                    idx_done = fut_map[fut]
                    if _is_cancelled():
                        was_cancelled = True
                        for pending_f in fut_map:
                            if not pending_f.done():
                                pending_f.cancel()
                        break
                    try:
                        slot_res = fut.result()
                    except Exception as exc1:
                        cls._log_engine_error("_run_parallel_generation(try1)", exc1, paragraph_idx=idx_done)
                        orig_p = cleaned_paragraphs[idx_done]
                        try:
                            if _is_cancelled():
                                was_cancelled = True
                                break
                            slot_res = cls._generate_paragraph_variants_by_micro_blocks(
                                orig_p,
                                idx_done,
                                profiles_to_use,
                                doc_dyn_bundle,
                                doc_few_shot,
                                skill_mode,
                                prot_list,
                                engine_info,
                                pass_num,
                                copied_to_avoid,
                                level,
                                ref_list[idx_done - 1] if (idx_done > 0 and idx_done - 1 < len(ref_list)) else None,
                                fail_map.get(idx_done),
                                pass_num,
                                None,
                                None,
                                idx_done == total_paras - 1,
                            )
                        except Exception as exc2:
                            err_msg = cls._log_engine_error("_run_parallel_generation(retry)", exc2, paragraph_idx=idx_done)
                            failed_txt = f"[NO HUMANIZADO - FALLO DE MOTOR] {orig_p}"
                            slot_res = {
                                "para_idx": idx_done,
                                "original_paragraph": orig_p,
                                "triaged_skip": False,
                                "fallback_failed": True,
                                "engine_error_reason": err_msg,
                                "candidate_a_text": failed_txt,
                                "candidate_b_text": failed_txt,
                                "tiempo_segundos": 0.1,
                                "micro_blocks_count": 1,
                                "variants": [{
                                    "profile_id": "fallback_failed",
                                    "profile_name": "[NO HUMANIZADO - FALLO DE MOTOR]",
                                    "text": failed_txt,
                                    "ai_probability": 95.0,
                                    "fallback_failed": True,
                                    "engine_error_reason": err_msg,
                                    "integrity": {"is_valid": False, "reasons": [f"[NO HUMANIZADO - FALLO DE MOTOR] {err_msg}"]},
                                }],
                                "candidates_generated": 0,
                                "applied_tags": doc_dyn_bundle["applied_tags"],
                                "sandbox_rule_id": active_sandbox_rule_id,
                                "token_usage": None,
                            }
                    generated_map[idx_done] = slot_res
                    top_v_txt = str(((slot_res.get("variants") or [{}])[0]).get("text", ""))
                    if top_v_txt and not slot_res.get("fallback_failed", False):
                        _record_doc_opening_and_connector(top_v_txt)
                    attempts_by_para[idx_done] = max(attempts_by_para.get(idx_done, 0), pass_num)
                    p_sec = float(slot_res.get("tiempo_segundos", 0.2))
                    paragraph_times_sec[idx_done] = round(paragraph_times_sec.get(idx_done, 0.0) + p_sec, 2)
                    total_candidates_gen += int(slot_res.get("candidates_generated", 0))
                    if slot_res.get("token_usage"):
                        has_real_tokens = True
                        sum_prompt_tokens += int(slot_res["token_usage"].get("prompt_tokens", 0))
                        sum_completion_tokens += int(slot_res["token_usage"].get("completion_tokens", 0))
                    if pass_num == 1:
                        completed_count += 1
                    _emit_progressive_paragraph(idx_done, slot_res)
                    _notify(
                        f"Procesando párrafo {completed_count} de {total_paras} • Párrafo #{idx_done+1} "
                        f"({slot_res.get('distillation_model', engine_info.get('model', 'qwen2.5:3b'))} en {p_sec:.2f}s — Intento #{pass_num})",
                        completed_count,
                        total_paras,
                    )
            return generated_map

        # Ejecutar Pasada 1 sobre los párrafos que no pasaron triaje
        p1_sources = {idx_p: cleaned_paragraphs[idx_p] for idx_p in indices_to_rewrite}
        p1_gen = _run_parallel_generation(
            pass_num=1,
            source_paragraphs_by_idx=p1_sources,
            reference_prev_paragraphs=cleaned_paragraphs,
        )
        for idx_k, slot_v in p1_gen.items():
            paragraph_slots[idx_k] = slot_v

        # Si se canceló en medio de Pasada 1, rellenar los párrafos pendientes con el original para ensamblar sin fallos
        for idx_fill in range(total_paras):
            if paragraph_slots[idx_fill] is None:
                orig_f = cleaned_paragraphs[idx_fill]
                paragraph_slots[idx_fill] = {
                    "para_idx": idx_fill,
                    "original_paragraph": orig_f,
                    "triaged_skip": True,
                    "fallback_failed": False,
                    "candidate_a_text": orig_f,
                    "candidate_b_text": orig_f,
                    "tiempo_segundos": 0.0,
                    "micro_blocks_count": 1,
                    "variants": [{"profile_name": "Cancelado por usuario", "text": orig_f, "ai_probability": 50.0, "integrity": {"is_valid": True, "reasons": []}}],
                    "candidates_generated": 0,
                    "applied_tags": ["Cancelado por usuario"],
                    "sandbox_rule_id": None,
                    "token_usage": None,
                }

        # =====================================================================
        # PASO 3: ENSAMBLADO ANTES DE PUNTUAR + JUEZ INTERNO DE 3 CAPAS (PASADA 1)
        # =====================================================================
        valid_slots = [s for s in paragraph_slots if s is not None]
        assembled_p1 = HybridEvaluatorAssemblerService.assemble_document_versions(
            paragraphs_slots=valid_slots,
            num_versions_to_assemble=num_assembled_to_eval,
        )
        eval_p1 = HybridEvaluatorAssemblerService.evaluate_assembled_versions(
            assembled_versions=assembled_p1,
            original_full_text=sanitized_input,
            protected_words=prot_list,
            remote_endpoint=remote_endpoint,
            text_type=doc_dyn_bundle["text_type"],
            paragraph_times=paragraph_times_sec,
        )

        # Bloque 4 (Punto 17) — Guardar Snapshot de Pasada 1 en memoria para el botón "Volver a Pasada 1"
        winner_paras_p1 = cls.split_paragraphs_strict(eval_p1["winner_text"])
        pass_1_snapshot = {
            "text": eval_p1["winner_text"],
            "profile": eval_p1["winner_profile"],
            "audit": eval_p1["winner_audit"],
            "paragraphs": list(winner_paras_p1),
        }

        best_eval = eval_p1
        best_slots_by_idx: dict[int, dict] = {
            i: paragraph_slots[i] for i in range(total_paras) if paragraph_slots[i] is not None
        }
        total_assembled_evaluated = eval_p1["evaluated_versions_count"]
        passes_used = 1 if indices_to_rewrite else 0
        early_stopped = False

        l3_p1_pen = eval_p1["winner_audit"].get("layer3_compound_patterns", {}).get("total_humanity_penalty", 0.0)
        changes_log.append(
            f"Pasada 1 (Destilación + Narración → Juez 3 Capas): {eval_p1['evaluated_versions_count']} versión(es) evaluada(s) "
            f"por [{eval_p1['evaluator_mode']}] → Ganadora: «{eval_p1['winner_profile']}» "
            f"({eval_p1['winner_audit']['human_probability']:.1f}% Humano / {eval_p1['winner_audit']['ai_probability']:.1f}% IA"
            f"{f' • Penalización Capa 3: -{l3_p1_pen:.0f} pts' if l3_p1_pen > 0 else ''} • Techo estricto: ≤45% IA)."
        )

        # =====================================================================
        # PASO 4 (PARTE 3.5): BUCLE ESTRICTO <= 45% IA (MÁX. 3 INTENTOS + EARLY STOPPING < 4 PTS)
        # Registro exclusivo de decisiones del Juez en `judge_decisions_log` (NUNCA en el texto)
        # =====================================================================
        judge_decisions_log: list[dict] = []
        for idx_tr in range(total_paras):
            sl_tr = paragraph_slots[idx_tr]
            if sl_tr and sl_tr.get("cache_hit"):
                c_ai = float((sl_tr.get("variants") or [{}])[0].get("ai_probability", 0.0))
                judge_decisions_log.append({
                    "paragraph": idx_tr + 1,
                    "attempt": 0,
                    "action": "triaje",
                    "ai_before": c_ai,
                    "ai_after": c_ai,
                    "reason": "Reutilizado desde caché LRU en RAM",
                    "summary": f"Párrafo #{idx_tr + 1} — Reutilizado al instante desde caché RAM ({c_ai:.1f}% IA)",
                })
            elif sl_tr and sl_tr.get("triaged_skip"):
                tr_ai = float(sl_tr.get("triage_ai", 0.0))
                judge_decisions_log.append({
                    "paragraph": idx_tr + 1,
                    "attempt": 0,
                    "action": "triaje",
                    "ai_before": tr_ai,
                    "ai_after": tr_ai,
                    "reason": "Superó triaje rápido <45% IA",
                    "summary": f"Párrafo #{idx_tr + 1} — Conservado en triaje rápido ({tr_ai:.1f}% IA < 45%)",
                })
            elif sl_tr and sl_tr.get("fallback_failed"):
                err_r = str(sl_tr.get("engine_error_reason") or "Fallo de motor")
                judge_decisions_log.append({
                    "paragraph": idx_tr + 1,
                    "attempt": 1,
                    "action": "alerta",
                    "ai_before": 95.0,
                    "ai_after": 95.0,
                    "reason": err_r,
                    "summary": f"Párrafo #{idx_tr + 1} — Fallo de motor en Pasada 1 ({err_r})",
                })

        p1_scores_map = {
            int(ps.get("idx", ps.get("paragraph_index", i))): ps
            for i, ps in enumerate(eval_p1["winner_audit"].get("paragraph_scores", []))
        }
        for idx_p1 in range(total_paras):
            if paragraph_slots[idx_p1] and paragraph_slots[idx_p1].get("triaged_skip"):
                continue
            ps1 = p1_scores_map.get(idx_p1)
            if ps1:
                ai1 = float(ps1.get("ai_probability", 0.0))
                if ai1 <= 45.0 and not ps1.get("vetoed", False):
                    judge_decisions_log.append({
                        "paragraph": idx_p1 + 1,
                        "attempt": 1,
                        "action": "aprobado",
                        "ai_before": ai1,
                        "ai_after": ai1,
                        "reason": "Cumplió techo <=45% IA en Pasada 1",
                        "summary": f"Párrafo #{idx_p1 + 1} — Intento 1 aprobado ({ai1:.1f}% IA)",
                    })

        is_online_engine = engine_info.get("level", 0) in (1, 2, 3)
        effective_max_attempts = max_paragraph_attempts if is_online_engine else 1
        early_stopped_paras: set[int] = set()
        early_stopped_count = 0

        for attempt_num in range(2, effective_max_attempts + 1):
            if _is_cancelled():
                was_cancelled = True
                changes_log.append("Proceso detenido por el usuario antes de completar el bucle correctivo.")
                judge_decisions_log.append({
                    "paragraph": 0,
                    "attempt": attempt_num,
                    "action": "cancelado",
                    "ai_before": float(best_eval["winner_audit"].get("ai_probability", 0.0)),
                    "ai_after": float(best_eval["winner_audit"].get("ai_probability", 0.0)),
                    "reason": "Cancelado por el usuario",
                    "summary": "Proceso detenido manualmente por el usuario",
                })
                break

            curr_audit = best_eval["winner_audit"]
            curr_paras_list = cls.split_paragraphs_strict(best_eval["winner_text"])
            needing_corr_list = curr_audit.get("paragraphs_needing_correction", [])
            paras_above_45 = curr_audit.get("paragraphs_above_45", [])
            avg_global_aligned = bool(curr_audit.get("avg_global_aligned", True))
            global_ai_curr = float(curr_audit.get("ai_probability", 0.0))

            # Construir mapa de párrafos que necesitan corrección en este intento (excluyendo los detenidos por Early Stopping)
            corr_sources: dict[int, str] = {}
            failures_by_idx: dict[int, list[str]] = {}
            pre_corr_ai_by_idx: dict[int, float] = {
                int(ps.get("idx", ps.get("paragraph_index", i))): float(ps.get("ai_probability", 50.0))
                for i, ps in enumerate(curr_audit.get("paragraph_scores", []))
            }

            for nc in needing_corr_list:
                idx_nc = int(nc.get("idx", nc.get("paragraph_index", -1)))
                if 0 <= idx_nc < len(cleaned_paragraphs) and idx_nc not in early_stopped_paras:
                    corr_sources[idx_nc] = cleaned_paragraphs[idx_nc]
                    failures_by_idx[idx_nc] = list(nc.get("reasons", [f"Supera techo <=45% IA ({nc.get('ai_probability', 50)}% IA)"]))

            for idx_45 in paras_above_45:
                i45 = int(idx_45)
                if 0 <= i45 < len(cleaned_paragraphs) and i45 not in corr_sources and i45 not in early_stopped_paras:
                    corr_sources[i45] = cleaned_paragraphs[i45]
                    failures_by_idx[i45] = ["Supera techo estricto <=45% IA"]

            if not corr_sources and (global_ai_curr > 45.0 or not avg_global_aligned):
                p_scores = curr_audit.get("paragraph_scores", [])
                if p_scores:
                    eligible_ps = [
                        x for x in p_scores
                        if int(x.get("idx", x.get("paragraph_index", -1))) not in early_stopped_paras
                    ]
                    if eligible_ps:
                        worst_ps = max(eligible_ps, key=lambda x: float(x.get("ai_probability", 0.0)))
                        w_idx = int(worst_ps.get("idx", worst_ps.get("paragraph_index", 0)))
                        if 0 <= w_idx < len(cleaned_paragraphs) and float(worst_ps.get("ai_probability", 0.0)) > 35.0:
                            corr_sources[w_idx] = cleaned_paragraphs[w_idx]
                            failures_by_idx[w_idx] = [
                                f"Párrafo con mayor pico ({worst_ps.get('ai_probability', 46):.1f}% IA) eleva el global ({global_ai_curr:.1f}% IA)"
                            ]

            if not corr_sources:
                break

            passes_used = attempt_num
            _notify(
                f"Bucle Correctivo ≤45% IA (Intento #{attempt_num}/{effective_max_attempts}): Corrigiendo {len(corr_sources)} párrafo(s)...",
                total_paras,
                total_paras,
            )

            gen_corr = _run_parallel_generation(
                pass_num=attempt_num,
                source_paragraphs_by_idx=corr_sources,
                copied_to_avoid=best_eval.get("winner_copied_phrases", []),
                reference_prev_paragraphs=curr_paras_list if curr_paras_list else cleaned_paragraphs,
                failures_by_idx=failures_by_idx,
            )

            # Conservar siempre la mejor versión por párrafo + Early Stopping si no mejora >= 4.0 puntos
            for idx_c, new_slot in gen_corr.items():
                prev_best_slot = best_slots_by_idx.get(idx_c)
                short_reason = "; ".join(str(r) for r in (failures_by_idx.get(idx_c) or ["Supera 45% IA"])[:2])[:90]
                ai_before_p = pre_corr_ai_by_idx.get(idx_c, 50.0)
                if prev_best_slot is None:
                    best_slots_by_idx[idx_c] = new_slot
                    paragraph_slots[idx_c] = new_slot
                else:
                    prev_v0 = (prev_best_slot.get("variants") or [{}])[0]
                    new_v0 = (new_slot.get("variants") or [{}])[0]
                    prev_ai = float(prev_v0.get("ai_probability", ai_before_p))
                    new_ai = float(new_v0.get("ai_probability", 100.0))
                    improvement_pts = prev_ai - new_ai

                    if not new_slot.get("fallback_failed", False) and (new_ai <= prev_ai or prev_best_slot.get("fallback_failed", False)):
                        best_slots_by_idx[idx_c] = new_slot
                        paragraph_slots[idx_c] = new_slot
                        kept_ai = new_ai
                    else:
                        prev_best_slot["attempt_number"] = attempt_num
                        paragraph_slots[idx_c] = prev_best_slot
                        kept_ai = prev_ai

                    status_after = "aprobado" if kept_ai <= 45.0 else "pendiente"
                    judge_decisions_log.append({
                        "paragraph": idx_c + 1,
                        "attempt": attempt_num,
                        "action": "reintento_aprobado" if kept_ai <= 45.0 else "reintento",
                        "ai_before": round(prev_ai, 1),
                        "ai_after": round(kept_ai, 1),
                        "reason": short_reason,
                        "summary": (
                            f"Párrafo #{idx_c + 1} — Intento {attempt_num - 1} rechazado ({prev_ai:.1f}% IA: {short_reason}) "
                            f"-> Reintento {attempt_num} {status_after} ({kept_ai:.1f}% IA)"
                        ),
                    })

                    # Early Stopping: si la mejora respecto al intento previo es menor a 4.0 puntos, detener reintentos de este párrafo
                    if improvement_pts < early_stop_min_delta:
                        early_stopped = True
                        early_stopped_paras.add(idx_c)
                        early_stopped_count += 1
                        changes_log.append(
                            f"Early Stopping en Párrafo #{idx_c+1} (Intento #{attempt_num}): mejora de {improvement_pts:+.1f} pts "
                            f"(< {early_stop_min_delta:.1f} pts mínimo) → Se conserva mejor versión."
                        )
                        judge_decisions_log.append({
                            "paragraph": idx_c + 1,
                            "attempt": attempt_num,
                            "action": "early_stop",
                            "ai_before": round(prev_ai, 1),
                            "ai_after": round(kept_ai, 1),
                            "reason": f"Mejora {improvement_pts:+.1f} pts < {early_stop_min_delta:.1f} pts",
                            "summary": (
                                f"Párrafo #{idx_c + 1} — Early Stopping en intento {attempt_num} "
                                f"(mejora {improvement_pts:+.1f} pts < {early_stop_min_delta:.0f} pts; se conserva {kept_ai:.1f}% IA)"
                            ),
                        })

            valid_slots_corr = [paragraph_slots[i] for i in range(total_paras) if paragraph_slots[i] is not None]
            assembled_corr = HybridEvaluatorAssemblerService.assemble_document_versions(
                paragraphs_slots=valid_slots_corr,
                num_versions_to_assemble=num_assembled_to_eval,
            )
            eval_corr = HybridEvaluatorAssemblerService.evaluate_assembled_versions(
                assembled_versions=assembled_corr,
                original_full_text=sanitized_input,
                protected_words=prot_list,
                remote_endpoint=remote_endpoint,
                text_type=doc_dyn_bundle["text_type"],
                paragraph_times=paragraph_times_sec,
            )
            total_assembled_evaluated += eval_corr["evaluated_versions_count"]

            if eval_corr["winner_audit"]["ai_probability"] <= best_eval["winner_audit"]["ai_probability"]:
                best_eval = eval_corr

            changes_log.append(
                f"Bucle ≤45% IA (Intento #{attempt_num}/{effective_max_attempts} sobre {len(corr_sources)} párrafo(s)): "
                f"Global realista → {best_eval['winner_audit']['human_probability']:.1f}% Humano / "
                f"{best_eval['winner_audit']['ai_probability']:.1f}% IA (MAD: ±{best_eval['winner_audit'].get('mad_ai', 0):.1f}%)."
            )

            if (
                best_eval["winner_audit"]["ai_probability"] <= 45.0
                and len(best_eval["winner_audit"].get("paragraphs_above_45", [])) == 0
                and best_eval["winner_audit"].get("avg_global_aligned", True)
            ):
                break

        # Verificar si tras el tope de intentos algún párrafo quedó por encima de 45% IA y marcarlo con alerta visible
        final_p_scores = {
            int(ps.get("idx", ps.get("paragraph_index", i))): ps
            for i, ps in enumerate(best_eval["winner_audit"].get("paragraph_scores", []))
        }
        for idx_p in range(total_paras):
            ps_fin = final_p_scores.get(idx_p)
            p_ai_fin = float(ps_fin.get("ai_probability", 0.0)) if ps_fin else 0.0
            sl_fin = paragraph_slots[idx_p]
            if (
                not was_cancelled
                and not force_sandbox
                and sl_fin is not None
                and not sl_fin.get("fallback_failed", False)
                and not sl_fin.get("triaged_skip", False)
                and p_ai_fin <= 45.0
            ):
                cls._put_cached_paragraph_slot(
                    cls._make_paragraph_cache_key(cleaned_paragraphs[idx_p], level, skill_mode, style_profile),
                    sl_fin,
                )
            if p_ai_fin > 45.0:
                failed_to_reach_45_by_para[idx_p] = True
                att_tot = max(1, attempts_by_para.get(idx_p, 1))
                changes_log.append(
                    f"[Alerta] Párrafo #{idx_p+1}: No alcanzó <45% IA tras {att_tot} intento(s) "
                    f"(se conservó la mejor versión: {p_ai_fin:.1f}% IA)."
                )
                judge_decisions_log.append({
                    "paragraph": idx_p + 1,
                    "attempt": att_tot,
                    "action": "alerta",
                    "ai_before": p_ai_fin,
                    "ai_after": p_ai_fin,
                    "reason": "Supera techo 45% tras tope de intentos",
                    "summary": f"Párrafo #{idx_p + 1} — No alcanzó <=45% IA tras {att_tot} intento(s) (mejor versión: {p_ai_fin:.1f}% IA)",
                })

        # Registrar detalles de la Pasada Final de Burstiness (Post-elección — Punto 1.3)
        burst_info = best_eval.get("burstiness_final_pass", {})
        if burst_info.get("variations_applied", 0) > 0:
            for b_det in burst_info.get("details", []):
                changes_log.append(f"Pasada Final de Burstiness (Post-elección): {b_det}")

        current_text = best_eval["winner_text"]
        audit_curr = best_eval["winner_audit"]
        avg_sim = round(float(best_eval.get("winner_similarity", 35.0)), 1)
        audit_curr["lexical_similarity"] = avg_sim

        # Construir traza por párrafo incluyendo tiempo en segundos por párrafo y flujo Destilación -> Narración
        humanized_paragraphs = cls.split_paragraphs_strict(current_text)
        step_trace_by_para = []
        tiempos_por_parrafo_lista = []
        for p_idx in range(len(cleaned_paragraphs)):
            slot = paragraph_slots[p_idx]
            p_sec_val = float(paragraph_times_sec.get(p_idx, slot.get("tiempo_segundos", 0.1) if slot else 0.1))
            tiempos_por_parrafo_lista.append({"parrafo": p_idx + 1, "tiempo_segundos": p_sec_val})
            if slot and slot.get("triaged_skip"):
                step_trace_by_para.append([
                    f"Triaje Rápido (<45% IA: {slot.get('triage_ai', 0):.1f}% IA → Intacto en {p_sec_val:.2f}s)"
                ])
            else:
                b_cnt = len(slot.get("validated_bullets", [])) if slot else 3
                d_mod = slot.get("distillation_model", cls.MODELO_DESTILACION) if slot else cls.MODELO_DESTILACION
                att_n = max(1, attempts_by_para.get(p_idx, 1))
                trace_p = [
                    f"Paso A: Destilación ({b_cnt} viñetas con {d_mod})",
                    f"Paso B: Narración ({best_eval['winner_profile']} • {att_n} intento(s))",
                    f"Juez 3 Capas ({p_sec_val:.2f}s)",
                ]
                if burst_info.get("variations_applied", 0) > 0:
                    trace_p.append("Burstiness Post-elección")
                step_trace_by_para.append(trace_p)

        avg_para_sec = round(sum(x["tiempo_segundos"] for x in tiempos_por_parrafo_lista) / max(1, len(tiempos_por_parrafo_lista)), 2)
        w_in = metrics_before["word_count"]
        w_out = len(current_text.split())
        audit_curr["word_count"] = w_out

        if has_real_tokens and (sum_prompt_tokens + sum_completion_tokens) > 0:
            token_usage = {
                "prompt_tokens": sum_prompt_tokens,
                "completion_tokens": sum_completion_tokens,
                "total_tokens": sum_prompt_tokens + sum_completion_tokens,
                "source": "ollama" if engine_info["level"] == 1 else "cloud",
            }
        else:
            p_est = cls.estimate_tokens(sanitized_input)
            c_est = cls.estimate_tokens(current_text)
            token_usage = {
                "prompt_tokens": p_est,
                "completion_tokens": c_est,
                "total_tokens": p_est + c_est,
                "source": "estimated",
            }

        token_usage["formatted"] = (
            f"Párrafos: {total_paras}/{total_paras} ({triaged_count} triaje <45% IA) | "
            f"Tiempo/párrafo: {avg_para_sec:.2f}s | "
            f"Juez 3 Capas: {total_assembled_evaluated} ensamblados ({best_eval['winner_profile']}) | "
            f"Entrada: {w_in} → Salida: {w_out} pal. ({int(round((w_out/max(1,w_in))*100))}%)"
        )

        diff_breakdown = cls.build_diff_breakdown_difflib(
            orig_text=sanitized_input,
            human_text=current_text,
            level=level,
            engine_badge=active_badge,
            style_profile=style_profile,
            unicode_diff_entry=unicode_rep["diff_entry"],
            protected_words=prot_list,
            step_trace_by_para=step_trace_by_para,
            paragraph_scores=audit_curr.get("paragraph_scores", []),
            voice_consistency=audit_curr.get("voice_consistency"),
            consecutive_structure_check=audit_curr.get("consecutive_structure_check"),
            winning_profiles_by_para=best_eval.get("winner_paragraph_profiles", []),
            fallback_flags_by_para=best_eval.get("winner_paragraph_fallbacks", []),
            paragraph_slots=paragraph_slots,
            pass_1_paragraphs=pass_1_snapshot["paragraphs"],
            attempts_by_para=attempts_by_para,
            failed_to_reach_45_by_para=failed_to_reach_45_by_para,
        )

        # Juez de Coherencia + Reparación Quirúrgica + Sanitización final de micro-marcas de IA
        coherence_res = cls.surgical_repair_coherence_and_leaks(
            candidate_text=current_text,
            original_text=sanitized_input,
            engine_info=engine_info,
        )
        if coherence_res["text"]:
            current_text = coherence_res["text"]
        if coherence_res["veto_triggered"]:
            ai_before_rep = float(audit_curr.get("ai_probability", 0.0))
            audit_curr = StrictAdversarialAuditor.audit_paragraphs_with_veto(
                current_text,
                reference_original=sanitized_input,
                per_paragraph_veto_threshold=realistic_target_ai,
            )
            ai_after_rep = float(audit_curr.get("ai_probability", 0.0))
            issues_snip = "; ".join(coherence_res["issues_found"][:2])
            judge_decisions_log.append({
                "paragraph": 0,
                "attempt": 0,
                "action": "reintento_aprobado",
                "ai_before": ai_before_rep,
                "ai_after": ai_after_rep,
                "reason": issues_snip or "Reparación quirúrgica de coherencia",
                "summary": (
                    f"Veto de Coherencia activado: {coherence_res['repaired_paragraphs']} párrafo(s) "
                    f"reparado(s) quirúrgicamente ({issues_snip})."
                ),
            })

        audit_report_card = cls.build_final_audit_report_card(
            original_text=sanitized_input,
            humanized_text=current_text,
            audit_after=audit_curr,
            protected_words=prot_list,
        )
        audit_curr["judge_decisions_log"] = judge_decisions_log
        audit_report_card["judge_decisions_log"] = judge_decisions_log

        # Módulo 4 + Punto 7 + Bloque 1.1: El Juez Interno NUNCA aprueba un texto con > 45.0% de IA
        final_l3_hits = audit_curr.get("layer3_compound_patterns", {}).get("matches_count", 0)
        final_vetoed = bool(audit_curr.get("paragraph_veto_triggered", False))
        is_approved_final = (
            audit_curr["ai_probability"] <= 45.0
            and final_l3_hits == 0
            and not final_vetoed
            and len(audit_curr.get("paragraphs_above_45", [])) == 0
        )
        if is_approved_final and hasattr(LearningManager, "learn_thematic_nouns_from_approved_text"):
            try:
                LearningManager.learn_thematic_nouns_from_approved_text(
                    current_text,
                    text_type=doc_dyn_bundle["text_type"],
                )
            except Exception:
                pass
        if save_to_history and is_approved_final:
            HistoryManager.add_entry(
                original_text=text,
                humanized_text=current_text,
                skill=skill_mode,
                level=level,
                ai_probability=audit_curr["ai_probability"],
                length_mode=length_mode,
                token_summary=token_usage["formatted"],
                protected_words=prot_list,
            )

        return {
            "original_text": text,
            "sanitized_input": sanitized_input,
            "humanized_text": current_text,
            "cancelled": was_cancelled,
            "early_stopped_count": early_stopped_count,
            "metrics_before": metrics_before,
            "metrics_after": audit_curr,
            "audit_report_card": audit_report_card,
            "judge_decisions_log": judge_decisions_log,
            "pass_1_snapshot": pass_1_snapshot,
            "attempts_by_paragraph": attempts_by_para,
            "failed_to_reach_45_by_paragraph": failed_to_reach_45_by_para,
            "changes_log": changes_log,
            "diff_breakdown": diff_breakdown,
            "engine_used": active_badge,
            "engine_info": {**engine_info, "badge": active_badge},
            "evaluator_mode": best_eval.get("evaluator_mode", "local"),
            "winning_profile": best_eval["winner_profile"],
            "iterations_used": max(1, passes_used),
            "gatekeeper_auto_rejections": 1 if early_stopped else 0,
            "gatekeeper_passed": is_approved_final,
            "gatekeeper_threshold": realistic_target_ai,
            "realistic_ai_target_threshold": realistic_target_ai,
            "tiempos_por_parrafo": tiempos_por_parrafo_lista,
            "tiempo_promedio_parrafo": avg_para_sec,
            "lexical_similarity": avg_sim,
            "triaged_paragraphs_count": triaged_count,
            "candidates_generated_total": total_candidates_gen,
            "assembled_texts_evaluated": total_assembled_evaluated,
            "burstiness_final_pass": burst_info,
            "active_sandbox_rule_id": active_sandbox_rule_id,
            "evolution_tier": current_tier,
            "applied_rules_tags": doc_dyn_bundle["applied_tags"],
            "step_trace_by_para": step_trace_by_para,
            "similar_case_label": f"{best_eval['winner_profile']} • Destilación+Narración • Lote 3+3 ({doc_dyn_bundle['text_type'].capitalize()})",
            "paragraph_count_in": len(cleaned_paragraphs),
            "paragraph_count_out": len(humanized_paragraphs),
            "level_used": level,
            "length_mode": length_mode,
            "skill_mode": skill_mode,
            "protected_terms": prot_list,
            "unicode_report": unicode_rep,
            "token_usage": token_usage,
            "semantic_similarity": round(100.0 - (avg_sim * 0.15), 1),
        }


SAMPLE_AI_TEXT = (
    "En el vertiginoso mundo actual, la inteligencia artificial se ha convertido en un catalizador "
    "crucial para el desarrollo tecnológico de las empresas modernas, destacando la importancia de "
    "adoptar soluciones integrales.\n\n"
    "Además, es importante destacar que la automatización de procesos permite optimizar los recursos "
    "disponibles, garantizando una eficiencia operativa sin precedentes dentro de las organizaciones modernas.\n\n"
    "Por otro lado, cabe señalar que este paradigma multifacético requiere un enfoque meticuloso para "
    "abordar los desafíos éticos, fomentando así una sinergia fundamental entre los sistemas digitales "
    "y el talento humano. En conclusión, la implementación de estas herramientas resulta invaluable "
    "para navegar con éxito hacia el futuro."
)

SAMPLE_HUMANIZED_PREVIEW = (
    "Hoy la inteligencia artificial impulsa a los negocios. "
    "Por eso conviene aplicar herramientas prácticas que resuelvan problemas reales desde la base en el trabajo diario.\n\n"
    "Automatizar las tareas repetitivas ahorra tiempo y presupuesto. "
    "Gracias a ello, los equipos trabajan con mucha mayor agilidad en sus operaciones diarias sin desgastarse en procesos manuales.\n\n"
    "Este escenario exige cuidar cada decisión moral. "
    "Cuando combinamos los programas digitales con el criterio de las personas, usar esta tecnología "
    "marca la diferencia para sostener resultados sólidos a largo plazo."
)

HumanizerEngine = TextHumanizerEngine


# =========================================================================
# FUNCIONES INDEPENDIENTES A NIVEL DE MÓDULO (PASO 1, PASO 3, PUNTO 1 Y PUNTO 7)
# =========================================================================
def clean_ai_cliches_and_banned(
    texto: str,
    banned_phrases: list[str] | None = None,
    protected_terms: list[str] | None = None,
) -> str:
    return TextHumanizerEngine.clean_ai_cliches_and_banned(
        texto=texto,
        banned_phrases=banned_phrases,
        protected_terms=protected_terms,
    )


def extraer_terminos_tecnicos(parrafo_original: str, glosario_usuario: list[str] | str | None = None) -> list[str]:
    return TextHumanizerEngine.extraer_terminos_tecnicos(parrafo_original, glosario_usuario=glosario_usuario)


def destilacion(parrafo_original: str, engine_info: dict | None = None) -> str:
    return TextHumanizerEngine.destilacion(parrafo_original, engine_info=engine_info)


def narracion_A(
    vinetas: str,
    terminos_tecnicos: list[str] | str,
    longitud_objetivo: int,
    engine_info: dict | None = None,
    inicio_anterior: str = "",
    cierre_anterior: str = "",
    para_idx: int = 0,
    allow_offline_fallback: bool = True,
) -> str:
    return TextHumanizerEngine.narracion_A(
        vinetas,
        terminos_tecnicos,
        longitud_objetivo,
        engine_info=engine_info,
        inicio_anterior=inicio_anterior,
        cierre_anterior=cierre_anterior,
        para_idx=para_idx,
        allow_offline_fallback=allow_offline_fallback,
    )


def narracion_B(
    vinetas: str,
    terminos_tecnicos: list[str] | str,
    longitud_objetivo: int,
    engine_info: dict | None = None,
    inicio_anterior: str = "",
    cierre_anterior: str = "",
    para_idx: int = 0,
    allow_offline_fallback: bool = True,
) -> str:
    return TextHumanizerEngine.narracion_B(
        vinetas,
        terminos_tecnicos,
        longitud_objetivo,
        engine_info=engine_info,
        inicio_anterior=inicio_anterior,
        cierre_anterior=cierre_anterior,
        para_idx=para_idx,
        allow_offline_fallback=allow_offline_fallback,
    )


def rehacer_parrafo_individual(
    full_original_text: str,
    full_current_humanized_text: str,
    paragraph_index: int,
    level: str = "Medio",
    skill_mode: str = "Estándar Natural",
    protected_words: str | list[str] | None = None,
) -> dict:
    return TextHumanizerEngine.rehumanize_single_paragraph(
        full_original_text=full_original_text,
        full_current_humanized_text=full_current_humanized_text,
        paragraph_index=paragraph_index,
        level=level,
        skill_mode=skill_mode,
        protected_words=protected_words,
    )


