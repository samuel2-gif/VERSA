import os
import re
import copy
import math
import json
import random
import shutil
import threading
from datetime import datetime
from typing import Callable, Optional
from .vector_rules_store import LocalRulesVectorStore

CONFIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config")
LOGS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs")
LEARNING_FILE = os.path.join(CONFIG_DIR, "learning_data.json")
LEARNING_BACKUP_FILE = os.path.join(CONFIG_DIR, "learning_data.backup.json")
PATRONES_IA_FILE = os.path.join(CONFIG_DIR, "patrones_ia.json")
BENCHMARK_FILE = os.path.join(CONFIG_DIR, "benchmark_texts.json")
DRAFT_AUTOSAVE_FILE = os.path.join(CONFIG_DIR, "draft_autosave.json")
HUMAN_EXAMPLES_FILE = os.path.join(CONFIG_DIR, "human_reference_examples.json")
DEBUG_CANDIDATAS_FILE = os.path.join(LOGS_DIR, "debug_candidatas.json")
DEBUG_RECHAZOS_LOG_FILE = os.path.join(LOGS_DIR, "debug_rechazos.jsonl")
HISTORY_FILE = os.path.join(CONFIG_DIR, "history.json")
_TELEMETRY_LOCK = threading.Lock()
_BENCHMARK_LOCK = threading.Lock()
_CACHE_LOCK = threading.RLock()


class LearningManager:
    """
    Sistema de Aprendizaje Evolutivo, Reglas Dinámicas 3+3, Curador en 2 Etapas,
    Sandbox A/B (5%–10%), Reputación de Colaboradores y Rollback Automático:
    - REGLA INAMOVIBLE: Mantiene 100% intacta la fórmula calibrada de `calculate_points_delta`
      (< 5% error gana puntos, 5%–9.9% se mantiene, >= 10% pierde puntos por cada bloque de 10%).
    - Bloque 1.5: Calibración asíncrona en hilo secundario (`threading.Thread(..., daemon=True)`).
    - Bloque 2.3 y 2.4: Extracción de 2–3 Ejemplos Humanos Reales (Few-Shot) y selector de modelo Ollama ligero.
    - Bloque 3.1: Clasificación en `reglas_positivas` y `reglas_negativas` con selección 3+3 por tipo de texto
      (académico, narrativo o descriptivo).
    - Bloque 4: Filtro Curador en 2 etapas, Sandbox A/B con presupuesto de exploración (5%–10%),
      Reputación de Colaboradores (inicia en 50 pts), Revisión Humana para casos límite y
      Versionado con Rollback Automático en `historial_versiones`.
    """

    POINTS_PER_UNIT = 5
    _STATE_CACHE: dict | None = None
    _PATTERNS_CACHE: dict | None = None
    _HUMAN_EXAMPLES_CACHE: list[dict] | None = None
    _HUMAN_STYLE_BASELINE_CACHE: dict[str, dict] = {}

    HUMAN_EXAMPLE_MODALITIES = {
        "estandar": "Estándar Natural",
        "fluido": "Cotidiano / Fluido",
        "academico": "Académico / Explicativo",
        "tecnico": "Técnico",
        "narrativo": "Narrativo",
        "descriptivo": "Descriptivo",
    }

    HUMAN_EXAMPLE_FRAMINGS = {
        "cualquiera": "Cualquiera",
        "narracion_a": "Oral A",
        "narracion_b": "Nota Técnica B",
    }

    DEFAULT_OLLAMA_MODEL = "versa-3b-v2"

    SUPPORTED_OLLAMA_MODELS = [
        "versa-3b-v2",
        "versa-3b",
        "qwen2.5:3b",
    ]

    # Sustantivos comunes y temáticos que NUNCA deben bloquearse como muletillas
    COMMON_THEMATIC_NOUNS_WHITELIST = {
        "mundo", "mundos", "nivel", "niveles", "escenario", "escenarios",
        "juego", "juegos", "videojuego", "videojuegos", "consola", "jugador", "jugadores",
        "cámara", "cámaras", "control", "controles", "sistema", "sistemas",
        "célula", "células", "cromosoma", "cromosomas", "núcleo", "núcleos", "tejido", "tejidos",
        "mitosis", "fase", "fases", "división", "organismo", "organismos",
        "paciente", "pacientes", "síntoma", "síntomas", "virus", "enfermedad", "tratamiento",
        "persona", "personas", "humano", "humanos", "vida", "cuerpo", "mente", "entorno",
        "tiempo", "espacio", "historia", "equipo", "equipos", "proceso", "procesos",
        "recurso", "recursos", "dato", "datos", "forma", "manera", "parte", "partes",
        "barrio", "barrios", "ciudad", "ciudades", "vivienda", "alquiler", "alquileres",
        "café", "grano", "taza", "aroma", "finca", "fincas", "internet", "página", "código",
    }

    NEVER_VALID_NOUNS = {
        "riesga", "riesga convertirse", "mundoides", "caldificativo", "preceptibles",
        "el resultado cambió toda esa etapa", "su impacto se nota de inmediato",
        "esa decisión transformó todo el conjunto", "ese cambio marcó una diferencia clara",
    }

    # Reglas Positivas base (Qué hacer) con efectividad por tipo de texto (Bloque 3.1)
    DEFAULT_POSITIVE_RULES = [
        {
            "id": "pos_vocabulario_cotidiano",
            "tag": "Vocabulario cotidiano claro",
            "rule": "Explica las ideas con palabras sencillas, naturales y cotidianas en español correcto, cambiando al menos el 40% del léxico formal.",
            "polarity": "positiva",
            "scores_by_type": {"academico": 9.6, "narrativo": 9.4, "descriptivo": 9.5},
            "priority": 10,
        },
        {
            "id": "pos_ritmo_variado",
            "tag": "Alternar frase corta (5-8 pal.) y mediana",
            "rule": "Combina dentro del párrafo una oración corta y directa (de 5 a 8 palabras sobre el mismo tema) con explicaciones medianas (de 15 a 24 palabras).",
            "polarity": "positiva",
            "scores_by_type": {"academico": 9.3, "narrativo": 9.7, "descriptivo": 9.4},
            "priority": 10,
        },
        {
            "id": "pos_cohesion_pronombres",
            "tag": "Conservar artículos y pronombres",
            "rule": "Conecta las oraciones manteniendo todos los artículos (el, la, los), pronombres (que, donde, su) y preposiciones (de, en, con, para).",
            "polarity": "positiva",
            "scores_by_type": {"academico": 9.5, "narrativo": 9.2, "descriptivo": 9.3},
            "priority": 10,
        },
        {
            "id": "pos_voz_activa_directa",
            "tag": "Sujeto claro y voz activa",
            "rule": "Inicia cada oración con sujeto concreto y verbo conjugado en voz activa, presentando primero el hecho o efecto práctico.",
            "polarity": "positiva",
            "scores_by_type": {"academico": 9.2, "narrativo": 9.5, "descriptivo": 9.0},
            "priority": 9,
        },
    ]

    # Reglas Negativas base (Qué evitar) con efectividad por tipo de texto (Bloque 3.1)
    DEFAULT_NEGATIVE_RULES = [
        {
            "id": "neg_cero_calcos",
            "tag": "Prohibido calcos ('riesga') o palabras raras",
            "rule": "Prohibido usar traducciones literales del inglés ('riesga') o palabras inventadas ('mundoides'); usa siempre español real ('corre el riesgo de', 'mundos').",
            "polarity": "negativa",
            "scores_by_type": {"academico": 9.8, "narrativo": 9.6, "descriptivo": 9.6},
            "priority": 10,
        },
        {
            "id": "neg_sin_gerundio_inicial",
            "tag": "Prohibido iniciar con gerundio (-ando/-iendo)",
            "rule": "Nunca empieces un párrafo u oración con gerundio (-ando, -iendo) ni con 'De + infinitivo' truncado.",
            "polarity": "negativa",
            "scores_by_type": {"academico": 9.4, "narrativo": 9.7, "descriptivo": 9.3},
            "priority": 10,
        },
        {
            "id": "neg_sin_adjetivos_poeticos",
            "tag": "Sin adjetivos dobles ni tono poético",
            "rule": "Elimina parejas de adjetivos exagerados ('atemporal y revolucionario', 'única e intrincada') y metáforas de folleto ('universo sensorial', 'su magia comienza').",
            "polarity": "negativa",
            "scores_by_type": {"academico": 9.1, "narrativo": 9.4, "descriptivo": 9.8},
            "priority": 10,
        },
        {
            "id": "neg_sin_conectores_ia",
            "tag": "Sin conectores rígidos de plantilla",
            "rule": "Evita conectores predecibles de IA ('en conclusión', 'cabe destacar', 'en última instancia', 'finalmente', 'asimismo').",
            "polarity": "negativa",
            "scores_by_type": {"academico": 9.6, "narrativo": 9.0, "descriptivo": 9.2},
            "priority": 9,
        },
    ]

    # Ejemplos Humanos Reales validados con mejores notas en el historial (Bloque 2.3 — Few-Shot)
    DEFAULT_REAL_HUMAN_EXAMPLES = [
        {
            "id": "hum_ex_1",
            "text_type": "academico",
            "human_pct": 94.0,
            "ai_pct": 2.3,
            "text": (
                "Automatizar las tareas repetitivas ahorra tiempo y presupuesto en la operación diaria. "
                "Gracias a eso, los equipos trabajan con mayor agilidad sin desgastarse en procesos manuales."
            ),
        },
        {
            "id": "hum_ex_2",
            "text_type": "narrativo",
            "human_pct": 93.8,
            "ai_pct": 2.3,
            "text": (
                "El estreno llegó en 1996 junto con la consola Nintendo 64. Antes el panorama era muy distinto, "
                "porque pasar del 2D al 3D complicaba el movimiento con controles rígidos y cámaras confusas."
            ),
        },
        {
            "id": "hum_ex_3",
            "text_type": "descriptivo",
            "human_pct": 92.5,
            "ai_pct": 3.1,
            "text": (
                "El grano nació en las zonas altas de Etiopía y hoy se consume en casi todo el mundo. "
                "Su sabor depende del clima, de la tierra y del tueste que libera aromas a cacao o fruta."
            ),
        },
    ]

    QUICK_RULE_CHIPS = {
        "parafraseo_profundo": {
            "id": "pos_vocabulario_cotidiano",
            "chip_label": "+ Parafraseo cotidiano",
            "tag": "Vocabulario cotidiano claro",
            "rule": DEFAULT_POSITIVE_RULES[0]["rule"],
            "polarity": "positiva",
            "priority": 10,
        },
        "oraciones_parejas": {
            "id": "pos_ritmo_variado",
            "chip_label": "+ Variar longitud (5-8 pal.)",
            "tag": "Alternar frase corta (5-8 pal.) y mediana",
            "rule": DEFAULT_POSITIVE_RULES[1]["rule"],
            "polarity": "positiva",
            "priority": 10,
        },
        "falta_cohesion": {
            "id": "pos_cohesion_pronombres",
            "chip_label": "+ Pronombres y cohesión",
            "tag": "Conservar artículos y pronombres",
            "rule": DEFAULT_POSITIVE_RULES[2]["rule"],
            "polarity": "positiva",
            "priority": 10,
        },
        "palabras_inventadas": {
            "id": "neg_cero_calcos",
            "chip_label": "+ Cero calcos/raras",
            "tag": "Prohibido calcos ('riesga') o palabras raras",
            "rule": DEFAULT_NEGATIVE_RULES[0]["rule"],
            "polarity": "negativa",
            "priority": 10,
        },
        "gerundio_inicial": {
            "id": "neg_sin_gerundio_inicial",
            "chip_label": "+ Sin gerundio inicial",
            "tag": "Prohibido iniciar con gerundio (-ando/-iendo)",
            "rule": DEFAULT_NEGATIVE_RULES[1]["rule"],
            "polarity": "negativa",
            "priority": 10,
        },
        "exceso_adjetivos": {
            "id": "neg_sin_adjetivos_poeticos",
            "chip_label": "+ Sin adjetivos poéticos",
            "tag": "Sin adjetivos dobles ni tono poético",
            "rule": DEFAULT_NEGATIVE_RULES[2]["rule"],
            "polarity": "negativa",
            "priority": 10,
        },
        "suena_robotico": {
            "id": "neg_sin_conectores_ia",
            "chip_label": "+ Sin conectores IA",
            "tag": "Sin conectores rígidos de plantilla",
            "rule": DEFAULT_NEGATIVE_RULES[3]["rule"],
            "polarity": "negativa",
            "priority": 9,
        },
    }

    # =========================================================================
    # CLASIFICADOR DE TIPO DE TEXTO Y SELECCIÓN DINÁMICA 3+3 (BLOQUE 3.1)
    # =========================================================================
    @classmethod
    def classify_text_type(cls, paragraph_text: str) -> str:
        """
        Bloque 3.1: Clasifica un párrafo como 'academico', 'narrativo' o 'descriptivo'
        para seleccionar el lote 3 Positivas + 3 Negativas más efectivo según el historial.
        """
        low = (paragraph_text or "").lower()
        acad_markers = (
            "proceso", "mediante", "sistema", "función", "célula", "datos", "análisis",
            "estudio", "política", "económ", "desarrollo", "tecnolog", "lenguaje", "código",
            "fenómeno", "estructura", "mecanismo", "inversión", "urbana", "social",
        )
        narr_markers = (
            "lanzado", "creó", "resolvió", "resolvieron", "permitió", "abandonó", "comenzó",
            "durante", "años", "historia", "cuando", "después", "equipo", "logró", "recorrido",
        )
        desc_markers = (
            "aroma", "sabor", "color", "textura", "espacio", "ambiente", "cálid", "intenso",
            "acidez", "dulzor", "visual", "sonor", "paisaje", "cafetería", "galería", "taza",
        )
        s_acad = sum(2 for m in acad_markers if m in low)
        s_narr = sum(2 for m in narr_markers if m in low) + len(re.findall(r"\b(?:19|20)\d{2}\b", low)) * 2
        s_desc = sum(2 for m in desc_markers if m in low)

        if s_narr > s_acad and s_narr >= s_desc:
            return "narrativo"
        if s_desc > s_acad and s_desc > s_narr:
            return "descriptivo"
        return "academico"

    @classmethod
    def check_and_consume_daily_sandbox_quota(
        cls,
        state: dict | None = None,
        consume: bool = False,
        force: bool = False,
    ) -> dict:
        """
        Punto 3.2 — Sandbox A/B con Presupuesto Fijo Diario (reiniciable cada 24 horas):
        Reemplaza el porcentaje variable por un cupo fijo de máximo `N` textos de prueba al día
        en `config/learning_data.json` para mantener el riesgo acotado sin importar el volumen de uso.
        """
        own_save = state is None
        if state is None:
            state = cls.load_data()

        quota = state.setdefault("sandbox_daily_quota", {
            "max_daily_tests": 5,
            "used_today": 0,
            "last_reset_timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "window_hours": 24,
        })
        max_daily = max(1, int(quota.get("max_daily_tests", 5)))
        used = int(quota.get("used_today", 0))
        last_reset_str = str(quota.get("last_reset_timestamp") or "")
        now = datetime.now()

        # Verificar si transcurrieron >= 24 horas desde el último reinicio
        elapsed_hours = 0.0
        try:
            clean_ts = last_reset_str.replace("T", " ")[:19]
            dt_last = datetime.strptime(clean_ts, "%Y-%m-%d %H:%M:%S")
            elapsed_hours = (now - dt_last).total_seconds() / 3600.0
        except Exception:
            elapsed_hours = 25.0

        if elapsed_hours >= float(quota.get("window_hours", 24)):
            used = 0
            quota["used_today"] = 0
            quota["last_reset_timestamp"] = now.strftime("%Y-%m-%d %H:%M:%S")
            if own_save:
                cls.save_data(state)

        can_explore = force or (used < max_daily)
        if can_explore and consume:
            quota["used_today"] = used + 1
            used = quota["used_today"]
            if own_save:
                cls.save_data(state)

        return {
            "allowed": can_explore,
            "used_today": used,
            "max_daily_tests": max_daily,
            "remaining_today": max(0, max_daily - used),
            "last_reset_timestamp": quota["last_reset_timestamp"],
        }

    @classmethod
    def set_daily_sandbox_quota(cls, max_daily_tests: int) -> dict:
        state = cls.load_data()
        quota = state.setdefault("sandbox_daily_quota", {
            "max_daily_tests": 5,
            "used_today": 0,
            "last_reset_timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "window_hours": 24,
        })
        quota["max_daily_tests"] = max(1, min(50, int(max_daily_tests)))
        return cls.save_data(state)

    @classmethod
    def select_dynamic_3plus3_rules(
        cls,
        paragraph_text: str,
        force_sandbox: bool = False,
        consume_daily_quota: bool = False,
    ) -> dict:
        """
        Bloque 3.1 + Bloque 2 (Punto 4 — Base de Datos Vectorial Local):
        Consulta `LocalRulesVectorStore` en `config/rules_vector_db/` por similitud semántica (coseno)
        contra el contenido del párrafo para recuperar las 3 reglas positivas + 3 reglas negativas
        más relevantes para ese párrafo específico sin saturar el prompt de `qwen2.5:3b`.
        Si hay cupo disponible en el Presupuesto Fijo Diario del Sandbox (máx. N textos cada 24h)
        o `force_sandbox=True`, inyecta 1 regla experimental activa desde `sandbox_rules`.
        """
        state = cls.load_data()
        t_type = cls.classify_text_type(paragraph_text)

        vec_res = LocalRulesVectorStore.query_relevant_rules(
            paragraph_text=paragraph_text,
            text_type=t_type,
            top_pos=3,
            top_neg=3,
            state=state,
        )
        top3_pos = vec_res.get("positive_rules") or []
        top3_neg = vec_res.get("negative_rules") or []

        if len(top3_pos) < 3:
            pos_list = list(state.get("reglas_positivas") or cls.DEFAULT_POSITIVE_RULES)
            pos_sorted = sorted(
                pos_list,
                key=lambda r: float((r.get("scores_by_type") or {}).get(t_type, r.get("priority", 9.0))),
                reverse=True,
            )
            for pr in pos_sorted:
                if len(top3_pos) >= 3:
                    break
                if not any(x.get("tag") == pr.get("tag") for x in top3_pos):
                    top3_pos.append(pr)

        if len(top3_neg) < 3:
            neg_list = list(state.get("reglas_negativas") or cls.DEFAULT_NEGATIVE_RULES)
            neg_sorted = sorted(
                neg_list,
                key=lambda r: float((r.get("scores_by_type") or {}).get(t_type, r.get("priority", 9.0))),
                reverse=True,
            )
            for nr in neg_sorted:
                if len(top3_neg) >= 3:
                    break
                if not any(x.get("tag") == nr.get("tag") for x in top3_neg):
                    top3_neg.append(nr)

        # Punto 3.2: Sandbox A/B con Cupo Fijo Diario (máximo N textos de prueba cada 24 horas)
        active_sandbox = [
            sr for sr in state.get("sandbox_rules", [])
            if sr.get("status") == "en_sandbox"
        ]
        rep_map = state.get("colaboradores_reputacion", {})
        active_sandbox.sort(
            key=lambda sr: float((rep_map.get(sr.get("author_id", "usuario_local")) or {}).get("points", 50)),
            reverse=True,
        )

        quota_status = cls.check_and_consume_daily_sandbox_quota(
            state=state,
            consume=False,
            force=force_sandbox,
        )
        sandbox_rule_used = None
        if active_sandbox and (force_sandbox or (consume_daily_quota and quota_status["allowed"])):
            if consume_daily_quota:
                quota_status = cls.check_and_consume_daily_sandbox_quota(
                    state=state,
                    consume=True,
                    force=force_sandbox,
                )
                cls.save_data(state)
            sandbox_rule_used = active_sandbox[0]

        return {
            "text_type": t_type,
            "positive_rules": top3_pos,
            "negative_rules": top3_neg,
            "sandbox_rule": sandbox_rule_used,
            "daily_quota_status": quota_status,
            "applied_tags": (
                [f"+ {r.get('tag', 'Positiva')}" for r in top3_pos]
                + [f"- {r.get('tag', 'Negativa')}" for r in top3_neg]
                + ([f"🧪 Sandbox ({quota_status['used_today']}/{quota_status['max_daily_tests']} hoy): {sandbox_rule_used.get('tag', 'Exp')}"] if sandbox_rule_used else [])
            ),
        }

    @classmethod
    def get_real_human_examples(cls, text_type: str = "academico", count: int = 2) -> list[str]:
        """
        Bloque 2.3: Extrae del JSON 2 o 3 ejemplos cortos de párrafos reales que hayan obtenido
        las mejores notas humanas en el historial para inyectarlos como Few-Shot estático.
        Garantiza diversidad temática: si el pool está dominado por un solo tema,
        rota para incluir al menos un ejemplo de tipo distinto cuando existe.
        """
        state = cls.load_data()
        examples_objs = list(state.get("ejemplos_humanos_reales") or cls.DEFAULT_REAL_HUMAN_EXAMPLES)

        # Separar ejemplos del tipo solicitado y de otros tipos
        same_type = [
            ex for ex in examples_objs
            if ex.get("text_type") == text_type and ex.get("text", "").strip()
        ]
        other_type = [
            ex for ex in examples_objs
            if ex.get("text_type") != text_type and ex.get("text", "").strip()
        ]

        # Ordenar cada grupo por % Humano descendente
        same_type.sort(key=lambda ex: float(ex.get("human_pct", 90.0)), reverse=True)
        other_type.sort(key=lambda ex: float(ex.get("human_pct", 90.0)), reverse=True)

        selected = []
        # Tomar el mejor del tipo solicitado
        if same_type:
            selected.append(same_type[0].get("text", "").strip())
        # Si count >= 2 y hay ejemplos de otro tipo, agregar diversidad temática
        if count >= 2 and other_type:
            selected.append(other_type[0].get("text", "").strip())
        # Completar con más del mismo tipo si quedan cupos
        for ex in same_type[1:]:
            if len(selected) >= count:
                break
            t = ex.get("text", "").strip()
            if t and t not in selected:
                selected.append(t)
        # Si aún faltan, completar con otros tipos
        for ex in other_type[1:]:
            if len(selected) >= count:
                break
            t = ex.get("text", "").strip()
            if t and t not in selected:
                selected.append(t)

        return selected[:max(1, count)]

    # =========================================================================
    # BLOQUE 4: SISTEMA CURADOR EN 2 ETAPAS, SANDBOX A/B, REPUTACIÓN Y ROLLBACK
    # =========================================================================
    @classmethod
    def filter_and_classify_proposal(cls, rule_text: str, author_id: str = "usuario_local") -> dict:
        """
        Bloque 4.1 — Filtro en 2 Etapas (Calidad Básica vs. Novedad):
        - Etapa 1 (Rechazo duro): Descarta solo basura técnica (vacío, < 3 palabras, spam,
          repetición de caracteres sin sentido o instrucciones que destruyan puntuación básica).
        - Etapa 2 (Clasificador de novedad): Si la regla es coherente pero inusual o incluso
          CONTRADICE una regla actual, NO se rechaza; entra como hipótesis experimental al Sandbox.
        """
        clean = re.sub(r"\s+", " ", (rule_text or "").strip())
        words = clean.split()

        # Etapa 1: Rechazo duro de basura técnica
        if not clean or len(words) < 3:
            return {
                "accepted": False,
                "stage": "rechazo_duro",
                "reason": "Rechazo duro: La propuesta tiene menos de 3 palabras o está vacía.",
            }
        if re.search(r"(.)\1{4,}", clean.lower()) or re.search(r"https?://|www\.|buy now|spam", clean.lower()):
            return {
                "accepted": False,
                "stage": "rechazo_duro",
                "reason": "Rechazo duro: Detectado spam o repetición de caracteres sin sentido.",
            }
        destructive_patterns = (
            "elimina todos los espacios",
            "borra toda la puntuación",
            "escribe sin vocales",
            "destruye la puntuación",
            "todo en mayúsculas",
            "sin ningún punto",
        )
        if any(dp in clean.lower() for dp in destructive_patterns):
            return {
                "accepted": False,
                "stage": "rechazo_duro",
                "reason": "Rechazo duro: La instrucción destruye la puntuación o legibilidad básica del español.",
            }

        # Etapa 2: Clasificador de polaridad (positiva vs negativa) y detector de novedad/contradicción
        low = clean.lower()
        is_negative = any(
            neg_kw in low
            for neg_kw in ("no ", "nunca ", "jamás ", "evita", "prohibido", "elimina", "quita", "sin ")
        )
        polarity = "negativa" if is_negative else "positiva"

        # Detectar si contradice alguna regla actual (ej. pide oraciones muy largas, adjetivos poéticos, gerundios, etc.)
        contradiction_triggers = (
            ("oraciones largas", "Alternar frase corta (5-8 pal.) y mediana"),
            ("solo frases largas", "Alternar frase corta (5-8 pal.) y mediana"),
            ("usa gerundio", "Prohibido iniciar con gerundio (-ando/-iendo)"),
            ("empieza con gerundio", "Prohibido iniciar con gerundio (-ando/-iendo)"),
            ("muchos adjetivos", "Sin adjetivos dobles ni tono poético"),
            ("lenguaje poético", "Sin adjetivos dobles ni tono poético"),
            ("vocabulario técnico complejo", "Vocabulario cotidiano claro"),
            ("deja igual el texto", "Vocabulario cotidiano claro"),
        )
        is_contradictory = False
        contradicted_tag = ""
        for trig_kw, c_tag in contradiction_triggers:
            if trig_kw in low:
                is_contradictory = True
                contradicted_tag = c_tag
                break

        # Calcular similitud léxica contra reglas activas para medir novedad
        state = cls.load_data()
        active_all = state.get("reglas_positivas", []) + state.get("reglas_negativas", [])
        prop_tokens = cls._extract_content_tokens(clean)
        max_sim = 0.0
        for r_act in active_all:
            sim = cls._compute_similarity(prop_tokens, cls._extract_content_tokens(r_act.get("rule", "")))
            if sim > max_sim:
                max_sim = sim

        novelty_score = round(max(0.1, 1.0 - max_sim), 2)
        is_high_novelty = is_contradictory or novelty_score >= 0.72

        short_tag = " ".join(w for w in words if len(w) > 2)[:26].strip(".,;:") or "Hipótesis Experimental"
        return {
            "accepted": True,
            "stage": "sandbox_experimental",
            "polarity": polarity,
            "tag": short_tag,
            "rule": clean[:180],
            "is_contradictory": is_contradictory,
            "contradicted_rule": contradicted_tag,
            "novelty_score": novelty_score,
            "is_high_novelty": is_high_novelty,
            "author_id": author_id,
            "reason": (
                f"Hipótesis contradictoria con «{contradicted_tag}» admitida en Sandbox A/B (no se rechaza; se evaluará empíricamente)."
                if is_contradictory
                else f"Regla coherente ({polarity}, novedad {int(novelty_score*100)}%) ingresada a Zona de Pruebas A/B (Sandbox)."
            ),
        }

    @classmethod
    def propose_rule_to_sandbox(
        cls,
        rule_text: str,
        author_id: str = "usuario_local",
    ) -> dict:
        """
        Bloque 4.1 y 4.2: Pasa una nueva recomendación por el Filtro en 2 Etapas y, si supera
        el filtro de calidad básica, la registra en `sandbox_rules` para pruebas A/B.
        """
        curated = cls.filter_and_classify_proposal(rule_text, author_id=author_id)
        state = cls.load_data()
        if not curated["accepted"]:
            return {"accepted": False, "curated": curated, "state": state}

        sandbox_list = state.get("sandbox_rules", [])
        # Si ya existe en sandbox, devolverla
        for existing in sandbox_list:
            if existing.get("rule", "").lower() == curated["rule"].lower():
                existing["status"] = "en_sandbox"
                cls.save_data(state)
                return {"accepted": True, "curated": curated, "sandbox_entry": existing, "state": state}

        # Calcular promedio actual de % Humano del modelo base como línea base A/B
        baseline_hum = cls._calculate_current_baseline_human(state)
        entry = {
            "id": f"sbx_{int(datetime.now().timestamp())}_{random.randint(10, 99)}",
            "tag": curated["tag"],
            "rule": curated["rule"],
            "polarity": curated["polarity"],
            "author_id": author_id,
            "status": "en_sandbox",
            "is_contradictory": curated["is_contradictory"],
            "contradicted_rule": curated["contradicted_rule"],
            "novelty_score": curated["novelty_score"],
            "is_high_novelty": curated["is_high_novelty"],
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "baseline_human_avg": baseline_hum,
            "trials_required": 3,
            "trials_completed": 0,
            "trial_human_scores": [],
            "trial_uncertain_scores": [],
            "trial_ai_scores": [],
            "avg_human_pct": 0.0,
            "delta_vs_baseline": 0.0,
            "verdict_note": curated["reason"],
        }
        sandbox_list.insert(0, entry)
        state["sandbox_rules"] = sandbox_list[:25]
        cls.save_data(state)
        return {"accepted": True, "curated": curated, "sandbox_entry": entry, "state": state}

    @staticmethod
    def _calculate_current_baseline_human(state: dict) -> float:
        hist = state.get("feedback_history", [])[:6]
        if not hist:
            return 65.0
        vals = [float(h.get("real_human_pct", 50.0)) for h in hist]
        return round(max(25.0, min(90.0, sum(vals) / len(vals))), 1)

    @classmethod
    def evaluate_sandbox_trial(
        cls,
        rule_id: str,
        real_human_pct: float,
        real_uncertain_pct: float,
        real_ai_pct: float,
        state: dict | None = None,
    ) -> dict:
        """
        Bloque 4.2, 4.3, 4.4 y 4.5:
        Registra un resultado real (% Humano / % Incierto / % IA) para una regla en Sandbox:
        - Tras 3 a 5 pruebas, si sube de forma consistente el % Humano sobre la línea base:
          * Si es contradictoria o caso límite (`is_contradictory`), pasa a `pendiente_revision_humana`.
          * Si es estándar, se promueve automáticamente a producción (`reglas_positivas`/`reglas_negativas`),
            sube la reputación del colaborador (+8 pts) y guarda un snapshot en `historial_versiones`.
        - Si no mejora tras 3 pruebas, se descarta sola (`descartada_sandbox`) y ajusta la reputación.
        """
        own_save = state is None
        if state is None:
            state = cls.load_data()

        sandbox_list = state.get("sandbox_rules", [])
        target_rule = None
        for sr in sandbox_list:
            if sr.get("id") == rule_id:
                target_rule = sr
                break

        if not target_rule:
            return {"updated": False, "action": "not_found", "state": state}

        target_rule.setdefault("trial_human_scores", []).append(round(float(real_human_pct), 1))
        target_rule.setdefault("trial_uncertain_scores", []).append(round(float(real_uncertain_pct), 1))
        target_rule.setdefault("trial_ai_scores", []).append(round(float(real_ai_pct), 1))
        target_rule["trials_completed"] = len(target_rule["trial_human_scores"])

        avg_h = round(sum(target_rule["trial_human_scores"]) / target_rule["trials_completed"], 1)
        base_h = float(target_rule.get("baseline_human_avg", 65.0))
        delta_h = round(avg_h - base_h, 1)
        target_rule["avg_human_pct"] = avg_h
        target_rule["delta_vs_baseline"] = delta_h

        trials_n = target_rule["trials_completed"]
        trials_req = int(target_rule.get("trials_required", 3))
        author_id = target_rule.get("author_id", "usuario_local")
        action_msg = (
            f"Sandbox A/B [{target_rule['tag']}]: Prueba {trials_n}/{trials_req} registrada "
            f"(Promedio: {avg_h:.1f}% Humano vs Base {base_h:.1f}% → {delta_h:+.1f}%)."
        )

        if trials_n >= trials_req:
            # Verificar si subió de forma consistente el % Humano
            consistent_improvement = delta_h >= 1.5 and sum(
                1 for s in target_rule["trial_human_scores"][-trials_req:] if s > base_h
            ) >= max(2, trials_req - 1)

            if consistent_improvement:
                if target_rule.get("is_contradictory"):
                    # Bloque 4.4: Revisión Humana para Casos Límite
                    target_rule["status"] = "pendiente_revision_humana"
                    target_rule["verdict_note"] = (
                        f"Caso límite/contradictorio con mejora real (+{delta_h:.1f}% Humano en {trials_n} pruebas). "
                        "Requiere aprobación manual en Laboratorio / Curaduría."
                    )
                    action_msg = (
                        f"CASO LÍMITE EN SANDBOX: «{target_rule['tag']}» subió +{delta_h:.1f}% Humano pero contradice "
                        f"una regla previa → Marcada como 'pendiente_revision_humana'."
                    )
                else:
                    # Promoción automática a producción + Snapshot + Reporte cuantitativo + Reputación
                    promo_rep = cls._promote_sandbox_rule_internal(state, target_rule)
                    cls._update_contributor_reputation(state, author_id, promoted=True)
                    action_msg = promo_rep.get(
                        "report_message",
                        f"Regla aprobada [{target_rule['tag']}]: promovida a producción.",
                    )
            elif trials_n >= 3 and delta_h <= 0.0:
                # Descarte automático si no mejora tras 3 pruebas
                target_rule["status"] = "descartada_sandbox"
                target_rule["verdict_note"] = (
                    f"Descartada automáticamente tras {trials_n} pruebas ({avg_h:.1f}% Humano <= Base {base_h:.1f}%)."
                )
                cls._update_contributor_reputation(state, author_id, promoted=False)
                action_msg = (
                    f"SANDBOX DESCARTÓ REGLA: «{target_rule['tag']}» no mejoró el % Humano tras {trials_n} pruebas "
                    f"({delta_h:+.1f}%) → Descartada automáticamente."
                )

        if own_save:
            cls.save_data(state)
        return {"updated": True, "action": action_msg, "rule": target_rule, "state": state}

    @classmethod
    def _promote_sandbox_rule_internal(cls, state: dict, sandbox_rule: dict) -> dict:
        """
        Bloque 4.5 + Bloque 2 (Punto 5 — Reporte de Mejora Cuantitativa al Aprobar Reglas en Sandbox A/B):
        - Calcula `ai_before_pct` (promedio de % IA antes de la regla), `ai_after_pct` (promedio con la regla)
          y la diferencia exacta (`delta_ai`).
        - Genera el mensaje con formato:
          "Regla aprobada [Nombre]: pasó de {ai_before_pct}% de IA estimada a {ai_after_pct}% ({delta:+.1f}% de mejora)."
        - Guarda el snapshot en `historial_versiones`, el reporte en `approved_rules_improvements`
          e incorpora la regla a `reglas_positivas` o `reglas_negativas` y en la Base de Datos Vectorial.
        """
        versions = state.setdefault("historial_versiones", [])
        ver_num = len(versions) + 1
        base_hum = float(sandbox_rule.get("baseline_human_avg", cls._calculate_current_baseline_human(state)))
        avg_hum_after = float(sandbox_rule.get("avg_human_pct", max(base_hum + 4.0, 76.0)))
        if avg_hum_after <= 0.0:
            avg_hum_after = max(base_hum + 5.0, 78.0)

        ai_before_pct = round(max(2.0, min(95.0, float(sandbox_rule.get("ai_before_pct", 100.0 - base_hum)))), 1)
        trial_ai_list = sandbox_rule.get("trial_ai_scores") or []
        if trial_ai_list:
            ai_after_pct = round(sum(float(x) for x in trial_ai_list) / float(len(trial_ai_list)), 1)
        else:
            ai_after_pct = round(max(1.5, 100.0 - avg_hum_after - 4.0), 1)

        delta_ai = round(ai_after_pct - ai_before_pct, 1)
        rule_name = str(sandbox_rule.get("tag") or "Regla Experimental")
        report_msg = (
            f"Regla aprobada [{rule_name}]: pasó de {ai_before_pct:.1f}% de IA estimada a {ai_after_pct:.1f}% "
            f"({delta_ai:+.1f}% de mejora)."
        )
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        improvement_report = {
            "rule_id": sandbox_rule.get("id", ""),
            "rule_tag": rule_name,
            "rule_text": sandbox_rule.get("rule", ""),
            "polarity": sandbox_rule.get("polarity", "positiva"),
            "timestamp": now_str,
            "version_id": f"v{ver_num}.0",
            "ai_before_pct": ai_before_pct,
            "ai_after_pct": ai_after_pct,
            "delta_ai_pct": delta_ai,
            "human_before_pct": round(base_hum, 1),
            "human_after_pct": round(avg_hum_after, 1),
            "report": report_msg,
            "report_message": report_msg,
        }

        improvements_list = state.setdefault("approved_rules_improvements", [])
        improvements_list.insert(0, improvement_report)
        state["approved_rules_improvements"] = improvements_list[:20]

        baseline_at_promo = max(avg_hum_after, cls._calculate_current_baseline_human(state))
        snapshot = {
            "version_id": f"v{ver_num}.0",
            "timestamp": now_str,
            "promoted_rule_id": sandbox_rule.get("id", ""),
            "promoted_rule_tag": rule_name,
            "promoted_rule_text": sandbox_rule.get("rule", ""),
            "baseline_human_avg": round(baseline_at_promo, 1),
            "ai_before_pct": ai_before_pct,
            "ai_after_pct": ai_after_pct,
            "delta_ai_pct": delta_ai,
            "improvement_message": report_msg,
            "improvement_report": report_msg,
            "post_promotion_human_scores": [],
            "status": "activa",
            "reglas_positivas_snapshot": json.loads(json.dumps(state.get("reglas_positivas", cls.DEFAULT_POSITIVE_RULES))),
            "reglas_negativas_snapshot": json.loads(json.dumps(state.get("reglas_negativas", cls.DEFAULT_NEGATIVE_RULES))),
        }
        versions.insert(0, snapshot)
        state["historial_versiones"] = versions[:15]

        sandbox_rule["status"] = "promovida_produccion"
        sandbox_rule["ai_before_pct"] = ai_before_pct
        sandbox_rule["ai_after_pct"] = ai_after_pct
        sandbox_rule["delta_ai_pct"] = delta_ai
        sandbox_rule["verdict_note"] = f"{report_msg} (Promovida en {snapshot['version_id']})."

        new_prod_rule = {
            "id": sandbox_rule.get("id"),
            "tag": rule_name,
            "rule": sandbox_rule.get("rule"),
            "polarity": sandbox_rule.get("polarity", "positiva"),
            "scores_by_type": {"academico": 9.7, "narrativo": 9.7, "descriptivo": 9.7},
            "priority": 10,
            "improvement_report": improvement_report,
        }
        if new_prod_rule["polarity"] == "negativa":
            neg_list = [r for r in state.get("reglas_negativas", []) if r.get("tag") != new_prod_rule["tag"]]
            neg_list.insert(0, new_prod_rule)
            state["reglas_negativas"] = neg_list[:12]
        else:
            pos_list = [r for r in state.get("reglas_positivas", []) if r.get("tag") != new_prod_rule["tag"]]
            pos_list.insert(0, new_prod_rule)
            state["reglas_positivas"] = pos_list[:12]

        # Sincronizar structured_rules y Base de Datos Vectorial
        state["structured_rules"] = (state.get("reglas_positivas", [])[:4] + state.get("reglas_negativas", [])[:4])
        state["learned_recommendations"] = [r["rule"] for r in state["structured_rules"]]
        try:
            LocalRulesVectorStore.sync_from_learning_state(state)
        except Exception:
            pass
        return improvement_report

    @classmethod
    def _update_contributor_reputation(cls, state: dict, author_id: str, promoted: bool):
        """
        Bloque 4.3 — Reputación de Colaboradores (inicia en 50 pts):
        Sube cuando sus reglas se promueven desde el Sandbox (+8 pts) y baja si fallan (-5 pts).
        """
        rep_map = state.setdefault("colaboradores_reputacion", {})
        author_rep = rep_map.setdefault(author_id, {
            "author_id": author_id,
            "points": 50,
            "promoted_count": 0,
            "discarded_count": 0,
            "consecutive_failures": 0,
            "priority_speed": "Normal (1.0x)",
        })
        if promoted:
            author_rep["points"] = min(150, int(author_rep.get("points", 50)) + 8)
            author_rep["promoted_count"] = int(author_rep.get("promoted_count", 0)) + 1
            author_rep["consecutive_failures"] = 0
        else:
            author_rep["discarded_count"] = int(author_rep.get("discarded_count", 0)) + 1
            author_rep["consecutive_failures"] = int(author_rep.get("consecutive_failures", 0)) + 1
            penalty = 5 if author_rep["consecutive_failures"] == 1 else 8
            author_rep["points"] = max(5, int(author_rep.get("points", 50)) - penalty)

        pts = author_rep["points"]
        if pts >= 70:
            author_rep["priority_speed"] = "Alta Prioridad (1.5x entrada rápida)"
        elif pts >= 40:
            author_rep["priority_speed"] = "Normal (1.0x)"
        else:
            author_rep["priority_speed"] = "Baja Prioridad (0.5x revisión lenta)"

    @classmethod
    def approve_human_review_rule(cls, rule_id: str) -> dict:
        """Bloque 4.4: Aprueba manualmente desde la pestaña Laboratorio una regla en `pendiente_revision_humana`."""
        state = cls.load_data()
        for sr in state.get("sandbox_rules", []):
            if sr.get("id") == rule_id:
                cls._promote_sandbox_rule_internal(state, sr)
                cls._update_contributor_reputation(state, sr.get("author_id", "usuario_local"), promoted=True)
                break
        return cls.save_data(state)

    @classmethod
    def discard_human_review_rule(cls, rule_id: str) -> dict:
        """Bloque 4.4: Descarta manualmente una regla del Sandbox o de revisión humana."""
        state = cls.load_data()
        for sr in state.get("sandbox_rules", []):
            if sr.get("id") == rule_id:
                sr["status"] = "descartada_revision_humana"
                sr["verdict_note"] = "Descartada manualmente en Laboratorio / Curaduría."
                cls._update_contributor_reputation(state, sr.get("author_id", "usuario_local"), promoted=False)
                break
        return cls.save_data(state)

    @classmethod
    def _check_auto_rollback_on_regression(cls, state: dict, new_real_human_pct: float) -> str | None:
        """
        Bloque 4.5 — Versionado y Reversión Automática (Rollback):
        Si tras promover una regla nueva el promedio real de % Humano cae en las siguientes evaluaciones,
        revierte automáticamente a la versión anterior y devuelve la regla a cuarentena.
        """
        versions = state.get("historial_versiones", [])
        if not versions:
            return None
        latest_v = versions[0]
        if latest_v.get("status") != "activa":
            return None

        scores = latest_v.setdefault("post_promotion_human_scores", [])
        scores.append(round(float(new_real_human_pct), 1))
        base_h = float(latest_v.get("baseline_human_avg", 65.0))

        # Si tras 2 evaluaciones posteriores el promedio cae más de 4 puntos bajo la línea base (o cae drásticamente < 35%)
        avg_post = sum(scores) / len(scores)
        if (len(scores) >= 2 and avg_post < base_h - 4.0) or (len(scores) == 1 and new_real_human_pct < base_h - 15.0):
            return cls._execute_rollback_internal(state, latest_v["version_id"], reason=f"Caída de % Humano ({avg_post:.1f}% < base {base_h:.1f}%)")
        return None

    @classmethod
    def _execute_rollback_internal(cls, state: dict, version_id: str, reason: str = "Reversión solicitada") -> str:
        versions = state.get("historial_versiones", [])
        target_v = None
        for v in versions:
            if v.get("version_id") == version_id:
                target_v = v
                break
        if not target_v:
            return "Versión no encontrada."

        # Restaurar snapshot de reglas positivas y negativas previo a la promoción
        if target_v.get("reglas_positivas_snapshot"):
            state["reglas_positivas"] = json.loads(json.dumps(target_v["reglas_positivas_snapshot"]))
        if target_v.get("reglas_negativas_snapshot"):
            state["reglas_negativas"] = json.loads(json.dumps(target_v["reglas_negativas_snapshot"]))

        target_v["status"] = "revertida_rollback"
        bad_rule_id = target_v.get("promoted_rule_id", "")
        bad_rule_tag = target_v.get("promoted_rule_tag", "Regla")

        for sr in state.get("sandbox_rules", []):
            if sr.get("id") == bad_rule_id or sr.get("tag") == bad_rule_tag:
                sr["status"] = "en_cuarentena_rollback"
                sr["verdict_note"] = f"Revertida a cuarentena por Rollback Automático ({reason})."

        state["structured_rules"] = (state.get("reglas_positivas", [])[:4] + state.get("reglas_negativas", [])[:4])
        state["learned_recommendations"] = [r["rule"] for r in state["structured_rules"]]

        msg = (
            f"ROLLBACK AUTOMÁTICO EJECUTADO ({version_id}): Se restauró la configuración previa "
            f"y la regla «{bad_rule_tag}» pasó a cuarentena ({reason})."
        )
        state.setdefault("rollback_log", []).insert(0, {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "version_id": version_id,
            "rule_tag": bad_rule_tag,
            "reason": reason,
        })
        return msg

    @classmethod
    def rollback_to_version(cls, version_id: str) -> dict:
        """Permite ejecutar un Rollback manual a cualquier snapshot desde la pestaña Laboratorio."""
        state = cls.load_data()
        cls._execute_rollback_internal(state, version_id, reason="Rollback manual desde Laboratorio")
        return cls.save_data(state)

    @classmethod
    def set_ollama_model(cls, model_name: str) -> dict:
        """Permite configurar el modelo activo de Ollama ('versa-3b-v2', 'qwen2.5:3b', 'gemma2:2b')."""
        state = cls.load_data()
        clean_m = (model_name or "versa-3b-v2").strip()
        state["ollama_model"] = clean_m
        return cls.save_data(state)

    @classmethod
    def get_ollama_model(cls) -> str:
        state = cls.load_data()
        return str(state.get("ollama_model") or "versa-3b-v2")

    @classmethod
    def get_multi_model_duel_enabled(cls) -> bool:
        """Indica si el Modo Duelo Multi-Modelo (Narración A: versa-3b vs. Narración B: qwen2.5:3b) está activo."""
        state = cls.load_data()
        return bool(state.get("multi_model_duel_enabled", False))

    @classmethod
    def set_multi_model_duel_enabled(cls, enabled: bool) -> dict:
        """Activa o desactiva el Modo Duelo Multi-Modelo en Laboratorio -> Motor & Debug."""
        state = cls.load_data()
        state["multi_model_duel_enabled"] = bool(enabled)
        return cls.save_data(state)

    @classmethod
    def get_duel_contenders(cls) -> tuple[str, str]:
        """Obtiene la pareja configurada (Contendiente A, Contendiente B) para el Modo Duelo."""
        state = cls.load_data()
        c_a = str(state.get("duel_contender_a") or "").strip()
        c_b = str(state.get("duel_contender_b") or "").strip()
        return c_a, c_b

    @classmethod
    def set_duel_contenders(cls, contender_a: str, contender_b: str) -> dict:
        """Guarda los modelos elegidos para Contendiente A y Contendiente B del Modo Duelo."""
        state = cls.load_data()
        state["duel_contender_a"] = str(contender_a or "").strip()
        state["duel_contender_b"] = str(contender_b or "").strip()
        return cls.save_data(state)

    @classmethod
    def get_force_idea_inversion(cls, data: dict | None = None) -> bool:
        """
        Punto 7: `force_idea_inversion` se mantiene en False por defecto y NUNCA se activa sola;
        solo puede activarse manualmente desde el Switch en la pestaña Laboratorio.
        """
        state = data if isinstance(data, dict) else cls.load_data()
        return bool(state.get("learned_parameters", {}).get("force_idea_inversion", False))

    @classmethod
    def set_force_idea_inversion(cls, enabled: bool) -> dict:
        """Punto 7 y 9: Activa o desactiva manualmente `force_idea_inversion` desde Laboratorio."""
        state = cls.load_data()
        params = state.setdefault("learned_parameters", {})
        params["force_idea_inversion"] = bool(enabled)
        return cls.save_data(state)

    @classmethod
    def get_per_paragraph_veto_threshold(cls) -> float:
        """Punto 4 y 9: Obtiene el umbral de veto individual por párrafo (68% por defecto, rango 50%–85%)."""
        state = cls.load_data()
        val = float(state.get("learned_parameters", {}).get("per_paragraph_veto_threshold", 68.0))
        return round(max(50.0, min(85.0, val)), 1)

    @classmethod
    def set_per_paragraph_veto_threshold(cls, threshold: float) -> dict:
        """Punto 4 y 9: Configura el umbral de veto individual por párrafo desde Laboratorio (50%–85%)."""
        state = cls.load_data()
        clamped = round(max(50.0, min(85.0, float(threshold))), 1)
        params = state.setdefault("learned_parameters", {})
        params["per_paragraph_veto_threshold"] = clamped
        return cls.save_data(state)

    @classmethod
    def _has_layer3_watermark(cls, text_fragment: str) -> bool:
        """Verifica si un fragmento contiene algún patrón compuesto de Capa 3."""
        if not text_fragment or not text_fragment.strip():
            return False
        for fam_c in cls.load_compound_ai_patterns().get("families", []):
            for pat_c in fam_c.get("patterns", []):
                rx = pat_c.get("regex", "")
                if rx and re.search(rx, text_fragment, flags=re.IGNORECASE):
                    return True
        return False

    @classmethod
    def _insert_balanced_human_example(cls, state: dict, new_example: dict, max_pool: int = 12) -> bool:
        """
        Punto 7: Inserta un nuevo ejemplo en `ejemplos_humanos_reales` manteniendo diversidad temática
        balanceada entre `academico`, `narrativo` y `descriptivo`.
        """
        clean_txt = (new_example.get("text") or "").strip()
        if not clean_txt or len(clean_txt.split()) < 10:
            return False
        if cls._has_layer3_watermark(clean_txt):
            return False

        pool = list(state.get("ejemplos_humanos_reales") or cls.DEFAULT_REAL_HUMAN_EXAMPLES)
        if any(ex.get("text", "").strip()[:65].lower() == clean_txt[:65].lower() for ex in pool):
            return False

        pool.insert(0, new_example)

        # Balancear por categoría para que ningún tipo monopolice el pool Few-Shot
        by_cat: dict[str, list[dict]] = {"academico": [], "narrativo": [], "descriptivo": []}
        other_cats: list[dict] = []
        for ex in pool:
            cat = str(ex.get("text_type") or "academico")
            if cat in by_cat:
                by_cat[cat].append(ex)
            else:
                other_cats.append(ex)

        max_per_cat = max(4, max_pool // 3)
        balanced_pool: list[dict] = []
        for cat_key in ("academico", "narrativo", "descriptivo"):
            cat_items = by_cat[cat_key][:max_per_cat]
            balanced_pool.extend(cat_items)
        balanced_pool.extend(other_cats[:2])

        # Ordenar poniendo el recién insertado al inicio y luego por human_pct descendente
        balanced_pool.sort(
            key=lambda x: (1 if x.get("id") == new_example.get("id") else 0, float(x.get("human_pct", 90.0))),
            reverse=True,
        )
        state["ejemplos_humanos_reales"] = balanced_pool[:max_pool]
        return True

    @classmethod
    def learn_thematic_nouns_from_approved_text(
        cls,
        text: str,
        text_type: str | None = None,
        state: dict | None = None,
    ) -> list[str]:
        """
        Punto 7: Hace que `valid_thematic_nouns` y `thematic_nouns_by_category` aprendan automáticamente
        sustantivos temáticos válidos por categoría ('academico', 'narrativo', 'descriptivo') cuando un
        texto o párrafo es aprobado o recibe buena calificación humana.
        """
        if not text or not text.strip():
            return []
        own_save = state is None
        if state is None:
            state = cls.load_data()

        t_type = text_type or cls.classify_text_type(text)
        if t_type not in ("academico", "narrativo", "descriptivo"):
            t_type = "academico"

        stop_and_function = {
            "para", "como", "este", "esta", "estos", "estas", "pero", "sino", "más", "menos",
            "todo", "toda", "todos", "todas", "cada", "entre", "desde", "hasta", "sobre", "bajo",
            "hacia", "donde", "cuando", "mientras", "aunque", "porque", "además", "asimismo",
            "finalmente", "también", "solo", "puede", "pueden", "hacer", "hace", "hacen", "tiene",
            "tienen", "había", "fueron", "siendo", "estado", "están", "estaba", "será", "sería",
            "mismo", "misma", "otros", "otras", "algunos", "algunas", "mucho", "mucha", "muchos",
            "muchas", "poco", "poca", "pocos", "pocas", "gran", "grandes", "nuevo", "nueva",
            "nuevos", "nuevas", "mejor", "mejores", "mayor", "mayores", "menor", "menores",
            "primer", "primera", "primeros", "último", "última", "gracias", "través", "mediante",
            "según", "durante", "después", "antes", "ahora", "siempre", "nunca", "jamás",
        }
        banned_set = {b.lower() for b in state.get("banned_custom_phrases", [])}

        words = re.findall(r"\b[a-záéíóúüñ]{5,18}\b", text.lower())
        counts: dict[str, int] = {}
        for w in words:
            if w in stop_and_function or w in cls.NEVER_VALID_NOUNS or w in banned_set:
                continue
            if w.endswith(("mente", "ando", "iendo", "yendo", "aban", "ían", "aron", "ieron")):
                continue
            counts[w] = counts.get(w, 0) + 1

        # Seleccionar sustantivos que se repiten >= 2 veces o tienen >= 3 sílabas vocálicas
        candidates = []
        for w, freq in sorted(counts.items(), key=lambda kv: (-kv[1], -len(kv[0]))):
            vowel_groups = len(re.findall(r"[aeiouáéíóúü]+", w))
            if freq >= 2 or (vowel_groups >= 3 and len(w) >= 6):
                candidates.append(w)

        valid_nouns = list(state.get("valid_thematic_nouns") or ["mundos", "niveles", "escenarios"])
        cat_map = state.setdefault("thematic_nouns_by_category", {
            "academico": ["sistema", "proceso", "datos", "código", "células"],
            "narrativo": ["mundos", "niveles", "escenarios", "historia", "consola"],
            "descriptivo": ["aroma", "grano", "taza", "espacio", "barrios"],
        })
        cat_list = list(cat_map.get(t_type) or [])

        learned_now = []
        for cand in candidates[:6]:
            cls.COMMON_THEMATIC_NOUNS_WHITELIST.add(cand)
            if cand not in [n.lower() for n in valid_nouns]:
                valid_nouns.append(cand)
                learned_now.append(cand)
            if cand not in [n.lower() for n in cat_list]:
                cat_list.append(cand)
                if cand not in learned_now:
                    learned_now.append(cand)

        state["valid_thematic_nouns"] = valid_nouns[:45]
        cat_map[t_type] = cat_list[:25]
        state["thematic_nouns_by_category"] = cat_map

        if own_save and learned_now:
            cls.save_data(state)
        return learned_now

    # =========================================================================
    # GESTIÓN DE VOCABULARIO Y PERSISTENCIA ROBUSTA (_cargar_datos)
    # =========================================================================
    @classmethod
    def is_valid_banned_phrase(cls, phrase: str) -> tuple[bool, str]:
        clean = (phrase or "").strip().strip("\"'“”‘’.,;:")
        if not clean or len(clean) < 2:
            return False, "Vacío"
        low = clean.lower()
        if low in ("de + infinitivo", "error crítico"):
            return False, "Etiqueta descriptiva, no muletilla literal"
        words = low.split()
        if len(words) > 7:
            return False, "Es una oración larga, no una muletilla (máximo 7 palabras)"
        if low in cls.COMMON_THEMATIC_NOUNS_WHITELIST:
            return False, f"«{clean}» es un sustantivo temático válido (protegido contra bloqueo)"
        return True, clean

    @classmethod
    def sanitize_banned_list_and_extract_nouns(
        cls,
        raw_banned: list[str],
        existing_nouns: list[str] | None = None,
    ) -> tuple[list[str], list[str]]:
        clean_banned = []
        seen_b = set()

        raw_nouns = list(existing_nouns or ["mundos", "niveles", "escenarios"])
        valid_nouns = []
        seen_n = set()
        for rn in raw_nouns:
            rn_c = (rn or "").strip().lower()
            if not rn_c or rn_c in cls.NEVER_VALID_NOUNS or "riesga" in rn_c or len(rn_c.split()) > 2:
                continue
            if rn_c not in seen_n:
                valid_nouns.append(rn_c)
                seen_n.add(rn_c)
        for base_n in ("mundos", "niveles", "escenarios"):
            if base_n not in seen_n:
                valid_nouns.append(base_n)
                seen_n.add(base_n)

        removed_code_fillers = {
            "el resultado cambió toda esa etapa",
            "su impacto se nota de inmediato",
            "esa decisión transformó todo el conjunto",
            "ese cambio marcó una diferencia clara",
            "¿que pasa en el terreno?",
            "de + infinitivo",
        }

        for item in (raw_banned or []):
            cand = (item or "").strip().strip("\"'“”‘’")
            if not cand:
                continue
            low = cand.lower()
            if low in removed_code_fillers:
                continue
            if low in cls.COMMON_THEMATIC_NOUNS_WHITELIST:
                if low not in seen_n:
                    valid_nouns.append(low)
                    seen_n.add(low)
                continue
            ok, norm = cls.is_valid_banned_phrase(cand)
            if ok and norm.lower() not in seen_b:
                clean_banned.append(norm)
                seen_b.add(norm.lower())

        for core_cliche in [
            "riesga",
            "De estimular la concentración",
            "calidez inconfundible",
            "su magia comienza",
            "universo sensorial",
            "puente social indiscutible",
            "única e intrincada",
            "atemporal y revolucionario",
            "mundoides",
            "finalmente",
            "cabe resaltar",
            "en este contexto",
            "obra maestra atemporal",
            "en conclusión",
        ]:
            if core_cliche.lower() not in seen_b:
                clean_banned.append(core_cliche)
                seen_b.add(core_cliche.lower())

        return clean_banned[:35], valid_nouns[:30]

    @classmethod
    def parse_atomic_rules_from_text(cls, raw_text: str) -> list[dict]:
        text = (raw_text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
        if not text:
            return []
        numbered_items = re.findall(r"(?:^|\n)\s*(?:\d+[.)]|[-•*])\s+([^\n]+)", text)
        candidates = []
        if numbered_items:
            candidates = [it.strip() for it in numbered_items if len(it.strip()) >= 8]
        else:
            for line in text.split("\n"):
                l_clean = line.strip()
                if not l_clean or len(l_clean) < 8:
                    continue
                if l_clean.lower().startswith(("reglas obligatorias", "error crítico")):
                    if ":" in l_clean and len(text.split("\n")) == 1:
                        l_clean = l_clean.split(":", 1)[1].strip()
                    else:
                        continue
                candidates.append(l_clean)

        atomic_list = []
        ts_base = int(datetime.now().timestamp())
        for idx, cand in enumerate(candidates):
            cur = cls.filter_and_classify_proposal(cand)
            if cur["accepted"]:
                atomic_list.append({
                    "id": f"atomic_{ts_base}_{idx}",
                    "chip_label": cur["tag"],
                    "tag": cur["tag"],
                    "rule": cur["rule"],
                    "polarity": cur["polarity"],
                    "is_contradictory": cur["is_contradictory"],
                    "novelty_score": cur["novelty_score"],
                    "priority": 10,
                })
        return atomic_list

    @classmethod
    def get_evolution_tier(cls, points: int) -> dict:
        pts = int(points)
        if pts < 80:
            return {
                "tier_id": "critico",
                "tier_name": "Modo Crítico / Triaje + Best-of-N + Reglas 3+3 + Sandbox A/B",
                "short_badge": f"MODO CRÍTICO ({pts} pts < 80)",
                "color_role": "critical",
                "gatekeeper_threshold": 8.0,
                "max_gatekeeper_cycles": 2,
                "max_lexical_similarity": 65.0,
                "temperature_boost": 0.0,
                "repeat_penalty_boost": 0.04,
                "aggressive_structure_variation": True,
                "force_idea_inversion": False,
                "prioritize_all_user_rules": True,
                "use_master_templates": False,
                "active_adjustments_summary": (
                    "ARQUITECTURA COMPLETA ACTIVA: Triaje (<45% IA intacto) • Paralelismo ThreadPool • "
                    "Best-of-N (Conservador/Balanceado/Creativo) • Reglas 3+3 + Validador 75%-130% • Sandbox A/B."
                ),
            }
        elif pts < 120:
            return {
                "tier_id": "estandar",
                "tier_name": "Modo Estándar / Triaje + Best-of-N + Reglas Dinámicas 3+3",
                "short_badge": f"MODO ESTÁNDAR ({pts} pts • 80–119)",
                "color_role": "standard",
                "gatekeeper_threshold": 8.5,
                "max_gatekeeper_cycles": 2,
                "max_lexical_similarity": 65.0,
                "temperature_boost": 0.00,
                "repeat_penalty_boost": 0.03,
                "aggressive_structure_variation": False,
                "force_idea_inversion": False,
                "prioritize_all_user_rules": True,
                "use_master_templates": False,
                "active_adjustments_summary": (
                    "MODO ESTÁNDAR: Triaje previo (<45% IA) • Selección Best-of-N con Juez Interno • "
                    "Lote dinámico 3 Positivas + 3 Negativas."
                ),
            }
        else:
            return {
                "tier_id": "maestro",
                "tier_name": "Modo Maestro / Best-of-N + Ejemplos Humanos Consolidados",
                "short_badge": f"MODO MAESTRO ({pts} pts ≥ 120)",
                "color_role": "master",
                "gatekeeper_threshold": 7.5,
                "max_gatekeeper_cycles": 2,
                "max_lexical_similarity": 65.0,
                "temperature_boost": 0.00,
                "repeat_penalty_boost": 0.04,
                "aggressive_structure_variation": False,
                "force_idea_inversion": False,
                "prioritize_all_user_rules": True,
                "use_master_templates": True,
                "active_adjustments_summary": (
                    "MODO MAESTRO: Few-Shot con Ejemplos Humanos Reales de máxima calificación • "
                    "Convergencia rápida con Early Stopping."
                ),
            }

    @classmethod
    def default_structured_rules(cls) -> list[dict]:
        return list(cls.DEFAULT_POSITIVE_RULES) + list(cls.DEFAULT_NEGATIVE_RULES)

    @classmethod
    def default_state(cls) -> dict:
        tier = cls.get_evolution_tier(100)
        clean_b, valid_n = cls.sanitize_banned_list_and_extract_nouns([])
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        return {
            "ai_accuracy_points": 100,
            "humanization_quality_points": 100,
            "scale_version": 10,
            "ollama_model": "versa-3b-v2",
            "multi_model_duel_enabled": False,
            "duel_contender_a": "",
            "duel_contender_b": "",
            "binoculars_enabled": False,
            "realistic_ai_target_threshold": 45.0,
            "max_paragraph_correction_attempts": 3,
            "active_detector_profile": "ZeroGPT",
            "detector_calibration_profiles": {
                "ZeroGPT": {"detector_calibration_bias": 14.0, "uncertain_calibration_bias": 10.0, "tests_count": 0},
                "GPTZero": {"detector_calibration_bias": 13.0, "uncertain_calibration_bias": 11.0, "tests_count": 0},
                "Turnitin": {"detector_calibration_bias": 15.0, "uncertain_calibration_bias": 9.0, "tests_count": 0},
                "Originality.ai": {"detector_calibration_bias": 16.0, "uncertain_calibration_bias": 10.0, "tests_count": 0},
                "Copyleaks": {"detector_calibration_bias": 13.5, "uncertain_calibration_bias": 9.5, "tests_count": 0},
            },
            "debug_telemetry_enabled": False,
            "patrones_ia_config": "config/patrones_ia.json",
            "evaluator_endpoint_url": "",
            "presupuesto_exploracion": 0.08,
            "sandbox_daily_quota": {
                "max_daily_tests": 5,
                "used_today": 0,
                "last_reset_timestamp": now_str,
                "window_hours": 24,
            },
            "min_calibration_words": 40,
            "total_tests_recorded": 0,
            "exact_hits_count": 0,
            "neutral_zone_count": 0,
            "penalties_count": 0,
            "quality_hits_count": 0,
            "quality_neutral_count": 0,
            "quality_penalties_count": 0,
            "current_tier": tier,
            "learned_parameters": {
                "temperature_offset": 0.0,
                "repeat_penalty_offset": 0.05,
                "detector_calibration_bias": 14.0,
                "uncertain_calibration_bias": 10.0,
                "gatekeeper_threshold": tier["gatekeeper_threshold"],
                "max_gatekeeper_cycles": 2,
                "max_paragraph_correction_attempts": 3,
                "realistic_ai_target_threshold": 45.0,
                "max_lexical_similarity": 65.0,
                "triage_skip_threshold": 45.0,
                "early_stopping_min_delta": 4.0,
                "force_idea_inversion": False,
                "idea_reordering_mode": "consequence_first_deep",
                "min_burstiness_target": 0.45,
            },
            "reglas_positivas": list(cls.DEFAULT_POSITIVE_RULES),
            "reglas_negativas": list(cls.DEFAULT_NEGATIVE_RULES),
            "ejemplos_humanos_reales": list(cls.DEFAULT_REAL_HUMAN_EXAMPLES),
            "sandbox_rules": [
                {
                    "id": "sbx_seed_ritmo_inverso",
                    "tag": "Abrir con efecto práctico corto",
                    "rule": "Empieza el párrafo con una consecuencia práctica directa en menos de 8 palabras antes de dar el contexto histórico.",
                    "polarity": "positiva",
                    "author_id": "usuario_local",
                    "status": "en_sandbox",
                    "is_contradictory": False,
                    "contradicted_rule": "",
                    "novelty_score": 0.65,
                    "is_high_novelty": False,
                    "created_at": "2026-11-21 20:30:00",
                    "baseline_human_avg": 65.0,
                    "trials_required": 3,
                    "trials_completed": 1,
                    "trial_human_scores": [72.0],
                    "trial_uncertain_scores": [8.0],
                    "trial_ai_scores": [20.0],
                    "avg_human_pct": 72.0,
                    "delta_vs_baseline": 7.0,
                    "verdict_note": "Hipótesis experimental en pruebas A/B (1/3 completadas, +7.0% sobre base).",
                }
            ],
            "colaboradores_reputacion": {
                "usuario_local": {
                    "author_id": "usuario_local",
                    "points": 50,
                    "promoted_count": 0,
                    "discarded_count": 0,
                    "consecutive_failures": 0,
                    "priority_speed": "Normal (1.0x)",
                }
            },
            "mode_transition_snapshots": [],
            "outlier_rejected_log": [],
            "approved_rules_improvements": [],
            "historial_versiones": [
                {
                    "version_id": "v1.0",
                    "timestamp": "2026-11-21 20:00:00",
                    "promoted_rule_id": "base_init",
                    "promoted_rule_tag": "Configuración Base Calibrada 3+3",
                    "promoted_rule_text": "Lote inicial de 3 reglas positivas + 3 reglas negativas y medidor interno calibrado.",
                    "baseline_human_avg": 65.0,
                    "post_promotion_human_scores": [],
                    "status": "activa",
                    "reglas_positivas_snapshot": list(cls.DEFAULT_POSITIVE_RULES),
                    "reglas_negativas_snapshot": list(cls.DEFAULT_NEGATIVE_RULES),
                }
            ],
            "rollback_log": [],
            "structured_rules": cls.default_structured_rules(),
            "learned_recommendations": [r["rule"] for r in cls.default_structured_rules()],
            "banned_custom_phrases": clean_b,
            "valid_thematic_nouns": valid_n,
            "thematic_nouns_by_category": {
                "academico": ["sistema", "proceso", "datos", "código", "células"],
                "narrativo": ["mundos", "niveles", "escenarios", "historia", "consola"],
                "descriptivo": ["aroma", "grano", "taza", "espacio", "barrios"],
            },
            "successful_style_templates": [ex["text"] for ex in cls.DEFAULT_REAL_HUMAN_EXAMPLES],
            "feedback_history": [],
            "paragraph_feedback_history": [],
            "positive_human_style_signals": [],
        }

    @classmethod
    def _sync_tier_parameters(cls, state: dict) -> dict:
        pts = int(state.get("ai_accuracy_points", 100))
        state.setdefault("humanization_quality_points", 100)
        state.setdefault("quality_hits_count", 0)
        state.setdefault("quality_neutral_count", 0)
        state.setdefault("quality_penalties_count", 0)
        tier = cls.get_evolution_tier(pts)
        state["current_tier"] = tier
        params = state.setdefault("learned_parameters", {})
        params["gatekeeper_threshold"] = tier["gatekeeper_threshold"]
        params["max_gatekeeper_cycles"] = 2
        params.setdefault("max_paragraph_correction_attempts", 3)
        params["max_lexical_similarity"] = 65.0
        params.setdefault("triage_skip_threshold", 45.0)
        params.setdefault("early_stopping_min_delta", 4.0)
        # Umbral individual por párrafo: techo estricto <= 45.0% IA (Bloque 1.1)
        params.setdefault("per_paragraph_veto_threshold", 45.0)
        params.setdefault("force_idea_inversion", False)

        state.setdefault("min_calibration_words", 40)
        state.setdefault("binoculars_enabled", False)
        state["realistic_ai_target_threshold"] = 45.0
        state.setdefault("max_paragraph_correction_attempts", 3)
        state.setdefault("active_detector_profile", "ZeroGPT")
        default_det_profiles = {
            "ZeroGPT": {"detector_calibration_bias": float(params.get("detector_calibration_bias", 14.0)), "uncertain_calibration_bias": float(params.get("uncertain_calibration_bias", 10.0)), "tests_count": 0},
            "GPTZero": {"detector_calibration_bias": 13.0, "uncertain_calibration_bias": 11.0, "tests_count": 0},
            "Turnitin": {"detector_calibration_bias": 15.0, "uncertain_calibration_bias": 9.0, "tests_count": 0},
            "Originality.ai": {"detector_calibration_bias": 16.0, "uncertain_calibration_bias": 10.0, "tests_count": 0},
            "Copyleaks": {"detector_calibration_bias": 13.5, "uncertain_calibration_bias": 9.5, "tests_count": 0},
        }
        det_profiles = state.setdefault("detector_calibration_profiles", default_det_profiles)
        if not isinstance(det_profiles, dict):
            state["detector_calibration_profiles"] = dict(default_det_profiles)
            det_profiles = state["detector_calibration_profiles"]
        for d_k, d_v in default_det_profiles.items():
            if d_k not in det_profiles or not isinstance(det_profiles[d_k], dict):
                det_profiles[d_k] = dict(d_v)
            else:
                det_profiles[d_k].setdefault("detector_calibration_bias", d_v["detector_calibration_bias"])
                det_profiles[d_k].setdefault("uncertain_calibration_bias", d_v["uncertain_calibration_bias"])
                det_profiles[d_k].setdefault("tests_count", 0)

        state.setdefault("debug_telemetry_enabled", False)
        state.setdefault("duel_contender_a", "")
        state.setdefault("duel_contender_b", "")
        state.setdefault("patrones_ia_config", "config/patrones_ia.json")
        state.setdefault("evaluator_endpoint_url", "")
        state.setdefault("mode_transition_snapshots", [])
        state.setdefault("outlier_rejected_log", [])
        state.setdefault("approved_rules_improvements", [])
        state.setdefault("paragraph_feedback_history", [])
        state.setdefault("positive_human_style_signals", [])
        state.setdefault("thematic_nouns_by_category", {
            "academico": ["sistema", "proceso", "datos", "código", "células"],
            "narrativo": ["mundos", "niveles", "escenarios", "historia", "consola"],
            "descriptivo": ["aroma", "grano", "taza", "espacio", "barrios"],
        })
        params["realistic_ai_target_threshold"] = 45.0
        if "sandbox_daily_quota" not in state or not isinstance(state.get("sandbox_daily_quota"), dict):
            state["sandbox_daily_quota"] = cls.default_state()["sandbox_daily_quota"]

        clean_b, valid_n = cls.sanitize_banned_list_and_extract_nouns(
            state.get("banned_custom_phrases", []),
            state.get("valid_thematic_nouns", ["mundos", "niveles", "escenarios"]),
        )
        state["banned_custom_phrases"] = clean_b
        state["valid_thematic_nouns"] = valid_n
        for n_item in valid_n:
            cls.COMMON_THEMATIC_NOUNS_WHITELIST.add(n_item.lower())
        for cat_items in state.get("thematic_nouns_by_category", {}).values():
            if isinstance(cat_items, list):
                for c_n in cat_items:
                    if isinstance(c_n, str) and c_n.strip():
                        cls.COMMON_THEMATIC_NOUNS_WHITELIST.add(c_n.strip().lower())

        if not state.get("reglas_positivas"):
            state["reglas_positivas"] = list(cls.DEFAULT_POSITIVE_RULES)
        if not state.get("reglas_negativas"):
            state["reglas_negativas"] = list(cls.DEFAULT_NEGATIVE_RULES)
        if not state.get("ejemplos_humanos_reales"):
            state["ejemplos_humanos_reales"] = list(cls.DEFAULT_REAL_HUMAN_EXAMPLES)
        if not state.get("colaboradores_reputacion"):
            state["colaboradores_reputacion"] = cls.default_state()["colaboradores_reputacion"]
        if not state.get("historial_versiones"):
            state["historial_versiones"] = cls.default_state()["historial_versiones"]
        if "sandbox_rules" not in state or not isinstance(state["sandbox_rules"], list):
            state["sandbox_rules"] = cls.default_state()["sandbox_rules"]

        state["structured_rules"] = (state.get("reglas_positivas", [])[:4] + state.get("reglas_negativas", [])[:4])
        state["learned_recommendations"] = [r.get("rule", "") for r in state["structured_rules"]]

        try:
            LocalRulesVectorStore.sync_from_learning_state(state)
        except Exception:
            pass
        return state

    @classmethod
    def _deep_fill_defaults(cls, raw_data: dict | None) -> dict:
        defaults = cls.default_state()
        if not isinstance(raw_data, dict):
            return defaults

        merged = dict(defaults)
        for k, v in raw_data.items():
            if k in ("current_tier", "learned_parameters", "colaboradores_reputacion", "sandbox_daily_quota", "thematic_nouns_by_category", "detector_calibration_profiles"):
                if isinstance(v, dict):
                    merged[k] = {**defaults.get(k, {}), **v}
                else:
                    merged[k] = dict(defaults.get(k, {}))
            elif k in (
                "reglas_positivas",
                "reglas_negativas",
                "ejemplos_humanos_reales",
                "sandbox_rules",
                "mode_transition_snapshots",
                "outlier_rejected_log",
                "approved_rules_improvements",
                "historial_versiones",
                "rollback_log",
                "structured_rules",
                "learned_recommendations",
                "banned_custom_phrases",
                "valid_thematic_nouns",
                "successful_style_templates",
                "feedback_history",
                "paragraph_feedback_history",
                "positive_human_style_signals",
            ):
                if isinstance(v, list) and (
                    len(v) > 0 or k in ("feedback_history", "paragraph_feedback_history", "positive_human_style_signals", "rollback_log", "mode_transition_snapshots", "outlier_rejected_log", "approved_rules_improvements")
                ):
                    merged[k] = list(v)
            elif v is not None:
                merged[k] = v

        # Normalizar structured_rules legacy si vienen como strings
        norm_rules = []
        for idx_r, r_item in enumerate(merged.get("structured_rules", [])):
            if isinstance(r_item, dict):
                r_tag = str(r_item.get("tag") or r_item.get("chip_label") or f"Regla #{idx_r+1}").strip()
                r_rule = str(r_item.get("rule") or r_tag).strip()
                norm_rules.append({
                    "id": str(r_item.get("id") or f"rule_{idx_r}"),
                    "chip_label": str(r_item.get("chip_label") or r_tag),
                    "tag": r_tag,
                    "rule": r_rule,
                    "polarity": str(r_item.get("polarity", "positiva")),
                    "priority": int(r_item.get("priority", 10)),
                })
            elif isinstance(r_item, str) and r_item.strip():
                short_t = " ".join(r_item.strip().split()[:4])[:28]
                norm_rules.append({
                    "id": f"legacy_{idx_r}",
                    "chip_label": short_t,
                    "tag": short_t,
                    "rule": r_item.strip(),
                    "polarity": "positiva",
                    "priority": 10,
                })
        merged["structured_rules"] = norm_rules if norm_rules else cls.default_structured_rules()

        default_hist_entry = {
            "timestamp": "",
            "detector_name": "GPTZero",
            "estimated_human": 90.0,
            "estimated_uncertain": 5.0,
            "estimated_ai": 5.0,
            "real_human_pct": 0.0,
            "real_uncertain_pct": 0.0,
            "real_external_ai": 100.0,
            "abs_error": 0.0,
            "unit_delta": 0,
            "delta_points": 0,
            "points_after": int(merged.get("ai_accuracy_points", 100)),
            "quality_delta_points": 0,
            "quality_points_after": int(merged.get("humanization_quality_points", 100)),
            "quality_verdict": "",
            "tier_after": merged["current_tier"].get("short_badge", "MODO ESTÁNDAR"),
            "verdict": "",
            "observations": "",
            "banned_added": [],
            "adjustments": [],
            "sample_snippet": "",
        }
        norm_history = []
        for h_item in merged.get("feedback_history", []):
            if isinstance(h_item, dict):
                norm_history.append({**default_hist_entry, **h_item})
        merged["feedback_history"] = norm_history
        return merged

    @classmethod
    def invalidate_cache(cls) -> None:
        """Limpia la caché en RAM (usado en tests o recarga manual desde disco)."""
        with _CACHE_LOCK:
            cls._STATE_CACHE = None
            cls._PATTERNS_CACHE = None
            cls._HUMAN_EXAMPLES_CACHE = None
            cls._HUMAN_STYLE_BASELINE_CACHE = {}

    @classmethod
    def _cargar_datos(cls, raw_override: dict | None = None) -> dict:
        os.makedirs(CONFIG_DIR, exist_ok=True)

        if isinstance(raw_override, dict):
            filled = cls._deep_fill_defaults(raw_override)
            return cls._sync_tier_parameters(filled)

        with _CACHE_LOCK:
            if cls._STATE_CACHE is not None:
                return copy.deepcopy(cls._STATE_CACHE)

            defaults = cls.default_state()
            target_file = LEARNING_FILE
            if not os.path.exists(target_file) and os.path.exists(LEARNING_BACKUP_FILE):
                target_file = LEARNING_BACKUP_FILE

            if not os.path.exists(target_file):
                saved = cls.save_data(defaults)
                return copy.deepcopy(saved)

            try:
                with open(target_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    needs_save = int(data.get("scale_version", 10)) == 9
                    merged = cls._deep_fill_defaults(data)
                    if needs_save:
                        merged["scale_version"] = 10
                        merged["realistic_ai_target_threshold"] = 45.0
                        merged["max_paragraph_correction_attempts"] = 3
                        merged["binoculars_enabled"] = bool(merged.get("binoculars_enabled", False))
                        lp = merged.setdefault("learned_parameters", {})
                        lp["force_idea_inversion"] = False
                        lp["realistic_ai_target_threshold"] = 45.0
                        lp["max_paragraph_correction_attempts"] = 3
                        lp["early_stopping_min_delta"] = 4.0
                        merged = cls._sync_tier_parameters(merged)
                        cls.save_data(merged)
                    else:
                        merged = cls._sync_tier_parameters(merged)
                        cls._STATE_CACHE = copy.deepcopy(merged)
                    return copy.deepcopy(merged)
            except Exception:
                pass
            cls._STATE_CACHE = copy.deepcopy(defaults)
            return copy.deepcopy(defaults)

    @classmethod
    def cargar_datos(cls) -> dict:
        return cls._cargar_datos()

    @classmethod
    def load_data(cls) -> dict:
        return cls._cargar_datos()

    @classmethod
    def save_data(cls, state: dict) -> dict:
        os.makedirs(CONFIG_DIR, exist_ok=True)
        with _CACHE_LOCK:
            state = cls._sync_tier_parameters(state)
            tmp_file = LEARNING_FILE + ".tmp"
            try:
                with open(tmp_file, "w", encoding="utf-8") as f:
                    json.dump(state, f, ensure_ascii=False, indent=2)
                os.replace(tmp_file, LEARNING_FILE)
                shutil.copyfile(LEARNING_FILE, LEARNING_BACKUP_FILE)
            except Exception:
                try:
                    with open(LEARNING_FILE, "w", encoding="utf-8") as f:
                        json.dump(state, f, ensure_ascii=False, indent=2)
                except Exception:
                    pass
            cls._STATE_CACHE = copy.deepcopy(state)
            return copy.deepcopy(state)

    @classmethod
    def get_binoculars_enabled(cls, data: dict | None = None) -> bool:
        state = data if isinstance(data, dict) else cls.load_data()
        return bool(state.get("binoculars_enabled", False))

    @classmethod
    def set_binoculars_enabled(cls, enabled: bool) -> dict:
        state = cls.load_data()
        state["binoculars_enabled"] = bool(enabled)
        return cls.save_data(state)

    @classmethod
    def save_draft_text(cls, text: str) -> None:
        """Autoguardado ligero del borrador de entrada en `config/draft_autosave.json`."""
        os.makedirs(CONFIG_DIR, exist_ok=True)
        payload = {
            "text": text or "",
            "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        try:
            tmp = DRAFT_AUTOSAVE_FILE + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False)
            os.replace(tmp, DRAFT_AUTOSAVE_FILE)
        except Exception:
            pass

    @classmethod
    def load_draft_text(cls) -> str:
        """Recupera el último borrador guardado automáticamente si existe."""
        if not os.path.exists(DRAFT_AUTOSAVE_FILE):
            return ""
        try:
            with open(DRAFT_AUTOSAVE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return str(data.get("text") or "")
        except Exception:
            pass
        return ""

    @classmethod
    def add_quick_rule_chip(cls, chip_id: str) -> dict:
        state = cls.load_data()
        chip = cls.QUICK_RULE_CHIPS.get(chip_id)
        if not chip:
            return state
        pol = chip.get("polarity", "positiva")
        target_key = "reglas_negativas" if pol == "negativa" else "reglas_positivas"
        r_list = [r for r in state.get(target_key, []) if r.get("tag") != chip["tag"]]
        r_list.insert(0, {
            **chip,
            "scores_by_type": {"academico": 9.8, "narrativo": 9.8, "descriptivo": 9.8},
        })
        state[target_key] = r_list[:12]
        return cls.save_data(state)

    @classmethod
    def add_custom_short_rule(cls, rule_text: str, tag: str | None = None, to_sandbox: bool = True) -> dict:
        """
        Bloque 4.1: Si `to_sandbox=True` (por defecto para nuevas recomendaciones), pasa por el
        Filtro Curador en 2 Etapas e ingresa al Sandbox A/B.
        """
        clean_r = (rule_text or "").strip()
        if not clean_r:
            return cls.load_data()
        if to_sandbox:
            res = cls.propose_rule_to_sandbox(clean_r, author_id="usuario_local")
            return res["state"]

        state = cls.load_data()
        cur = cls.filter_and_classify_proposal(clean_r)
        if not cur["accepted"]:
            return state
        target_key = "reglas_negativas" if cur["polarity"] == "negativa" else "reglas_positivas"
        r_list = state.get(target_key, [])
        r_list.insert(0, {
            "id": f"custom_{int(datetime.now().timestamp())}",
            "tag": tag or cur["tag"],
            "rule": cur["rule"],
            "polarity": cur["polarity"],
            "scores_by_type": {"academico": 9.5, "narrativo": 9.5, "descriptivo": 9.5},
            "priority": 10,
        })
        state[target_key] = r_list[:12]
        return cls.save_data(state)

    @classmethod
    def remove_structured_rule(cls, tag_or_id: str) -> dict:
        state = cls.load_data()
        for key in ("reglas_positivas", "reglas_negativas", "structured_rules", "sandbox_rules"):
            state[key] = [
                r for r in state.get(key, [])
                if r.get("tag") != tag_or_id and r.get("id") != tag_or_id
            ]
        return cls.save_data(state)

    @classmethod
    def remove_banned_phrase(cls, phrase: str) -> dict:
        state = cls.load_data()
        target_low = (phrase or "").strip().lower()
        state["banned_custom_phrases"] = [
            p for p in state.get("banned_custom_phrases", []) if p.lower() != target_low
        ]
        return cls.save_data(state)

    @staticmethod
    def _extract_content_tokens(text: str) -> list[str]:
        stop = {
            "para", "como", "este", "esta", "estos", "estas", "pero", "sino", "más",
            "menos", "todo", "toda", "todos", "todas", "cada", "entre", "desde", "hasta",
            "sobre", "bajo", "hacia", "donde", "cuando", "mientras", "aunque", "porque",
            "además", "asimismo", "finalmente", "también", "solo", "puede", "pueden",
        }
        words = re.findall(r"\b[a-záéíóúüñ]{4,}\b", (text or "").lower())
        return [w[:6] for w in words if w not in stop]

    @classmethod
    def _compute_similarity(cls, tokens_a: list[str], tokens_b: list[str]) -> float:
        if not tokens_a or not tokens_b:
            return 0.0
        set_a = set(tokens_a)
        set_b = set(tokens_b)
        inter = len(set_a & set_b)
        if inter == 0:
            return 0.0
        return inter / math.sqrt(len(set_a) * len(set_b))

    @classmethod
    def select_single_rule_for_step3(
        cls,
        original_paragraph: str,
        step2_draft: str,
        protected_words: list[str] | None = None,
    ) -> dict:
        """Selecciona una regla prioritaria puntual para refinamiento."""
        dyn = cls.select_dynamic_3plus3_rules(original_paragraph)
        if dyn["sandbox_rule"]:
            sb = dyn["sandbox_rule"]
            return {
                "tag": f"Sandbox: {sb.get('tag', 'Exp')}",
                "rule_text": sb.get("rule", ""),
                "specific_instruction": sb.get("rule", ""),
                "trigger_reason": "Prueba A/B de Sandbox activa",
            }
        top_pos = dyn["positive_rules"][0] if dyn["positive_rules"] else cls.DEFAULT_POSITIVE_RULES[0]
        return {
            "tag": top_pos.get("tag", "Vocabulario cotidiano claro"),
            "rule_text": top_pos.get("rule", ""),
            "specific_instruction": top_pos.get("rule", ""),
            "trigger_reason": f"Regla 3+3 ({dyn['text_type']})",
        }

    @classmethod
    def retrieve_smart_memory_context(cls, input_text: str) -> dict:
        dyn = cls.select_dynamic_3plus3_rules(input_text)
        t_type = dyn["text_type"]
        examples = cls.get_real_human_examples(text_type=t_type, count=2)
        pos_lines = [f"  + {r['rule']}" for r in dyn["positive_rules"]]
        neg_lines = [f"  - {r['rule']}" for r in dyn["negative_rules"]]
        prompt_block = (
            f"REGLAS DINÁMICAS 3+3 (Texto {t_type}):\n"
            "QUÉ HACER (3 Positivas):\n" + "\n".join(pos_lines) + "\n"
            "QUÉ EVITAR (3 Negativas):\n" + "\n".join(neg_lines)
        )
        if examples:
            prompt_block += "\nEJEMPLOS HUMANOS REALES DE REFERENCIA:\n" + "\n".join(f"«{ex}»" for ex in examples)
        return {
            "prompt_injection": prompt_block,
            "applied_tags": dyn["applied_tags"],
            "text_type": t_type,
            "similarity_score": 1.0,
            "similar_case_label": f"Lote 3+3 ({t_type.capitalize()})",
        }

    # =========================================================================
    # REGLA INAMOVIBLE: FÓRMULA CALIBRADA DE PUNTOS Y MARGEN DE ERROR INTACTA
    # =========================================================================
    @staticmethod
    def normalize_three_metrics(
        human_pct: float | None,
        uncertain_pct: float | None,
        ai_pct: float | None,
    ) -> dict:
        h = float(human_pct) if human_pct is not None else None
        u = float(uncertain_pct) if uncertain_pct is not None else None
        a = float(ai_pct) if ai_pct is not None else None

        if h is not None and u is not None and a is not None:
            pass
        elif a is not None and u is not None and h is None:
            h = max(0.0, 100.0 - a - u)
        elif h is not None and u is not None and a is None:
            a = max(0.0, 100.0 - h - u)
        elif h is not None and a is not None and u is None:
            u = max(0.0, 100.0 - h - a)
        elif a is not None:
            u = 0.0
            h = max(0.0, 100.0 - a)
        elif h is not None:
            u = 0.0
            a = max(0.0, 100.0 - h)
        elif u is not None:
            h = max(0.0, 100.0 - u)
            a = 0.0
        else:
            h, u, a = 90.0, 5.0, 5.0

        return {
            "human_pct": round(max(0.0, min(100.0, h)), 1),
            "uncertain_pct": round(max(0.0, min(100.0, u)), 1),
            "ai_pct": round(max(0.0, min(100.0, a)), 1),
        }

    @classmethod
    def calculate_points_delta(
        cls,
        estimated_ai: float,
        real_external_ai: float,
        estimated_human: float | None = None,
        estimated_uncertain: float | None = None,
        real_human_pct: float | None = None,
        real_uncertain_pct: float | None = None,
    ) -> dict:
        est_a = max(0.0, min(100.0, float(estimated_ai)))
        est_u = float(estimated_uncertain) if estimated_uncertain is not None else min(15.0, round(est_a * 0.6, 1))
        est_h = float(estimated_human) if estimated_human is not None else max(0.0, round(100.0 - est_a - est_u, 1))

        real_norm = cls.normalize_three_metrics(real_human_pct, real_uncertain_pct, real_external_ai)
        real_h = real_norm["human_pct"]
        real_u = real_norm["uncertain_pct"]
        real_a = real_norm["ai_pct"]

        ai_diff = abs(est_a - real_a)
        uncertain_excess = max(0.0, real_u - est_u)
        effective_diff = round(max(ai_diff, ai_diff + (uncertain_excess * 0.5)), 1) if real_uncertain_pct is not None else round(ai_diff, 1)
        signed_error = round((real_a + real_u * 0.5) - (est_a + est_u * 0.5), 1)

        if effective_diff < 5.0:
            unit_delta = 1
            pts_delta = 1 * cls.POINTS_PER_UNIT
            verdict = f"Acierto Preciso (< 5% error: {effective_diff:.1f}%): +{pts_delta} pts (+1 acierto)"
            zone = "hit"
        elif effective_diff < 10.0:
            unit_delta = 0
            pts_delta = 0
            verdict = f"Zona Neutra (5% a 9.9% error: {effective_diff:.1f}%): 0 pts (se mantiene igual)"
            zone = "neutral"
        else:
            blocks_of_10 = int(effective_diff // 10.0)
            unit_delta = -max(1, blocks_of_10)
            pts_delta = unit_delta * cls.POINTS_PER_UNIT
            verdict = (
                f"Penalización por Desfase ({effective_diff:.1f}% error → {blocks_of_10} bloque(s) de 10%): "
                f"{pts_delta} pts ({unit_delta} penalización(es))"
            )
            zone = "penalty"

        return {
            "estimated_human": round(est_h, 1),
            "estimated_uncertain": round(est_u, 1),
            "estimated_ai": round(est_a, 1),
            "real_human_pct": real_h,
            "real_uncertain_pct": real_u,
            "real_external_ai": real_a,
            "abs_error": effective_diff,
            "ai_only_error": round(ai_diff, 1),
            "signed_error": signed_error,
            "unit_delta": unit_delta,
            "delta_points": pts_delta,
            "verdict": verdict,
            "zone": zone,
        }

    @classmethod
    def calculate_quality_points_delta(cls, real_external_ai: float) -> dict:
        """
        Bloque 1.2 — Puntaje Independiente de Calidad del Humanizador (`humanization_quality_points`):
        Evalúa EXCLUSIVAMENTE si el resultado final venció al detector externo (`real_external_ai`),
        separado de la precisión de calibración (`ai_accuracy_points`):
          * Si real_external_ai <= 35.0%: gana +5 pts.
          * Si 35.1% <= real_external_ai <= 45.0%: 0 pts (zona neutra).
          * Si real_external_ai > 45.0%: penaliza -5 pts por cada bloque de 10% por encima de 45%
            (ej. 72% IA -> ceil((72 - 45)/10) = 3 bloques -> -15 pts de calidad).
        """
        real_a = round(max(0.0, min(100.0, float(real_external_ai))), 1)
        if real_a <= 35.0:
            unit_delta = 1
            pts_delta = 1 * cls.POINTS_PER_UNIT
            zone = "hit"
            verdict = f"Calidad Aprobada ({real_a:.1f}% IA ≤ 35%): +{pts_delta} pts de Calidad"
        elif real_a <= 45.0:
            unit_delta = 0
            pts_delta = 0
            zone = "neutral"
            verdict = f"Zona Neutra de Calidad ({real_a:.1f}% IA entre 35.1% y 45%): 0 pts"
        else:
            excess_over_45 = max(0.1, real_a - 45.0)
            blocks_of_10 = max(1, int(math.ceil(excess_over_45 / 10.0)))
            unit_delta = -blocks_of_10
            pts_delta = unit_delta * cls.POINTS_PER_UNIT
            zone = "penalty"
            verdict = (
                f"Penalización de Calidad ({real_a:.1f}% IA > 45% → {blocks_of_10} bloque(s) de 10% sobre 45%): "
                f"{pts_delta} pts de Calidad"
            )
        return {
            "real_external_ai": real_a,
            "quality_unit_delta": unit_delta,
            "quality_delta_points": pts_delta,
            "quality_verdict": verdict,
            "quality_zone": zone,
        }

    @classmethod
    def get_detector_profile(cls, detector_name: str | None = None, state: dict | None = None) -> dict:
        """
        Bloque 4.14 — Obtiene el perfil de calibración independiente para el detector externo especificado
        (ZeroGPT, GPTZero, Turnitin, Originality.ai, Copyleaks).
        """
        st = state if isinstance(state, dict) else cls.load_data()
        active_name = (detector_name or st.get("active_detector_profile") or "ZeroGPT").strip()
        profiles = st.get("detector_calibration_profiles", {})
        if isinstance(profiles, dict) and active_name in profiles and isinstance(profiles[active_name], dict):
            return dict(profiles[active_name])
        params = st.get("learned_parameters", {})
        return {
            "detector_calibration_bias": float(params.get("detector_calibration_bias", 14.0)),
            "uncertain_calibration_bias": float(params.get("uncertain_calibration_bias", 10.0)),
            "tests_count": 0,
        }

    @classmethod
    def set_active_detector_profile(cls, detector_name: str) -> dict:
        """
        Bloque 4.14 — Cambia el perfil activo de detector externo sin descalibrar los demás.
        """
        state = cls.load_data()
        clean_name = (detector_name or "ZeroGPT").strip()
        profiles = state.setdefault("detector_calibration_profiles", {})
        if clean_name not in profiles or not isinstance(profiles.get(clean_name), dict):
            profiles[clean_name] = {
                "detector_calibration_bias": 14.0,
                "uncertain_calibration_bias": 10.0,
                "tests_count": 0,
            }
        state["active_detector_profile"] = clean_name
        prof = profiles[clean_name]
        lp = state.setdefault("learned_parameters", {})
        lp["detector_calibration_bias"] = float(prof.get("detector_calibration_bias", 14.0))
        lp["uncertain_calibration_bias"] = float(prof.get("uncertain_calibration_bias", 10.0))
        return cls.save_data(state)

    # =========================================================================
    # PUNTO 3.1 y 3.3: FILTRO ANTI-OUTLIERS Y SNAPSHOT / ROLLBACK 24H POR CAMBIO DE MODO
    # =========================================================================
    @classmethod
    def validate_calibration_anti_outlier(
        cls,
        sample_text: str,
        real_ai_pct: float,
        real_human_pct: float,
        estimated_ai: float,
        state: dict,
        full_word_count: int | None = None,
        min_words: int | None = None,
    ) -> dict:
        """
        Punto 3.1 — Filtro Anti-Outliers en Calibración:
        1. Valida que el texto cumpla una longitud mínima (al menos 40 palabras).
        2. Valida que el puntaje reportado no sea un valor atípico extremo frente al promedio
           histórico de esa misma categoría de texto ('academico', 'narrativo', 'descriptivo').
        Si es un outlier ruidoso o muy corto, se registra en el log sin alterar el sesgo del modelo ni los puntos.
        """
        req_min_words = int(min_words or state.get("min_calibration_words", 40))
        clean_t = (sample_text or "").strip()
        w_count = int(full_word_count) if full_word_count is not None else len(clean_t.split())

        if w_count < req_min_words:
            return {
                "is_outlier": True,
                "reason": (
                    f"Filtro Anti-Outliers: El texto evaluado tiene {w_count} palabras (mínimo exigido: {req_min_words} palabras). "
                    "Registrado en el log sin alterar puntos ni el sesgo del modelo."
                ),
                "word_count": w_count,
                "text_type": cls.classify_text_type(clean_t),
            }

        t_type = cls.classify_text_type(clean_t)
        hist = [
            h for h in state.get("feedback_history", [])
            if not h.get("outlier_filtered", False)
            and cls.classify_text_type(h.get("sample_snippet", "")) == t_type
        ]

        if len(hist) >= 3:
            ai_vals = [float(h.get("real_external_ai", 50.0)) for h in hist[:10]]
            mean_ai = sum(ai_vals) / len(ai_vals)
            variance = sum((v - mean_ai) ** 2 for v in ai_vals) / len(ai_vals)
            std_ai = max(10.0, math.sqrt(variance))
            z_score = abs(float(real_ai_pct) - mean_ai) / std_ai

            # Si el valor reportado se desvía > 2.6 desviaciones estándar (>= 55 puntos del promedio histórico de esa categoría)
            # y contradice de forma extrema la tendencia reciente de esa categoría:
            if z_score > 2.6 and abs(float(real_ai_pct) - mean_ai) >= 55.0:
                return {
                    "is_outlier": True,
                    "reason": (
                        f"Filtro Anti-Outliers: Puntaje atípico extremo ({real_ai_pct:.1f}% IA vs promedio histórico "
                        f"{mean_ai:.1f}% IA en categoría '{t_type}', Z={z_score:.2f}). "
                        "Registrado en el log sin alterar el sesgo del modelo."
                    ),
                    "word_count": w_count,
                    "text_type": t_type,
                    "z_score": round(z_score, 2),
                }

        return {
            "is_outlier": False,
            "reason": "",
            "word_count": w_count,
            "text_type": t_type,
        }

    @classmethod
    def _create_mode_transition_snapshot(
        cls,
        state: dict,
        old_tier: dict,
        new_tier: dict,
        prev_points: int,
        prev_params: dict,
        prev_pos_rules: list,
        prev_neg_rules: list,
    ) -> dict:
        """
        Punto 3.3 — Snapshot Automático por Cambio de Modo (Crítico / Estándar / Optimizado):
        Cada vez que el puntaje provoque una transición de estado, guarda automáticamente un
        snapshot con `timestamp` y los parámetros previos para monitorear las siguientes 24 horas.
        """
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        base_hum = cls._calculate_current_baseline_human(state)
        snap = {
            "snapshot_id": f"mode_snap_{int(datetime.now().timestamp())}",
            "timestamp": now_str,
            "from_tier_id": old_tier.get("tier_id", "estandar"),
            "from_tier_name": old_tier.get("tier_name", "Modo Estándar"),
            "to_tier_id": new_tier.get("tier_id", "critico"),
            "to_tier_name": new_tier.get("tier_name", "Modo Crítico"),
            "previous_points": int(prev_points),
            "previous_baseline_human_avg": round(base_hum, 1),
            "previous_learned_parameters": json.loads(json.dumps(prev_params)),
            "previous_reglas_positivas": json.loads(json.dumps(prev_pos_rules)),
            "previous_reglas_negativas": json.loads(json.dumps(prev_neg_rules)),
            "monitoring_window_hours": 24,
            "window_human_scores": [],
            "status": "monitoreando_24h",
        }
        snaps = state.setdefault("mode_transition_snapshots", [])
        snaps.insert(0, snap)
        state["mode_transition_snapshots"] = snaps[:15]

        # Registrar también en historial_versiones para visibilidad unificada en Laboratorio
        versions = state.setdefault("historial_versiones", [])
        versions.insert(0, {
            "version_id": f"v_modo_{old_tier.get('tier_id', 'est')}_a_{new_tier.get('tier_id', 'nue')}",
            "timestamp": now_str,
            "promoted_rule_id": snap["snapshot_id"],
            "promoted_rule_tag": f"Transición {old_tier.get('short_badge', '')} → {new_tier.get('short_badge', '')}",
            "promoted_rule_text": "Snapshot automático por transición de modo (monitoreo activo 24h).",
            "baseline_human_avg": snap["previous_baseline_human_avg"],
            "post_promotion_human_scores": [],
            "status": "monitoreando_24h",
            "reglas_positivas_snapshot": snap["previous_reglas_positivas"],
            "reglas_negativas_snapshot": snap["previous_reglas_negativas"],
        })
        state["historial_versiones"] = versions[:15]
        return snap

    @classmethod
    def _check_24h_mode_transition_rollback(cls, state: dict, new_real_human_pct: float) -> str | None:
        """
        Punto 3.3 — Monitoreo de 24 Horas y Rollback Automático por Modo:
        Si dentro de las 24 horas posteriores a una transición de modo el porcentaje Humano
        promedio cae respecto al estado anterior, ejecuta un rollback automático al snapshot previo.
        """
        snaps = state.get("mode_transition_snapshots", [])
        if not snaps:
            return None
        latest_snap = snaps[0]
        if latest_snap.get("status") != "monitoreando_24h":
            return None

        now = datetime.now()
        try:
            clean_ts = str(latest_snap.get("timestamp", "")).replace("T", " ")[:19]
            dt_snap = datetime.strptime(clean_ts, "%Y-%m-%d %H:%M:%S")
            elapsed_hours = (now - dt_snap).total_seconds() / 3600.0
        except Exception:
            elapsed_hours = 1.0

        window_h = float(latest_snap.get("monitoring_window_hours", 24))
        if elapsed_hours > window_h:
            latest_snap["status"] = "consolidado_24h"
            return None

        w_scores = latest_snap.setdefault("window_human_scores", [])
        w_scores.append(round(float(new_real_human_pct), 1))
        avg_window = sum(w_scores) / len(w_scores)
        prev_base = float(latest_snap.get("previous_baseline_human_avg", 65.0))

        # Si el promedio en la ventana de 24h cae respecto al estado anterior (más de 2.5 puntos bajo la base previa)
        if avg_window < prev_base - 2.5:
            state["learned_parameters"] = json.loads(json.dumps(latest_snap["previous_learned_parameters"]))
            state["reglas_positivas"] = json.loads(json.dumps(latest_snap["previous_reglas_positivas"]))
            state["reglas_negativas"] = json.loads(json.dumps(latest_snap["previous_reglas_negativas"]))
            state["ai_accuracy_points"] = int(latest_snap.get("previous_points", state.get("ai_accuracy_points", 100)))
            latest_snap["status"] = "revertido_rollback_24h"

            msg = (
                f"ROLLBACK AUTOMÁTICO DE MODO (Ventana 24h: {elapsed_hours:.1f}h): El promedio real "
                f"({avg_window:.1f}% Humano) cayó respecto al modo previo «{latest_snap.get('from_tier_name', '')}» "
                f"({prev_base:.1f}% Humano) → Restaurado snapshot «{latest_snap['snapshot_id']}»."
            )
            state.setdefault("rollback_log", []).insert(0, {
                "timestamp": now.strftime("%Y-%m-%d %H:%M:%S"),
                "version_id": latest_snap["snapshot_id"],
                "rule_tag": f"Modo {latest_snap.get('to_tier_id', '')} → {latest_snap.get('from_tier_id', '')}",
                "reason": msg,
            })
            return msg
        return None

    @classmethod
    def set_evaluator_endpoint(cls, endpoint_url: str) -> dict:
        state = cls.load_data()
        state["evaluator_endpoint_url"] = (endpoint_url or "").strip()
        return cls.save_data(state)

    @classmethod
    def get_evaluator_endpoint(cls) -> str:
        state = cls.load_data()
        return str(state.get("evaluator_endpoint_url") or "")

    # =========================================================================
    # MÓDULO 3: SINCRONIZACIÓN DUAL (PREVENTIVO VS. CORRECTIVO) — patrones_ia.json
    # =========================================================================
    DEFAULT_COMPOUND_PATTERNS_CONFIG = {
        "schema_version": 2,
        "realistic_ai_target_threshold": 52.0,
        "realistic_ai_target_range": [50.0, 55.0],
        "families": [
            {
                "family_id": "familia_a_correlativas",
                "family_code": "Familia A",
                "name": "Construcciones correlativas con estructura fija",
                "humanity_penalty": 14.0,
                "preventive_rule": "PROHIBIDO usar construcciones correlativas fijas como «no solo X sino que también Y», «no solo X sino Y», «tanto X como Y» o «si bien X también Y».",
                "negative_examples": [
                    "no solo optimiza el tiempo, sino que también reduce los costos",
                    "tanto en el ámbito académico como en el sector industrial",
                    "si bien presenta desafíos técnicos, también ofrece grandes ventajas",
                ],
                "patterns": [
                    {
                        "id": "correlativa_no_solo_sino_que_tambien",
                        "label": "Familia A: no solo X sino que también Y",
                        "regex": r"\bno\s+s[oó]lo\b[^.!?]{1,160}\bsino\s+que\s+tambi[eé]n\b",
                        "penalty": 15.0,
                        "contrasted_example": "No escribas: «no solo reduce costos, sino que también ahorra tiempo» → Escribe: «Reduce los costos y además ahorra tiempo en la planta».",
                    },
                    {
                        "id": "correlativa_no_solo_sino",
                        "label": "Familia A: no solo X sino Y",
                        "regex": r"\bno\s+s[oó]lo\b[^.!?]{1,160}\bsino\s+(?!que\s+tambi[eé]n\b)(?:que\s+)?(?:tambi[eé]n\b|adem[aá]s\b|[a-záéíóúüñ]{2,})",
                        "penalty": 14.0,
                        "contrasted_example": "No escribas: «no solo afecta al motor, sino a toda la red» → Escribe: «Afecta al motor y al resto de la red eléctrica».",
                    },
                    {
                        "id": "correlativa_tanto_como",
                        "label": "Familia A: tanto X como Y",
                        "regex": r"\btanto\s+(?:en|para|por|desde|con|el|la|los|las|un|una|su|sus|[a-záéíóúüñ]{3,18})\b[^.!?;]{1,95}\bcomo\s+(?:en|para|por|desde|con|el|la|los|las|un|una|su|sus|[a-záéíóúüñ]{3,18})\b",
                        "penalty": 13.0,
                        "contrasted_example": "No escribas: «tanto en la oficina como en el taller» → Escribe: «En la oficina y en el taller pasa lo mismo».",
                    },
                    {
                        "id": "correlativa_si_bien_tambien",
                        "label": "Familia A: si bien X también Y",
                        "regex": r"\bsi\s+bien\b[^.!?]{2,150}\btambi[eé]n\b",
                        "penalty": 13.0,
                        "contrasted_example": "No escribas: «si bien el método es lento, también es seguro» → Escribe: «El método tarda un poco más, pero resulta muy seguro».",
                    },
                ],
            },
            {
                "family_id": "familia_b_cierres_impacto",
                "family_code": "Familia B",
                "name": "Cierres de impacto genérico formados por verbo + sustantivo abstracto",
                "humanity_penalty": 14.0,
                "preventive_rule": "PROHIBIDO usar cierres de impacto genérico como «abrió nuevas puertas», «enfrentar los retos actuales», «transformar el panorama», «marcar un hito» o «creando un impacto».",
                "negative_examples": [
                    "abrió nuevas puertas para el desarrollo",
                    "enfrentar los retos actuales del sector",
                    "transformar el panorama tecnológico",
                    "marcar un hito en la industria",
                    "creando un impacto duradero",
                ],
                "patterns": [
                    {
                        "id": "cierre_abrio_nuevas_puertas",
                        "label": "Familia B: abrió nuevas puertas",
                        "regex": r"\babr(?:ir|e|en|iendo|i[oó]|ir[aá]|ir[aá]n|ieron)\s+(?:nuevas\s+)?puertas(?:\s+(?:para|a|hacia|en))?\b",
                        "penalty": 14.0,
                        "contrasted_example": "No escribas: «este hallazgo abrió nuevas puertas para el equipo» → Escribe: «gracias a este hallazgo el equipo probó otros materiales».",
                    },
                    {
                        "id": "cierre_enfrentar_retos_actuales",
                        "label": "Familia B: enfrentar los retos actuales",
                        "regex": r"\b(?:enfrent(?:ar|a|an|ando|[oó])|abord(?:ar|a|an|ando|[oó])|super(?:ar|a|an|ando|[oó])|afront(?:ar|a|an|ando|[oó]))\s+los\s+(?:grandes\s+|nuevos\s+|complejos\s+|m[uú]ltiples\s+)?(?:retos|desaf[ií]os)(?:\s+(?:actuales|modernos|contempor[aá]neos|del\s+futuro|de\s+hoy))?\b",
                        "penalty": 14.0,
                        "contrasted_example": "No escribas: «permite enfrentar los retos actuales de la fábrica» → Escribe: «ayuda a resolver las fallas diarias de la fábrica».",
                    },
                    {
                        "id": "cierre_transformar_panorama",
                        "label": "Familia B: transformar el panorama",
                        "regex": r"\b(?:transform(?:ar|a|an|ando|[oó]|ar[aá])|redefin(?:ir|e|en|iendo|i[oó]|ir[aá])|revolucion(?:ar|a|an|ando|[oó]|ar[aá]))\s+el\s+panorama\b",
                        "penalty": 14.0,
                        "contrasted_example": "No escribas: «logró transformar el panorama energético» → Escribe: «cambió la forma en que la ciudad consume electricidad».",
                    },
                    {
                        "id": "cierre_marcar_un_hito",
                        "label": "Familia B: marcar un hito",
                        "regex": r"\bmarc(?:ar|a|an|ando|[oó]|ar[aá]|aron)\s+un\s+(?:nuevo\s+|verdadero\s+|importante\s+)?hito(?:\s+en)?\b",
                        "penalty": 14.0,
                        "contrasted_example": "No escribas: «el proyecto logró marcar un hito en la medicina» → Escribe: «fue la primera vez que los médicos aplicaron esa cirugía con éxito».",
                    },
                    {
                        "id": "cierre_creando_un_impacto",
                        "label": "Familia B: creando un impacto",
                        "regex": r"\b(?:cre(?:ar|a|an|ando|[oó])|gener(?:ar|a|an|ando|[oó]))\s+un\s+(?:gran\s+|profundo\s+|fuerte\s+)?impacto\b",
                        "penalty": 13.0,
                        "contrasted_example": "No escribas: «creando un impacto positivo en los usuarios» → Escribe: «y por eso los usuarios terminan sus trámites en la mitad del tiempo».",
                    },
                ],
            },
            {
                "family_id": "familia_c_enumeraciones_tripartitas",
                "family_code": "Familia C",
                "name": "Enumeraciones tripartitas con preposición variada",
                "humanity_penalty": 15.0,
                "preventive_rule": "PROHIBIDO construir enumeraciones tripartitas con preposición variada donde aparece «X con ..., Y a través de ... y Z mediante ...» en la misma oración o en oraciones consecutivas.",
                "negative_examples": [
                    "mejora la precisión con sensores ópticos, acelera el cálculo a través de redes locales, y asegura la estabilidad mediante controles automáticos",
                ],
                "patterns": [
                    {
                        "id": "tripartita_con_atraves_mediante",
                        "label": "Familia C: X con ..., Y a través de ... y Z mediante ...",
                        "regex": r"\b(?:con|mediante|a\s+trav[eé]s\s+de|por\s+medio\s+de)\s+[^.;!?]{2,85}[,.;!?]\s+[^.;!?]{0,65}\b(?:a\s+trav[eé]s\s+de|mediante|con|por\s+medio\s+de|gracias\s+a)\s+[^.;!?]{2,85}(?:[,.;!?]?\s+(?:y|e)\s+|[,.;!?]\s+)[^.;!?]{0,65}\b(?:mediante|a\s+trav[eé]s\s+de|por\s+medio\s+de|con|gracias\s+a)\s+[^.;!?]{2,85}",
                        "penalty": 15.0,
                        "contrasted_example": "No escribas: «mide la presión con válvulas, envía alertas a través de sensores y corrige fallos mediante motores» → Escribe: «Las válvulas miden la presión y los sensores avisan si algo falla para que el motor lo corrija».",
                    },
                ],
            },
        ],
    }

    @classmethod
    def load_compound_ai_patterns(cls) -> dict:
        """
        Módulo 3 — Sincronización Dual (Preventivo vs. Correctivo):
        Carga la configuración centralizada de las 3 familias de patrones sintácticos compuestos
        desde `config/patrones_ia.json` usando caché en RAM para evitar lecturas repetitivas en disco.
        """
        with _CACHE_LOCK:
            if cls._PATTERNS_CACHE is not None:
                return cls._PATTERNS_CACHE
            os.makedirs(CONFIG_DIR, exist_ok=True)
            if not os.path.exists(PATRONES_IA_FILE):
                try:
                    with open(PATRONES_IA_FILE, "w", encoding="utf-8") as f:
                        json.dump(cls.DEFAULT_COMPOUND_PATTERNS_CONFIG, f, ensure_ascii=False, indent=2)
                except Exception:
                    pass
                cls._PATTERNS_CACHE = dict(cls.DEFAULT_COMPOUND_PATTERNS_CONFIG)
                return cls._PATTERNS_CACHE
            try:
                with open(PATRONES_IA_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict) and isinstance(data.get("families"), list):
                    cls._PATTERNS_CACHE = data
                    return cls._PATTERNS_CACHE
            except Exception:
                pass
            cls._PATTERNS_CACHE = dict(cls.DEFAULT_COMPOUND_PATTERNS_CONFIG)
            return cls._PATTERNS_CACHE

    @classmethod
    def get_preventive_prompt_block(cls) -> str:
        """
        Módulo 3 (Rol Preventivo — Prompt de Narración Paso B):
        Traduce las 3 familias de patrones sintácticos compuestos de `config/patrones_ia.json`
        en instrucciones preventivas y ejemplos negativos explícitos que el modelo tiene prohibido escribir.
        """
        cfg = cls.load_compound_ai_patterns()
        lines = [
            "PROHIBICIÓN ESTRICTA DE ESTRUCTURAS MARCA DE AGUA DE IA (ROL PREVENTIVO — SINCRONIZACIÓN DUAL):"
        ]
        for fam in cfg.get("families", []):
            f_code = fam.get("family_code", "Familia")
            f_name = fam.get("name", "")
            p_rule = fam.get("preventive_rule", "")
            neg_exs = fam.get("negative_examples", [])[:2]
            ex_str = " / ".join(f"«{ex}»" for ex in neg_exs) if neg_exs else ""
            lines.append(f"- [{f_code} — {f_name}]: {p_rule}" + (f" Ejemplos PROHIBIDOS: {ex_str}." if ex_str else ""))
        return "\n".join(lines)

    # =========================================================================
    # PASO 7 & PASO 8: ARCHIVO DE DEPURACIÓN (logs/debug_candidatas.json) Y REFUERZO DINÁMICO
    # =========================================================================
    @classmethod
    def get_debug_telemetry_enabled(cls) -> bool:
        state = cls.load_data()
        return bool(state.get("debug_telemetry_enabled", False))

    @classmethod
    def set_debug_telemetry_enabled(cls, enabled: bool) -> dict:
        state = cls.load_data()
        state["debug_telemetry_enabled"] = bool(enabled)
        return cls.save_data(state)

    @classmethod
    def log_debug_candidate_rejection(
        cls,
        patron: str,
        fragmento: str,
        puntaje_antes: float,
        puntaje_despues: float,
        force_write: bool = False,
    ) -> dict | None:
        """
        Paso 7 — Implementar el archivo de depuración en la pestaña Laboratorio (`logs/debug_candidatas.json`):
        Cuando la bandera de activación (Switch) está encendida manualmente y el juez rechaza una candidata,
        escribe una entrada en `logs/debug_candidatas.json` con exactamente tres datos:
        1) `patron`: El nombre o descripción corta del patrón que activó el rechazo.
        2) `fragmento`: El fragmento exacto del texto donde apareció ese patrón.
        3) `puntaje_juez`: El puntaje estimado del juez antes y después de aplicar la penalización.
        Este archivo es completamente independiente de `learning_data.json` y del historial principal.
        """
        if not force_write and not cls.get_debug_telemetry_enabled():
            return None

        entry = {
            "patron": str(patron or "Rechazo de Juez Interno"),
            "fragmento": str(fragmento or "")[:240],
            "puntaje_juez": {
                "antes": round(float(puntaje_antes), 1),
                "despues": round(float(puntaje_despues), 1),
            },
        }
        with _TELEMETRY_LOCK:
            try:
                os.makedirs(LOGS_DIR, exist_ok=True)
                existing_list = []
                if os.path.exists(DEBUG_CANDIDATAS_FILE):
                    try:
                        with open(DEBUG_CANDIDATAS_FILE, "r", encoding="utf-8") as f:
                            loaded = json.load(f)
                        if isinstance(loaded, list):
                            existing_list = loaded
                    except Exception:
                        existing_list = []
                existing_list.append(entry)
                with open(DEBUG_CANDIDATAS_FILE, "w", encoding="utf-8") as f:
                    json.dump(existing_list[-300:], f, ensure_ascii=False, indent=2)
            except Exception:
                pass
        return entry

    @classmethod
    def get_top_frequent_debug_patterns(cls, top_n: int = 3) -> list[dict]:
        """
        Paso 8 — Identifica los tres patrones que aparecen con más frecuencia en `logs/debug_candidatas.json`
        (cuando exista y tenga datos) y los asocia a un ejemplo concreto contrastado (lo que no debe escribir
        seguido de cómo sonaría ese mismo contenido sin esa construcción).
        """
        if not os.path.exists(DEBUG_CANDIDATAS_FILE):
            return []
        try:
            with open(DEBUG_CANDIDATAS_FILE, "r", encoding="utf-8") as f:
                entries = json.load(f)
            if not isinstance(entries, list) or not entries:
                return []
        except Exception:
            return []

        counts: dict[str, int] = {}
        sample_fragments: dict[str, str] = {}
        for item in entries:
            if not isinstance(item, dict):
                continue
            pat_name = str(item.get("patron") or "").strip()
            frag = str(item.get("fragmento") or "").strip()
            if not pat_name:
                continue
            counts[pat_name] = counts.get(pat_name, 0) + 1
            if frag and pat_name not in sample_fragments:
                sample_fragments[pat_name] = frag

        if not counts:
            return []

        # Mapa de ejemplos contrastados de config/patrones_ia.json
        contrasted_map: dict[str, str] = {}
        cfg = cls.load_compound_ai_patterns()
        for fam in cfg.get("families", []):
            for p_obj in fam.get("patterns", []):
                lbl = str(p_obj.get("label") or "").strip()
                c_ex = str(p_obj.get("contrasted_example") or "").strip()
                if lbl and c_ex:
                    contrasted_map[lbl.lower()] = c_ex

        sorted_pats = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)[: max(1, int(top_n))]
        top_results = []
        for pat_label, freq in sorted_pats:
            frag_seen = sample_fragments.get(pat_label, "")
            contrasted = contrasted_map.get(pat_label.lower(), "")
            if not contrasted:
                # Buscar coincidencia parcial en el mapa de ejemplos contrastados
                for k_low, v_ex in contrasted_map.items():
                    if k_low in pat_label.lower() or pat_label.lower() in k_low:
                        contrasted = v_ex
                        break
            if not contrasted:
                bad_ex = frag_seen if frag_seen else pat_label
                good_ex = cls._rewrite_fragment_without_pattern(bad_ex)
                contrasted = f"No escribas: «{bad_ex}» → Escribe en su lugar: «{good_ex}»."
            elif frag_seen and f"«{frag_seen}»" not in contrasted:
                good_ex = cls._rewrite_fragment_without_pattern(frag_seen)
                contrasted = f"No escribas: «{frag_seen}» → Escribe así sin esa estructura: «{good_ex}»."

            top_results.append({
                "patron": pat_label,
                "frecuencia": freq,
                "fragmento_detectado": frag_seen,
                "ejemplo_contrastado": contrasted,
            })
        return top_results

    @classmethod
    def _rewrite_fragment_without_pattern(cls, fragment: str) -> str:
        """Transforma un fragmento rechazado en cómo sonaría ese mismo contenido sin la construcción de IA."""
        w = (fragment or "").strip()
        if not w:
            return "Explica el hecho directamente con sujeto y verbo simple"
        w = re.sub(r"\bno\s+s[oó]lo\s+", "", w, flags=re.IGNORECASE)
        w = re.sub(r",?\s*sino\s+(?:que\s+)?(?:tambi[eé]n\s+)?", " y además ", w, flags=re.IGNORECASE)
        w = re.sub(r"\btanto\s+", "", w, flags=re.IGNORECASE)
        w = re.sub(r"\s+como\s+", " y ", w, flags=re.IGNORECASE)
        w = re.sub(r"\bsi\s+bien\s+", "Aunque ", w, flags=re.IGNORECASE)
        w = re.sub(r",?\s*tambi[eé]n\s+", ", ", w, flags=re.IGNORECASE)
        w = re.sub(r"\babr(?:ir|e|en|iendo|i[oó])\s+(?:nuevas\s+)?puertas(?:\s+(?:para|a|hacia))?", "permite avanzar en", w, flags=re.IGNORECASE)
        w = re.sub(r"\b(?:enfrentar|abordar|superar)\s+los\s+(?:retos|desaf[ií]os)(?:\s+actuales)?", "resolver los problemas diarios", w, flags=re.IGNORECASE)
        w = re.sub(r"\btransform(?:ar|a|ando|[oó])\s+el\s+panorama", "cambiar el funcionamiento", w, flags=re.IGNORECASE)
        w = re.sub(r"\bmarc(?:ar|a|ando|[oó])\s+un\s+hito(?:\s+en)?", "lograr un avance importante en", w, flags=re.IGNORECASE)
        w = re.sub(r",?\s*(?:creando|generando)\s+un\s+impacto", " y mejora el resultado", w, flags=re.IGNORECASE)
        w = re.sub(r"\ba\s+trav[eé]s\s+de\b", "con", w, flags=re.IGNORECASE)
        w = re.sub(r"\bmediante\b", "usando", w, flags=re.IGNORECASE)
        w = re.sub(r"\s+", " ", w).strip()
        return w

    @classmethod
    def build_dynamic_debug_prohibitions_block(cls, top_n: int = 3) -> str:
        """
        Paso 8 — Construye el bloque dinámico con los 3 patrones más frecuentes de `logs/debug_candidatas.json`
        expresados con ejemplos concretos contrastados (lo que no debe escribir seguido de cómo sonaría sin esa construcción).
        """
        top_pats = cls.get_top_frequent_debug_patterns(top_n=top_n)
        if not top_pats:
            return ""
        lines = [
            "Evita especialmente estos giros detectados en rechazos recientes (usa la forma natural):"
        ]
        for item in top_pats:
            lines.append(f"- {item['ejemplo_contrastado']}")
        return "\n".join(lines)

    @classmethod
    def log_rejection_telemetry(
        cls,
        tipo_texto: str,
        numero_parrafo: int,
        patron_o_razon_rechazo: str,
        puntaje_antes_penalizacion: float,
        puntaje_despues_penalizacion: float,
        tiempo_segundos: float,
        fragmento_exacto: str = "",
        force_write: bool = False,
    ) -> dict | None:
        """
        Registra el rechazo en `logs/debug_candidatas.json` (Paso 7: con exactamente 3 datos:
        patron, fragmento, puntaje_juez) cuando el Switch de Laboratorio está encendido.
        """
        if not force_write and not cls.get_debug_telemetry_enabled():
            return None

        frag = str(fragmento_exacto or patron_o_razon_rechazo)[:240]
        cls.log_debug_candidate_rejection(
            patron=patron_o_razon_rechazo,
            fragmento=frag,
            puntaje_antes=puntaje_antes_penalizacion,
            puntaje_despues=puntaje_despues_penalizacion,
            force_write=force_write,
        )

        entry = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "tipo_texto": str(tipo_texto or "academico"),
            "numero_parrafo": int(numero_parrafo),
            "patron_o_razon_rechazo": str(patron_o_razon_rechazo or "Rechazo de Juez Interno"),
            "fragmento": frag,
            "puntaje_antes_penalizacion": round(float(puntaje_antes_penalizacion), 1),
            "puntaje_despues_penalizacion": round(float(puntaje_despues_penalizacion), 1),
            "tiempo_segundos": round(float(tiempo_segundos), 2),
        }
        with _TELEMETRY_LOCK:
            try:
                os.makedirs(LOGS_DIR, exist_ok=True)
                with open(DEBUG_RECHAZOS_LOG_FILE, "a", encoding="utf-8") as f:
                    f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            except Exception:
                pass
        return entry

    @classmethod
    def get_debug_rejections_summary(cls, limit: int = 8) -> dict:
        """
        Devuelve el conteo total y las últimas entradas registradas en `logs/debug_candidatas.json`
        (Paso 7 y Paso 8) para mostrarlas en la pestaña Laboratorio.
        """
        if os.path.exists(DEBUG_CANDIDATAS_FILE):
            try:
                with open(DEBUG_CANDIDATAS_FILE, "r", encoding="utf-8") as f:
                    items = json.load(f)
                if isinstance(items, list):
                    return {
                        "total_logged": len(items),
                        "recent_entries": list(reversed(items[-limit:])),
                        "top_frequent": cls.get_top_frequent_debug_patterns(top_n=3),
                        "log_path": "logs/debug_candidatas.json",
                    }
            except Exception:
                pass
        return {
            "total_logged": 0,
            "recent_entries": [],
            "top_frequent": [],
            "log_path": "logs/debug_candidatas.json",
        }

    @classmethod
    def validate_paragraph_anti_outlier(
        cls,
        paragraph_text: str,
        real_ai_pct: float,
        state: dict,
        min_paragraph_words: int = 15,
        estimated_ai: float | None = None,
    ) -> dict:
        """
        Punto 8.a — Filtro Anti-Outliers por párrafo:
        Descarta del ajuste de sesgo cualquier párrafo con menos de 15 palabras (títulos, líneas sueltas)
        o con puntajes estadísticamente atípicos extremos (Z > 2.6, diferencia >= 55 pts respecto a la media
        y desfase extremo >= 45 pts frente al estimador interno), registrándolo en el log sin contaminar el aprendizaje.
        """
        clean_p = (paragraph_text or "").strip()
        w_cnt = len(clean_p.split())
        t_type = cls.classify_text_type(clean_p)

        if w_cnt < min_paragraph_words:
            return {
                "is_outlier": True,
                "reason": (
                    f"Filtro Anti-Outliers por párrafo: Párrafo corto de {w_cnt} palabras "
                    f"(< {min_paragraph_words} palabras mínimas). Descartado del ajuste de sesgo."
                ),
                "word_count": w_cnt,
                "text_type": t_type,
            }

        # Si el resultado real coincide razonablemente con el Juez Interno (diferencia < 45 pts), no es un outlier ruidoso
        if estimated_ai is not None and abs(float(real_ai_pct) - float(estimated_ai)) < 45.0:
            return {
                "is_outlier": False,
                "reason": "",
                "word_count": w_cnt,
                "text_type": t_type,
            }

        p_hist = [
            ph for ph in state.get("paragraph_feedback_history", [])
            if not ph.get("outlier_filtered", False) and ph.get("text_type") == t_type
        ]

        if len(p_hist) >= 4:
            ai_vals = [float(x.get("real_ai", 50.0)) for x in p_hist[:10]]
            mean_ai = sum(ai_vals) / len(ai_vals)
            variance = sum((v - mean_ai) ** 2 for v in ai_vals) / len(ai_vals)
            std_ai = max(10.0, math.sqrt(variance))
            z_score = abs(float(real_ai_pct) - mean_ai) / std_ai
            if z_score > 2.6 and abs(float(real_ai_pct) - mean_ai) >= 55.0:
                return {
                    "is_outlier": True,
                    "reason": (
                        f"Filtro Anti-Outliers por párrafo: Puntaje atípico extremo ({real_ai_pct:.1f}% IA vs "
                        f"media {mean_ai:.1f}% IA en '{t_type}', Z={z_score:.2f}). Descartado del ajuste de sesgo."
                    ),
                    "word_count": w_cnt,
                    "text_type": t_type,
                    "z_score": round(z_score, 2),
                }

        return {
            "is_outlier": False,
            "reason": "",
            "word_count": w_cnt,
            "text_type": t_type,
        }

    @classmethod
    def record_paragraph_feedbacks(
        cls,
        paragraph_feedbacks: list[dict],
        detector_name: str = "ZeroGPT",
        state: dict | None = None,
        author_id: str = "usuario_local",
    ) -> dict:
        """
        PARTE 3 (Punto 8) — Retroalimentación y puntuación individual por párrafo con DESINTOXICACIÓN:
        Recibe una lista opcional de evaluaciones por párrafo:
        [{"paragraph_index": 0, "text": "...", "estimated_ai": 40.0, "real_ai": 79.0, "real_human": 21.0, "observation": "..."}]
        Aplica:
          a) Filtro Anti-Outliers por párrafo (< 15 palabras o outlier estadístico extremo).
          b) Filtro Curador en 2 etapas para observaciones por párrafo (rechaza basura/spam y envía reglas a Sandbox A/B).
          c) Protección de vocabulario con `COMMON_THEMATIC_NOUNS_WHITELIST` y `valid_thematic_nouns`.
          d) Aprovechamiento limpio:
             - Si un párrafo individual obtiene >= 75% Humano real (<= 25% IA) y 0 patrones Capa 3,
               entra al pool Few-Shot (`ejemplos_humanos_reales`) respetando balance temático y aprende sus sustantivos.
             - Si un párrafo falla fuerte (ej. >= 70% IA real cuando el juez estimó < 40%, o brecha >= 15 pts),
               registra la brecha en el historial y ajusta la calibración interna con peso suave controlado.
        """
        own_save = state is None
        if state is None:
            state = cls.load_data()

        if not isinstance(paragraph_feedbacks, list) or not paragraph_feedbacks:
            return {
                "processed_count": 0,
                "valid_count": 0,
                "outliers_rejected": 0,
                "few_shot_added": 0,
                "sandbox_rules_added": 0,
                "total_bias_delta": 0.0,
                "adjustments": [],
                "entries": [],
                "state": state,
            }

        params = state.setdefault("learned_parameters", {})
        banned_list = state.setdefault("banned_custom_phrases", [])
        valid_nouns = state.setdefault("valid_thematic_nouns", ["mundos", "niveles", "escenarios"])
        sandbox_list = state.setdefault("sandbox_rules", [])
        para_hist = state.setdefault("paragraph_feedback_history", [])
        outlier_log = state.setdefault("outlier_rejected_log", [])
        base_h = cls._calculate_current_baseline_human(state)

        adjustments: list[str] = []
        entries_recorded: list[dict] = []
        valid_count = 0
        outliers_rejected = 0
        few_shot_added = 0
        sandbox_added = 0
        ai_marked_processed = 0
        human_marked_processed = 0
        total_bias_delta = 0.0
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        pos_signals_list = state.setdefault("positive_human_style_signals", [])

        for idx_item, pf in enumerate(paragraph_feedbacks):
            if not isinstance(pf, dict):
                continue
            p_idx = int(pf.get("paragraph_index", idx_item))
            p_num = p_idx + 1
            p_text = str(pf.get("text") or "").strip()
            p_obs = str(pf.get("observation") or "").strip()
            est_ai = float(pf.get("estimated_ai", 35.0))
            failed_marked = bool(pf.get("failed_marked", False))
            raw_ai_marked = pf.get("ai_marked_phrases") or []
            raw_hum_marked = pf.get("human_marked_phrases") or []
            ai_marked_clean: list[str] = []
            hum_marked_clean: list[str] = []

            # Procesar frases subrayadas como IA por el usuario (con DESINTOXICACIÓN: whitelist + anti-outliers + Curador 2 etapas -> Sandbox A/B)
            for idx_am, raw_ph in enumerate(raw_ai_marked):
                ph_str = re.sub(r"\s+", " ", str(raw_ph or "").strip()).strip(".,;:¡!¿?\"'“”‘’()[]")
                ph_low = ph_str.lower()
                if len(ph_str) < 3 or len(ph_str) > 90:
                    continue
                # Protección estricta de sustantivos temáticos comunes (nunca bloquear sustantivos válidos)
                if ph_low in cls.COMMON_THEMATIC_NOUNS_WHITELIST or ph_low in {n.lower() for n in valid_nouns}:
                    adjustments.append(
                        f"Párrafo #{p_num} (Subrayador IA): «{ph_str}» protegido por whitelist temática (no bloqueado)."
                    )
                    continue
                if ph_low in cls.NEVER_VALID_NOUNS:
                    continue
                ai_marked_clean.append(ph_str)
                proposal_ai = f"Evita usar la expresión artificial «{ph_str}» y exprésala con lenguaje directo y natural."
                cur_ai = cls.filter_and_classify_proposal(proposal_ai, author_id=author_id)
                if cur_ai.get("accepted"):
                    if not any(sr.get("rule", "").lower() == cur_ai["rule"].lower() for sr in sandbox_list):
                        sandbox_list.insert(0, {
                            "id": f"sbx_mark_ai_p{p_num}_{int(datetime.now().timestamp())}_{idx_am}",
                            "tag": f"Evitar «{ph_str[:28]}»",
                            "rule": cur_ai["rule"],
                            "polarity": "negativa",
                            "author_id": author_id,
                            "status": "en_sandbox",
                            "source_paragraph": p_num,
                            "source_kind": "highlighter_ai",
                            "marked_phrase": ph_str,
                            "is_contradictory": cur_ai["is_contradictory"],
                            "contradicted_rule": cur_ai["contradicted_rule"],
                            "novelty_score": cur_ai["novelty_score"],
                            "is_high_novelty": cur_ai["is_high_novelty"],
                            "created_at": now_str,
                            "baseline_human_avg": base_h,
                            "trials_required": 3,
                            "trials_completed": 0,
                            "trial_human_scores": [],
                            "trial_uncertain_scores": [],
                            "trial_ai_scores": [],
                            "avg_human_pct": 0.0,
                            "delta_vs_baseline": 0.0,
                            "verdict_note": f"[Subrayador IA Párrafo #{p_num}] Candidata a evitar en Sandbox A/B.",
                        })
                        sandbox_added += 1
                        ai_marked_processed += 1
                        adjustments.append(
                            f"Párrafo #{p_num} (Subrayador IA -> Sandbox A/B): «{ph_str}» ingresada como candidata a evitar."
                        )

            # Procesar frases subrayadas como Humanas por el usuario (señales positivas de estilo con filtro anti-outliers)
            for idx_hm, raw_ph in enumerate(raw_hum_marked):
                ph_str = re.sub(r"\s+", " ", str(raw_ph or "").strip()).strip(".,;:¡!¿?\"'“”‘’()[]")
                if len(ph_str) < 4 or len(ph_str) > 120:
                    continue
                hum_marked_clean.append(ph_str)
                human_marked_processed += 1
                if not any(
                    isinstance(x, dict) and str(x.get("phrase", "")).lower() == ph_str.lower()
                    for x in pos_signals_list
                ):
                    pos_signals_list.insert(0, {
                        "phrase": ph_str,
                        "paragraph_number": p_num,
                        "detector_name": detector_name,
                        "timestamp": now_str,
                    })
                if len(ph_str.split()) >= 3:
                    proposal_hum = f"Usa giros naturales y directos como «{ph_str}» para mantener fluidez humana."
                    cur_h = cls.filter_and_classify_proposal(proposal_hum, author_id=author_id)
                    if cur_h.get("accepted") and not any(sr.get("rule", "").lower() == cur_h["rule"].lower() for sr in sandbox_list):
                        sandbox_list.insert(0, {
                            "id": f"sbx_mark_hum_p{p_num}_{int(datetime.now().timestamp())}_{idx_hm}",
                            "tag": f"Estilo natural «{ph_str[:24]}»",
                            "rule": cur_h["rule"],
                            "polarity": "positiva",
                            "author_id": author_id,
                            "status": "en_sandbox",
                            "source_paragraph": p_num,
                            "source_kind": "highlighter_human",
                            "marked_phrase": ph_str,
                            "is_contradictory": cur_h["is_contradictory"],
                            "contradicted_rule": cur_h["contradicted_rule"],
                            "novelty_score": cur_h["novelty_score"],
                            "is_high_novelty": cur_h["is_high_novelty"],
                            "created_at": now_str,
                            "baseline_human_avg": base_h,
                            "trials_required": 3,
                            "trials_completed": 0,
                            "trial_human_scores": [],
                            "trial_uncertain_scores": [],
                            "trial_ai_scores": [],
                            "avg_human_pct": 0.0,
                            "delta_vs_baseline": 0.0,
                            "verdict_note": f"[Subrayador Humano Párrafo #{p_num}] Señal positiva de estilo en Sandbox A/B.",
                        })
                        sandbox_added += 1
                adjustments.append(
                    f"Párrafo #{p_num} (Subrayador Humano): «{ph_str}» guardada como señal positiva de estilo."
                )

            has_real_score = (pf.get("real_ai") is not None) or (pf.get("real_human") is not None)
            real_ai_val = float(pf["real_ai"]) if pf.get("real_ai") is not None else (
                max(0.0, 100.0 - float(pf["real_human"])) if pf.get("real_human") is not None else None
            )
            real_hum_val = float(pf["real_human"]) if pf.get("real_human") is not None else (
                max(0.0, 100.0 - real_ai_val) if real_ai_val is not None else None
            )
            if failed_marked and not has_real_score:
                has_real_score = True
                real_ai_val = max(70.0, min(100.0, round(est_ai + 25.0, 1)))
                real_hum_val = round(max(0.0, 100.0 - real_ai_val), 1)

            # b) & c) Procesar observación por párrafo con Curador en 2 etapas y Protección de Vocabulario
            if p_obs:
                cands = cls.parse_atomic_rules_from_text(p_obs)
                if not cands:
                    cur_one = cls.filter_and_classify_proposal(p_obs, author_id=author_id)
                    if not cur_one["accepted"]:
                        adjustments.append(f"Párrafo #{p_num} (Curador): {cur_one['reason']}")
                    else:
                        cands = [cur_one]

                for c_idx, c_item in enumerate(cands):
                    cur_obj = cls.filter_and_classify_proposal(c_item.get("rule", p_obs), author_id=author_id)
                    if not cur_obj["accepted"]:
                        adjustments.append(f"Párrafo #{p_num} (Curador): {cur_obj['reason']}")
                        continue
                    if not any(sr.get("rule", "").lower() == cur_obj["rule"].lower() for sr in sandbox_list):
                        sb_entry = {
                            "id": f"sbx_p{p_num}_{int(datetime.now().timestamp())}_{c_idx}",
                            "tag": cur_obj["tag"],
                            "rule": cur_obj["rule"],
                            "polarity": cur_obj["polarity"],
                            "author_id": author_id,
                            "status": "en_sandbox",
                            "source_paragraph": p_num,
                            "is_contradictory": cur_obj["is_contradictory"],
                            "contradicted_rule": cur_obj["contradicted_rule"],
                            "novelty_score": cur_obj["novelty_score"],
                            "is_high_novelty": cur_obj["is_high_novelty"],
                            "created_at": now_str,
                            "baseline_human_avg": base_h,
                            "trials_required": 3,
                            "trials_completed": 0,
                            "trial_human_scores": [],
                            "trial_uncertain_scores": [],
                            "trial_ai_scores": [],
                            "avg_human_pct": 0.0,
                            "delta_vs_baseline": 0.0,
                            "verdict_note": f"[Párrafo #{p_num}] {cur_obj['reason']}",
                        }
                        sandbox_list.insert(0, sb_entry)
                        sandbox_added += 1
                        adjustments.append(
                            f"Párrafo #{p_num} → Sandbox A/B: «{cur_obj['tag']}» ingresada a pruebas empíricas."
                        )

                # Protección de vocabulario sobre palabras entrecomilladas en la observación del párrafo
                for m_q in re.finditer(r'["“”\'‘’]([^"“”\'‘’]{2,40})["“”\'‘’]', p_obs):
                    q_val = m_q.group(1).strip()
                    q_low = q_val.lower()
                    if q_low in cls.COMMON_THEMATIC_NOUNS_WHITELIST or q_low in [n.lower() for n in valid_nouns]:
                        if q_low not in [n.lower() for n in valid_nouns]:
                            valid_nouns.append(q_low)
                        adjustments.append(
                            f"Párrafo #{p_num}: Sustantivo temático «{q_val}» protegido en whitelist (no bloqueado)."
                        )
                    elif q_low not in cls.NEVER_VALID_NOUNS:
                        raw_prefix = p_obs[max(0, m_q.start() - 32):m_q.start()].lower()
                        is_pos = any(pk in raw_prefix for pk in ("usa ", "usar ", "términos reales", "naturales"))
                        if not is_pos:
                            ok_b, norm_q = cls.is_valid_banned_phrase(q_val)
                            if ok_b and norm_q.lower() not in [x.lower() for x in banned_list]:
                                banned_list.insert(0, norm_q)
                                adjustments.append(f"Párrafo #{p_num}: Muletilla «{norm_q}» añadida a lista bloqueada.")

            if not has_real_score or real_ai_val is None or real_hum_val is None:
                continue

            # a) Filtro Anti-Outliers por párrafo (< 15 palabras o outlier estadístico extremo)
            p_outlier = cls.validate_paragraph_anti_outlier(
                paragraph_text=p_text,
                real_ai_pct=real_ai_val,
                state=state,
                min_paragraph_words=15,
                estimated_ai=est_ai,
            )
            if p_outlier["is_outlier"]:
                outliers_rejected += 1
                adjustments.append(f"Párrafo #{p_num}: {p_outlier['reason']}")
                outlier_log.insert(0, {
                    "timestamp": now_str,
                    "detector_name": detector_name,
                    "paragraph_index": p_idx,
                    "real_external_ai": round(real_ai_val, 1),
                    "real_human_pct": round(real_hum_val, 1),
                    "word_count": p_outlier.get("word_count", 0),
                    "reason": p_outlier["reason"],
                })
                continue

            valid_count += 1
            p_type = p_outlier["text_type"]
            gap_ai = round(real_ai_val - est_ai, 1)
            w_frame_raw = str(pf.get("winning_frame") or pf.get("profile_name") or "Narración A (Oral)")
            frame_key = "narracion_b" if ("narración b" in w_frame_raw.lower() or "narracion b" in w_frame_raw.lower() or "nota técnica" in w_frame_raw.lower()) else "narracion_a"

            # Punto 6.1 + Bloque 1.3: Comparar estimación interna vs. real por párrafo y vincular el fallo al encuadre usado (A vs B) y tipo de texto
            frame_stats_map = state.setdefault("frame_performance_by_type", {})
            type_f_stats = frame_stats_map.setdefault(p_type, {
                "narracion_a": {"trials": 0, "avg_real_human": 75.0, "avg_real_ai": 25.0, "failures": 0},
                "narracion_b": {"trials": 0, "avg_real_human": 75.0, "avg_real_ai": 25.0, "failures": 0},
                "preferred_frame": "narracion_a",
            })
            f_entry = type_f_stats.setdefault(frame_key, {"trials": 0, "avg_real_human": 75.0, "avg_real_ai": 25.0, "failures": 0})
            prev_n = int(f_entry.get("trials", 0))
            new_n = prev_n + 1
            f_entry["avg_real_human"] = round(((float(f_entry.get("avg_real_human", 75.0)) * prev_n) + real_hum_val) / new_n, 1)
            f_entry["avg_real_ai"] = round(((float(f_entry.get("avg_real_ai", 25.0)) * prev_n) + real_ai_val) / new_n, 1)
            f_entry["trials"] = new_n
            if failed_marked or real_ai_val > 45.0:
                f_entry["failures"] = int(f_entry.get("failures", 0)) + 1

            avg_a = float(type_f_stats.get("narracion_a", {}).get("avg_real_human", 75.0))
            avg_b = float(type_f_stats.get("narracion_b", {}).get("avg_real_human", 75.0))
            type_f_stats["preferred_frame"] = "narracion_b" if avg_b > avg_a else "narracion_a"
            pref_lbl = "Narración B (Nota Técnica)" if type_f_stats["preferred_frame"] == "narracion_b" else "Narración A (Oral)"

            if failed_marked:
                adjustments.append(
                    f"Párrafo #{p_num} [FALLÓ ESTE PÁRRAFO • {w_frame_raw} • '{p_type}']: Reportado {real_ai_val:.1f}% IA real "
                    f"(Juez estimó {est_ai:.1f}% IA). Motivo registrado: «{p_obs or 'Fallo marcado por el usuario'}»."
                )

            # d.1) Aprovechamiento limpio: Párrafo con >= 75% Humano real (<= 25% IA) y 0 patrones Capa 3
            if not failed_marked and real_hum_val >= 75.0 and real_ai_val <= 25.0 and not cls._has_layer3_watermark(p_text):
                clean_p_snip = re.sub(r"\s+", " ", p_text).strip()[:240]
                added_ex = cls._insert_balanced_human_example(
                    state=state,
                    new_example={
                        "id": f"hum_p{p_num}_{int(datetime.now().timestamp())}",
                        "text_type": p_type,
                        "human_pct": round(real_hum_val, 1),
                        "ai_pct": round(real_ai_val, 1),
                        "text": clean_p_snip,
                    },
                )
                if added_ex:
                    few_shot_added += 1
                    adjustments.append(
                        f"Párrafo #{p_num} [{w_frame_raw}] ({real_hum_val:.0f}% Humano real, 0 Capa 3): Añadido como Ejemplo Humano Real ({p_type})."
                    )
                learned_n = cls.learn_thematic_nouns_from_approved_text(clean_p_snip, text_type=p_type, state=state)
                if learned_n:
                    adjustments.append(
                        f"Párrafo #{p_num}: Vocabulario temático aprendido ({p_type}): {', '.join(learned_n[:4])}."
                    )

            # d.2) Si un párrafo falla fuerte (ej. >= 70% IA real con estimado < 40%, o brecha >= 15 pts, o marcado [Falló este párrafo]),
            # ajustar calibración interna del perfil activo con peso suave controlado
            det_profiles = state.setdefault("detector_calibration_profiles", {})
            det_prof = det_profiles.setdefault(detector_name, {
                "detector_calibration_bias": float(params.get("detector_calibration_bias", 14.0)),
                "uncertain_calibration_bias": float(params.get("uncertain_calibration_bias", 10.0)),
                "tests_count": 0,
            })
            if failed_marked or (real_ai_val >= 70.0 and est_ai < 40.0) or gap_ai >= 15.0:
                remaining_cap = max(0.0, 4.5 - total_bias_delta)
                eff_gap = max(15.0, gap_ai) if failed_marked else gap_ai
                soft_step = min(remaining_cap, min(2.5, round(max(0.0, eff_gap) * 0.08, 2)))
                if soft_step > 0.0:
                    new_b = round(min(30.0, float(det_prof.get("detector_calibration_bias", 10.0)) + soft_step), 2)
                    det_prof["detector_calibration_bias"] = new_b
                    params["detector_calibration_bias"] = new_b
                    total_bias_delta = round(total_bias_delta + soft_step, 2)
                    adjustments.append(
                        f"Párrafo #{p_num} [{w_frame_raw}] (Brecha +{gap_ai:.1f}% IA en {detector_name}): Ajuste suave de sesgo (+{soft_step:.2f} pts • Mejor encuadre '{p_type}': {pref_lbl})."
                    )
            elif abs(gap_ai) < 5.0 and real_ai_val <= 35.0:
                curr_b = float(det_prof.get("detector_calibration_bias", params.get("detector_calibration_bias", 10.0)))
                if curr_b > 5.0:
                    soft_decay = round(curr_b * 0.03, 2)
                    new_b = round(max(5.0, curr_b - soft_decay), 2)
                    det_prof["detector_calibration_bias"] = new_b
                    params["detector_calibration_bias"] = new_b

            p_entry = {
                "timestamp": now_str,
                "detector_name": detector_name,
                "paragraph_index": p_idx,
                "paragraph_number": p_num,
                "text_type": p_type,
                "winning_frame": w_frame_raw,
                "preferred_frame_for_type": pref_lbl,
                "failed_marked": failed_marked,
                "word_count": p_outlier["word_count"],
                "estimated_ai": round(est_ai, 1),
                "real_ai": round(real_ai_val, 1),
                "real_human": round(real_hum_val, 1),
                "gap_ai": gap_ai,
                "observation": p_obs,
                "ai_marked_phrases": ai_marked_clean,
                "human_marked_phrases": hum_marked_clean,
                "outlier_filtered": False,
                "snippet": p_text[:140],
            }
            para_hist.insert(0, p_entry)
            entries_recorded.append(p_entry)

        state["paragraph_feedback_history"] = para_hist[:60]
        state["positive_human_style_signals"] = pos_signals_list[:40]
        state["outlier_rejected_log"] = outlier_log[:30]
        state["sandbox_rules"] = sandbox_list[:25]
        state["banned_custom_phrases"] = banned_list[:35]
        state["valid_thematic_nouns"] = valid_nouns[:45]

        if own_save:
            cls.save_data(state)

        return {
            "processed_count": len(paragraph_feedbacks),
            "valid_count": valid_count,
            "ai_marked_processed": ai_marked_processed,
            "human_marked_processed": human_marked_processed,
            "outliers_rejected": outliers_rejected,
            "few_shot_added": few_shot_added,
            "sandbox_rules_added": sandbox_added,
            "total_bias_delta": total_bias_delta,
            "adjustments": adjustments,
            "entries": entries_recorded,
            "state": state,
        }

    @classmethod
    def record_feedback(
        cls,
        estimated_ai: float,
        real_external_ai: float | None = None,
        detector_name: str = "GPTZero",
        observations: str = "",
        banned_words_input: str = "",
        sample_snippet: str = "",
        real_human_pct: float | None = None,
        real_uncertain_pct: float | None = None,
        estimated_human: float | None = None,
        estimated_uncertain: float | None = None,
        active_sandbox_rule_id: str | None = None,
        author_id: str = "usuario_local",
        full_text_word_count: int | None = None,
        bypass_outlier_filter: bool = False,
        paragraph_feedbacks: list[dict] | None = None,
        on_benchmark_complete: Optional[Callable[[dict], None]] = None,
    ) -> dict:
        state = cls.load_data()
        old_tier_obj = dict(state.get("current_tier", cls.get_evolution_tier(state.get("ai_accuracy_points", 100))))
        old_tier_name = old_tier_obj.get("tier_name", "Modo Estándar")
        prev_points = int(state.get("ai_accuracy_points", 100))
        prev_quality_points = int(state.get("humanization_quality_points", 100))
        prev_params = json.loads(json.dumps(state.get("learned_parameters", {})))
        prev_pos_rules = json.loads(json.dumps(state.get("reglas_positivas", cls.DEFAULT_POSITIVE_RULES)))
        prev_neg_rules = json.loads(json.dumps(state.get("reglas_negativas", cls.DEFAULT_NEGATIVE_RULES)))

        # Si el usuario envió evaluaciones por párrafo pero dejó vacío el campo global, derivar el promedio real de los párrafos
        if real_external_ai is None and real_human_pct is None and paragraph_feedbacks:
            p_ai_scores = [
                float(pf["real_ai"])
                for pf in paragraph_feedbacks
                if isinstance(pf, dict) and pf.get("real_ai") is not None
            ]
            if not p_ai_scores:
                p_ai_scores = [
                    max(70.0, min(100.0, float(pf.get("estimated_ai", 45.0)) + 25.0))
                    for pf in paragraph_feedbacks
                    if isinstance(pf, dict) and pf.get("failed_marked")
                ]
            if p_ai_scores:
                real_external_ai = round(sum(p_ai_scores) / len(p_ai_scores), 1)
                real_human_pct = round(max(0.0, 100.0 - real_external_ai), 1)

        eval_res = cls.calculate_points_delta(
            estimated_ai=estimated_ai,
            real_external_ai=real_external_ai if real_external_ai is not None else 0.0,
            estimated_human=estimated_human,
            estimated_uncertain=estimated_uncertain,
            real_human_pct=real_human_pct,
            real_uncertain_pct=real_uncertain_pct,
        )
        quality_eval = cls.calculate_quality_points_delta(eval_res["real_external_ai"])

        # Punto 3.1: Validar Filtro Anti-Outliers antes de alterar puntos o sesgo en learning_data.json
        outlier_check = {"is_outlier": False, "reason": ""}
        if not bypass_outlier_filter:
            outlier_check = cls.validate_calibration_anti_outlier(
                sample_text=sample_snippet,
                real_ai_pct=eval_res["real_external_ai"],
                real_human_pct=eval_res["real_human_pct"],
                estimated_ai=eval_res["estimated_ai"],
                state=state,
                full_word_count=full_text_word_count,
            )

        adjustments_made = []
        params = state["learned_parameters"]
        state["active_detector_profile"] = detector_name
        det_profiles = state.setdefault("detector_calibration_profiles", {})
        det_prof = det_profiles.setdefault(detector_name, {
            "detector_calibration_bias": float(params.get("detector_calibration_bias", 14.0)),
            "uncertain_calibration_bias": float(params.get("uncertain_calibration_bias", 10.0)),
            "tests_count": 0,
        })

        if outlier_check["is_outlier"]:
            # Registrar en el log sin alterar puntos ni el sesgo del modelo
            adjustments_made.append(outlier_check["reason"])
            state.setdefault("outlier_rejected_log", []).insert(0, {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "detector_name": detector_name,
                "real_external_ai": eval_res["real_external_ai"],
                "real_human_pct": eval_res["real_human_pct"],
                "word_count": outlier_check.get("word_count", 0),
                "reason": outlier_check["reason"],
            })
            state["outlier_rejected_log"] = state["outlier_rejected_log"][:25]
        else:
            # a) Puntaje de Precisión del Medidor / Calibración (ai_accuracy_points)
            new_points = max(0, prev_points + eval_res["delta_points"])
            state["ai_accuracy_points"] = new_points
            state["total_tests_recorded"] = int(state.get("total_tests_recorded", 0)) + 1
            det_prof["tests_count"] = int(det_prof.get("tests_count", 0)) + 1

            if eval_res["zone"] == "hit":
                state["exact_hits_count"] = int(state.get("exact_hits_count", 0)) + 1
            elif eval_res["zone"] == "neutral":
                state["neutral_zone_count"] = int(state.get("neutral_zone_count", 0)) + 1
            else:
                state["penalties_count"] = int(state.get("penalties_count", 0)) + 1

            # b) Puntaje Independiente de Calidad del Humanizador (humanization_quality_points)
            new_quality_points = max(0, prev_quality_points + quality_eval["quality_delta_points"])
            state["humanization_quality_points"] = new_quality_points
            if quality_eval["quality_zone"] == "hit":
                state["quality_hits_count"] = int(state.get("quality_hits_count", 0)) + 1
            elif quality_eval["quality_zone"] == "neutral":
                state["quality_neutral_count"] = int(state.get("quality_neutral_count", 0)) + 1
            else:
                state["quality_penalties_count"] = int(state.get("quality_penalties_count", 0)) + 1

            adjustments_made.append(
                f"Calidad de Humanización ({detector_name}): {quality_eval['quality_verdict']} → {new_quality_points} pts."
            )

            curr_det_bias = float(det_prof.get("detector_calibration_bias", params.get("detector_calibration_bias", 14.0)))
            curr_det_unc = float(det_prof.get("uncertain_calibration_bias", params.get("uncertain_calibration_bias", 10.0)))

            if eval_res["real_uncertain_pct"] >= 12.0:
                u_step = min(8.0, round(eval_res["real_uncertain_pct"] * 0.20, 1))
                new_u = round(min(25.0, curr_det_unc + u_step), 1)
                det_prof["uncertain_calibration_bias"] = new_u
                params["uncertain_calibration_bias"] = new_u
                adjustments_made.append(
                    f"Detectado {eval_res['real_uncertain_pct']:.1f}% Incierto en {detector_name}: reforzada variación estructural."
                )

            if eval_res["signed_error"] >= 5.0:
                bias_step = min(10.0, round(eval_res["signed_error"] * 0.25, 2))
                new_b = round(min(30.0, curr_det_bias + bias_step), 2)
                det_prof["detector_calibration_bias"] = new_b
                params["detector_calibration_bias"] = new_b
                adjustments_made.append(f"Perfil {detector_name} sincronizado (+{bias_step}% rigor, sesgo={new_b:.2f}).")

            # DECAIMIENTO GRADUAL DEL SESGO: si el motor acierta consecutivamente,
            # el sesgo acumulado baja lentamente para evitar sobrecompensación.
            # Se activa solo cuando el error es < 5% (acierto) y el sesgo actual > 5.
            if eval_res["zone"] == "hit":
                current_bias = float(det_prof.get("detector_calibration_bias", params.get("detector_calibration_bias", 0.0)))
                if current_bias > 5.0:
                    # Bajar el sesgo en un 8% de su valor actual por cada acierto consecutivo
                    decay_amount = round(current_bias * 0.08, 2)
                    new_b = round(max(5.0, current_bias - decay_amount), 2)
                    det_prof["detector_calibration_bias"] = new_b
                    params["detector_calibration_bias"] = new_b
                    adjustments_made.append(
                        f"Decaimiento de sesgo ({detector_name}): {current_bias:.1f} → {new_b:.1f} "
                        f"(-{decay_amount:.2f} por acierto consecutivo)."
                    )
                current_uncertain_bias = float(det_prof.get("uncertain_calibration_bias", params.get("uncertain_calibration_bias", 0.0)))
                if current_uncertain_bias > 3.0:
                    decay_u = round(current_uncertain_bias * 0.08, 2)
                    new_u = round(max(3.0, current_uncertain_bias - decay_u), 2)
                    det_prof["uncertain_calibration_bias"] = new_u
                    params["uncertain_calibration_bias"] = new_u

        banned_list = state.get("banned_custom_phrases", [])
        valid_nouns = state.get("valid_thematic_nouns", ["mundos", "niveles", "escenarios"])
        added_banned = []
        protected_as_noun = []

        if banned_words_input and banned_words_input.strip():
            for raw_w in banned_words_input.split(","):
                w_clean = raw_w.strip().strip("\"'“”‘’")
                if not w_clean:
                    continue
                if w_clean.lower() in cls.COMMON_THEMATIC_NOUNS_WHITELIST:
                    if w_clean.lower() not in [n.lower() for n in valid_nouns]:
                        valid_nouns.append(w_clean.lower())
                    protected_as_noun.append(w_clean)
                    continue
                ok, norm_b = cls.is_valid_banned_phrase(w_clean)
                if ok and norm_b.lower() not in [x.lower() for x in banned_list]:
                    banned_list.insert(0, norm_b)
                    added_banned.append(norm_b)

        clean_obs = (observations or "").strip()
        if clean_obs:
            candidates = cls.parse_atomic_rules_from_text(clean_obs)
            if not candidates:
                cur_single = cls.filter_and_classify_proposal(clean_obs, author_id=author_id)
                if not cur_single["accepted"]:
                    adjustments_made.append(cur_single["reason"])
                else:
                    candidates = [cur_single]

            sandbox_list = state.setdefault("sandbox_rules", [])
            base_h = cls._calculate_current_baseline_human(state)
            for idx_c, c_item in enumerate(candidates):
                cur_obj = cls.filter_and_classify_proposal(c_item.get("rule", clean_obs), author_id=author_id)
                if not cur_obj["accepted"]:
                    adjustments_made.append(cur_obj["reason"])
                    continue
                if not any(sr.get("rule", "").lower() == cur_obj["rule"].lower() for sr in sandbox_list):
                    sb_entry = {
                        "id": f"sbx_{int(datetime.now().timestamp())}_{idx_c}",
                        "tag": cur_obj["tag"],
                        "rule": cur_obj["rule"],
                        "polarity": cur_obj["polarity"],
                        "author_id": author_id,
                        "status": "en_sandbox",
                        "is_contradictory": cur_obj["is_contradictory"],
                        "contradicted_rule": cur_obj["contradicted_rule"],
                        "novelty_score": cur_obj["novelty_score"],
                        "is_high_novelty": cur_obj["is_high_novelty"],
                        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "baseline_human_avg": base_h,
                        "trials_required": 3,
                        "trials_completed": 0,
                        "trial_human_scores": [],
                        "trial_uncertain_scores": [],
                        "trial_ai_scores": [],
                        "avg_human_pct": 0.0,
                        "delta_vs_baseline": 0.0,
                        "verdict_note": cur_obj["reason"],
                    }
                    sandbox_list.insert(0, sb_entry)
                    adjustments_made.append(f"Curador → Sandbox A/B: «{cur_obj['tag']}» ({cur_obj['reason']})")

            for m_q in re.finditer(r'["“”\'‘’]([^"“”\'‘’]{2,40})["“”\'‘’]', clean_obs):
                q_val = m_q.group(1).strip()
                q_low = q_val.lower()
                if q_low in cls.NEVER_VALID_NOUNS:
                    ok, norm_q = cls.is_valid_banned_phrase(q_val)
                    if ok and norm_q.lower() not in [x.lower() for x in banned_list]:
                        banned_list.insert(0, norm_q)
                        added_banned.append(norm_q)
                    continue
                raw_prefix = clean_obs[max(0, m_q.start() - 32):m_q.start()].lower()
                if ";" in raw_prefix:
                    raw_prefix = raw_prefix.split(";")[-1]
                is_positive_ctx = any(
                    pk in raw_prefix
                    for pk in ("usa ", "usar ", "expresiones reales como", "términos reales", "naturales")
                )
                if is_positive_ctx or q_low in cls.COMMON_THEMATIC_NOUNS_WHITELIST:
                    if q_low in cls.COMMON_THEMATIC_NOUNS_WHITELIST and q_low not in [n.lower() for n in valid_nouns]:
                        valid_nouns.append(q_low)
                        protected_as_noun.append(q_val)
                else:
                    ok, norm_q = cls.is_valid_banned_phrase(q_val)
                    if ok and norm_q.lower() not in [x.lower() for x in banned_list]:
                        banned_list.insert(0, norm_q)
                        added_banned.append(norm_q)

        state["banned_custom_phrases"] = banned_list[:35]
        state["valid_thematic_nouns"] = valid_nouns[:45]

        if added_banned:
            adjustments_made.append(f"Muletillas bloqueadas: {', '.join(added_banned)}.")
        if protected_as_noun:
            adjustments_made.append(f"Sustantivos temáticos protegidos: {', '.join(protected_as_noun)}.")

        if not outlier_check["is_outlier"]:
            if eval_res["real_human_pct"] >= 70.0 and eval_res["real_external_ai"] <= 20.0 and sample_snippet:
                clean_snip = re.sub(r"\s+", " ", sample_snippet).strip()[:220]
                if len(clean_snip.split()) >= 10:
                    # Módulo 4 + Punto 7: No contaminar los ejemplos Few-Shot con textos que contengan patrones de Capa 3
                    if not cls._has_layer3_watermark(clean_snip):
                        t_type = cls.classify_text_type(clean_snip)
                        inserted_ex = cls._insert_balanced_human_example(
                            state=state,
                            new_example={
                                "id": f"hum_{int(datetime.now().timestamp())}",
                                "text_type": t_type,
                                "human_pct": eval_res["real_human_pct"],
                                "ai_pct": eval_res["real_external_ai"],
                                "text": clean_snip,
                            },
                        )
                        if inserted_ex:
                            adjustments_made.append(
                                f"Nuevo Ejemplo Humano Real aprobado ({eval_res['real_human_pct']:.0f}% Humano, 0 patrones Capa 3) añadido al pool Few-Shot ({t_type})."
                            )
                        learned_nouns = cls.learn_thematic_nouns_from_approved_text(
                            clean_snip,
                            text_type=t_type,
                            state=state,
                        )
                        if learned_nouns:
                            adjustments_made.append(
                                f"Vocabulario temático aprendido ({t_type}): {', '.join(learned_nouns[:4])}."
                            )

            target_sbx_id = active_sandbox_rule_id
            if not target_sbx_id:
                active_sbx = [sr for sr in state.get("sandbox_rules", []) if sr.get("status") == "en_sandbox"]
                if active_sbx:
                    target_sbx_id = active_sbx[0]["id"]
            if target_sbx_id:
                sbx_res = cls.evaluate_sandbox_trial(
                    rule_id=target_sbx_id,
                    real_human_pct=eval_res["real_human_pct"],
                    real_uncertain_pct=eval_res["real_uncertain_pct"],
                    real_ai_pct=eval_res["real_external_ai"],
                    state=state,
                )
                if sbx_res.get("updated"):
                    adjustments_made.append(sbx_res["action"])

            rb_msg = cls._check_auto_rollback_on_regression(state, eval_res["real_human_pct"])
            if rb_msg:
                adjustments_made.append(rb_msg)

            # Punto 3.3: Monitoreo de 24 horas sobre snapshots de cambio de modo
            mode_rb_msg = cls._check_24h_mode_transition_rollback(state, eval_res["real_human_pct"])
            if mode_rb_msg:
                adjustments_made.append(mode_rb_msg)

        # PARTE 3 (Punto 8): Procesar evaluaciones individuales por párrafo con Desintoxicación
        para_eval_report = None
        if paragraph_feedbacks:
            para_eval_report = cls.record_paragraph_feedbacks(
                paragraph_feedbacks=paragraph_feedbacks,
                detector_name=detector_name,
                state=state,
                author_id=author_id,
            )
            for p_adj in para_eval_report.get("adjustments", []):
                if p_adj not in adjustments_made:
                    adjustments_made.append(p_adj)

        state = cls._sync_tier_parameters(state)
        new_tier = state["current_tier"]

        # Punto 3.3: Si hubo una transición de modo (ej. Estándar -> Crítico o Estándar -> Maestro), guardar snapshot automático
        if new_tier.get("tier_id") != old_tier_obj.get("tier_id") and not outlier_check["is_outlier"]:
            snap = cls._create_mode_transition_snapshot(
                state=state,
                old_tier=old_tier_obj,
                new_tier=new_tier,
                prev_points=prev_points,
                prev_params=prev_params,
                prev_pos_rules=prev_pos_rules,
                prev_neg_rules=prev_neg_rules,
            )
            adjustments_made.append(
                f"CAMBIO DE MODO ({old_tier_name} → {new_tier['tier_name']}): Snapshot automático «{snap['snapshot_id']}» "
                "guardado con monitoreo de Rollback activo por 24 horas."
            )

        entry = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "detector_name": detector_name,
            "estimated_human": eval_res["estimated_human"],
            "estimated_uncertain": eval_res["estimated_uncertain"],
            "estimated_ai": eval_res["estimated_ai"],
            "real_human_pct": eval_res["real_human_pct"],
            "real_uncertain_pct": eval_res["real_uncertain_pct"],
            "real_external_ai": eval_res["real_external_ai"],
            "abs_error": eval_res["abs_error"],
            "unit_delta": 0 if outlier_check["is_outlier"] else eval_res["unit_delta"],
            "delta_points": 0 if outlier_check["is_outlier"] else eval_res["delta_points"],
            "points_after": state["ai_accuracy_points"],
            "quality_delta_points": 0 if outlier_check["is_outlier"] else quality_eval["quality_delta_points"],
            "quality_points_after": state.get("humanization_quality_points", 100),
            "quality_verdict": outlier_check["reason"] if outlier_check["is_outlier"] else quality_eval["quality_verdict"],
            "tier_after": new_tier["short_badge"],
            "verdict": outlier_check["reason"] if outlier_check["is_outlier"] else eval_res["verdict"],
            "outlier_filtered": outlier_check["is_outlier"],
            "observations": clean_obs,
            "banned_added": added_banned,
            "adjustments": adjustments_made,
            "sample_snippet": (sample_snippet or "")[:140],
            "paragraph_evaluations": para_eval_report["entries"] if para_eval_report else [],
        }
        history = state.get("feedback_history", [])
        history.insert(0, entry)
        state["feedback_history"] = history[:30]

        cls.save_data(state)

        # Punto 10 — Ejecución asíncrona automática del Benchmark en segundo plano tras cada retroalimentación
        cls.run_regression_benchmark_async(
            trigger_source="post-calibración",
            on_complete=on_benchmark_complete,
        )

        return {
            "state": state,
            "evaluation": eval_res,
            "quality_evaluation": quality_eval,
            "outlier_check": outlier_check,
            "paragraph_evaluation_report": para_eval_report,
            "entry": entry,
            "tier": new_tier,
        }

    @classmethod
    def record_feedback_async(
        cls,
        on_complete: Optional[Callable[[dict], None]] = None,
        on_benchmark_complete: Optional[Callable[[dict], None]] = None,
        **kwargs,
    ) -> threading.Thread:
        """
        Bloque 1.5 + Punto 10 — Calibración Asíncrona + Benchmark Post-Calibración en 2º Plano:
        Ejecuta los cálculos de aprendizaje, Sandbox A/B, Rollback y guardado en JSON
        dentro de un hilo secundario (`threading.Thread(..., daemon=True)`) y dispara el
        Banco de Pruebas de Regresión con candado (`_BENCHMARK_LOCK`) sin congelar la interfaz.
        """
        def _worker():
            try:
                res = cls.record_feedback(on_benchmark_complete=on_benchmark_complete, **kwargs)
                if on_complete:
                    on_complete(res)
            except Exception:
                pass

        t = threading.Thread(target=_worker, daemon=True)
        t.start()
        return t

    # =========================================================================
    # PUNTO 10: BANCO DE PRUEBAS DE REGRESIÓN (BENCHMARK) ASÍNCRONO EN LABORATORIO
    # =========================================================================
    DEFAULT_BENCHMARK_CONFIG = {
        "schema_version": 1,
        "description": "Banco de Pruebas de Regresión (Benchmark) con los 5 textos de referencia del proyecto (Messi, ChatGPT, Balatas, Ingeniería Inversa, Química Orgánica).",
        "texts": [
            {
                "id": "messi",
                "title": "Messi",
                "text_type": "narrativo",
                "original_text": (
                    "En el vertiginoso mundo actual del fútbol profesional, Lionel Messi se ha consolidado como una leyenda absoluta "
                    "cuya excelencia sostenida va más allá de las estadísticas tradicionales.\n\n"
                    "Además, cabe destacar que su consagración en el Mundial de Qatar 2022 representó el capítulo más conmovedor "
                    "de su carrera deportiva, alcanzando la gloria máxima y demostrando una resiliencia sin precedentes."
                ),
                "reference_humanized": (
                    "Hoy Lionel Messi destaca en el fútbol mundial. "
                    "Durante casi veinte temporadas seguidas en Europa mantuvo números goleadores que ningún otro delantero pudo igualar.\n\n"
                    "El Mundial de Qatar 2022 cambió su historia. "
                    "Allí levantó por fin la copa con Argentina tras superar partidos muy duros desde la primera ronda."
                ),
            },
            {
                "id": "chatgpt",
                "title": "ChatGPT",
                "text_type": "academico",
                "original_text": (
                    "En la era digital, los modelos de lenguaje como ChatGPT han emergido como un catalizador crucial para la "
                    "automatización de tareas cognitivas, teniendo implicaciones sustanciales en la productividad empresarial.\n\n"
                    "Por otro lado, es importante mencionar que la adopción de estas soluciones integrales requiere un análisis "
                    "meticuloso de la veracidad de los datos, garantizando así un uso responsable de la inteligencia artificial."
                ),
                "reference_humanized": (
                    "Hoy programas como ChatGPT agilizan el trabajo diario. "
                    "En muchas oficinas estas herramientas redactan borradores y resumen informes largos en cuestión de pocos segundos.\n\n"
                    "Pero conviene revisar siempre cada dato generado. "
                    "Cuando un equipo verifica las fuentes antes de publicar un documento, evita errores graves frente a sus clientes."
                ),
            },
            {
                "id": "balatas",
                "title": "Balatas",
                "text_type": "descriptivo",
                "original_text": (
                    "El sistema de frenado automotriz depende fundamentalmente del estado de las balatas, las cuales generan "
                    "la fricción necesaria contra el disco metálico, permitiendo detener el vehículo de manera segura.\n\n"
                    "Asimismo, cabe señalar que el desgaste excesivo del material cerámico o semimetálico produce un chirrido "
                    "agudo al frenar, reduciendo drásticamente la eficiencia operativa del automóvil en carretera."
                ),
                "reference_humanized": (
                    "Los frenos dependen del grosor de las balatas. "
                    "Estas piezas presionan con fuerza el disco de acero para detener las cuatro ruedas en pocos metros.\n\n"
                    "Con el uso diario esa pasta se gasta. "
                    "Cuando empieza a sonar un chillido metálico al pisar el pedal, toca cambiarlas de inmediato en el taller."
                ),
            },
            {
                "id": "ingenieria_inversa",
                "title": "Ingeniería Inversa",
                "text_type": "academico",
                "original_text": (
                    "La ingeniería inversa constituye un proceso técnico mediante el cual se desensambla y analiza un software "
                    "o dispositivo electrónico con el objetivo de comprender su arquitectura interna y funcionamiento.\n\n"
                    "En conclusión, esta metodología resulta invaluable para la ciberseguridad moderna, facilitando la detección "
                    "de vulnerabilidades críticas y fomentando la interoperabilidad entre sistemas heredados."
                ),
                "reference_humanized": (
                    "La ingeniería inversa estudia aparatos o programas terminados. "
                    "Los técnicos desarman cada pieza paso a paso para descubrir cómo fue construida su estructura por dentro.\n\n"
                    "En seguridad informática esta práctica ayuda muchísimo. "
                    "Gracias a esas pruebas es posible detectar fallos ocultos a tiempo y conectar máquinas antiguas con programas nuevos."
                ),
            },
            {
                "id": "quimica_organica",
                "title": "Química Orgánica",
                "text_type": "academico",
                "original_text": (
                    "La química orgánica estudia la estructura y reactividad de las moléculas compuestas principalmente por enlaces "
                    "covalentes de carbono e hidrógeno, formando cadenas complejas que sustentan la bioquímica celular.\n\n"
                    "Finalmente, es fundamental destacar que la síntesis de polímeros e hidrocarburos a través de reacciones "
                    "catalíticas ha permitido desarrollar materiales innovadores, transformando el panorama industrial contemporáneo."
                ),
                "reference_humanized": (
                    "La química orgánica analiza los compuestos del carbono. "
                    "Sus átomos se unen con el hidrógeno en cadenas estables que forman la base de todas las células vivas.\n\n"
                    "En el laboratorio estas mezclas tienen miles de usos. "
                    "Al combinar hidrocarburos y polímeros bajo calor controlado, las plantas fabrican desde plásticos resistentes hasta medicinas."
                ),
            },
        ],
        "last_result": {
            "timestamp": "2026-11-23 17:00:00",
            "trigger_source": "base_inicial",
            "promedio_simple_ai": 28.4,
            "mad_ai": 4.2,
            "ai_global_realista": 30.9,
            "human_global": 64.1,
            "previous_ai_global_realista": 35.0,
            "delta_vs_previous": -4.1,
            "trend": "mejoró",
            "summary_badge": "Último Benchmark post-calibración: 30.9% IA (-4.1% vs anterior • Prom: 28.4% • MAD: ±4.2%)",
        },
        "history": [],
    }

    @classmethod
    def load_benchmark_data(cls) -> dict:
        os.makedirs(CONFIG_DIR, exist_ok=True)
        if not os.path.exists(BENCHMARK_FILE):
            default_copy = json.loads(json.dumps(cls.DEFAULT_BENCHMARK_CONFIG))
            default_copy["history"] = [dict(default_copy["last_result"])]
            cls.save_benchmark_data(default_copy)
            return default_copy
        try:
            with open(BENCHMARK_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and isinstance(data.get("texts"), list) and len(data["texts"]) >= 5:
                data.setdefault("last_result", dict(cls.DEFAULT_BENCHMARK_CONFIG["last_result"]))
                data.setdefault("history", [dict(data["last_result"])])
                return data
        except Exception:
            pass
        return json.loads(json.dumps(cls.DEFAULT_BENCHMARK_CONFIG))

    @classmethod
    def save_benchmark_data(cls, data: dict) -> dict:
        os.makedirs(CONFIG_DIR, exist_ok=True)
        tmp_f = BENCHMARK_FILE + ".tmp"
        try:
            with open(tmp_f, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            os.replace(tmp_f, BENCHMARK_FILE)
        except Exception:
            try:
                with open(BENCHMARK_FILE, "w", encoding="utf-8") as f:
                    json.dump(data, f, ensure_ascii=False, indent=2)
            except Exception:
                pass
        return data

    @classmethod
    def run_regression_benchmark(
        cls,
        trigger_source: str = "manual",
        use_full_llm: bool = False,
    ) -> dict:
        """
        Punto 10 — Banco de Pruebas de Regresión (Benchmark):
        Evalúa los 5 textos de referencia del proyecto (Messi, ChatGPT, Balatas, Ingeniería Inversa, Química Orgánica)
        protegido con `_BENCHMARK_LOCK` para evitar ejecuciones simultáneas.
        Calcula promedio simple, desviación media (MAD) y puntaje global realista (`promedio + 0.6 * MAD`),
        lo compara con el resultado anterior y persiste el snapshot en `config/benchmark_texts.json`.
        """
        if not _BENCHMARK_LOCK.acquire(blocking=False):
            curr = cls.load_benchmark_data()
            return {
                "ran": False,
                "skipped_busy": True,
                "last_result": curr.get("last_result", {}),
                "benchmark_data": curr,
            }

        try:
            from .post_processor import TextPostProcessor  # lazy import (evita ciclo)
            from .ai_detector import StrictAdversarialAuditor  # lazy import (evita ciclo)

            bench_data = cls.load_benchmark_data()
            state = cls.load_data()
            banned_phrases = state.get("banned_custom_phrases", [])
            veto_thr = float(state.get("learned_parameters", {}).get("per_paragraph_veto_threshold", 68.0))

            prev_res = bench_data.get("last_result") or {}
            prev_global_ai = float(prev_res.get("ai_global_realista", 35.0))

            per_text_results = []
            text_ai_scores = []
            text_hum_scores = []

            for item in bench_data.get("texts", [])[:5]:
                t_id = str(item.get("id", "ref"))
                t_title = str(item.get("title", t_id))
                t_type = str(item.get("text_type", "academico"))
                orig_txt = str(item.get("original_text", ""))
                ref_hum = str(item.get("reference_humanized", orig_txt))

                candidate_txt = ref_hum
                if use_full_llm:
                    try:
                        from .text_humanizer import TextHumanizerEngine
                        h_res = TextHumanizerEngine.humanize_text(
                            orig_txt,
                            level="Suave",
                            save_to_history=False,
                        )
                        if h_res.get("humanized_text"):
                            candidate_txt = h_res["humanized_text"]
                    except Exception:
                        candidate_txt = ref_hum

                # Aplicar doble filtro de clichés, reparación de gerundios de cola y burstiness con la configuración actual
                cleaned_p = []
                for p_raw in TextPostProcessor.split_paragraphs(candidate_txt):
                    p_c = TextPostProcessor.clean_ai_cliches_and_banned(
                        p_raw,
                        banned_phrases=banned_phrases,
                        thematic_whitelist=cls.COMMON_THEMATIC_NOUNS_WHITELIST,
                    )
                    p_c = TextPostProcessor.repair_tail_gerunds(p_c)["text"]
                    cleaned_p.append(p_c)
                eval_txt = "\n\n".join(cleaned_p)
                eval_txt = TextPostProcessor.enforce_final_burstiness_pass(eval_txt)["text"]

                aud = StrictAdversarialAuditor.audit_paragraphs_with_veto(
                    eval_txt,
                    reference_original=orig_txt,
                    per_paragraph_veto_threshold=veto_thr,
                )
                t_ai = float(aud["ai_probability"])
                t_hum = float(aud["human_probability"])
                t_mad = float(aud.get("mad_ai", 0.0))
                text_ai_scores.append(t_ai)
                text_hum_scores.append(t_hum)
                per_text_results.append({
                    "id": t_id,
                    "title": t_title,
                    "text_type": t_type,
                    "ai_probability": round(t_ai, 1),
                    "human_probability": round(t_hum, 1),
                    "mad_ai": round(t_mad, 1),
                    "vetoed": bool(aud.get("vetoed", False)),
                })

            n_t = max(1, len(text_ai_scores))
            prom_simple = sum(text_ai_scores) / float(n_t)
            mad_global = sum(abs(x - prom_simple) for x in text_ai_scores) / float(n_t)
            ai_realista = round(min(99.6, prom_simple + (0.6 * mad_global)), 1)
            hum_global = round(sum(text_hum_scores) / float(n_t), 1)
            delta_prev = round(ai_realista - prev_global_ai, 1)
            trend = "mejoró" if delta_prev < 0 else ("igual" if delta_prev == 0 else "subió")
            sign_str = f"{delta_prev:+.1f}%" if delta_prev != 0 else "0.0%"

            summary_badge = (
                f"Último Benchmark ({trigger_source}): {ai_realista:.1f}% IA "
                f"({sign_str} vs anterior • Prom: {prom_simple:.1f}% • MAD: ±{mad_global:.1f}%)"
            )

            snapshot = {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "trigger_source": trigger_source,
                "promedio_simple_ai": round(prom_simple, 1),
                "mad_ai": round(mad_global, 1),
                "ai_global_realista": ai_realista,
                "human_global": hum_global,
                "previous_ai_global_realista": round(prev_global_ai, 1),
                "delta_vs_previous": delta_prev,
                "trend": trend,
                "summary_badge": summary_badge,
                "per_text_results": per_text_results,
            }
            bench_data["last_result"] = snapshot
            hist = list(bench_data.get("history") or [])
            hist.insert(0, snapshot)
            bench_data["history"] = hist[:20]
            cls.save_benchmark_data(bench_data)

            return {
                "ran": True,
                "skipped_busy": False,
                "last_result": snapshot,
                "benchmark_data": bench_data,
            }
        finally:
            _BENCHMARK_LOCK.release()

    @classmethod
    def run_regression_benchmark_async(
        cls,
        trigger_source: str = "post-calibración",
        on_complete: Optional[Callable[[dict], None]] = None,
        use_full_llm: bool = False,
    ) -> threading.Thread:
        """
        Punto 10 — Ejecución asíncrona del Benchmark en segundo plano dentro de un hilo daemon
        protegido por `_BENCHMARK_LOCK`, para no bloquear ni congelar la interfaz gráfica.
        """
        def _bench_worker():
            try:
                res = cls.run_regression_benchmark(
                    trigger_source=trigger_source,
                    use_full_llm=use_full_llm,
                )
                if on_complete:
                    on_complete(res)
            except Exception:
                pass

        t = threading.Thread(target=_bench_worker, daemon=True)
        t.start()
        return t

    @classmethod
    def set_points_level(cls, target_points: int, reason: str = "Ajuste de nivel evolutivo") -> dict:
        state = cls.load_data()
        old_tier_obj = dict(state.get("current_tier", cls.get_evolution_tier(state.get("ai_accuracy_points", 100))))
        prev_pts = int(state.get("ai_accuracy_points", 100))
        prev_params = json.loads(json.dumps(state.get("learned_parameters", {})))
        prev_pos = json.loads(json.dumps(state.get("reglas_positivas", cls.DEFAULT_POSITIVE_RULES)))
        prev_neg = json.loads(json.dumps(state.get("reglas_negativas", cls.DEFAULT_NEGATIVE_RULES)))

        state["ai_accuracy_points"] = max(0, int(target_points))
        new_tier_obj = cls.get_evolution_tier(state["ai_accuracy_points"])
        if new_tier_obj.get("tier_id") != old_tier_obj.get("tier_id"):
            cls._create_mode_transition_snapshot(
                state=state,
                old_tier=old_tier_obj,
                new_tier=new_tier_obj,
                prev_points=prev_pts,
                prev_params=prev_params,
                prev_pos_rules=prev_pos,
                prev_neg_rules=prev_neg,
            )
        state = cls.save_data(state)
        return state

    @classmethod
    def build_learned_prompt_injection(cls, input_text: str = "") -> str:
        ctx = cls.retrieve_smart_memory_context(input_text)
        return ctx["prompt_injection"]

    # =========================================================================
    # BANCO DE EJEMPLOS HUMANOS POR MODALIDAD + LIMPIADOR DE CHATS WHATSAPP
    # =========================================================================
    _WA_HEADER_PATTERNS = [
        # iOS / exportaciones con corchetes: [5/12/26, 16:32:10] Remitente: mensaje | [4/17/26, 1:37:57 PM] - [Llamada]
        re.compile(
            r"^\s*[\u200e\u200f]*\[\s*\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4},?\s+\d{1,2}:\d{2}(?::\d{2})?(?:\s*(?:[ap]\.?\s*m\.?|AM|PM))?\s*\]\s*(?:-\s*)?",
            flags=re.IGNORECASE,
        ),
        # Android / exportaciones con guion: 05/12/2026, 4:32 p. m. - Juan: Hola... | 5/12/2026 16:32 - +52 55 1234 5678: ...
        re.compile(
            r"^\s*[\u200e\u200f]*\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4},?\s+\d{1,2}:\d{2}(?::\d{2})?(?:\s*(?:[ap]\.?\s*m\.?|AM|PM))?\s*[-–—]\s*",
            flags=re.IGNORECASE,
        ),
    ]
    _WA_SENDER_PREFIX_RE = re.compile(r"^[^:\n]{1,65}:\s+")
    _WA_SYSTEM_OR_MEDIA_RE = re.compile(
        r"(?:"
        r"<\s*(?:multimedia|media|sticker|imagen|image|audio|video|documento|document|gif|contacto|contact)\s+omitid[oa]\s*>|"
        r"<\s*media\s+omitted\s*>|"
        r"\b(?:imagen|audio|video|sticker|documento|gif)\s+omitid[oa]\b|"
        r"cifrados\s+de\s+extremo\s+a\s+extremo|"
        r"se\s+elimin[oó]\s+este\s+mensaje|eliminaste\s+este\s+mensaje|this\s+message\s+was\s+deleted|"
        r"editaste\s+este\s+mensaje|<\s*se\s+edit[oó]\s+este\s+mensaje\s*>|"
        r"llamada\s+perdida|videollamada\s+perdida|\[\s*llamada\s*\]|\[\s*videollamada\s*\]|"
        r"esperando\s+este\s+mensaje|cre[oó]\s+el\s+grupo|a[ñn]adi[oó]\s+a\s+|sali[oó]\s+del\s+grupo|"
        r"cambi[oó]\s+(?:el\s+asunto|el\s+icono|la\s+descripci[oó]n|su\s+n[uú]mero)"
        r")",
        flags=re.IGNORECASE,
    )
    _WA_URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
    _WA_EMOJI_RE = re.compile(
        r"[\U0001F300-\U0001F9FF\U00002600-\U000027BF\U0001FA00-\U0001FAFF\u200d\ufe0f\u200e\u200f]"
    )
    _WA_SHORT_FILLERS = {
        "jaja", "jajaja", "jajajaja", "jajaj", "jeje", "jejeje", "jsjs", "jsjsjs", "haha", "hahaha",
        "ok", "oki", "okei", "okey", "okay", "si", "sí", "sisi", "sii", "siii", "no", "noo", "nooo",
        "oye", "hola", "holi", "va", "vale", "dale", "bueno", "gracias", "grax", "ntp", "xd", "lol",
        "ah", "ahh", "oh", "eh", "mm", "mmm", "sip", "nop", "simon", "simón", "claro", "bien", "ya",
        "ajá", "aja", "sale", "listo", "perfecto", "genial", "súper", "super", "aww", "uwu", "wtf",
    }

    @classmethod
    def normalize_modality_key(cls, skill_or_modality: str | None) -> str:
        low = (skill_or_modality or "").strip().lower()
        if any(k in low for k in ("fluido", "cotidiano", "natural_chat", "whatsapp")):
            return "fluido"
        if any(k in low for k in ("acad", "explicativo", "cientif")):
            return "academico"
        if "tecnic" in low or "técnic" in low:
            return "tecnico"
        if "narrat" in low:
            return "narrativo"
        if "descrip" in low:
            return "descriptivo"
        return "estandar"

    @classmethod
    def normalize_framing_key(cls, framing: str | None) -> str:
        low = (framing or "").strip().lower()
        if "narracion_a" in low or "oral" in low or low == "a":
            return "narracion_a"
        if "narracion_b" in low or "nota" in low or "tecnica" in low or low == "b":
            return "narracion_b"
        return "cualquiera"

    @classmethod
    def clean_whatsapp_chat_to_human_text(
        cls,
        raw_text: str,
        min_words: int = 48,
        max_words: int = 120,
    ) -> list[str]:
        """
        Limpiador automático de chats de WhatsApp (Android/iOS, 12h/24h):
        - Elimina fechas, horas y nombres/números de remitentes al inicio de cada línea.
        - Elimina mensajes del sistema, llamadas y multimedia omitida.
        - Elimina URLs sueltas, líneas vacías, emojis sueltos y muletillas/risas aisladas de 1–2 palabras.
        - Agrupa mensajes cortos consecutivos en bloques humanos coherentes de 50–120 palabras
          (o conserva mensajes largos como ejemplos independientes).
        """
        if not raw_text or not raw_text.strip():
            return []

        cleaned_messages: list[str] = []
        for raw_line in raw_text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
            ln = raw_line.strip()
            if not ln:
                continue
            # Quitar marcas invisibles direccionales
            ln = ln.replace("\u200e", "").replace("\u200f", "").replace("\ufeff", "").strip()
            if not ln:
                continue

            # 1. Quitar encabezado de fecha/hora (Android o iOS)
            had_wa_header = False
            for h_rx in cls._WA_HEADER_PATTERNS:
                m_h = h_rx.match(ln)
                if m_h:
                    ln = ln[m_h.end():].strip()
                    had_wa_header = True
                    break

            # Quitar texto del sistema o multimedia antes y después de quitar remitente
            if cls._WA_SYSTEM_OR_MEDIA_RE.search(ln):
                continue

            # Quitar "Remitente: " cuando hubo encabezado de WhatsApp o formato "Nombre: mensaje" en exportaciones
            if had_wa_header:
                m_s = cls._WA_SENDER_PREFIX_RE.match(ln)
                if m_s:
                    ln = ln[m_s.end():].strip()
                else:
                    # Mensaje de sistema tras fecha sin remitente (ej. "[Llamada]" o "X creó el grupo")
                    if ln.startswith("[") and ln.endswith("]"):
                        continue

            if not ln or cls._WA_SYSTEM_OR_MEDIA_RE.search(ln):
                continue

            # 2. Quitar URLs sueltas, etiquetas residuales <Se editó...> y emojis puros
            ln = cls._WA_URL_RE.sub("", ln)
            ln = re.sub(r"<\s*se\s+edit[oó]\s+este\s+mensaje\s*>", "", ln, flags=re.IGNORECASE)
            ln = cls._WA_EMOJI_RE.sub("", ln)
            ln = re.sub(r"\s+", " ", ln).strip()
            if not ln:
                continue

            # 3. Filtrar mensajes de 1-2 palabras sin valor estilístico (risas, "ok", "sí", etc.)
            alpha_words = re.findall(r"[a-záéíóúüñA-ZÁÉÍÓÚÜÑ]+", ln.lower())
            if not alpha_words:
                continue
            if len(alpha_words) == 1 and (
                alpha_words[0] in cls._WA_SHORT_FILLERS
                or re.fullmatch(r"(?:ja|je|ji|ha|js)+[a-z]?", alpha_words[0])
                or len(alpha_words[0]) <= 3
            ):
                continue
            if len(alpha_words) <= 2 and all(
                w in cls._WA_SHORT_FILLERS or re.fullmatch(r"(?:ja|je|ji|ha|js)+[a-z]?", w)
                for w in alpha_words
            ):
                continue
            if len(alpha_words) < 3 and len(ln) < 14:
                continue

            # Asegurar mayúscula inicial y cierre de puntuación limpio para cohesión al agrupar
            if ln[0].islower():
                ln = ln[0].upper() + ln[1:]
            if ln[-1] not in ".!?…":
                ln = ln + "."
            cleaned_messages.append(ln)

        if not cleaned_messages:
            return []

        # 4. Agrupar mensajes cortos consecutivos en bloques de 50-120 palabras (o conservar mensajes largos)
        blocks: list[str] = []
        buf: list[str] = []
        buf_words = 0

        for msg in cleaned_messages:
            w_cnt = len(msg.split())
            if w_cnt >= min_words:
                if buf and buf_words >= 35:
                    blocks.append(" ".join(buf).strip())
                    buf = []
                    buf_words = 0
                # Si el mensaje es muy largo, recortarlo limpiamente en límite de oración <= max_words
                if w_cnt > max_words + 15:
                    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", msg) if s.strip()]
                    acc = []
                    acc_w = 0
                    for s in sents:
                        sw = len(s.split())
                        if acc_w + sw > max_words and acc_w >= min_words:
                            break
                        acc.append(s)
                        acc_w += sw
                    if acc:
                        blocks.append(" ".join(acc).strip())
                else:
                    blocks.append(msg)
                continue

            if buf_words + w_cnt > max_words and buf_words >= min_words:
                blocks.append(" ".join(buf).strip())
                buf = [msg]
                buf_words = w_cnt
            else:
                buf.append(msg)
                buf_words += w_cnt
                if buf_words >= 75:
                    blocks.append(" ".join(buf).strip())
                    buf = []
                    buf_words = 0

        if buf and buf_words >= 35:
            blocks.append(" ".join(buf).strip())
        elif buf and not blocks:
            # Si el usuario pegó un fragmento único más corto pero útil (>= 12 palabras)
            if buf_words >= 12:
                blocks.append(" ".join(buf).strip())

        return blocks

    @classmethod
    def load_human_reference_examples(cls) -> list[dict]:
        """Carga `config/human_reference_examples.json` usando caché en RAM (cero lecturas repetitivas en disco)."""
        with _CACHE_LOCK:
            if cls._HUMAN_EXAMPLES_CACHE is not None:
                return copy.deepcopy(cls._HUMAN_EXAMPLES_CACHE)
            os.makedirs(CONFIG_DIR, exist_ok=True)
            if not os.path.exists(HUMAN_EXAMPLES_FILE):
                cls._HUMAN_EXAMPLES_CACHE = []
                return []
            try:
                with open(HUMAN_EXAMPLES_FILE, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                items = raw.get("examples", []) if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
                norm: list[dict] = []
                for idx, it in enumerate(items):
                    if not isinstance(it, dict):
                        continue
                    txt = re.sub(r"\s+", " ", str(it.get("text") or "").strip())
                    if not txt:
                        continue
                    norm.append({
                        "id": str(it.get("id") or f"href_{idx + 1:03d}"),
                        "modality": cls.normalize_modality_key(it.get("modality")),
                        "framing": cls.normalize_framing_key(it.get("framing")),
                        "text": txt,
                        "source": str(it.get("source") or "manual_curated"),
                        "word_count": int(it.get("word_count") or len(txt.split())),
                        "created_at": str(it.get("created_at") or datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
                    })
                cls._HUMAN_EXAMPLES_CACHE = norm
                cls._HUMAN_STYLE_BASELINE_CACHE = {}
                return copy.deepcopy(norm)
            except Exception:
                cls._HUMAN_EXAMPLES_CACHE = []
                return []

    @classmethod
    def save_human_reference_examples(cls, examples: list[dict]) -> list[dict]:
        """Guarda atómicamente `config/human_reference_examples.json` y refresca la caché en RAM."""
        os.makedirs(CONFIG_DIR, exist_ok=True)
        with _CACHE_LOCK:
            payload = {
                "schema_version": 1,
                "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "total_examples": len(examples),
                "examples": examples,
            }
            tmp_file = HUMAN_EXAMPLES_FILE + ".tmp"
            try:
                with open(tmp_file, "w", encoding="utf-8") as f:
                    json.dump(payload, f, ensure_ascii=False, indent=2)
                os.replace(tmp_file, HUMAN_EXAMPLES_FILE)
            except Exception:
                try:
                    with open(HUMAN_EXAMPLES_FILE, "w", encoding="utf-8") as f:
                        json.dump(payload, f, ensure_ascii=False, indent=2)
                except Exception:
                    pass
            cls._HUMAN_EXAMPLES_CACHE = copy.deepcopy(examples)
            cls._HUMAN_STYLE_BASELINE_CACHE = {}
            return copy.deepcopy(examples)

    @classmethod
    def get_human_reference_counts(cls) -> dict[str, int]:
        items = cls.load_human_reference_examples()
        counts = {k: 0 for k in cls.HUMAN_EXAMPLE_MODALITIES}
        for it in items:
            m = it.get("modality", "estandar")
            counts[m] = counts.get(m, 0) + 1
        counts["todas"] = len(items)
        return counts

    @classmethod
    def add_human_reference_example(
        cls,
        text: str,
        modality: str = "estandar",
        framing: str = "cualquiera",
        clean_whatsapp: bool = True,
        source: str = "manual_curated",
    ) -> dict:
        raw = (text or "").strip()
        if not raw:
            return {"added": 0, "examples": [], "message": "El texto está vacío."}

        mod_k = cls.normalize_modality_key(modality)
        fr_k = cls.normalize_framing_key(framing)

        if clean_whatsapp:
            blocks = cls.clean_whatsapp_chat_to_human_text(raw)
            if not blocks:
                # Fallback si era prosa normal sin metadatos de WhatsApp
                plain = re.sub(r"\s+", " ", raw).strip()
                blocks = [plain] if len(plain.split()) >= 12 else []
        else:
            blocks = [re.sub(r"\s+", " ", b).strip() for b in re.split(r"\n\s*\n+", raw) if len(b.strip().split()) >= 12]
            if not blocks and len(raw.split()) >= 12:
                blocks = [re.sub(r"\s+", " ", raw).strip()]

        if not blocks:
            return {"added": 0, "examples": [], "message": "No se encontraron fragmentos humanos válidos (>= 12 palabras)."}

        items = cls.load_human_reference_examples()
        existing_low = {it["text"].lower() for it in items}
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ts_id = int(datetime.now().timestamp() * 1000)
        added_entries: list[dict] = []

        for idx_b, blk in enumerate(blocks):
            if blk.lower() in existing_low:
                continue
            entry = {
                "id": f"href_{mod_k}_{ts_id}_{idx_b}",
                "modality": mod_k,
                "framing": fr_k,
                "text": blk,
                "source": source,
                "word_count": len(blk.split()),
                "created_at": now_str,
            }
            items.insert(0, entry)
            existing_low.add(blk.lower())
            added_entries.append(entry)

        if added_entries:
            cls.save_human_reference_examples(items)
        return {
            "added": len(added_entries),
            "examples": added_entries,
            "total": len(items),
            "message": f"Se agregaron {len(added_entries)} ejemplo(s) humano(s) en modalidad {cls.HUMAN_EXAMPLE_MODALITIES.get(mod_k, mod_k)}.",
        }

    @classmethod
    def update_human_reference_example(
        cls,
        example_id: str,
        text: str,
        modality: str = "estandar",
        framing: str = "cualquiera",
        clean_whatsapp: bool = False,
    ) -> dict:
        raw = (text or "").strip()
        if not raw:
            return {"updated": False, "message": "El texto no puede estar vacío."}
        if clean_whatsapp:
            blks = cls.clean_whatsapp_chat_to_human_text(raw)
            clean_txt = blks[0] if blks else re.sub(r"\s+", " ", raw).strip()
        else:
            clean_txt = re.sub(r"\s+", " ", raw).strip()

        items = cls.load_human_reference_examples()
        for it in items:
            if it.get("id") == example_id:
                it["text"] = clean_txt
                it["modality"] = cls.normalize_modality_key(modality)
                it["framing"] = cls.normalize_framing_key(framing)
                it["word_count"] = len(clean_txt.split())
                cls.save_human_reference_examples(items)
                return {"updated": True, "example": it, "message": "Ejemplo actualizado."}
        return {"updated": False, "message": "No se encontró el ejemplo a editar."}

    @classmethod
    def delete_human_reference_example(cls, example_id: str) -> bool:
        items = cls.load_human_reference_examples()
        filtered = [it for it in items if it.get("id") != example_id]
        if len(filtered) != len(items):
            cls.save_human_reference_examples(filtered)
            return True
        return False

    @classmethod
    def import_human_reference_batch(
        cls,
        raw_content_or_path: str,
        modality: str = "estandar",
        framing: str = "cualquiera",
        clean_whatsapp: bool = True,
        max_items: int = 80,
    ) -> dict:
        """
        Importa un lote de ejemplos humanos desde:
        - Ruta de archivo `.json`, `.txt`, `.md` o `.pdf`
        - O texto plano separado por líneas en blanco / exportación de WhatsApp
        """
        mod_k = cls.normalize_modality_key(modality)
        fr_k = cls.normalize_framing_key(framing)
        items = cls.load_human_reference_examples()
        existing_low = {it["text"].lower() for it in items}
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ts_id = int(datetime.now().timestamp() * 1000)

        candidates: list[tuple[str, str, str]] = []  # (text, modality, framing)
        is_file = bool(raw_content_or_path and len(raw_content_or_path) < 350 and os.path.isfile(raw_content_or_path))

        if is_file:
            ext = os.path.splitext(raw_content_or_path)[1].lower()
            if ext == ".json":
                try:
                    with open(raw_content_or_path, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    raw_list = data.get("examples", []) if isinstance(data, dict) else (data if isinstance(data, list) else [])
                    for row in raw_list:
                        if isinstance(row, dict) and row.get("text"):
                            t_raw = str(row["text"]).strip()
                            m_row = cls.normalize_modality_key(row.get("modality") or mod_k)
                            f_row = cls.normalize_framing_key(row.get("framing") or fr_k)
                            if clean_whatsapp:
                                for blk in cls.clean_whatsapp_chat_to_human_text(t_raw) or [re.sub(r"\s+", " ", t_raw)]:
                                    candidates.append((blk, m_row, f_row))
                            else:
                                candidates.append((re.sub(r"\s+", " ", t_raw), m_row, f_row))
                        elif isinstance(row, str) and row.strip():
                            candidates.append((re.sub(r"\s+", " ", row.strip()), mod_k, fr_k))
                except Exception as exc:
                    return {"added": 0, "total": len(items), "message": f"Error leyendo JSON: {exc}"}
            elif ext == ".pdf":
                try:
                    import pymupdf  # lazy import (pesado, solo al importar PDF en lote)
                    doc = pymupdf.open(raw_content_or_path)
                    try:
                        raw_txt = "\n\n".join(page.get_text("text") for page in doc)
                    finally:
                        doc.close()
                except Exception:
                    try:
                        import fitz  # lazy import (pesado)
                        doc = fitz.open(raw_content_or_path)
                        try:
                            raw_txt = "\n\n".join(page.get_text("text") for page in doc)
                        finally:
                            doc.close()
                    except Exception as exc:
                        return {"added": 0, "total": len(items), "message": f"Error leyendo PDF: {exc}"}
                paras = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n+", raw_txt) if p.strip()]
                for p in paras:
                    w_n = len(p.split())
                    if 45 <= w_n <= 135:
                        candidates.append((p, mod_k, fr_k))
            else:
                try:
                    with open(raw_content_or_path, "r", encoding="utf-8", errors="ignore") as f:
                        raw_txt = f.read()
                except Exception as exc:
                    return {"added": 0, "total": len(items), "message": f"Error leyendo archivo: {exc}"}
                if clean_whatsapp:
                    for blk in cls.clean_whatsapp_chat_to_human_text(raw_txt):
                        candidates.append((blk, mod_k, fr_k))
                else:
                    for p in re.split(r"\n\s*\n+", raw_txt):
                        p_c = re.sub(r"\s+", " ", p).strip()
                        if len(p_c.split()) >= 20:
                            candidates.append((p_c, mod_k, fr_k))
        else:
            raw_txt = str(raw_content_or_path or "").strip()
            if raw_txt.startswith("[") or raw_txt.startswith("{"):
                try:
                    data = json.loads(raw_txt)
                    raw_list = data.get("examples", []) if isinstance(data, dict) else (data if isinstance(data, list) else [])
                    for row in raw_list:
                        if isinstance(row, dict) and row.get("text"):
                            candidates.append((
                                re.sub(r"\s+", " ", str(row["text"]).strip()),
                                cls.normalize_modality_key(row.get("modality") or mod_k),
                                cls.normalize_framing_key(row.get("framing") or fr_k),
                            ))
                except Exception:
                    pass
            if not candidates:
                if clean_whatsapp:
                    for blk in cls.clean_whatsapp_chat_to_human_text(raw_txt):
                        candidates.append((blk, mod_k, fr_k))
                else:
                    for p in re.split(r"\n\s*\n+", raw_txt):
                        p_c = re.sub(r"\s+", " ", p).strip()
                        if len(p_c.split()) >= 15:
                            candidates.append((p_c, mod_k, fr_k))

        added = 0
        for idx_c, (txt_c, m_c, f_c) in enumerate(candidates):
            if added >= max_items:
                break
            if len(txt_c.split()) < 12 or txt_c.lower() in existing_low:
                continue
            items.insert(0, {
                "id": f"href_{m_c}_{ts_id}_{idx_c}",
                "modality": m_c,
                "framing": f_c,
                "text": txt_c,
                "source": "manual_curated",
                "word_count": len(txt_c.split()),
                "created_at": now_str,
            })
            existing_low.add(txt_c.lower())
            added += 1

        if added > 0:
            cls.save_human_reference_examples(items)

        return {
            "added": added,
            "total": len(items),
            "message": f"Importación completada: {added} ejemplo(s) humano(s) nuevo(s) guardado(s).",
        }

    @classmethod
    def get_human_reference_examples_for_modality(
        cls,
        modality: str = "estandar",
        framing: str = "cualquiera",
        para_idx: int = 0,
        max_count: int = 2,
    ) -> list[dict]:
        """
        Recupera únicamente los ejemplos humanos cuya `modality` coincida con la modalidad activa,
        priorizando los que coinciden con `framing` (`narracion_a` / `narracion_b`) y rotándolos
        por `para_idx` para que `qwen2.5:3b` no repita la misma estructura entre párrafos.
        """
        mod_k = cls.normalize_modality_key(modality)
        fr_k = cls.normalize_framing_key(framing)
        all_items = cls.load_human_reference_examples()
        same_mod = [it for it in all_items if it.get("modality") == mod_k]
        if not same_mod:
            return []

        exact_fr = [it for it in same_mod if it.get("framing") == fr_k and fr_k != "cualquiera"]
        any_fr = [it for it in same_mod if it.get("framing") == "cualquiera"]
        other_fr = [it for it in same_mod if it not in exact_fr and it not in any_fr]
        ordered_pool = exact_fr + any_fr + other_fr

        n = len(ordered_pool)
        k = max(1, min(int(max_count), n))
        start = (int(para_idx) * k) % n
        selected = [ordered_pool[(start + offset) % n] for offset in range(k)]
        return selected

    HUMAN_BANK_MIN_RECOMMENDED_PER_MODALITY = 3
    _DIVERSITY_STOPWORDS = frozenset({
        "para", "como", "pero", "porque", "sobre", "entre", "desde", "hasta", "cuando", "donde",
        "cual", "quien", "este", "esta", "estos", "estas", "esos", "esas", "todo", "toda", "todos",
        "todas", "muy", "más", "menos", "también", "tambien", "aunque", "mientras", "entonces",
        "solo", "sólo", "cada", "puede", "pueden", "tiene", "tienen", "hace", "hacen", "sido",
        "estar", "hacer", "tener", "poder", "forma", "manera", "parte", "caso", "tipo", "cosa",
    })

    @classmethod
    def analyze_human_bank_diversity(
        cls,
        modalities: tuple[str, ...] = ("estandar", "academico", "fluido"),
    ) -> dict:
        """
        Analiza por modalidad el estado del Banco de Ejemplos Humanos:
        - Cantidad actual vs. mínimo recomendado (`HUMAN_BANK_MIN_RECOMMENDED_PER_MODALITY = 3`).
        - Diversidad temática estimada por distancia léxica Jaccard entre ejemplos de la misma modalidad.
        - Comportamiento exacto en 0 ejemplos (fallback automático sin bloqueo).
        """
        all_items = cls.load_human_reference_examples()
        min_rec = cls.HUMAN_BANK_MIN_RECOMMENDED_PER_MODALITY
        report_modalities: list[dict] = []

        for mk in modalities:
            mod_items = [it for it in all_items if it.get("modality") == mk]
            cnt = len(mod_items)
            label = cls.HUMAN_EXAMPLE_MODALITIES.get(mk, mk)

            if cnt == 0:
                status = "empty"
                div_status = "sin_ejemplos"
                div_msg = "0 ejemplos: usa fallback base (reglas 3+3 + pool general)"
                avg_sim = 0.0
            elif cnt == 1:
                status = "low"
                div_status = "faltan_temas"
                div_msg = f"Solo 1 ejemplo (faltan {min_rec - cnt} de temas distintos para rotación)"
                avg_sim = 1.0
            else:
                token_sets: list[set[str]] = []
                for it in mod_items:
                    toks = {
                        w for w in re.findall(r"[a-záéíóúüñ]{4,}", str(it.get("text", "")).lower())
                        if w not in cls._DIVERSITY_STOPWORDS
                    }
                    if toks:
                        token_sets.append(toks)
                sims: list[float] = []
                for i in range(len(token_sets)):
                    for j in range(i + 1, len(token_sets)):
                        u = len(token_sets[i] | token_sets[j])
                        if u > 0:
                            sims.append(len(token_sets[i] & token_sets[j]) / float(u))
                avg_sim = round(sum(sims) / float(len(sims)), 3) if sims else 0.0

                if cnt < min_rec:
                    status = "low"
                    if avg_sim >= 0.28:
                        div_status = "mismo_tema"
                        div_msg = f"Faltan {min_rec - cnt} y los actuales comparten tema (sim. {avg_sim:.0%})"
                    else:
                        div_status = "faltan_ejemplos"
                        div_msg = f"Buena variedad, pero faltan {min_rec - cnt} para el mínimo ({min_rec})"
                else:
                    if avg_sim >= 0.28:
                        status = "low"
                        div_status = "mismo_tema"
                        div_msg = f"Alerta: todos parecen del mismo tema (sim. {avg_sim:.0%}); añade temas distintos"
                    else:
                        status = "ok"
                        div_status = "diverso"
                        div_msg = f"Diversidad temática saludable (sim. media {avg_sim:.0%})"

            report_modalities.append({
                "key": mk,
                "label": label,
                "count": cnt,
                "min_recommended": min_rec,
                "status": status,
                "diversity_status": div_status,
                "diversity_message": div_msg,
                "avg_similarity": avg_sim,
            })

        return {
            "min_recommended": min_rec,
            "modalities": report_modalities,
            "zero_examples_behavior": (
                "Comportamiento con 0 ejemplos: el motor NO falla ni se detiene; omite la inyección de "
                "referencia estilística manual y opera con fallback base (reglas 3+3 + pool general de ejemplos)."
            ),
        }

    @classmethod
    def get_modality_style_baseline(cls, modality: str = "estandar") -> dict:
        """
        Calcula (con caché en RAM) las métricas promedio de ritmo humano (longitud media de oración
        y burstiness CV) de los ejemplos manuales curados para la modalidad activa, como referencia
        opcional para el Juez Interno sin alterar el techo <=45% IA ni la fórmula de puntos.
        """
        mod_k = cls.normalize_modality_key(modality)
        with _CACHE_LOCK:
            if mod_k in cls._HUMAN_STYLE_BASELINE_CACHE:
                return dict(cls._HUMAN_STYLE_BASELINE_CACHE[mod_k])

        items = [it for it in cls.load_human_reference_examples() if it.get("modality") == mod_k]
        if not items:
            return {
                "modality": mod_k,
                "sample_count": 0,
                "target_mean_sentence_len": None,
                "target_burstiness": None,
            }

        mean_lens: list[float] = []
        cvs: list[float] = []
        for it in items:
            sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", it.get("text", "")) if s.strip()]
            lens = [len(s.split()) for s in sents if len(s.split()) >= 2]
            if not lens:
                continue
            avg_l = sum(lens) / float(len(lens))
            mean_lens.append(avg_l)
            if len(lens) >= 2 and avg_l > 0:
                var = sum((x - avg_l) ** 2 for x in lens) / float(len(lens) - 1)
                cvs.append(math.sqrt(var) / avg_l)

        res = {
            "modality": mod_k,
            "sample_count": len(items),
            "target_mean_sentence_len": round(sum(mean_lens) / len(mean_lens), 1) if mean_lens else None,
            "target_burstiness": round(sum(cvs) / len(cvs), 3) if cvs else None,
        }
        with _CACHE_LOCK:
            cls._HUMAN_STYLE_BASELINE_CACHE[mod_k] = dict(res)
        return res


def clean_whatsapp_chat_to_human_text(
    raw_text: str,
    min_words: int = 48,
    max_words: int = 120,
) -> list[str]:
    return LearningManager.clean_whatsapp_chat_to_human_text(
        raw_text=raw_text,
        min_words=min_words,
        max_words=max_words,
    )
