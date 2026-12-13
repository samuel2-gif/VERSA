import re
import math
import hashlib
from collections import Counter
import numpy as np
from .learning_manager import LearningManager
from .post_processor import TextPostProcessor
from .nlp_guard import SpacyNLPGuard


class StrictAdversarialAuditor:
    """
    Auditor Adversario Estricto y Calibrador Realista en Python (Punto 4):
    No depende del prompt: aplica validaciones matemáticas y morfológicas duras en Python
    sincronizadas con los resultados reales de GPTZero/Turnitin/ZeroGPT guardados en `config/learning_data.json`:
    1. Detector de gerundio inicial (-ando / -iendo).
    2. Detector de saturación de adjetivos grandilocuentes y adverbios en -mente.
    3. Control estricto de Burstiness por párrafo: exige al menos 1 oración corta (<= 8 palabras)
       y 1 oración desarrollada (>= 16 palabras) dentro de cada párrafo.
    4. Detector de palabras inventadas ('mundoides') o falta de cohesión gramatical.
    5. Puntuación individual por párrafo (`score_individual_paragraphs`) + Veto Global (`audit_paragraphs_with_veto`).
    6. Consistencia de voz (`check_voice_consistency`) y estructura consecutiva (`check_consecutive_paragraph_structure`).
    """

    HIGH_SEVERITY_PATTERNS = [
        r"\ben el (?:vertiginoso )?mundo actual\b", r"\ben la era digital\b", r"\ben conclusión\b",
        r"\ben resumen\b", r"\bcabe destacar\b", r"\bcabe señalar\b", r"\bcabe mencionar\b",
        r"\bcabe resaltar\b", r"\ben este contexto\b", r"\bes importante destacar\b",
        r"\bes importante mencionar\b", r"\bes fundamental mencionar\b", r"\bhoy en día\b",
        r"\bpor otro lado\b", r"\bademás\b", r"\basimismo\b", r"\bfinalmente\b",
        r"\bsumado a esto\b",
        r"\bigualmente trascendental\b", r"\ben última instancia\b", r"\bsin lugar a dudas\b",
        r"\bno se trata solo de\b", r"\bcatalizador\b", r"\bparadigma\b", r"\bsinergia\b",
        r"\bmultifacétic[oa]\b", r"\bmultilaterales\b", r"\bmeticulos[oa]\b", r"\binvaluable\b",
        r"\batemporal y revolucionari[oa]\b", r"\búnic[oa] e intrincad[oa]\b", r"\bobra maestra atemporal\b",
        r"\bmundoides\b", r"\bpreceptibles\b", r"\bcaldificativo\b",
        r"\bsin precedentes\b", r"\beficiencia operativa\b", r"\bsoluciones integrales\b",
        r"\ben un panorama en constante evolución\b", r"\bnavegar (?:con éxito )?hacia el futuro\b",
    ]

    MEDIUM_SEVERITY_ROBOTIC = [
        r"\bpermite optimizar\b", r"\boptimizar (?:los )?recursos\b", r"\brecursos disponibles\b",
        r"\bempresas modernas\b", r"\bdesarrollo tecnológico\b", r"\bdesafíos éticos\b",
        r"\bretos éticos\b", r"\btalento humano\b", r"\bsistemas digitales\b",
        r"\bla implementación de\b", r"\bla adopción de\b", r"\bla optimización de\b",
        r"\bla automatización de\b", r"\bcon el objetivo de\b", r"\bcon el fin de\b",
        r"\ba través de la\b", r"\bdesempeña un papel\b", r"\bjuega un rol\b",
        r"\bresulta fundamental\b", r"\bes esencial\b", r"\ben este sentido\b",
        r"\bpor consiguiente\b", r"\bcrucial\b", r"\bfundamental\b", r"\bintegral\b",
        r"\btrascendental\b", r"\brevolucionari[oa]\b", r"\bintrincad[oa]\b",
        r"\boptimizar\b", r"\babordar\b", r"\bfomentar\b", r"\bgarantizar\b",
    ]

    GERUND_CLOSERS = [
        r",\s*(?:ganando|rompiendo|consolidando|demostrando|destacando|permitiendo|garantizando|fomentando|impulsando|logrando|facilitando|asegurando|promoviendo|estableciendo|sentando|haciendo|convirtiendo|convirtiéndose|eliminando|completando|marcando|dejando|alcanzando|superando|obteniendo|generando|creando)\b",
    ]

    ENGLISH_SYNTACTIC_CALQUES = TextPostProcessor.ENGLISH_SYNTACTIC_CALQUES
    AI_STATISTICAL_TRIGRAMS = TextPostProcessor.AI_STATISTICAL_TRIGRAMS

    LOGICAL_CONNECTORS = (
        "sin embargo",
        "además",
        "por eso",
        "por lo tanto",
        "no obstante",
        "asimismo",
        "aunque",
        "mientras tanto",
        "por otro lado",
    )

    PREDICTABLE_TOKENS = {
        "importante", "además", "asimismo", "conclusión", "fundamental", "crucial", "integral",
        "desarrollo", "proceso", "sistema", "sistemas", "manera", "forma", "través", "permite",
        "garantiza", "contexto", "impacto", "objetivo", "resultados", "eficiente", "eficaz",
        "significativo", "esencial", "diversos", "diferentes", "actualmente", "modernas",
        "disponibles", "implementación", "adopción", "optimizar", "herramientas", "tecnológico",
        "futuro", "beneficios", "enfoque", "análisis", "relación", "atemporal", "revolucionario",
        "trascendental", "intrincada", "finalmente", "igualmente",
    }

    # Precompilación única de expresiones regulares al cargar la clase (Optimización de rendimiento)
    _COMPILED_HIGH_SEVERITY = [
        (re.compile(p, flags=re.IGNORECASE), p.replace(r"\b", "").strip())
        for p in HIGH_SEVERITY_PATTERNS
    ]
    _COMPILED_MEDIUM_ROBOTIC = [
        (re.compile(p, flags=re.IGNORECASE), p.replace(r"\b", "").strip())
        for p in MEDIUM_SEVERITY_ROBOTIC
    ]
    _COMPILED_GERUND_CLOSERS = [re.compile(p, flags=re.IGNORECASE) for p in GERUND_CLOSERS]
    _COMPILED_LOGICAL_CONNECTORS = [
        (re.compile(rf"(?<!\w){re.escape(conn)}(?!\w)", flags=re.IGNORECASE), conn)
        for conn in LOGICAL_CONNECTORS
    ]
    _COMPILED_AI_TRIGRAMS = [
        (re.compile(rf"(?<!\w){re.escape(trig)}(?!\w)", flags=re.IGNORECASE), trig)
        for trig in AI_STATISTICAL_TRIGRAMS
    ]
    _LAYER3_REGEX_CACHE: dict[str, re.Pattern] = {}

    @classmethod
    def split_sentences(cls, text: str) -> list[str]:
        cleaned = re.sub(r"[ \t]+", " ", (text or "").strip())
        if not cleaned:
            return []
        raw = re.split(r"(?<=[.!?])\s+", cleaned)
        return [s.strip() for s in raw if s.strip()]

    @classmethod
    def calculate_mattr(cls, words_list: list[str], window_size: int = 25) -> float:
        """
        Punto 9 — Riqueza léxica por ventana móvil (MATTR):
        Calcula el Moving-Average Type-Token Ratio con ventanas móviles de 25 palabras
        para medir la repetición real de vocabulario sin sesgo por longitud del documento.
        """
        if not words_list:
            return 1.0
        n = len(words_list)
        w = max(5, int(window_size))
        if n <= w:
            return round(len(set(words_list)) / float(max(1, n)), 3)
        ratios = []
        for i in range(n - w + 1):
            win = words_list[i:i + w]
            ratios.append(len(set(win)) / float(w))
        return round(sum(ratios) / float(len(ratios)), 3)

    @classmethod
    def calculate_cross_perplexity_binoculars(cls, text: str) -> dict:
        """
        Punto 8 — Perplejidad cruzada simplificada (estilo Binoculars):
        Compara la predictibilidad de la candidata bajo una distribución pequeña tipo `qwen2.5:1.5b`
        (tokens frecuentes y colisiones cortas) frente a una distribución más rica tipo `qwen2.5:3b`
        (transiciones de segundo orden y variación morfológica).
        Si la razón B = H_1.5b / H_3b cae por debajo de 0.86, el texto es demasiado predecible.
        """
        t_low = (text or "").lower()
        words = re.findall(r"\b[a-záéíóúüñ0-9]+\b", t_low)
        if len(words) < 6:
            return {"ratio": 1.02, "binoculars_ratio": 1.02, "predictable_alert": False, "status": "Normal (B=1.02)"}

        # Estimador rápido de sorpresa léxica 1.5b vs sorpresa contextual 3b
        n_w = len(words)
        pred_15b = sum(1 for w in words if w in cls.PREDICTABLE_TOKENS or len(w) <= 3)
        for trig in getattr(TextPostProcessor, "AI_STATISTICAL_TRIGRAMS", ()):
            if trig in t_low:
                pred_15b += 3
        for pat_rx, _ in cls._COMPILED_HIGH_SEVERITY[:12]:
            if pat_rx.search(t_low):
                pred_15b += 3
        h_15b = max(1.2, 4.8 - min(3.2, (pred_15b / float(n_w)) * 2.6))

        bigrams = [(words[i], words[i + 1]) for i in range(n_w - 1)]
        unique_bi_ratio = len(set(bigrams)) / float(max(1, len(bigrams)))
        h_3b = max(1.2, 3.6 + unique_bi_ratio * 1.1)

        b_ratio = round(h_15b / float(h_3b), 3)
        too_predictable = b_ratio < 0.84 and n_w >= 18
        status = (
            f"Predecible Binoculars (B={b_ratio:.2f} < 0.84)"
            if too_predictable
            else f"Natural Binoculars (B={b_ratio:.2f})"
        )
        return {
            "ratio": b_ratio,
            "binoculars_ratio": b_ratio,
            "h_1_5b": round(h_15b, 2),
            "h_3b": round(h_3b, 2),
            "predictable_alert": too_predictable,
            "status": status,
        }

    @classmethod
    def score_individual_paragraphs(
        cls,
        text: str,
        reference_original: str | None = None,
        per_paragraph_veto_threshold: float = 68.0,
    ) -> list[dict]:
        """
        Punto 3 y 4.a: Puntúa cada párrafo del documento por separado y devuelve
        su índice, extracto, porcentaje de IA, porcentaje de Humanidad, estado de veto
        y si supera el techo estricto de 45% IA (`above_45_ceiling`).
        """
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", (text or "").strip()) if p.strip()]
        if not paragraphs:
            paragraphs = [text.strip()] if text and text.strip() else [""]

        ref_paragraphs = (
            [p.strip() for p in re.split(r"\n\s*\n+", (reference_original or "").strip()) if p.strip()]
            if reference_original and reference_original.strip()
            else []
        )

        paragraph_scores: list[dict] = []
        for p_idx, para in enumerate(paragraphs):
            w_cnt = len(para.split())
            ref_p = ref_paragraphs[p_idx] if p_idx < len(ref_paragraphs) else None
            p_audit = cls.audit_text(para, reference_original=ref_p)
            p_ai = round(float(p_audit.get("ai_probability", 35.0)), 1)
            p_hum = round(float(p_audit.get("human_probability", 65.0)), 1)
            p_unc = round(float(p_audit.get("uncertain_probability", 0.0)), 1)
            p_l3 = int(p_audit.get("layer3_compound_patterns", {}).get("matches_count", 0))
            is_short = w_cnt < 8
            p_vetoed = (not is_short) and (p_ai >= float(per_paragraph_veto_threshold))
            above_45 = p_ai > 45.0

            paragraph_scores.append({
                "idx": p_idx,
                "paragraph_index": p_idx,
                "text_snippet": para[:75],
                "full_paragraph": para,
                "word_count": w_cnt,
                "ai_probability": p_ai,
                "human_probability": p_hum,
                "uncertain_probability": p_unc,
                "layer3_matches": p_l3,
                "detected_patterns": p_audit.get("detected_patterns", [])[:5],
                "hard_validation_failures": p_audit.get("hard_validation_failures", [])[:5],
                "sentence_audits": p_audit.get("sentence_audits", []),
                "vetoed": p_vetoed,
                "above_45_ceiling": above_45,
                "skipped_short": is_short,
                "copy_similarity_pct": round(float(p_audit.get("copy_similarity_pct", 0.0)), 1),
                "copy_risk_alert": bool(p_audit.get("copy_risk_alert", False)),
                "extreme_copy_literal": bool(p_audit.get("extreme_copy_literal", False)),
            })

        return paragraph_scores

    @classmethod
    def audit_paragraphs_with_veto(
        cls,
        text: str,
        reference_original: str | None = None,
        per_paragraph_veto_threshold: float = 68.0,
    ) -> dict:
        """
        Bloque 1 (Punto 1) + Punto 2 y 4.b — Techo Estricto <= 45% IA, Promedio Global Realista con MAD,
        Alineación Promedio vs. Global (diferencia máxima <= 10 puntos) y Veto por Párrafo:
        - Calcula:
            * promedio = sum(scores) / n
            * mad = sum(abs(x - promedio) for x in scores) / n
            * ai_global_realista = min(99.6, promedio + (0.6 * mad))
        - Valida que la diferencia entre `promedio` y `ai_global_realista` sea <= 10.0 puntos.
          Si un párrafo disparado rompe esa relación o supera 45.0% IA, se marca en
          `paragraphs_needing_correction` con su fallo exacto para el bucle de corrección.
        - El Juez Interno NUNCA aprueba un texto con `ai_global_realista > 45.0%` o con algún
          párrafo por encima de `45.0%` IA.
        """
        global_audit = cls.audit_text(text, reference_original=reference_original)
        paragraph_scores = cls.score_individual_paragraphs(
            text=text,
            reference_original=reference_original,
            per_paragraph_veto_threshold=per_paragraph_veto_threshold,
        )

        if paragraph_scores:
            scores = [float(ps.get("ai_probability", 35.0)) for ps in paragraph_scores]
            weights = [max(1, int(ps.get("word_count", 1))) for ps in paragraph_scores]
            promedio = sum(s * w for s, w in zip(scores, weights)) / float(max(1, sum(weights)))
        else:
            scores = [float(global_audit.get("ai_probability", 35.0))]
            promedio = scores[0]
        n_paras = max(1, len(scores))
        mad = sum(abs(x - promedio) for x in scores) / float(n_paras)
        ai_global_realista = min(99.6, promedio + (0.15 * mad))

        # Si el audit global detectó penalizaciones globales entre párrafos (voz o estructura consecutiva),
        # asegurar que ai_global_realista refleje al menos ese piso si supera al promedio+MAD
        cross_para_pen = (
            float(global_audit.get("voice_consistency", {}).get("humanity_penalty", 0.0))
            + float(global_audit.get("consecutive_structure_check", {}).get("humanity_penalty", 0.0))
        )
        if cross_para_pen > 0:
            ai_global_realista = min(99.6, ai_global_realista + (cross_para_pen * 0.5))

        avg_global_diff = round(abs(ai_global_realista - promedio), 1)
        dispersion_exceeded = avg_global_diff > 10.0

        total_paragraphs = len(paragraph_scores) if paragraph_scores else 1
        review_thr = float(per_paragraph_veto_threshold)
        paragraphs_needing_review = sum(
            1 for ps in paragraph_scores if float(ps.get("ai_probability", 0.0)) > review_thr
        )
        if paragraphs_needing_review == 1:
            review_notice = f"1 de {total_paragraphs} párrafos requiere retoque"
        elif paragraphs_needing_review > 1:
            review_notice = f"{paragraphs_needing_review} de {total_paragraphs} párrafos requieren retoque"
        else:
            review_notice = ""

        copy_alert_paras = [int(ps["idx"]) + 1 for ps in paragraph_scores if ps.get("copy_risk_alert", False)]
        copy_notice = (
            f"Alta similitud al original en {', '.join(f'P{i}' for i in copy_alert_paras)}"
            if copy_alert_paras
            else ""
        )
        global_copy_sim = round(
            sum(float(ps.get("copy_similarity_pct", 0.0)) for ps in paragraph_scores) / float(max(1, len(paragraph_scores))),
            1,
        ) if paragraph_scores else round(float(global_audit.get("copy_similarity_pct", 0.0)), 1)

        # Ajustar human_probability y uncertain_probability de forma consistente con ai_global_realista
        raw_unc = float(global_audit.get("uncertain_probability", 8.0))
        remaining_for_hum_unc = max(0.0, 100.0 - ai_global_realista)
        unc_realista = min(remaining_for_hum_unc * 0.35, raw_unc)
        hum_realista = max(0.0, 100.0 - ai_global_realista - unc_realista)

        global_audit["weighted_average_ai"] = round(promedio, 1)
        global_audit["simple_average_ai"] = round(promedio, 1)
        global_audit["mad_ai"] = round(mad, 1)
        global_audit["ai_global_realista"] = round(ai_global_realista, 1)
        global_audit["avg_global_diff"] = avg_global_diff
        global_audit["dispersion_exceeded"] = dispersion_exceeded
        global_audit["paragraphs_needing_review"] = paragraphs_needing_review
        global_audit["total_paragraphs"] = total_paragraphs
        global_audit["review_notice"] = review_notice
        global_audit["copy_similarity_pct"] = global_copy_sim
        global_audit["copy_risk_alert"] = len(copy_alert_paras) > 0
        global_audit["copy_notice"] = copy_notice
        global_audit["ai_probability"] = round(ai_global_realista, 1)
        global_audit["uncertain_probability"] = round(unc_realista, 1)
        global_audit["human_probability"] = round(hum_realista, 1)
        global_audit["puntaje_despues_penalizacion"] = round(hum_realista, 1)

        mad_summary = (
            f"Promedio ponderado: {promedio:.1f}% IA • MAD: ±{mad:.1f}% (×0.15) → Global Realista: {ai_global_realista:.1f}% IA"
        )
        global_audit["judge_mad_summary"] = mad_summary

        vetoed = False
        veto_paragraph_index = None
        veto_ai_score = 0.0
        vetoed_paragraphs_list = []
        paragraphs_above_45 = []
        paragraphs_needing_correction: list[dict] = []

        for ps in paragraph_scores:
            p_idx = int(ps["idx"])
            p_ai = float(ps["ai_probability"])
            p_l3 = int(ps.get("layer3_matches", 0))
            if ps.get("vetoed", False):
                vetoed_paragraphs_list.append(ps)
                if not vetoed:
                    vetoed = True
                    veto_paragraph_index = p_idx
                    veto_ai_score = p_ai

            if p_ai > 45.0:
                paragraphs_above_45.append(p_idx)

            breaks_dispersion = dispersion_exceeded and (p_ai > promedio + 10.0)
            if p_ai > 45.0 or ps.get("vetoed", False) or p_l3 > 0 or breaks_dispersion:
                reasons_p = list(ps.get("detected_patterns") or ps.get("hard_validation_failures") or [])
                if breaks_dispersion:
                    reasons_p.insert(0, f"Párrafo disparado rompe alineación Promedio vs Global ({p_ai:.1f}% IA vs prom {promedio:.1f}%)")
                if not reasons_p:
                    reasons_p = [f"Puntaje del párrafo ({p_ai:.1f}% IA) supera el techo estricto de 45.0% IA"]
                paragraphs_needing_correction.append({
                    "idx": p_idx,
                    "ai_probability": p_ai,
                    "reasons": reasons_p[:4],
                })

        strict_ceiling = 45.0
        approved_under_45 = (
            ai_global_realista <= strict_ceiling
            and len(paragraphs_above_45) == 0
            and not vetoed
            and not dispersion_exceeded
        )

        if vetoed:
            veto_msg = (
                f"VETO POR PÁRRAFO #{veto_paragraph_index + 1} "
                f"({veto_ai_score:.1f}% IA ≥ {per_paragraph_veto_threshold:.0f}% umbral individual)"
            )
            global_audit["verdict"] = f"RECHAZADO — {veto_msg} | {mad_summary}"
            global_audit["hard_validation_failures"] = (
                [veto_msg] + global_audit.get("hard_validation_failures", [])
            )
            if veto_msg not in global_audit.get("detected_patterns", []):
                global_audit["detected_patterns"] = [veto_msg] + global_audit.get("detected_patterns", [])
        elif not approved_under_45:
            ceil_msg = (
                f"RECHAZADO POR TECHO ESTRICTO ≤45% IA "
                f"(Global: {ai_global_realista:.1f}% IA • Párrafos >45%: {[i+1 for i in paragraphs_above_45]})"
            )
            global_audit["verdict"] = f"{ceil_msg} | {mad_summary}"
        else:
            global_audit["verdict"] = (
                f"APROBADO ({hum_realista:.1f}% Humano • {ai_global_realista:.1f}% IA ≤ 45% techo estricto) | {mad_summary}"
            )

        return {
            **global_audit,
            "paragraph_scores": paragraph_scores,
            "simple_average_ai": round(promedio, 1),
            "mad_ai": round(mad, 1),
            "ai_global_realista": round(ai_global_realista, 1),
            "avg_global_diff": avg_global_diff,
            "avg_global_aligned": not dispersion_exceeded,
            "dispersion_exceeded": dispersion_exceeded,
            "paragraphs_above_45": paragraphs_above_45,
            "paragraphs_needing_correction": paragraphs_needing_correction,
            "approved_under_45": approved_under_45,
            "judge_mad_summary": mad_summary,
            "vetoed": vetoed,
            "paragraph_veto_triggered": vetoed,
            "vetoed_paragraphs": vetoed_paragraphs_list,
            "veto_paragraph_index": veto_paragraph_index,
            "veto_ai_score": round(veto_ai_score, 1),
            "per_paragraph_veto_threshold": per_paragraph_veto_threshold,
        }

    @classmethod
    def check_voice_consistency(cls, text: str) -> dict:
        """
        Punto 6.a: Detecta inconsistencia de voz entre párrafos.
        Compara formalidad léxica y longitud media de oración entre el primer
        y último párrafo. Si la diferencia es mayor al umbral, el texto suena
        como escrito por dos personas distintas (señal fuerte de IA).
        """
        FORMAL_MARKERS = {
            "asimismo", "no obstante", "por consiguiente", "en consecuencia",
            "dado que", "puesto que", "respecto a", "en relación con",
            "cabe precisar", "mediante", "por ende", "sin embargo",
            "cabe destacar", "en este contexto", "resulta fundamental",
        }
        INFORMAL_MARKERS = {
            "la verdad", "o sea", "básicamente", "al final", "creo que",
            "pienso que", "para mí", "digamos", "bueno", "claro", "obvio",
            "fíjate", "mira", "acabo de", "sí acabo",
        }

        paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", (text or "").strip()) if p.strip()]
        if len(paragraphs) < 2:
            return {
                "consistent": True,
                "formality_delta": 0.0,
                "length_delta": 0.0,
                "humanity_penalty": 0.0,
                "details": "Un solo párrafo — sin comparación posible.",
                "reason": "Un solo párrafo — sin comparación posible.",
            }

        def _para_stats(para: str) -> dict:
            words = re.findall(r"\b[\wáéíóúüñÁÉÍÓÚÜÑ]+\b", para.lower())
            sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", para.strip()) if s.strip()]
            avg_len = sum(len(s.split()) for s in sents) / max(1, len(sents))
            formal_hits = sum(1 for m in FORMAL_MARKERS if m in para.lower())
            informal_hits = sum(1 for m in INFORMAL_MARKERS if m in para.lower())
            total = max(1, formal_hits + informal_hits)
            formality_score = formal_hits / total
            return {
                "avg_sent_len": avg_len,
                "formality_score": formality_score,
                "formal_hits": formal_hits,
                "informal_hits": informal_hits,
                "word_count": len(words),
            }

        first_stats = _para_stats(paragraphs[0])
        last_stats = _para_stats(paragraphs[-1])

        formality_delta = abs(first_stats["formality_score"] - last_stats["formality_score"])
        length_delta = abs(first_stats["avg_sent_len"] - last_stats["avg_sent_len"])

        inconsistent = formality_delta > 0.45 or length_delta > 10.0

        details = ""
        voice_penalty = 0.0
        if inconsistent:
            voice_penalty = round(min(18.0, 8.0 + formality_delta * 15.0 + length_delta * 0.4), 1)
            details = (
                f"Inconsistencia de voz detectada entre párrafo #1 y #{len(paragraphs)}: "
                f"Δ Formalidad={formality_delta:.2f} (umbral 0.45), "
                f"Δ Longitud media oración={length_delta:.1f} palabras (umbral 10)."
            )

        return {
            "consistent": not inconsistent,
            "formality_delta": round(formality_delta, 3),
            "length_delta": round(length_delta, 1),
            "humanity_penalty": voice_penalty,
            "first_para_stats": first_stats,
            "last_para_stats": last_stats,
            "paragraph_count": len(paragraphs),
            "details": details,
            "reason": details,
        }

    @classmethod
    def _classify_opening_syntactic_signature(cls, paragraph: str) -> dict:
        """
        Extrae la firma sintáctica de arranque de un párrafo:
        - Las primeras 2 y 3 palabras normalizadas.
        - La categoría gramatical de apertura (ej. 'CONECTOR_COMA', 'PREP_ART_SUST',
          'DEMOSTRATIVO_SUST', 'ART_DEF_SUST', 'ADV_MENTE', 'GERUNDIO_INICIAL').
        """
        clean_p = (paragraph or "").strip()
        words = re.findall(r"\b[\wáéíóúüñÁÉÍÓÚÜÑ]+\b", clean_p.lower())
        if not words:
            return {"first_2": "", "first_3": "", "pattern_tag": "VACIO", "opening_snippet": ""}

        first_1 = words[0]
        first_2 = " ".join(words[:2])
        first_3 = " ".join(words[:3])
        opening_snippet = " ".join(words[:4])

        articles_def = {"el", "la", "los", "las"}
        articles_indef = {"un", "una", "unos", "unas"}
        prepositions = {"en", "con", "por", "para", "desde", "durante", "mediante", "bajo", "sobre", "ante", "tras", "según"}
        demonstratives = {"este", "esta", "estos", "estas", "ese", "esa", "esos", "esas", "aquel", "aquella"}
        connectors = {"además", "asimismo", "sin", "no", "por", "en", "de", "al", "cuando", "mientras", "aunque", "actualmente", "hoy"}

        first_clause = clean_p.split(",")[0].strip().lower()
        has_early_comma = ("," in clean_p[:45]) and (len(first_clause.split()) <= 4)

        pattern_tag = "OTRO"
        if first_1.endswith(("ando", "iendo", "yendo")) and len(first_1) >= 5:
            pattern_tag = "GERUNDIO_INICIAL"
        elif first_1.endswith("mente") and len(first_1) >= 7:
            pattern_tag = "ADVERBIO_MENTE_INICIAL"
        elif has_early_comma and first_1 in connectors:
            pattern_tag = f"CONECTOR_COMA:{first_1}"
        elif len(words) >= 3 and first_1 in prepositions and (words[1] in articles_def or words[1] in articles_indef or words[1] in demonstratives):
            pattern_tag = f"PREP_DET_SUST:{first_1}_{words[1]}"
        elif len(words) >= 2 and first_1 in demonstratives:
            pattern_tag = "DEMOSTRATIVO_SUST"
        elif len(words) >= 2 and first_1 in articles_def:
            pattern_tag = "ART_DEFINIDO_SUST"

        return {
            "first_1": first_1,
            "first_2": first_2,
            "first_3": first_3,
            "pattern_tag": pattern_tag,
            "opening_snippet": opening_snippet,
        }

    @classmethod
    def check_consecutive_paragraph_structure(cls, text: str) -> dict:
        """
        Punto 6.b: Detecta si 2 o más párrafos consecutivos abren con la misma estructura
        sintáctica inicial (mismas 2–3 palabras iniciales o patrón gramatical idéntico).
        Si ocurre, resta de -8 a -12 puntos al puntaje de humanidad (-10 pts por par consecutivo).
        """
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", (text or "").strip()) if p.strip()]
        if len(paragraphs) < 2:
            return {
                "consistent": True,
                "repeated_pairs": [],
                "humanity_penalty": 0.0,
                "reason": "Menos de 2 párrafos.",
            }

        signatures = [cls._classify_opening_syntactic_signature(p) for p in paragraphs]
        repeated_pairs = []
        total_penalty = 0.0

        for idx in range(len(paragraphs) - 1):
            s1 = signatures[idx]
            s2 = signatures[idx + 1]
            match_reason = None
            pair_pen = 0.0

            if s1["first_3"] and len(s1["first_3"].split()) >= 3 and s1["first_3"] == s2["first_3"]:
                match_reason = f"Mismas 3 palabras iniciales («{s1['first_3']}...»)"
                pair_pen = 12.0
            elif s1["first_2"] and len(s1["first_2"].split()) >= 2 and s1["first_2"] == s2["first_2"]:
                match_reason = f"Mismas 2 palabras iniciales («{s1['first_2']}...»)"
                pair_pen = 10.0
            elif (
                s1["pattern_tag"] != "OTRO"
                and s1["pattern_tag"] != "VACIO"
                and s1["pattern_tag"] == s2["pattern_tag"]
                and (
                    s1["first_1"] == s2["first_1"]
                    or s1["pattern_tag"].startswith(("CONECTOR_COMA", "PREP_DET_SUST", "DEMOSTRATIVO_SUST", "GERUNDIO_INICIAL", "ADVERBIO_MENTE_INICIAL"))
                )
            ):
                match_reason = (
                    f"Misma estructura sintáctica inicial [{s1['pattern_tag']}] "
                    f"(«{s1['opening_snippet']}...» / «{s2['opening_snippet']}...»)"
                )
                pair_pen = 9.0

            if match_reason:
                total_penalty += pair_pen
                repeated_pairs.append({
                    "paragraph_indices": [idx, idx + 1],
                    "paragraphs_human": f"#{idx + 1} y #{idx + 2}",
                    "reason": match_reason,
                    "penalty": pair_pen,
                })

        total_penalty = round(min(24.0, total_penalty), 1)
        reason_str = ""
        if repeated_pairs:
            joined = "; ".join(f"Párrafos {rp['paragraphs_human']}: {rp['reason']}" for rp in repeated_pairs)
            reason_str = f"Estructura inicial repetida en párrafos consecutivos (-{total_penalty:.0f} pts Humanidad): {joined}"

        return {
            "consistent": len(repeated_pairs) == 0,
            "repeated_pairs": repeated_pairs,
            "humanity_penalty": total_penalty,
            "reason": reason_str,
        }

    @classmethod
    def evaluate_layer3_compound_patterns(cls, text: str) -> dict:
        """
        Módulo 2 y 3 — Juez Interno Capa 3 (Patrones Sintácticos Compuestos — Penalización Dura):
        Lee las 3 familias sincronizadas desde `config/patrones_ia.json`.
        """
        if not text or not text.strip():
            return {
                "matches": [],
                "matches_count": 0,
                "total_humanity_penalty": 0.0,
                "families_triggered": [],
            }

        cfg = LearningManager.load_compound_ai_patterns()
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", text.strip()) if p.strip()]
        if not paragraphs:
            paragraphs = [text.strip()]

        matches = []
        families_set = []
        total_penalty = 0.0

        for p_idx, para_text in enumerate(paragraphs):
            p_num = p_idx + 1
            for fam in cfg.get("families", []):
                fam_code = fam.get("family_code", "Familia")
                fam_name = fam.get("name", "")
                default_pen = float(fam.get("humanity_penalty", 14.0))
                for pat_obj in fam.get("patterns", []):
                    pat_id = pat_obj.get("id", "pat")
                    pat_label = pat_obj.get("label", f"{fam_code}: {pat_id}")
                    pat_regex = pat_obj.get("regex", "")
                    pen_val = float(pat_obj.get("penalty", default_pen))
                    pen_val = max(10.0, min(15.0, pen_val))
                    if not pat_regex:
                        continue
                    try:
                        compiled_l3 = cls._LAYER3_REGEX_CACHE.get(pat_regex)
                        if compiled_l3 is None:
                            compiled_l3 = re.compile(pat_regex, flags=re.IGNORECASE)
                            cls._LAYER3_REGEX_CACHE[pat_regex] = compiled_l3
                        for m in compiled_l3.finditer(para_text):
                            snippet = re.sub(r"\s+", " ", m.group(0)).strip()
                            matches.append({
                                "family_code": fam_code,
                                "family_name": fam_name,
                                "pattern_id": pat_id,
                                "label": pat_label,
                                "matched_text": snippet[:110],
                                "humanity_penalty": pen_val,
                                "paragraph_number": p_num,
                            })
                            total_penalty += pen_val
                            if fam_code not in families_set:
                                families_set.append(fam_code)
                    except Exception:
                        pass

        return {
            "matches": matches,
            "matches_count": len(matches),
            "total_humanity_penalty": round(total_penalty, 1),
            "families_triggered": families_set,
        }

    @classmethod
    def audit_text(
        cls,
        text: str,
        reference_original: str | None = None,
        modality: str | None = None,
        postprocess_meta: dict | None = None,
    ) -> dict:
        if not text or not text.strip():
            return {
                "perplexity": 0.0,
                "burstiness": 0.0,
                "shannon_entropy": 0.0,
                "gltr_top10_ratio": 0.0,
                "watermark_z_score": 0.0,
                "human_probability": 100.0,
                "uncertain_probability": 0.0,
                "ai_probability": 0.0,
                "verdict": "SIN CONTENIDO",
                "sentence_count": 0,
                "word_count": 0,
                "detected_patterns": [],
                "sentence_lengths": [],
                "sentence_audits": [],
                "problematic_indices": [],
                "hard_validation_failures": [],
                "voice_consistency": {"consistent": True, "humanity_penalty": 0.0, "details": "", "reason": ""},
                "consecutive_structure_check": {"consistent": True, "repeated_pairs": [], "humanity_penalty": 0.0, "reason": ""},
                "grammatical_person_lock": {"violated": False, "leaked_markers": [], "penalty": 0.0, "reason": ""},
            }

        sentences = cls.split_sentences(text)
        words_raw = re.findall(r"\b[\wáéíóúüñÁÉÍÓÚÜÑ']+\b", text.lower())
        total_words = len(words_raw)
        if total_words < 3:
            return {
                "perplexity": 18.0,
                "burstiness": 0.0,
                "shannon_entropy": 1.5,
                "gltr_top10_ratio": 70.0,
                "watermark_z_score": 0.0,
                "human_probability": 35.0,
                "uncertain_probability": 20.0,
                "ai_probability": 45.0,
                "verdict": "TEXTO MUY CORTO",
                "sentence_count": len(sentences),
                "word_count": total_words,
                "detected_patterns": ["Texto insuficiente (< 3 palabras)"],
                "sentence_lengths": [total_words],
                "sentence_audits": [],
                "problematic_indices": [0],
                "hard_validation_failures": ["Texto insuficiente"],
                "voice_consistency": {"consistent": True, "humanity_penalty": 0.0, "details": "", "reason": ""},
                "consecutive_structure_check": {"consistent": True, "repeated_pairs": [], "humanity_penalty": 0.0, "reason": ""},
                "grammatical_person_lock": {"violated": False, "leaked_markers": [], "penalty": 0.0, "reason": ""},
            }

        learning_state = LearningManager.load_data()
        learned_banned = learning_state.get("banned_custom_phrases", [])
        # Punto 14: Usar perfil de calibración del detector externo activo si existe
        active_det = str(learning_state.get("active_detector_profile", "ZeroGPT"))
        det_profiles = learning_state.get("detector_calibration_profiles", {})
        det_prof_obj = det_profiles.get(active_det, {}) if isinstance(det_profiles, dict) else {}
        calibration_bias = float(
            det_prof_obj.get(
                "detector_calibration_bias",
                learning_state.get("learned_parameters", {}).get("detector_calibration_bias", 10.0),
            )
        )
        uncertain_bias = float(
            det_prof_obj.get(
                "uncertain_calibration_bias",
                learning_state.get("learned_parameters", {}).get("uncertain_calibration_bias", 8.0),
            )
        )

        sent_lengths = [max(1, len(s.split())) for s in sentences]
        arr_lens = np.array(sent_lengths, dtype=np.float64)

        if len(arr_lens) >= 2:
            mean_len = float(np.mean(arr_lens))
            std_len = float(np.std(arr_lens, ddof=1))
            burstiness = std_len / mean_len if mean_len > 0 else 0.0
        else:
            burstiness = 0.05

        sentence_audits = []
        problematic_indices = []
        detected_patterns = []
        hard_validation_failures = []
        total_high_hits = 0
        total_med_hits = 0
        total_gerund_hits = 0
        total_calque_trigram_hits = 0

        starters_seen = []
        for idx, s in enumerate(sentences):
            s_low = s.lower()
            s_words = re.findall(r"\b[\wáéíóúüñÁÉÍÓÚÜÑ']+\b", s_low)
            w_len = len(s_words)
            s_score = 3.0
            s_reasons = []

            # 1. Validar gerundio inicial (-ando / -iendo) en cada oración (Punto 4.1)
            is_ger, ger_w = TextPostProcessor.starts_with_gerund(s)
            if is_ger:
                total_gerund_hits += 1
                s_score += 38.0
                msg_g = f"Gerundio inicial prohibido («{ger_w}»)"
                s_reasons.append(msg_g)
                detected_patterns.append(f"Oración #{idx+1}: {msg_g}")
                hard_validation_failures.append(msg_g)

            # 2. Validar muletillas aprendidas y calcos/alucinaciones (sin bloquear sustantivos temáticos válidos)
            for custom_b in learned_banned:
                if custom_b and len(custom_b) >= 3:
                    if custom_b.lower() in LearningManager.COMMON_THEMATIC_NOUNS_WHITELIST:
                        continue
                    if re.search(rf"(?<!\w){re.escape(custom_b.lower())}(?!\w)", s_low):
                        total_high_hits += 1
                        s_score += 34.0
                        msg_b = f"Muletilla prohibida («{custom_b}»)"
                        s_reasons.append(msg_b)
                        detected_patterns.append(f"Oración #{idx+1}: {msg_b}")
                        hard_validation_failures.append(msg_b)

            for calque_rx in TextPostProcessor._COMPILED_NONSENSE[:12]:
                m_c = calque_rx.search(s_low)
                if m_c:
                    total_high_hits += 1
                    s_score += 38.0
                    msg_calq = f"Calco o palabra inválida («{m_c.group(0)}»)"
                    s_reasons.append(msg_calq)
                    detected_patterns.append(f"Oración #{idx+1}: {msg_calq}")
                    if msg_calq not in hard_validation_failures:
                        hard_validation_failures.append(msg_calq)

            # Punto 10: Detector de calcos sintácticos del inglés y trigramas estadísticos de IA (precompilados)
            for calq_rx, calq_lbl in TextPostProcessor._COMPILED_ENGLISH_CALQUES:
                if calq_rx.search(s_low):
                    total_calque_trigram_hits += 1
                    total_high_hits += 1
                    s_score += 32.0
                    msg_ec = f"Calco sintáctico del inglés («{calq_lbl}»)"
                    s_reasons.append(msg_ec)
                    detected_patterns.append(f"Oración #{idx+1}: {msg_ec}")
                    hard_validation_failures.append(msg_ec)

            for trig_rx, trig in cls._COMPILED_AI_TRIGRAMS:
                if trig_rx.search(s_low):
                    total_calque_trigram_hits += 1
                    total_med_hits += 1
                    s_score += 24.0
                    msg_tr = f"Trigrama estadístico de IA («{trig}»)"
                    s_reasons.append(msg_tr)
                    detected_patterns.append(f"Oración #{idx+1}: {msg_tr}")

            for filler_ph in TextPostProcessor.BANNED_INJECTED_FILLERS:
                if filler_ph in s_low:
                    total_high_hits += 1
                    s_score += 45.0
                    msg_fil = f"Frase prefabricada prohibida («{filler_ph}»)"
                    s_reasons.append(msg_fil)
                    detected_patterns.append(f"Oración #{idx+1}: {msg_fil}")
                    hard_validation_failures.append(msg_fil)

            # 3. Patrones de alta severidad de IA (precompilados)
            for pat_rx, lbl in cls._COMPILED_HIGH_SEVERITY:
                m = pat_rx.findall(s_low)
                if m:
                    total_high_hits += len(m)
                    s_score += 36.0 * len(m)
                    s_reasons.append(f"Patrón IA («{lbl}»)")
                    detected_patterns.append(f"Oración #{idx+1}: Patrón IA «{lbl}»")

            # 4. Patrones de severidad media / giros robóticos (precompilados)
            for pat_rx, lbl in cls._COMPILED_MEDIUM_ROBOTIC:
                m = pat_rx.findall(s_low)
                if m:
                    total_med_hits += len(m)
                    s_score += 22.0 * len(m)
                    s_reasons.append(f"Giro robótico («{lbl}»)")
                    detected_patterns.append(f"Oración #{idx+1}: Giro robótico «{lbl}»")

            # 5. Gerundios de cola (', estableciendo...', ', haciendo que...', ', sentando...')
            for g_rx in cls._COMPILED_GERUND_CLOSERS:
                m_g = g_rx.findall(s_low)
                if m_g:
                    total_gerund_hits += len(m_g)
                    s_score += 30.0 * len(m_g)
                    s_reasons.append(f"Gerundio de cola IA ({m_g[0].strip(', ')})")
                    detected_patterns.append(f"Oración #{idx+1}: Gerundio de cola «{m_g[0].strip(', ')}»")
                    hard_validation_failures.append(f"Gerundio de cola ({m_g[0].strip(', ')})")

            # 6. Longitudes uniformes entre oraciones consecutivas
            if idx > 0:
                prev_len = sent_lengths[idx - 1]
                has_nearby_short = (
                    (idx >= 2 and sent_lengths[idx - 2] <= 8)
                    or (idx + 1 < len(sent_lengths) and sent_lengths[idx + 1] <= 8)
                )
                if 14 <= w_len <= 34 and 14 <= prev_len <= 34 and abs(w_len - prev_len) <= 4 and not has_nearby_short:
                    s_score += 24.0
                    s_reasons.append(f"Longitud uniforme con oración previa ({prev_len} y {w_len} pal.)")

            first_token = s_words[0] if s_words else ""
            if idx > 0 and first_token and first_token in starters_seen[-2:]:
                s_score += 15.0
                s_reasons.append(f"Inicio repetitivo («{first_token.capitalize()}...»)")
            starters_seen.append(first_token)

            pred_in_s = sum(1 for w in s_words if w in cls.PREDICTABLE_TOKENS)
            if w_len >= 15 and pred_in_s >= 2:
                s_score += 18.0
                s_reasons.append("Densidad léxica predecible de IA")

            if 3 <= w_len <= 8 and s_score <= 7.0:
                s_score = max(1.5, s_score - 1.5)

            s_score = float(np.clip(s_score, 1.5, 99.0))
            sentence_audits.append({
                "index": idx,
                "text": s,
                "word_count": w_len,
                "ai_score": round(s_score, 1),
                "reasons": s_reasons,
            })

            if s_score > 9.0:
                problematic_indices.append(idx)

        # --- VALIDACIONES ESTRICTAS POR PÁRRAFO EN PYTHON (Punto 4.2, 4.3, Punto 7 y Punto 9) ---
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", text.strip()) if p.strip()]
        rhythm_penalty = 0.0
        saturation_penalty = 0.0
        connector_density_penalty = 0.0
        hamburger_penalty = 0.0
        connector_density_details = []

        for p_i, para_str in enumerate(paragraphs):
            p_words_n = len(para_str.split())
            if p_words_n >= 16:
                b_check = TextPostProcessor.check_burstiness_and_lengths(para_str)
                if not b_check["passed"]:
                    rhythm_penalty += 17.0 / max(1, len(paragraphs))
                    msg_b = f"Párrafo #{p_i+1}: {b_check['reason']}"
                    detected_patterns.append(msg_b)
                    hard_validation_failures.append(msg_b)

            sat_check = TextPostProcessor.count_adjective_and_adverb_saturation(para_str)
            if sat_check["is_saturated"]:
                saturation_penalty += 28.0 / max(1, len(paragraphs))
                msg_sat = (
                    f"Párrafo #{p_i+1}: Saturación de adjetivos/adverbios "
                    f"({', '.join(sat_check['grandiloquent_hits'][:2] + sat_check['mente_hits'][:2])})"
                )
                detected_patterns.append(msg_sat)
                hard_validation_failures.append(msg_sat)

            # Punto 7: Detector de "Párrafo Hamburguesa" y oraciones interminables (>30 pal. en 1 oración)
            hamb_check = TextPostProcessor.check_hamburger_and_endless_sentences(para_str)
            if hamb_check["penalty"] > 0:
                hamburger_penalty += hamb_check["penalty"] / max(1, len(paragraphs))
                for r_h in hamb_check["reasons"]:
                    msg_h = f"Párrafo #{p_i+1}: {r_h}"
                    detected_patterns.insert(0, msg_h)
                    hard_validation_failures.append(msg_h)

            # Punto 9: Límite de densidad de conectores lógicos por párrafo (máx. 1 conector por cada 40 palabras)
            para_low = para_str.lower()
            found_connectors = []
            for conn_rx, _ in cls._COMPILED_LOGICAL_CONNECTORS:
                matches_c = conn_rx.findall(para_low)
                if matches_c:
                    found_connectors.extend(matches_c)
            conn_count = len(found_connectors)
            max_allowed_conns = max(1, int(p_words_n // 40))
            if conn_count > max_allowed_conns:
                excess_c = conn_count - max_allowed_conns
                # Penalización directa al puntaje de humanidad entre -6 y -10 pts
                pen_c = float(min(10.0, 6.0 + (excess_c - 1) * 2.0))
                connector_density_penalty += pen_c
                msg_conn = (
                    f"Párrafo #{p_i+1}: Exceso de conectores lógicos ({conn_count} en {p_words_n} pal., "
                    f"máx. {max_allowed_conns} [1 c/40 pal.]: {', '.join(found_connectors[:4])}) (-{pen_c:.0f} pts Humanidad)"
                )
                connector_density_details.append(msg_conn)
                detected_patterns.insert(0, msg_conn)
                hard_validation_failures.append(msg_conn)

        # Punto 3 + Punto 6 + Punto 11: Similitud léxica (desacoplada de % IA; rechazo solo si copia literal >= 85%)
        lexical_similarity_pct = 0.0
        copy_risk_alert = False
        extreme_copy_literal = False
        copy_notice_single = ""
        semantic_fidelity_res = {"passed": True, "penalty": 0.0, "reasons": []}
        inflesz_info = TextPostProcessor.calculate_inflesz_readability(text)
        readability_cmp = {
            "original_inflesz": inflesz_info["score"],
            "candidate_inflesz": inflesz_info["score"],
            "original_scale": inflesz_info["scale"],
            "candidate_scale": inflesz_info["scale"],
            "delta": 0.0,
            "penalty": 0.0,
            "alert": "",
        }
        if reference_original and reference_original.strip():
            sim_info = TextPostProcessor.compute_lexical_similarity(reference_original, text)
            lexical_similarity_pct = sim_info["similarity_pct"]
            if lexical_similarity_pct > 65.0 and len(reference_original.split()) >= 14:
                copy_risk_alert = True
                copy_notice_single = f"Alta similitud al original ({lexical_similarity_pct:.1f}%)"
            if lexical_similarity_pct >= 85.0 and len(reference_original.split()) >= 14:
                extreme_copy_literal = True
                msg_ext = f"Copia literal extrema del original ({lexical_similarity_pct:.1f}% >= 85%)"
                detected_patterns.append(msg_ext)
                hard_validation_failures.append(msg_ext)

            semantic_fidelity_res = TextPostProcessor.audit_semantic_fidelity(reference_original, text)
            if not semantic_fidelity_res["passed"]:
                for r_sem in semantic_fidelity_res["reasons"]:
                    detected_patterns.insert(0, r_sem)
                    hard_validation_failures.append(r_sem)

            readability_cmp = TextPostProcessor.compare_readability(reference_original, text)
            if readability_cmp["alert"]:
                detected_patterns.append(readability_cmp["alert"])

        if burstiness < 0.28 and len(sentences) >= 2:
            rhythm_penalty += 11.0
            detected_patterns.append(f"Ritmo global uniforme (CV = {burstiness:.2f} < 0.28)")

        # Punto 9: Riqueza léxica por ventana móvil (MATTR 25 palabras)
        mattr_25 = cls.calculate_mattr(words_raw, window_size=25)
        mattr_penalty = 0.0
        if total_words >= 25 and mattr_25 < 0.68:
            mattr_penalty = round((0.68 - mattr_25) * 45.0, 1)
            msg_mattr = f"Repetición léxica en ventana móvil (MATTR-25 = {mattr_25:.2f} < 0.68)"
            detected_patterns.append(msg_mattr)

        # Punto 8 / Optimización: Perplejidad cruzada (estilo Binoculars) desactivada por defecto (Switch opcional en Laboratorio)
        if bool(learning_state.get("binoculars_enabled", False)):
            binoculars_info = cls.calculate_cross_perplexity_binoculars(text)
            binoculars_info["enabled"] = True
        else:
            binoculars_info = {
                "ratio": 1.0,
                "binoculars_ratio": 1.0,
                "predictable_alert": False,
                "status": "Desactivado (Opcional en Laboratorio)",
                "enabled": False,
            }

        word_counts = Counter(words_raw)
        probs = np.array([c / total_words for c in word_counts.values()], dtype=np.float64)
        shannon_entropy = float(-np.sum(probs * np.log2(probs + 1e-12)))
        guiraud_rttr = len(word_counts) / math.sqrt(total_words)

        pred_total = sum(1 for w in words_raw if w in cls.PREDICTABLE_TOKENS or len(w) <= 3)
        raw_gltr = (
            (pred_total / total_words)
            + (total_high_hits * 0.035)
            + (total_med_hits * 0.022)
        )
        gltr_top10 = float(np.clip(raw_gltr, 0.28, 0.95))

        green_hits = 0
        for i in range(len(words_raw) - 1):
            digest = int(hashlib.sha256(f"{words_raw[i]}:{words_raw[i+1]}".encode("utf-8")).hexdigest()[:8], 16)
            if (digest % 1000) < 500:
                green_hits += 1
        eff_green = green_hits + (total_high_hits * 2.2) + (total_med_hits * 1.5) + (total_gerund_hits * 2.0)
        n_bi = max(1, len(words_raw) - 1)
        z_water = float(np.clip((eff_green - 0.5 * n_bi) / math.sqrt(n_bi * 0.25), -1.8, 6.8))

        base_ppl = 15.0 + (guiraud_rttr * 7.5) + (burstiness * 42.0)
        penalty_ppl = (total_high_hits * 7.0) + (total_med_hits * 4.5) + (total_gerund_hits * 6.5) + (rhythm_penalty * 0.6)
        perplexity = float(np.clip(base_ppl - penalty_ppl, 8.5, 118.0))

        # Blindaje anti-fugas del Juez: si el texto filtra meta-comentarios del motor/juez, rechazo automático obligatorio
        judge_meta_leaks = TextPostProcessor.detect_judge_meta_leaks(text)
        judge_leak_penalty = 0.0
        if judge_meta_leaks:
            judge_leak_penalty = 58.0
            for jl in judge_meta_leaks[:3]:
                msg_jl = f"Fuga de meta-comentario del Juez detectada («{jl}»)"
                detected_patterns.insert(0, msg_jl)
                hard_validation_failures.insert(0, msg_jl)

        # Señales NLP de spaCy (oraciones sin verbo conjugado, diversidad sintáctica de aperturas, exceso de parches y cierre de moraleja)
        spacy_gv = SpacyNLPGuard.detect_tail_gerunds_and_verbless_sentences(text)
        spacy_div = SpacyNLPGuard.analyze_opening_syntactic_diversity(text)
        spacy_penalty = 0.0
        if spacy_gv["verbless_count"] > 0:
            spacy_penalty += min(28.0, spacy_gv["verbless_count"] * 14.0)
            msg_vb = f"Oración sin verbo conjugado detectada ({spacy_gv['verbless_count']})"
            detected_patterns.insert(0, msg_vb)
            hard_validation_failures.append(msg_vb)
        if spacy_div["low_diversity"]:
            spacy_penalty += 12.0
            st_info = spacy_div["repeated_streaks"][0]
            msg_div = (
                f"Baja diversidad sintáctica de aperturas ({st_info['length']} inicios seguidos "
                f"con {st_info['pos']})"
            )
            detected_patterns.append(msg_div)

        pp_meta = postprocess_meta if isinstance(postprocess_meta, dict) else {}
        patch_count_val = int(pp_meta.get("patch_count", 0))
        excess_patches = bool(pp_meta.get("excess_patches", patch_count_val > 4))
        if excess_patches:
            spacy_penalty += 10.0
            msg_ep = f"Exceso de parches deterministas ({patch_count_val} > 4)"
            detected_patterns.append(msg_ep)
            hard_validation_failures.append(msg_ep)

        moral_check = TextPostProcessor.detect_and_trim_moral_closing(text, trim=False)
        moral_remaining = bool(moral_check.get("moral_closing_detected", False))
        if moral_remaining:
            spacy_penalty += 10.0
            msg_mc = "Cierre de moraleja genérico vacío detectado"
            detected_patterns.append(msg_mc)

        # Calibración realista sincronizada con el historial de GPTZero/Turnitin (Punto 4.4 — INTACTA)
        mean_sent_score = float(np.mean([sa["ai_score"] for sa in sentence_audits]))
        max_sent_score = float(np.max([sa["ai_score"] for sa in sentence_audits]))
        combined_score = (
            (mean_sent_score * 0.60)
            + (max_sent_score * 0.25)
            + rhythm_penalty
            + saturation_penalty
            + hamburger_penalty
            + mattr_penalty
            + judge_leak_penalty
            + spacy_penalty
            + float(semantic_fidelity_res.get("penalty", 0.0))
            + float(readability_cmp.get("penalty", 0.0))
            + (total_high_hits * 8.0)
            + (total_med_hits * 4.5)
            + (total_gerund_hits * 9.0)
        )

        non_copy_hard_fails = [f for f in hard_validation_failures if not f.startswith("Copia literal extrema")]
        has_any_issue = (
            len(non_copy_hard_fails) > 0
            or total_high_hits > 0
            or total_med_hits > 0
            or total_gerund_hits > 0
            or rhythm_penalty > 0
        )
        if has_any_issue and calibration_bias > 0:
            combined_score += calibration_bias * 0.55

        ai_prob_before_layer3 = float(np.clip(combined_score, 1.8, 99.6))

        if ai_prob_before_layer3 <= 8.5 and not hard_validation_failures:
            uncertain_prob_before_l3 = float(np.clip((ai_prob_before_layer3 * 0.70) + (uncertain_bias * 0.12), 1.5, 9.5))
        elif ai_prob_before_layer3 <= 45.0:
            uncertain_prob_before_l3 = float(np.clip(18.0 + (45.0 - ai_prob_before_layer3) * 0.50 + (uncertain_bias * 0.4), 14.0, 52.0))
        else:
            uncertain_prob_before_l3 = float(np.clip((100.0 - ai_prob_before_layer3) * 0.40, 0.5, 24.0))

        human_prob_before_layer3 = float(np.clip(100.0 - ai_prob_before_layer3 - uncertain_prob_before_l3, 0.0, 96.5))

        # --- CAPA 3: PATRONES SINTÁCTICOS COMPUESTOS (PENALIZACIÓN DURA -12 A -15 PTS HUMANIDAD) ---
        layer3_res = cls.evaluate_layer3_compound_patterns(text)
        layer3_penalty = float(layer3_res.get("total_humanity_penalty", 0.0))

        if layer3_penalty > 0.0:
            for m_l3 in layer3_res.get("matches", []):
                msg_l3 = (
                    f"Capa 3 [{m_l3['label']}] (Párrafo #{m_l3['paragraph_number']}): "
                    f"«{m_l3['matched_text']}» (-{m_l3['humanity_penalty']:.0f} pts Humanidad)"
                )
                detected_patterns.insert(0, msg_l3)
                hard_validation_failures.append(f"{m_l3['label']} (-{m_l3['humanity_penalty']:.0f} pts)")

            human_prob = float(np.clip(human_prob_before_layer3 - layer3_penalty, 0.0, 96.5))
            ai_prob = float(np.clip(ai_prob_before_layer3 + layer3_penalty, 1.8, 99.6))
            uncertain_prob = float(np.clip(100.0 - human_prob - ai_prob, 0.0, 52.0))
        else:
            human_prob = human_prob_before_layer3
            ai_prob = ai_prob_before_layer3
            uncertain_prob = uncertain_prob_before_l3

        # --- PUNTO 9: PENALIZACIÓN DIRECTA POR DENSIDAD DE CONECTORES LÓGICOS (-6 A -10 PTS HUMANIDAD) ---
        if connector_density_penalty > 0.0:
            human_prob = float(max(0.0, human_prob - connector_density_penalty))
            ai_prob = float(min(99.6, ai_prob + connector_density_penalty))
            uncertain_prob = float(max(0.0, min(52.0, 100.0 - human_prob - ai_prob)))

        # --- PUNTO 6.a: VERIFICACIÓN DE CONSISTENCIA DE VOZ ENTRE PÁRRAFOS ---
        voice_check = {"consistent": True, "formality_delta": 0.0, "length_delta": 0.0, "humanity_penalty": 0.0, "details": "", "reason": ""}
        paragraphs_for_checks = [p.strip() for p in re.split(r"\n\s*\n+", text.strip()) if p.strip()]
        if len(paragraphs_for_checks) >= 2:
            voice_check = cls.check_voice_consistency(text)
            if not voice_check["consistent"]:
                voice_penalty = float(voice_check.get("humanity_penalty", 10.0))
                human_prob = float(max(0.0, human_prob - voice_penalty))
                ai_prob = float(min(99.6, ai_prob + voice_penalty))
                uncertain_prob = float(max(0.0, min(52.0, 100.0 - human_prob - ai_prob)))
                voice_msg = f"Inconsistencia de voz entre párrafos (-{voice_penalty:.0f} pts Humanidad): {voice_check['details']}"
                detected_patterns.insert(0, voice_msg)
                hard_validation_failures.append(voice_msg)

        # --- PUNTO 6.b: REPETICIÓN DE ESTRUCTURA SINTÁCTICA ENTRE PÁRRAFOS CONSECUTIVOS (-8 A -12 PTS) ---
        struct_check = {"consistent": True, "repeated_pairs": [], "humanity_penalty": 0.0, "reason": ""}
        if len(paragraphs_for_checks) >= 2:
            struct_check = cls.check_consecutive_paragraph_structure(text)
            if not struct_check["consistent"]:
                struct_penalty = float(struct_check.get("humanity_penalty", 10.0))
                human_prob = float(max(0.0, human_prob - struct_penalty))
                ai_prob = float(min(99.6, ai_prob + struct_penalty))
                uncertain_prob = float(max(0.0, min(52.0, 100.0 - human_prob - ai_prob)))
                struct_msg = struct_check["reason"]
                detected_patterns.insert(0, struct_msg)
                hard_validation_failures.append(struct_msg)

        # --- CANDADO DE PERSONA GRAMATICAL (MODOS ESTÁNDAR Y ACADÉMICO) ---
        person_lock = {"violated": False, "leaked_markers": [], "penalty": 0.0, "reason": ""}
        if reference_original and str(reference_original).strip():
            person_lock = TextPostProcessor.check_grammatical_person_lock(
                original_text=reference_original,
                candidate_text=text,
                modality=modality,
            )
            if person_lock["violated"]:
                p_pen = float(person_lock.get("penalty", 22.0))
                human_prob = float(max(0.0, human_prob - p_pen))
                ai_prob = float(min(99.6, ai_prob + p_pen))
                uncertain_prob = float(max(0.0, min(52.0, 100.0 - human_prob - ai_prob)))
                p_msg = f"{person_lock['reason']} (-{p_pen:.0f} pts Humanidad)"
                detected_patterns.insert(0, p_msg)
                hard_validation_failures.append(p_msg)

        # Bloque 1 (Punto 1): Techo estricto del Juez (<= 45.0% IA). Nunca aprueba si ai_prob > 45.0% o si hay fuga del Juez
        realistic_target = min(45.0, float(learning_state.get("realistic_ai_target_threshold", 45.0)))
        if ai_prob > 45.0 or layer3_res["matches_count"] > 0 or not semantic_fidelity_res.get("passed", True) or len(judge_meta_leaks) > 0:
            verdict = (
                f"RECHAZADO POR JUEZ 3 CAPAS ({ai_prob:.1f}% IA > 45.0% techo estricto • "
                f"{len(hard_validation_failures)} fallos / Capa 3: -{layer3_penalty:.0f} pts)"
            )
        elif ai_prob <= realistic_target:
            verdict = f"APROBADO ({human_prob:.1f}% Humano • {uncertain_prob:.1f}% Incierto • {ai_prob:.1f}% IA ≤ {realistic_target:.0f}% techo estricto)"
        else:
            verdict = f"RECHAZADO ({ai_prob:.1f}% IA > {realistic_target:.0f}% techo estricto)"

        # Referencia opcional de estilo humano desde el Banco de Ejemplos (sin alterar el techo <=45% IA ni la fórmula de puntos)
        style_ref_mod = LearningManager.normalize_modality_key(modality) if modality else "estandar"
        human_style_baseline = LearningManager.get_modality_style_baseline(style_ref_mod)
        actual_mean_sent = round(float(np.mean(arr_lens)), 1) if len(arr_lens) > 0 else 0.0
        human_style_reference = {
            **human_style_baseline,
            "actual_mean_sentence_len": actual_mean_sent,
            "actual_burstiness": round(burstiness, 3),
        }

        return {
            "perplexity": round(perplexity, 2),
            "burstiness": round(burstiness, 3),
            "shannon_entropy": round(shannon_entropy, 2),
            "mattr_25": mattr_25,
            "mattr_score": mattr_25,
            "human_style_reference": human_style_reference,
            "spacy_nlp_audit": {
                "used_spacy": bool(spacy_gv.get("used_spacy", False)),
                "verbless_count": int(spacy_gv.get("verbless_count", 0)),
                "tail_gerunds_spacy": spacy_gv.get("tail_gerunds", []),
                "opening_pos_sequence": spacy_div.get("opening_pos_sequence", []),
                "low_opening_diversity": bool(spacy_div.get("low_diversity", False)),
                "patch_count": patch_count_val,
                "excess_patches": excess_patches,
                "moral_closing_detected": moral_remaining,
            },
            "cross_perplexity_ratio": binoculars_info["ratio"],
            "binoculars_info": binoculars_info,
            "cross_perplexity_binoculars": {**binoculars_info, "binoculars_ratio": binoculars_info["ratio"]},
            "inflesz_readability": inflesz_info,
            "readability_comparison": readability_cmp,
            "semantic_fidelity": semantic_fidelity_res,
            "judge_meta_leaks": judge_meta_leaks,
            "gltr_top10_ratio": round(gltr_top10 * 100.0, 1),
            "watermark_z_score": round(z_water, 2),
            "human_probability": round(human_prob, 1),
            "uncertain_probability": round(uncertain_prob, 1),
            "ai_probability": round(ai_prob, 1),
            "approved_under_45": (
                ai_prob <= 45.0
                and layer3_res["matches_count"] == 0
                and semantic_fidelity_res.get("passed", True)
                and len(judge_meta_leaks) == 0
            ),
            "puntaje_antes_penalizacion": round(human_prob_before_layer3, 1),
            "puntaje_despues_penalizacion": round(human_prob, 1),
            "ai_antes_capa3": round(ai_prob_before_layer3, 1),
            "ai_despues_capa3": round(ai_prob, 1),
            "layer1_base_stats": {
                "perplexity": round(perplexity, 2),
                "burstiness": round(burstiness, 3),
                "shannon_entropy": round(shannon_entropy, 2),
                "mattr_25": mattr_25,
                "inflesz_score": inflesz_info["score"],
                "binoculars_ratio": binoculars_info["ratio"],
                "gltr_top10_ratio": round(gltr_top10 * 100.0, 1),
                "human_score_base": round(human_prob_before_layer3, 1),
                "ai_score_base": round(ai_prob_before_layer3, 1),
            },
            "layer2_simple_connectors": {
                "high_severity_hits": total_high_hits,
                "medium_severity_hits": total_med_hits,
                "gerund_hits": total_gerund_hits,
                "calque_trigram_hits": total_calque_trigram_hits,
            },
            "english_calques_detected": [p for p in detected_patterns if "Calco sintáctico del inglés" in p],
            "ai_trigrams_detected": [p for p in detected_patterns if "Trigrama estadístico de IA" in p],
            "layer3_compound_patterns": layer3_res,
            "verdict": verdict,
            "sentence_count": len(sentences),
            "word_count": total_words,
            "detected_patterns": detected_patterns[:12],
            "sentence_lengths": sent_lengths,
            "sentence_audits": sentence_audits,
            "problematic_indices": sorted(list(set(problematic_indices))),
            "hard_validation_failures": hard_validation_failures,
            "lexical_similarity": round(lexical_similarity_pct, 1),
            "copy_similarity_pct": round(lexical_similarity_pct, 1),
            "copy_risk_alert": copy_risk_alert,
            "extreme_copy_literal": extreme_copy_literal,
            "copy_notice": copy_notice_single,
            "voice_consistency": voice_check,
            "consecutive_structure_check": struct_check,
            "grammatical_person_lock": person_lock,
            "connector_density_penalty": round(connector_density_penalty, 1),
            "connector_density_details": connector_density_details,
            "active_detector_profile": active_det,
        }

    # =========================================================================
    # VETO DE COHERENCIA, FUGAS DE META-TEXTO, PALABRAS INVENTADAS Y REDUNDANCIA
    # =========================================================================
    _COMPILED_META_LEAK_SENT = re.compile(
        r"(?:^\s*(?:habla\s+de\b|redactado\s+por\b|escrito\s+por\b|en\s+este\s+texto\b|"
        r"este\s+texto\s+(?:habla|trata|explica)\b|en\s+este\s+p[aá]rrafo\b|el\s+presente\s+texto\b|"
        r"a\s+continuaci[oó]n\s+se\s+(?:presenta|muestra)\b|aqu[ií]\s+tienes\b|versi[oó]n\s+humanizada\b)|"
        r"\b(?:redactado\s+por\s+mi\s+amigo|escrito\s+por\s+mi\s+amigo|para\s+el\s+libro\s+[\"«“']?|"
        r"mi\s+amigo\s+[A-ZÁÉÍÓÚÜÑ][a-záéíóúüñ]+)\b)",
        flags=re.IGNORECASE,
    )
    _COMPILED_INVENTED_WORDS = re.compile(
        r"\b(?:expansionable|mundoides|riesga|caldificativo|preceptibles|inmediatitud|"
        r"posibilitaci[oó]n|utilizamiento|desarrollamiento|optimizamiento|implementamiento|"
        r"funcionalizable|adaptablemente|tecnologizaci[oó]n|expansivoable)\b",
        flags=re.IGNORECASE,
    )
    _COMPILED_BROKEN_AGREEMENT = re.compile(
        r"\b(?:el\s+(?:casa|vida|forma|manera|historia|industria|consola|empresa|calidad|persona|cultura)|"
        r"la\s+(?:libro|sistema|juego|mundo|videojuego|mercado|tiempo|proyecto|cambio|avance)|"
        r"los\s+(?:persona|empresa|consola|forma|manera|cosa)|"
        r"las\s+(?:sistema|juego|mundo|videojuego|mercado|tiempo))\b",
        flags=re.IGNORECASE,
    )
    _COMPILED_PROPER_NAME_PAIR = re.compile(
        r"\b([A-ZÁÉÍÓÚÜÑ][a-záéíóúüñ]{2,}\s+[A-ZÁÉÍÓÚÜÑ][a-záéíóúüñ]{2,})\b"
    )
    _COHERENCE_STOPWORDS = frozenset({
        "para", "como", "pero", "este", "esta", "estos", "estas", "entre", "sobre", "desde",
        "hasta", "donde", "cuando", "porque", "aunque", "también", "además", "sino", "solo",
        "todo", "toda", "todos", "todas", "cada", "unos", "unas", "unos", "ellos", "ellas",
        "tiene", "tienen", "puede", "pueden", "hace", "hacen", "siendo", "sido", "gran",
        "más", "menos", "muy", "poco", "mucho", "mucha", "muchos", "muchas", "otro", "otra",
    })

    @classmethod
    def audit_coherence_and_leaks(
        cls,
        candidate_text: str,
        original_text: str,
        prev_paragraph: str = "",
        extra_lexicon_check=None,
    ) -> dict:
        """
        Veto obligatorio de coherencia, fugas de meta-texto, autoría inventada,
        palabras inventadas/sintaxis rota, fragmentos sin verbo conjugado y redundancia
        entre párrafos consecutivos.

        Hook futuro (`extra_lexicon_check`):
        Callable opcional `(candidate_text: str, original_text: str) -> list[str]`
        reservado para conectar en una iteración posterior un diccionario/lista ligera
        de español contra palabras inventadas o deformes (ej. 'cálculoras', 'exprumieran').
        """
        cand = str(candidate_text or "").strip()
        orig = str(original_text or "").strip()
        prev_p = str(prev_paragraph or "").strip()
        if not cand:
            return {"passed": False, "vetoed": True, "issues": ["Texto candidato vacío"], "offending_sentences": []}

        issues: list[str] = []
        offending_sentences: list[str] = []
        orig_low = orig.lower()

        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cand) if s.strip()]
        if not sents:
            sents = [cand]

        for s in sents:
            # 1. Fugas de meta-instrucción o autoría inventada
            if cls._COMPILED_META_LEAK_SENT.search(s):
                issues.append(f"Fuga de meta-texto o autoría inventada: «{s[:90]}»")
                if s not in offending_sentences:
                    offending_sentences.append(s)

            # 1b. Nombres propios compuestos inventados (ej. 'Diego Mena') ausentes en el original
            for m_np in cls._COMPILED_PROPER_NAME_PAIR.finditer(s):
                np_val = m_np.group(1).strip()
                if np_val.lower() not in orig_low:
                    first_w = np_val.split()[0].lower()
                    if first_w not in {"el", "la", "los", "las", "un", "una", "en", "de", "del", "por", "para", "con", "sin", "al", "es", "son", "su", "sus"}:
                        issues.append(f"Nombre propio o entidad inventada no presente en el original: «{np_val}»")
                        if s not in offending_sentences:
                            offending_sentences.append(s)

            # 2a. Palabras inventadas o deformadas (ej. 'expansionable')
            m_inv = cls._COMPILED_INVENTED_WORDS.search(s)
            if m_inv and m_inv.group(0).lower() not in orig_low:
                issues.append(f"Palabra inventada o deforme: «{m_inv.group(0)}»")
                if s not in offending_sentences:
                    offending_sentences.append(s)

            # 2b. Errores graves de concordancia / sintaxis rota
            m_agr = cls._COMPILED_BROKEN_AGREEMENT.search(s)
            if m_agr and m_agr.group(0).lower() not in orig_low:
                issues.append(f"Concordancia o sintaxis rota: «{m_agr.group(0)}»")
                if s not in offending_sentences:
                    offending_sentences.append(s)

        # 2c. Oraciones/fragmentos sin verbo conjugado vía spaCy
        spacy_gv = SpacyNLPGuard.detect_tail_gerunds_and_verbless_sentences(cand)
        if spacy_gv.get("verbless_count", 0) > 0:
            for vb_s in spacy_gv.get("verbless_sentences", [])[:3]:
                issues.append(f"Oración sin verbo conjugado: «{str(vb_s)[:90]}»")
                if vb_s not in offending_sentences:
                    offending_sentences.append(vb_s)
            if not spacy_gv.get("verbless_sentences"):
                issues.append(f"Oración sin verbo conjugado detectada ({spacy_gv['verbless_count']})")

        # 2d. Hook opcional para validación léxica externa contra palabras inventadas (no implementado aún)
        if callable(extra_lexicon_check):
            try:
                lex_hits = extra_lexicon_check(cand, orig) or []
                for lh in lex_hits:
                    if lh:
                        issues.append(f"Palabra fuera de léxico español: «{lh}»")
            except Exception:
                pass

        # 3. Redundancia entre párrafos consecutivos
        if prev_p:
            tok_c = {
                w for w in re.findall(r"\b[a-záéíóúüñ]{4,}\b", cand.lower())
                if w not in cls._COHERENCE_STOPWORDS
            }
            tok_p = {
                w for w in re.findall(r"\b[a-záéíóúüñ]{4,}\b", prev_p.lower())
                if w not in cls._COHERENCE_STOPWORDS
            }
            if len(tok_c) >= 6 and len(tok_p) >= 6:
                jac = len(tok_c & tok_p) / float(max(1, len(tok_c | tok_p)))
                if jac >= 0.58:
                    issues.append(f"Redundancia alta con el párrafo anterior (similitud {jac * 100:.0f}%)")
                    if sents and sents[0] not in offending_sentences:
                        offending_sentences.append(sents[0])

        vetoed = len(issues) > 0
        return {
            "passed": not vetoed,
            "vetoed": vetoed,
            "issues": issues,
            "offending_sentences": offending_sentences,
        }
