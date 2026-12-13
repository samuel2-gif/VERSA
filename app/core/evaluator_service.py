import os
import requests
from .ai_detector import StrictAdversarialAuditor
from .learning_manager import LearningManager
from .post_processor import TextPostProcessor


class HybridEvaluatorAssemblerService:
    """
    Servicio Desacoplado de Ensamblado por Voz Homogénea, Evaluación con Veto por Párrafo
    y Burstiness Final (Arquitectura Híbrida Cliente-Servidor):
    - Ensamblado por Voz Homogénea (Punto 2):
      * Versión 0: toma siempre `profile_id == "narracion_a"` (Narración A: Oral) en todos los párrafos.
      * Versión 1: toma siempre `profile_id == "narracion_b"` (Narración B: Nota Técnica) en todos los párrafos.
      * Versión 2 (si aplica): toma la mejor candidata individual por párrafo (`variants[0]`).
    - Evalúa con `StrictAdversarialAuditor.audit_paragraphs_with_veto` (Juez 3 Capas + Veto por párrafo >= umbral
      + Consistencia de Voz + Estructura Consecutiva entre párrafos).
    """

    DEFAULT_REMOTE_ENDPOINT = os.environ.get("HUMANIZER_EVALUATOR_ENDPOINT", "").strip()

    @classmethod
    def get_service_status(cls, configured_endpoint: str = "") -> dict:
        endpoint = (configured_endpoint or cls.DEFAULT_REMOTE_ENDPOINT).strip()
        if not endpoint:
            return {
                "mode": "local",
                "endpoint": "",
                "online": True,
                "badge": "Evaluador/Ensamblador: Local Desacoplado",
            }
        try:
            r = requests.get(f"{endpoint.rstrip('/')}/health", timeout=1.2)
            if r.status_code == 200:
                return {
                    "mode": "remote_endpoint",
                    "endpoint": endpoint,
                    "online": True,
                    "badge": f"Evaluador/Ensamblador: Servidor Remoto ({endpoint})",
                }
        except Exception:
            pass
        return {
            "mode": "local_fallback",
            "endpoint": endpoint,
            "online": False,
            "badge": "Evaluador/Ensamblador: Local (Fallback de Servidor)",
        }

    @classmethod
    def assemble_document_versions(
        cls,
        paragraphs_slots: list[dict],
        num_versions_to_assemble: int = 3,
    ) -> list[dict]:
        """
        Parte 1 (Punto 2) — Alinear el ensamblado por voz homogénea:
        No mezcla Narración A (Oral) y Narración B (Nota Técnica) en distintos párrafos al ensamblar:
        - Versión 0 (`v_idx == 0`): toma siempre `profile_id == "narracion_a"` en todos los párrafos.
        - Versión 1 (`v_idx == 1`): toma siempre `profile_id == "narracion_b"` en todos los párrafos.
        - Versión 2 (`v_idx >= 2`, si aplica): toma la mejor candidata individual por párrafo (`variants[0]`).
        """
        if not paragraphs_slots:
            return []

        k_total = max(1, int(num_versions_to_assemble))
        assembled_versions = []

        for v_idx in range(k_total):
            para_texts = []
            profile_names_used = []
            fallback_flags = []
            all_integrity_valid = True
            integrity_issues = []

            for slot in paragraphs_slots:
                if slot.get("triaged_skip") or slot.get("triaged"):
                    para_texts.append(slot["original_paragraph"])
                    profile_names_used.append("Triaje (<45% IA)")
                    fallback_flags.append(False)
                    continue

                variants = slot.get("variants") or []
                if not variants:
                    fb_flag = bool(slot.get("fallback_failed", True))
                    fb_txt = slot["original_paragraph"]
                    if fb_flag and not fb_txt.startswith("[NO HUMANIZADO - FALLO DE MOTOR]"):
                        fb_txt = f"[NO HUMANIZADO - FALLO DE MOTOR] {fb_txt}"
                    para_texts.append(fb_txt)
                    profile_names_used.append("[NO HUMANIZADO - FALLO DE MOTOR]" if fb_flag else "Base")
                    fallback_flags.append(fb_flag)
                    continue

                # Normalizar variantes si alguna viene como string
                norm_variants = []
                for idx_var, raw_v in enumerate(variants):
                    if isinstance(raw_v, str):
                        norm_variants.append({
                            "profile_id": "narracion_a" if idx_var == 0 else "narracion_b",
                            "profile_name": f"Candidata #{idx_var+1}",
                            "text": raw_v,
                            "integrity": {"is_valid": True, "reasons": []},
                        })
                    else:
                        norm_variants.append(raw_v)

                chosen_var = None
                if v_idx == 0:
                    # Versión 0: Toma siempre profile_id == "narracion_a" en todos los párrafos (Voz Oral Homogénea)
                    for nv in norm_variants:
                        pid = str(nv.get("profile_id", "")).lower()
                        pname = str(nv.get("profile_name", "")).lower()
                        if pid == "narracion_a" or "narración a" in pname or "narracion a" in pname or "candidata a" in pname:
                            chosen_var = nv
                            break
                    if chosen_var is None:
                        chosen_var = norm_variants[0]
                elif v_idx == 1:
                    # Versión 1: Toma siempre profile_id == "narracion_b" en todos los párrafos (Voz Nota Técnica Homogénea)
                    for nv in norm_variants:
                        pid = str(nv.get("profile_id", "")).lower()
                        pname = str(nv.get("profile_name", "")).lower()
                        if pid == "narracion_b" or "narración b" in pname or "narracion b" in pname or "candidata b" in pname:
                            chosen_var = nv
                            break
                    if chosen_var is None:
                        chosen_var = norm_variants[1] if len(norm_variants) > 1 else norm_variants[0]
                else:
                    # Versión 2 (si aplica): Toma la mejor candidata individual por párrafo (norm_variants[0] ya ordenada)
                    chosen_var = norm_variants[0] if v_idx == 2 else (
                        norm_variants[v_idx] if v_idx < len(norm_variants) else norm_variants[0]
                    )

                is_fb = bool(chosen_var.get("fallback_failed", False) or slot.get("fallback_failed", False))
                para_texts.append(chosen_var["text"])
                profile_names_used.append(
                    "[NO HUMANIZADO - FALLO DE MOTOR]" if is_fb else chosen_var.get("profile_name", f"Candidata #{v_idx+1}")
                )
                fallback_flags.append(is_fb)
                if not chosen_var.get("integrity", {}).get("is_valid", True) or is_fb:
                    all_integrity_valid = False
                    integrity_issues.extend(chosen_var.get("integrity", {}).get("reasons", [])[:1])

            full_text = "\n\n".join(para_texts)
            if v_idx == 0 and any("narración a" in p.lower() or "narracion a" in p.lower() for p in profile_names_used):
                primary_label = "Narración A (Oral)"
            elif v_idx == 1 and any("narración b" in p.lower() or "narracion b" in p.lower() for p in profile_names_used):
                primary_label = "Narración B (Nota Técnica)"
            elif v_idx == 2:
                non_triage = [p for p in profile_names_used if p not in ("Triaje (<45% IA)", "Base")]
                if len(set(non_triage)) > 1:
                    primary_label = "Mejor por Párrafo (Híbrida)"
                else:
                    primary_label = non_triage[0] if non_triage else profile_names_used[0]
            else:
                primary_label = (
                    next((p for p in profile_names_used if p not in ("Triaje (<45% IA)", "Base")), None)
                    or profile_names_used[0]
                )

            assembled_versions.append({
                "version_index": v_idx,
                "profile_name": primary_label,
                "full_text": full_text,
                "paragraph_texts": para_texts,
                "paragraph_profiles": profile_names_used,
                "paragraph_fallback_flags": fallback_flags,
                "all_integrity_valid": all_integrity_valid,
                "integrity_issues": integrity_issues,
            })

        # Eliminar versiones duplicadas exactas para no evaluar dos veces el mismo texto
        unique_versions = []
        seen_texts = set()
        for av in assembled_versions:
            norm_t = av["full_text"].strip()
            if norm_t not in seen_texts or len(unique_versions) == 0:
                seen_texts.add(norm_t)
                unique_versions.append(av)
        return unique_versions

    @classmethod
    def evaluate_assembled_versions(
        cls,
        assembled_versions: list[dict],
        original_full_text: str,
        protected_words: list[str] | None = None,
        remote_endpoint: str = "",
        text_type: str = "academico",
        paragraph_times: dict[int, float] | None = None,
    ) -> dict:
        """
        Evalúa los textos completos ensamblados con `StrictAdversarialAuditor.audit_paragraphs_with_veto`
        (Juez Interno de 3 Capas + Veto por párrafo individual + Consistencia de Voz + Estructura Consecutiva).
        """
        _lm_state = LearningManager.load_data()
        _per_para_veto = min(
            45.0,
            float(_lm_state.get("learned_parameters", {}).get("per_paragraph_veto_threshold", 45.0)),
        )

        if not assembled_versions:
            empty_aud = StrictAdversarialAuditor.audit_paragraphs_with_veto(
                "",
                reference_original=original_full_text,
                per_paragraph_veto_threshold=_per_para_veto,
            )
            return {
                "winner_text": "",
                "winner_profile": "Base",
                "winner_audit": empty_aud,
                "winner_similarity": 100.0,
                "evaluated_versions_count": 0,
                "burstiness_final_pass": {"triplets_detected": 0, "variations_applied": 0, "details": []},
                "evaluator_mode": "local",
            }

        endpoint = (remote_endpoint or cls.DEFAULT_REMOTE_ENDPOINT).strip()
        evaluated_list = []
        evaluator_mode = "local"
        p_times = paragraph_times or {}

        if endpoint:
            try:
                payload = {
                    "original_full_text": original_full_text,
                    "protected_words": protected_words or [],
                    "assembled_versions": [
                        {
                            "version_index": av["version_index"],
                            "profile_name": av["profile_name"],
                            "full_text": av["full_text"],
                        }
                        for av in assembled_versions
                    ],
                }
                resp = requests.post(
                    f"{endpoint.rstrip('/')}/api/v1/evaluate-assembled",
                    json=payload,
                    timeout=6.0,
                )
                if resp.status_code == 200:
                    r_data = resp.json()
                    if isinstance(r_data, dict) and "evaluated_versions" in r_data:
                        evaluated_list = r_data["evaluated_versions"]
                        evaluator_mode = "remote_endpoint"
            except Exception:
                evaluated_list = []

        if not evaluated_list:
            for av in assembled_versions:
                f_txt = av["full_text"]
                audit = StrictAdversarialAuditor.audit_paragraphs_with_veto(
                    f_txt,
                    reference_original=original_full_text,
                    per_paragraph_veto_threshold=_per_para_veto,
                )
                sim_info = TextPostProcessor.compute_lexical_similarity(
                    original_full_text,
                    f_txt,
                    protected_words=protected_words,
                )
                l3_info = audit.get("layer3_compound_patterns", {})
                l3_pen = float(l3_info.get("total_humanity_penalty", 0.0))
                integrity_pen = 0.0 if av.get("all_integrity_valid", True) else 65.0
                sim_pen = max(0.0, sim_info["similarity_pct"] - 65.0) * 2.5
                veto_pen = 40.0 if audit.get("vetoed", False) else 0.0
                voice_pen = 15.0 if not audit.get("voice_consistency", {}).get("consistent", True) else 0.0
                struct_pen = float(audit.get("consecutive_structure_check", {}).get("humanity_penalty", 0.0))
                rank_score = (
                    integrity_pen
                    + sim_pen
                    + (l3_pen * 1.4)
                    + audit["ai_probability"]
                    - (audit["human_probability"] * 0.15)
                    + veto_pen
                    + voice_pen
                    + struct_pen
                )
                evaluated_list.append({
                    **av,
                    "audit": audit,
                    "ai_probability": audit["ai_probability"],
                    "human_probability": audit["human_probability"],
                    "uncertain_probability": audit.get("uncertain_probability", 0.0),
                    "puntaje_antes_penalizacion": audit.get("puntaje_antes_penalizacion", audit["human_probability"]),
                    "puntaje_despues_penalizacion": audit.get("puntaje_despues_penalizacion", audit["human_probability"]),
                    "layer3_compound_patterns": l3_info,
                    "similarity_pct": sim_info["similarity_pct"],
                    "copied_phrases": sim_info.get("copied_phrases", []),
                    "judge_rank_score": round(rank_score, 2),
                    "paragraph_scores": audit.get("paragraph_scores", []),
                    "vetoed_by_paragraph": audit.get("vetoed", False),
                    "veto_paragraph_index": audit.get("veto_paragraph_index"),
                    "veto_ai_score": audit.get("veto_ai_score", 0.0),
                    "voice_consistent": audit.get("voice_consistency", {}).get("consistent", True),
                    "voice_details": audit.get("voice_consistency", {}).get("details", ""),
                    "consecutive_structure_ok": audit.get("consecutive_structure_check", {}).get("passed", True),
                })

        orig_target_90 = max(5, int(len((original_full_text or "").split()) * 0.90))
        evaluated_list.sort(
            key=lambda x: (
                x.get("judge_rank_score", 999.0),
                x.get("ai_probability", 100.0),
                -x.get("human_probability", 0.0),
                abs(len((x.get("full_text") or "").split()) - orig_target_90),
            )
        )
        # Regla de desempate por longitud cuando la diferencia entre las 2 mejores es <= 3.0 puntos
        if len(evaluated_list) >= 2:
            e0, e1 = evaluated_list[0], evaluated_list[1]
            if abs(e0.get("judge_rank_score", 999.0) - e1.get("judge_rank_score", 999.0)) <= 3.0:
                d0 = abs(len((e0.get("full_text") or "").split()) - orig_target_90)
                d1 = abs(len((e1.get("full_text") or "").split()) - orig_target_90)
                if d1 < d0 or (d1 == d0 and len((e1.get("full_text") or "").split()) < len((e0.get("full_text") or "").split())):
                    evaluated_list[0], evaluated_list[1] = e1, e0
        winner = evaluated_list[0]
        winner_text = winner["full_text"]

        # Paso 7: Registrar en logs/debug_candidatas.json las candidatas rechazadas o con fallos Capa 3
        if LearningManager.get_debug_telemetry_enabled():
            for idx_ev, ev_item in enumerate(evaluated_list):
                l3_matches = ev_item.get("layer3_compound_patterns", {}).get("matches", [])
                for m_l3 in l3_matches:
                    p_num = int(m_l3.get("paragraph_number", 1))
                    LearningManager.log_rejection_telemetry(
                        tipo_texto=text_type,
                        numero_parrafo=p_num,
                        patron_o_razon_rechazo=m_l3.get("label", "Familia Sintáctica Capa 3"),
                        puntaje_antes_penalizacion=ev_item.get("puntaje_antes_penalizacion", 0.0),
                        puntaje_despues_penalizacion=ev_item.get("puntaje_despues_penalizacion", 0.0),
                        tiempo_segundos=float(p_times.get(p_num - 1, p_times.get(0, 0.5))),
                        fragmento_exacto=m_l3.get("matched_text", ""),
                    )
                if idx_ev > 0 and not l3_matches:
                    reasons_rej = ev_item.get("integrity_issues", [])
                    reason_lbl = reasons_rej[0] if reasons_rej else (
                        f"Descartada en Juez 3 Capas ({ev_item.get('profile_name', 'Candidata')}: {ev_item.get('ai_probability', 0):.1f}% IA)"
                    )
                    frag_rej = (ev_item.get("full_text") or "")[:180]
                    LearningManager.log_rejection_telemetry(
                        tipo_texto=text_type,
                        numero_parrafo=1,
                        patron_o_razon_rechazo=reason_lbl,
                        puntaje_antes_penalizacion=ev_item.get("puntaje_antes_penalizacion", 0.0),
                        puntaje_despues_penalizacion=ev_item.get("puntaje_despues_penalizacion", 0.0),
                        tiempo_segundos=float(p_times.get(0, 0.5)),
                        fragmento_exacto=frag_rej,
                    )

        # Punto 1.3 — Pasada final de Burstiness (Post-elección):
        burst_pass = TextPostProcessor.enforce_final_burstiness_pass(winner_text)
        if burst_pass["variations_applied"] > 0:
            winner_text = burst_pass["text"]
            winner["audit"] = StrictAdversarialAuditor.audit_paragraphs_with_veto(
                winner_text,
                reference_original=original_full_text,
                per_paragraph_veto_threshold=_per_para_veto,
            )
            winner["ai_probability"] = winner["audit"]["ai_probability"]
            winner["human_probability"] = winner["audit"]["human_probability"]

        return {
            "winner_text": winner_text,
            "winner_profile": winner["profile_name"],
            "winner_paragraph_profiles": winner.get("paragraph_profiles", []),
            "winner_paragraph_fallbacks": winner.get("paragraph_fallback_flags", []),
            "winner_audit": winner["audit"],
            "winner_similarity": winner["similarity_pct"],
            "winner_copied_phrases": winner.get("copied_phrases", []),
            "evaluated_versions_count": len(evaluated_list),
            "all_evaluated": evaluated_list,
            "burstiness_final_pass": burst_pass,
            "evaluator_mode": evaluator_mode,
        }
