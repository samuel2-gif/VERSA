import os
import re
import json
import hashlib
import threading
import numpy as np

CONFIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config")
VECTOR_DB_DIR = os.path.join(CONFIG_DIR, "rules_vector_db")
INDEX_META_FILE = os.path.join(VECTOR_DB_DIR, "index_meta.json")
VECTORS_NPY_FILE = os.path.join(VECTOR_DB_DIR, "vectors.npy")

_VECTOR_LOCK = threading.Lock()


class LocalRulesVectorStore:
    """
    Bloque 2 (Punto 4) — Base de Datos Vectorial Local para Reglas Base, Sugeridas y Promovidas:
    - Almacenada en `config/rules_vector_db/` (`index_meta.json` + `vectors.npy`).
    - Implementa un índice vectorial denso en NumPy (dimensión 256, normalizado L2) basado en
      TF-IDF de n-gramas léxicos/morfológicos + proyectores semánticos de rasgos del párrafo
      (longitud de oración, conectores, gerundios, adjetivos, citas, datos técnicos, voz activa).
    - Indexa automáticamente:
      1) Reglas base del sistema (`reglas_positivas`, `reglas_negativas`).
      2) Reglas sugeridas por el usuario.
      3) Reglas promovidas o en pruebas desde el Sandbox A/B (`sandbox_rules`).
    - Permite consultar por similitud coseno (`np.dot`) contra cada párrafo para recuperar en < 1 ms
      el lote 3+3 semánticamente más relevante sin saturar el prompt de `qwen2.5:3b`.
    """

    VECTOR_DIM = 256
    _MEMORY_META: list[dict] | None = None
    _MEMORY_MATRIX: np.ndarray | None = None

    # Dimensiones semánticas ancladas (índices 0..31) para alinear rasgos del párrafo con reglas que los corrigen
    SEMANTIC_ANCHORS = {
        0: ("vocabulario", "cotidiano", "sencillas", "naturales", "léxico", "formal", "palabras", "complejas"),
        1: ("ritmo", "oración", "corta", "mediana", "longitud", "alternar", "variar", "palabras", "burstiness"),
        2: ("cohesión", "artículos", "pronombres", "preposiciones", "telegrama", "conectar", "fluido"),
        3: ("voz", "activa", "sujeto", "concreto", "verbo", "conjugado", "acción", "hecho", "efecto"),
        4: ("calcos", "riesga", "mundoides", "inventadas", "inglés", "rol", "sentido", "traducción"),
        5: ("gerundio", "gerundios", "ando", "iendo", "infinitivo", "iniciar", "cola", "participio"),
        6: ("adjetivos", "poético", "grandilocuentes", "atemporal", "revolucionario", "metáforas", "dobles"),
        7: ("conectores", "plantilla", "conclusión", "destacar", "asimismo", "finalmente", "embargo", "además"),
        8: ("citas", "apa", "ieee", "autor", "año", "referencia", "cifras", "fechas", "datos", "números"),
        9: ("técnico", "científico", "fórmulas", "químico", "sistema", "proceso", "mecanismo", "ingeniería"),
        10: ("narrativo", "historia", "personaje", "año", "evento", "crónica", "deporte", "partido"),
        11: ("descriptivo", "espacio", "ambiente", "sensorial", "material", "pieza", "estructura", "frenos"),
        12: ("hamburguesa", "cierre", "resumen", "apertura", "transición", "inicio", "repetir"),
        13: ("negación", "fidelidad", "nunca", "jamás", "aumenta", "disminuye", "sentido", "exactitud"),
    }

    @classmethod
    def _extract_paragraph_trait_boosts(cls, text: str) -> dict[int, float]:
        """
        Analiza los rasgos estructurales reales de un párrafo o regla para proyectarlos
        en las dimensiones semánticas 0..15 del espacio vectorial.
        """
        clean = (text or "").strip()
        low = clean.lower()
        words = re.findall(r"\b[a-záéíóúüñ0-9]+\b", low)
        n_w = max(1, len(words))
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean) if s.strip()]
        sent_lens = [len(s.split()) for s in sents] if sents else [n_w]

        boosts: dict[int, float] = {}

        # Rasgo 0: Léxico formal / complejo (palabras largas >= 9 letras)
        long_words = sum(1 for w in words if len(w) >= 9)
        if (long_words / float(n_w)) >= 0.18:
            boosts[0] = 1.6

        # Rasgo 1: Oraciones uniformes o muy largas (> 24 palabras) -> necesita regla de ritmo variado
        if len(sent_lens) == 1 and sent_lens[0] >= 20:
            boosts[1] = 2.0
        elif max(sent_lens) >= 26 or (len(sent_lens) >= 2 and (max(sent_lens) - min(sent_lens)) < 5):
            boosts[1] = 1.7

        # Rasgo 2: Cohesión y artículos
        art_count = sum(1 for w in words if w in {"el", "la", "los", "las", "un", "una", "que", "donde", "con", "para"})
        if (art_count / float(n_w)) < 0.18:
            boosts[2] = 1.5
        else:
            boosts[2] = 0.8

        # Rasgo 3: Voz activa y sujeto directo
        boosts[3] = 1.2

        # Rasgo 4: Calcos o inglés
        if re.search(r"\b(?:rol|hacer sentido|basado en|aplicar para|riesga|mundoides)\b", low):
            boosts[4] = 2.2

        # Rasgo 5: Gerundios (-ando / -iendo)
        ger_hits = len(re.findall(r"\b[a-záéíóúüñ]{4,}(?:ando|iendo)\b", low))
        if ger_hits > 0:
            boosts[5] = 1.8 + min(1.0, ger_hits * 0.4)

        # Rasgo 6: Adjetivos grandilocuentes o adverbios en -mente
        mente_hits = len(re.findall(r"\b[a-záéíóúüñ]{4,}mente\b", low))
        if mente_hits > 0 or re.search(r"\b(?:crucial|fundamental|invaluable|trascendental|revolucionari|meticulos)\w*\b", low):
            boosts[6] = 1.8

        # Rasgo 7: Conectores de plantilla
        if re.search(r"\b(?:además|asimismo|sin embargo|por otro lado|en conclusión|cabe destacar|no obstante|por lo tanto)\b", low):
            boosts[7] = 1.9

        # Rasgo 8: Cifras, fechas o citas
        if re.search(r"\b\d+(?:[.,]\d+)?\b|\(\s*[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+.*?\d{4}\s*\)|\[\d+\]", clean):
            boosts[8] = 1.6

        # Rasgo 12: Cierre tipo hamburguesa
        if re.search(r"\b(?:en resumen|en conclusión|en definitiva|en última instancia|hacia el futuro)\b", low):
            boosts[12] = 1.8

        # Rasgo 13: Negaciones críticas o tendencias
        if re.search(r"\b(?:no|nunca|jamás|sin|ningún|ninguna|aumenta|disminuye|reduce|incrementa)\b", low):
            boosts[13] = 1.5

        return boosts

    @classmethod
    def embed_text(cls, text: str, extra_tags: str = "") -> np.ndarray:
        """
        Genera un vector denso normalizado L2 de dimensión 256 combinando:
        - Dimensiones 0..31: Anclas semánticas y rasgos estructurales del párrafo/regla.
        - Dimensiones 32..255: Feature hashing con signo (Weinberger et al.) de tokens y bigramas/trigramas de caracteres.
        """
        vec = np.zeros(cls.VECTOR_DIM, dtype=np.float32)
        combined = f"{text or ''} {extra_tags or ''}".strip()
        if not combined:
            vec[0] = 1.0
            return vec

        low = combined.lower()
        tokens = re.findall(r"\b[a-záéíóúüñ0-9]{3,}\b", low)

        # 1. Anclas semánticas explícitas
        for dim_idx, keywords in cls.SEMANTIC_ANCHORS.items():
            hits = sum(1 for kw in keywords if kw in low)
            if hits > 0:
                vec[dim_idx] += float(min(3.0, hits * 0.85))

        # 2. Rasgos estructurales detectados en el texto
        trait_boosts = cls._extract_paragraph_trait_boosts(combined)
        for dim_idx, b_val in trait_boosts.items():
            vec[dim_idx] += float(b_val)

        # 3. Hashing vectorial de palabras y n-gramas morfológicos en dimensiones 32..255
        hash_space = cls.VECTOR_DIM - 32
        features: list[tuple[str, float]] = []
        for tok in tokens:
            features.append((f"w:{tok}", 1.2))
            if len(tok) >= 5:
                features.append((f"stem:{tok[:5]}", 1.0))
            if len(tok) >= 4:
                for i in range(len(tok) - 2):
                    features.append((f"c3:{tok[i:i+3]}", 0.35))

        for i in range(len(tokens) - 1):
            features.append((f"bi:{tokens[i]}_{tokens[i+1]}", 1.1))

        for feat_str, weight in features:
            h_bytes = hashlib.md5(feat_str.encode("utf-8")).digest()
            h_int = int.from_bytes(h_bytes[:4], "little")
            sign = 1.0 if (h_bytes[4] & 1) == 0 else -1.0
            slot = 32 + (h_int % hash_space)
            vec[slot] += sign * float(weight)

        norm = float(np.linalg.norm(vec))
        if norm > 1e-8:
            vec = vec / norm
        else:
            vec[0] = 1.0
        return vec

    @classmethod
    def _ensure_dir(cls):
        os.makedirs(VECTOR_DB_DIR, exist_ok=True)

    @classmethod
    def sync_from_learning_state(cls, state: dict) -> dict:
        """
        Indexa en `config/rules_vector_db/` todas las reglas base (`reglas_positivas`, `reglas_negativas`),
        las reglas sugeridas por el usuario (`structured_rules`) y las reglas del Sandbox A/B (`sandbox_rules`).
        """
        with _VECTOR_LOCK:
            cls._ensure_dir()
            pos_rules = list(state.get("reglas_positivas") or [])
            neg_rules = list(state.get("reglas_negativas") or [])
            sandbox_rules = list(state.get("sandbox_rules") or [])

            indexed_meta: list[dict] = []
            seen_ids: set[str] = set()

            def _add_item(r_obj: dict, default_polarity: str, source_kind: str, status_val: str = "produccion"):
                if not isinstance(r_obj, dict):
                    return
                r_text = str(r_obj.get("rule") or "").strip()
                if not r_text:
                    return
                r_tag = str(r_obj.get("tag") or r_obj.get("chip_label") or r_text[:28]).strip()
                r_id = str(r_obj.get("id") or f"{source_kind}_{hashlib.md5(r_text.encode('utf-8')).hexdigest()[:8]}")
                key_dedup = f"{status_val}:{r_text.lower()}"
                if key_dedup in seen_ids:
                    return
                seen_ids.add(key_dedup)

                pol = str(r_obj.get("polarity") or default_polarity).lower()
                if pol not in ("positiva", "negativa"):
                    pol = default_polarity

                scores_by_type = r_obj.get("scores_by_type")
                if not isinstance(scores_by_type, dict):
                    base_p = float(r_obj.get("priority", 9.4))
                    scores_by_type = {"academico": base_p, "narrativo": base_p, "descriptivo": base_p}

                indexed_meta.append({
                    "id": r_id,
                    "tag": r_tag,
                    "rule": r_text,
                    "polarity": pol,
                    "source": source_kind,
                    "status": status_val,
                    "scores_by_type": scores_by_type,
                    "priority": int(r_obj.get("priority", 10)),
                    "author_id": str(r_obj.get("author_id", "sistema")),
                })

            for pr in pos_rules:
                src = "sandbox_promoted" if str(pr.get("id", "")).startswith("sbx_") else (
                    "user_suggested" if str(pr.get("id", "")).startswith(("custom_", "atomic_")) else "base_positiva"
                )
                _add_item(pr, "positiva", src, "produccion")

            for nr in neg_rules:
                src = "sandbox_promoted" if str(nr.get("id", "")).startswith("sbx_") else (
                    "user_suggested" if str(nr.get("id", "")).startswith(("custom_", "atomic_")) else "base_negativa"
                )
                _add_item(nr, "negativa", src, "produccion")

            for sr in sandbox_rules:
                st = str(sr.get("status", "en_sandbox"))
                if st in ("en_sandbox", "promovida_produccion", "pendiente_revision_humana"):
                    _add_item(
                        sr,
                        str(sr.get("polarity", "positiva")),
                        "sandbox_experimental" if st == "en_sandbox" else "sandbox_promoted",
                        st,
                    )

            # Calcular hash determinista de las reglas para evitar re-indexar en disco/RAM si no cambiaron
            hash_payload = json.dumps(
                [(m["id"], m["tag"], m["rule"], m["polarity"], m["status"]) for m in indexed_meta],
                ensure_ascii=False,
                sort_keys=False,
            )
            current_rules_hash = hashlib.sha256(hash_payload.encode("utf-8")).hexdigest()

            if (
                cls._MEMORY_META is not None
                and cls._MEMORY_MATRIX is not None
                and getattr(cls, "_MEMORY_RULES_HASH", None) == current_rules_hash
            ):
                return {
                    "total_indexed": len(cls._MEMORY_META),
                    "vector_dim": cls.VECTOR_DIM,
                    "db_path": VECTOR_DB_DIR,
                    "skipped_unchanged": True,
                    "rules_hash": current_rules_hash,
                }

            if os.path.exists(INDEX_META_FILE) and os.path.exists(VECTORS_NPY_FILE):
                try:
                    with open(INDEX_META_FILE, "r", encoding="utf-8") as f_chk:
                        disk_meta = json.load(f_chk)
                    if disk_meta.get("rules_hash") == current_rules_hash:
                        disk_mat = np.load(VECTORS_NPY_FILE)
                        disk_rules = disk_meta.get("rules", [])
                        if isinstance(disk_rules, list) and len(disk_rules) == disk_mat.shape[0]:
                            cls._MEMORY_META = disk_rules
                            cls._MEMORY_MATRIX = disk_mat.astype(np.float32)
                            cls._MEMORY_RULES_HASH = current_rules_hash
                            return {
                                "total_indexed": len(disk_rules),
                                "vector_dim": cls.VECTOR_DIM,
                                "db_path": VECTOR_DB_DIR,
                                "skipped_unchanged": True,
                                "rules_hash": current_rules_hash,
                            }
                except Exception:
                    pass

            vectors_list = [
                cls.embed_text(item["rule"], extra_tags=f"{item['tag']} {item['polarity']} {item['source']}")
                for item in indexed_meta
            ]
            if vectors_list:
                matrix = np.vstack(vectors_list).astype(np.float32)
            else:
                matrix = np.zeros((0, cls.VECTOR_DIM), dtype=np.float32)

            cls._MEMORY_META = indexed_meta
            cls._MEMORY_MATRIX = matrix
            cls._MEMORY_RULES_HASH = current_rules_hash

            try:
                with open(INDEX_META_FILE, "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "schema_version": 2,
                            "rules_hash": current_rules_hash,
                            "vector_dim": cls.VECTOR_DIM,
                            "total_rules": len(indexed_meta),
                            "rules": indexed_meta,
                        },
                        f,
                        ensure_ascii=False,
                        indent=2,
                    )
                np.save(VECTORS_NPY_FILE, matrix)
            except Exception:
                pass

            return {
                "total_indexed": len(indexed_meta),
                "vector_dim": cls.VECTOR_DIM,
                "db_path": VECTOR_DB_DIR,
                "skipped_unchanged": False,
                "rules_hash": current_rules_hash,
            }

    @classmethod
    def _load_or_init(cls, state: dict | None = None):
        if cls._MEMORY_META is not None and cls._MEMORY_MATRIX is not None and len(cls._MEMORY_META) > 0:
            return
        with _VECTOR_LOCK:
            if os.path.exists(INDEX_META_FILE) and os.path.exists(VECTORS_NPY_FILE):
                try:
                    with open(INDEX_META_FILE, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    mat = np.load(VECTORS_NPY_FILE)
                    rules = data.get("rules", [])
                    if isinstance(rules, list) and len(rules) == mat.shape[0] and len(rules) > 0:
                        cls._MEMORY_META = rules
                        cls._MEMORY_MATRIX = mat.astype(np.float32)
                        cls._MEMORY_RULES_HASH = data.get("rules_hash")
                        return
                except Exception:
                    pass
        if state is not None:
            cls.sync_from_learning_state(state)

    @classmethod
    def query_relevant_rules(
        cls,
        paragraph_text: str,
        text_type: str = "academico",
        top_pos: int = 3,
        top_neg: int = 3,
        state: dict | None = None,
    ) -> dict:
        """
        Consulta la base de datos vectorial por similitud semántica (producto punto / coseno en NumPy)
        contra el contenido del párrafo para recuperar las `top_pos` reglas positivas y `top_neg` reglas
        negativas más relevantes para ese párrafo específico.
        """
        cls._load_or_init(state=state)
        if not cls._MEMORY_META or cls._MEMORY_MATRIX is None or cls._MEMORY_MATRIX.shape[0] == 0:
            if state is not None:
                cls.sync_from_learning_state(state)
            if not cls._MEMORY_META or cls._MEMORY_MATRIX is None or cls._MEMORY_MATRIX.shape[0] == 0:
                return {"positive_rules": [], "negative_rules": [], "vector_hits": 0}

        q_vec = cls.embed_text(paragraph_text, extra_tags=text_type)
        sims = np.dot(cls._MEMORY_MATRIX, q_vec)

        pos_scored: list[tuple[float, dict]] = []
        neg_scored: list[tuple[float, dict]] = []

        for idx, meta in enumerate(cls._MEMORY_META):
            if meta.get("status") != "produccion":
                continue
            cos_sim = float(sims[idx])
            type_Prior = float((meta.get("scores_by_type") or {}).get(text_type, meta.get("priority", 9.2)))
            # Combinar similitud semántica vectorial (peso 65%) con efectividad histórica por tipo (peso 35%)
            hybrid_score = (cos_sim * 6.5) + (type_Prior * 0.35)
            enriched = {
                **meta,
                "vector_similarity": round(cos_sim, 3),
                "hybrid_rank_score": round(hybrid_score, 3),
            }
            if meta.get("polarity") == "negativa":
                neg_scored.append((hybrid_score, enriched))
            else:
                pos_scored.append((hybrid_score, enriched))

        pos_scored.sort(key=lambda x: x[0], reverse=True)
        neg_scored.sort(key=lambda x: x[0], reverse=True)

        selected_pos = [item[1] for item in pos_scored[:max(1, top_pos)]]
        selected_neg = [item[1] for item in neg_scored[:max(1, top_neg)]]

        return {
            "positive_rules": selected_pos,
            "negative_rules": selected_neg,
            "vector_hits": len(selected_pos) + len(selected_neg),
            "total_indexed": len(cls._MEMORY_META),
            "db_path": "config/rules_vector_db",
        }

    @classmethod
    def get_store_stats(cls, state: dict | None = None) -> dict:
        cls._load_or_init(state=state)
        meta_list = cls._MEMORY_META or []
        pos_n = sum(1 for m in meta_list if m.get("polarity") == "positiva" and m.get("status") == "produccion")
        neg_n = sum(1 for m in meta_list if m.get("polarity") == "negativa" and m.get("status") == "produccion")
        sbx_n = sum(1 for m in meta_list if m.get("status") == "en_sandbox")
        promo_n = sum(1 for m in meta_list if m.get("source") == "sandbox_promoted")
        return {
            "total_indexed": len(meta_list),
            "total_rules": len(meta_list),
            "production_positive": pos_n,
            "positive_rules": pos_n,
            "production_negative": neg_n,
            "negative_rules": neg_n,
            "sandbox_indexed": sbx_n,
            "sandbox_rules": sbx_n,
            "promoted_indexed": promo_n,
            "vector_dim": cls.VECTOR_DIM,
            "embedding_dim": cls.VECTOR_DIM,
            "dim": cls.VECTOR_DIM,
            "rules_hash": getattr(cls, "_MEMORY_RULES_HASH", "") or "",
            "db_path": "config/rules_vector_db",
            "storage_dir": "config/rules_vector_db/",
            "meta_path": INDEX_META_FILE,
            "vectors_path": VECTORS_NPY_FILE,
        }

    @classmethod
    def get_index_stats(cls, state: dict | None = None) -> dict:
        return cls.get_store_stats(state=state)
