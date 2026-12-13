# 02 — Juez Interno de 3 Capas y Sistema de Calibración (`core/ai_detector.py` y `core/learning_manager.py`)

> **Módulos Principales:** `app/core/ai_detector.py` (`StrictAdversarialAuditor`), `app/core/evaluator_service.py` (`HybridEvaluatorAssemblerService`), `app/core/learning_manager.py` (`LearningManager`), `app/core/vector_rules_store.py` (`LocalRulesVectorStore`), `app/config/patrones_ia.json`
>
> **Actualización VERSA `v1.0` (`scale_version: 10`):**
> - **Techo estricto $\le 45.0\%$ IA:** `realistic_ai_target_threshold = 45.0` y `per_paragraph_veto_threshold = 45.0`.
> - **Fórmula Global Ponderada por Palabras + `MAD * 0.15` (`v10.34`):** `promedio_ponderado = sum(ai_i * palabras_i) / sum(palabras_i)` y **`ai_global_realista = min(99.6, promedio_ponderado + 0.15 * MAD)`**, exponiendo `paragraphs_needing_review` y `review_notice` para señalar qué párrafos individuales superan `45%` en el Mapa de Calor.
> - **Calibración Quirúrgica ZeroGPT (`v10.33`):** `detector_calibration_bias` recalibrado a **`14.0`** y lista `banned_custom_phrases` depurada a 17 muletillas reales de IA (sin palabras comunes del español).
> - **Desacoplamiento de Similitud / Calco (`v10.35`–`v10.38`):** `copy_penalty` **NO** se suma a `combined_score` ni al `% IA`; se reporta aparte mediante **`copy_similarity_pct`**, **`copy_risk_alert`** (`> 65%`) y **`copy_notice`**, mientras `text_humanizer.py` desempata copias perezosas (`is_lazy_copy >= 72%`) en `variants.sort()` sin distorsionar la métrica estadística de `% IA`.
> - **Doble Puntaje Separado:** `ai_accuracy_points` (*Precisión del Medidor*) y `humanization_quality_points` (*Calidad de Humanización*).
> - **Métricas Avanzadas Integradas:** MATTR-25 (`calculate_mattr`), Legibilidad INFLESZ, Fidelidad Semántica anti-alucinación, detector de Párrafo Hamburguesa / oraciones interminables (`>30` palabras), calcos sintácticos del inglés, trigramas IA y blindaje de citas APA/IEEE.
> - **Rendimiento:** Patrones regex precompilados (`_COMPILED_*` y `_LAYER3_REGEX_CACHE`), caché en RAM en `LearningManager` y **Binoculars** desactivado por defecto (`binoculars_enabled = False`, activable en `Configuración > Modo Avanzado > Motor & Debug`).
> - **Referencia Opcional de Estilo Humano (`human_style_reference`):** `StrictAdversarialAuditor.audit_text(..., modality=...)` consulta en RAM (`LearningManager.get_modality_style_baseline`) la longitud media de oración y el *burstiness* objetivo de los ejemplos manuales curados de la modalidad activa (`config/human_reference_examples.json`) como referencia estilística sin alterar el techo $\le 45\%$ IA ni la fórmula de puntos.
> - **Señales NLP de spaCy (`spacy_nlp_audit`):** `audit_text(..., postprocess_meta=...)` penaliza oraciones sin verbo conjugado (`+14` pts c/u, máx. `28`), baja diversidad sintáctica de aperturas (`3+` inicios consecutivos con igual `pos_`, `+12` pts), exceso de parches deterministas (`patch_count > 4`, `+10` pts) y cierres de moraleja vacíos residuales (`+10` pts), registrando toda decisión exclusivamente en `judge_decisions_log`.

---

## 1. Arquitectura Secuencial del Juez Interno de 3 Capas

El **Juez Interno** (`StrictAdversarialAuditor.audit_text`) no depende de prompts ni de la autoevaluación del LLM; ejecuta un pipeline determinista en Python de **3 capas secuenciales** donde las Capas 1 y 2 calculan el puntaje estadístico y léxico base (`0–100`), y la **Capa 3** aplica una penalización dura e independiente sobre el texto ensamblado.

```text
+-----------------------------------------------------------------------------------+
|                   TEXTO CANDIDATO / DOCUMENTO ENSAMBLADO (\n\n)                   |
+-----------------------------------------+-----------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
| CAPA 1: CÁLCULO ESTADÍSTICO BASE (0 - 100)                                        |
| - Burstiness (Coeficiente de variación CV = std / mean de longitudes de oración)  |
| - Perplejidad estimada (Riqueza léxica RTTR de Guiraud + Burstiness - Penaliz.)   |
| - Entropía de Shannon, GLTR Top-10 Ratio y Z-Score de marca de agua por bigramas  |
| - Sesgo calibrado con detectores externos (detector_calibration_bias)             |
+-----------------------------------------+-----------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
| CAPA 2: CONECTORES SIMPLES Y VALIDACIÓN ELIMINATORIA DE INTEGRIDAD                |
| - Revisión granular oración por oración (HIGH_SEVERITY_PATTERNS, MEDIUM_ROBOTIC)  |
| - Gerundios iniciales (-ando / -iendo) y gerundios de cola (", permitiendo...")   |
| - Validación anti-telegrama, calcos ("riesga", "mundoides") y similitud <= 65%    |
| - Validador de Integridad: Rango 85%-115% palabras + Preservación de glosario     |
|   ==> Produce: {puntaje_antes_penalizacion} (% Humano Base) y {ai_antes_capa3}    |
+-----------------------------------------+-----------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
| CAPA 3: PATRONES SINTÁCTICOS COMPUESTOS (PENALIZACIÓN DURA E INDEPENDIENTE)       |
| - Evalúa Regex de config/patrones_ia.json sobre todo el texto ensamblado:         |
|   * Familia A (Correlativas): "no solo X sino (que también) Y", "tanto X como Y"  |
|   * Familia B (Cierres de impacto): "abrió nuevas puertas", "creando un impacto"  |
|   * Familia C (Tripartitas): "X con..., Y a través de... y Z mediante..."         |
| - Corrección directa: Resta entre 10 y 15 puntos por coincidencia a Humanidad     |
|   ==> Produce: {puntaje_despues_penalizacion} (% Humano Final) y {ai_probability} |
+-----------------------------------------------------------------------------------+
```

---

## 2. Detalle Técnico de las 3 Capas

### 2.1 Capa 1: Cálculo Estadístico Base (`0–100`)
En `StrictAdversarialAuditor.audit_text` (`app/core/ai_detector.py`):
1. **Burstiness (Varianza de ritmo):**
   - Se calcula sobre el vector de longitudes de oración en palabras:
     $$\text{Burstiness (CV)} = \frac{\sigma_{\text{longitudes}}}{\mu_{\text{longitudes}}}$$
   - Si $\text{CV} < 0.28$ en un texto de 2 o más oraciones, se aplica una penalización rítmica (`rhythm_penalty += 22.0`).
   - Además, `TextPostProcessor.check_burstiness_and_lengths` verifica por párrafo que exista contraste real (al menos una oración corta $\le 8$ palabras o variación no uniforme).
2. **Entropía de Shannon y Riqueza de Guiraud (RTTR):**
   - Mide la diversidad de vocabulario mediante $\text{RTTR} = \frac{|V|}{\sqrt{N}}$ y la entropía de distribución de frecuencias $H = -\sum p_i \log_2(p_i)$.
3. **GLTR Top-10 Ratio y Z-Score de Marca de Agua:**
   - Mide la concentración de tokens altamente predecibles (`PREDICTABLE_TOKENS`) y evalúa la distribución hash SHA-256 de bigramas consecutivos (`watermark_z_score`).
4. **Sesgo de Calibración Sincronizado (`detector_calibration_bias` y `uncertain_calibration_bias`):**
   - Si el texto presenta cualquier alerta estructural o léxica, el puntaje bruto incorpora `calibration_bias * 0.55` para alinearse con el rigor real de GPTZero, Turnitin y ZeroGPT.

### 2.2 Capa 2: Conectores Simples y Validación Eliminatoria de Integridad
Evalúa cada oración de forma granular (`sentence_audits`) y el párrafo en su conjunto:
- **Patrones de Alta Severidad (`HIGH_SEVERITY_PATTERNS`, `+36.0` pts IA c/u):** Muletillas como *"en el vertiginoso mundo actual"*, *"cabe destacar"*, *"en conclusión"*, *"sin lugar a dudas"*, *"catalizador"*, *"paradigma"*, *"sinergia"*, *"atemporal y revolucionario"*.
- **Giros Robóticos de Severidad Media (`MEDIUM_SEVERITY_ROBOTIC`, `+22.0` pts IA c/u):** *"permite optimizar"*, *"con el objetivo de"*, *"desempeña un papel"*, *"resulta fundamental"*.
- **Gerundios Iniciales y de Cola (`+38.0` y `+30.0` pts IA):** Detecta cualquier oración que inicie con `-ando/-iendo` (`TextPostProcessor.starts_with_gerund`) o cláusulas finales como `", permitiendo..."`, `", garantizando..."`, `", fomentando..."`.
- **Muletillas Aprendidas (`banned_custom_phrases`):** Penaliza con `+34.0` pts cualquier frase bloqueada por el usuario, protegiendo siempre los sustantivos temáticos válidos (`COMMON_THEMATIC_NOUNS_WHITELIST` como *"mundos"*, *"niveles"*, *"escenarios"*).
- **Validación Eliminatoria de Integridad, Sentido y Coherencia (`TextPostProcessor.validate_candidate_integrity`):**
  1. **Rango de extensión `85%–115%`:** Descarta candidatas truncadas o infladas fuera del rango de palabras permitido.
  2. **Anti-Telegrama y Gramática:** Rechaza textos con discordancias gramaticales (`GRAMMAR_DISCORDANCE_PATTERNS`), calcos del inglés (`"riesga"`), palabras inventadas (`"mundoides"`) o preguntas inventadas (`¿?`) ausentes en el original.
  3. **Protección de Glosario Técnico y Cifras:** Verifica que no se haya perdido ninguna fecha, porcentaje, sigla científica (`CO2`, `H2O`, `ATP`) ni sustantivo técnico extraído en el Paso 3.
  4. **Control Anti-Copia Desacoplado (`copy_similarity_pct` / `copy_risk_alert`):** Calcula la similitud léxica frente al original (`0–100%`) y levanta `copy_risk_alert = True` + `copy_notice` cuando supera el `65.0%`, **sin sumar penalización al `% IA` estadístico**. En la selección de candidatas (`text_humanizer.py`), `is_lazy_copy = (copy_similarity_pct >= 72.0)` garantiza que una reescritura real venza siempre a una copia literal.

Al concluir la Capa 2 se obtiene el puntaje base:
- `puntaje_antes_penalizacion` (`human_prob_before_layer3`)
- `ai_antes_capa3` (`ai_prob_before_layer3`)

### 2.3 Capa 3: Patrones Sintácticos Compuestos (Penalización Dura e Independiente)
Implementada en `StrictAdversarialAuditor.evaluate_layer3_compound_patterns(text)` y sincronizada con `app/config/patrones_ia.json`.

A diferencia de la Capa 2, **la penalización de la Capa 3 NO se promedia** con el cálculo estadístico: funciona como una **resta directa al puntaje final estimado de humanidad** (de **-10 a -15 puntos por coincidencia**), evitando aprobar textos con buena varianza estadística que conserven estructuras marca de agua de ChatGPT.

| Familia Sintáctica | Patrones Compuestos Detectados (Regex en `patrones_ia.json`) | Penalización Directa a Humanidad |
| :--- | :--- | :---: |
| **Familia A:** Construcciones correlativas con estructura fija | 1. `"no solo X sino que también Y"`<br>2. `"no solo X sino Y"`<br>3. `"tanto X como Y"`<br>4. `"si bien X también Y"` | **-13 a -15 pts** por coincidencia |
| **Familia B:** Cierres de impacto genérico (verbo + sustantivo abstracto) | 1. `"abrió nuevas puertas"` (y conjugaciones de *abrir puertas*)<br>2. `"enfrentar los retos actuales"` (*abordar/superar desafíos*)<br>3. `"transformar el panorama"` (*redefinir el panorama*)<br>4. `"marcar un hito"`<br>5. `"creando un impacto"` (*generando un impacto*) | **-13 a -14 pts** por coincidencia |
| **Familia C:** Enumeraciones tripartitas con preposición variada | Listas donde aparece `"X con ..., Y a través de ... y Z mediante ..."` dentro de la misma oración o en oraciones consecutivas. | **-15 pts** por coincidencia |

Fórmula de corrección directa en Capa 3:
$$\text{Humanidad}_{\text{final}} = \max\left(0.0,\; \text{Humanidad}_{\text{antes\_capa3}} - \sum \text{Penalizaciones}_{\text{Capa 3}}\right)$$
$$\text{IA}_{\text{final}} = \min\left(99.6,\; \text{IA}_{\text{antes\_capa3}} + \sum \text{Penalizaciones}_{\text{Capa 3}}\right)$$

---

## 3. Regla de Desempate por Longitud ($\le 3.0$ Puntos)

Cuando el Juez Interno compara las candidatas generadas en paralelo (`narracion_A` vs. `narracion_B` en `core/text_humanizer.py` o las versiones ensambladas en `core/evaluator_service.py`):

1. **Criterio Primario:** Menor número de coincidencias en Capa 3 (`0` patrones compuestos), aprobación del Validador de Integridad (`85%–115%`) y menor porcentaje de IA (`ai_probability`).
2. **Regla de Desempate por Longitud ($\Delta \le 3.0$ puntos):**
   - Si las dos mejores candidatas tienen el mismo estado de validez y la diferencia entre sus puntajes del juez es **menor o igual a 3.0 puntos** (`abs(score_A - score_B) <= 3.0`), el Juez Interno aplica el desempate por concisión:
   - **Gana la candidata cuya cantidad de palabras esté más cerca de `{longitud_objetivo}` (`90%` del original) o sea más concisa dentro del rango válido**, premiando la densidad informativa sin relleno.

---

## 4. Sistema de Calibración con Detectores Externos y Rangos Evolutivos

### 4.1 Fórmula Inamovible de Puntos por Margen de Error (`calculate_points_delta`)
En la sección inferior de la interfaz (**"Calibración Permanente con 3 Métricas Reales"**), el usuario ingresa los porcentajes arrojados por un detector externo (**GPTZero**, **Turnitin**, **ZeroGPT**):
1. `% Humano Real`
2. `% Incierto Real`
3. `% IA Real`

El método `LearningManager.calculate_points_delta` normaliza las 3 métricas reales para que sumen $100\%$ y calcula el margen de error absoluto frente a la estimación interna (`abs_error`):

| Zona de Precisión | Margen de Error (`abs_error`) | Cambio en Puntos (`delta_points`) | Efecto en Contadores y Sesgo |
| :--- | :---: | :---: | :--- |
| **Acierto Preciso (`hit`)** | `< 5.0%` | **`+5 puntos`** (`+1` unidad) | Incrementa `exact_hits_count`. Consolida las reglas 3+3 aplicadas. |
| **Zona Neutra (`neutral`)** | `5.0%` a `9.9%` | **`0 puntos`** | Incrementa `neutral_zone_count`. Mantiene el puntaje actual sin penalizar. |
| **Penalización por Desfase (`penalty`)** | `>= 10.0%` | **`-5 puntos` por cada bloque completo de `10%`** (`-int(abs_error // 10) * 5`) | Incrementa `penalties_count` y ajusta `detector_calibration_bias` (+25% del error con signo) para sincronizar el rigor del Juez Interno. |

> **Blindaje Anti-Outliers (`validate_calibration_anti_outlier`):** Antes de alterar los puntos o el sesgo en `config/learning_data.json`, el sistema verifica que el texto evaluado tenga **al menos 40 palabras** (`min_calibration_words: 40`) y que el resultado no sea un valor atípico estadístico extremo ($Z > 2.6$) para esa categoría de texto (`academico`, `narrativo`, `descriptivo`). Si es un outlier ruidoso o un fragmento corto de prueba, lo registra en `outlier_rejected_log` sin alterar los puntos ni el sesgo.

### 4.2 Sistema de Doble Puntaje Separado: Precisión vs. Calidad (`ai_accuracy_points` y `humanization_quality_points`)
En `app/core/learning_manager.py`, VERSA desacopla explícitamente dos métricas independientes para evitar que un buen diagnóstico del juez sea castigado cuando el LLM falló (o viceversa):

1. **Precisión del Medidor (`ai_accuracy_points` — `calculate_points_delta`):**
   - **Qué mide:** qué tan cerca estuvo la predicción del Juez Interno (`estimated_ai`) del porcentaje real reportado por el detector externo (`real_external_ai`).
   - **Fórmula:** $\text{error} = |\text{estimated\_ai} - \text{real\_external\_ai}|$:
     - $\text{error} < 5.0\%$ → **`+5 pts`** (`hit`)
     - $5.0\% \le \text{error} \le 9.9\%$ → **`0 pts`** (`neutral`)
     - $\text{error} \ge 10.0\%$ → **`-5 × floor(error / 10)` pts** (`penalty`) y ajuste de `detector_calibration_bias`.
2. **Calidad de Humanización (`humanization_quality_points` — `calculate_quality_points_delta`):**
   - **Qué mide:** exclusivamente si el texto humanizado final venció al detector externo (`real_external_ai`), sin depender de la predicción interna.
   - **Fórmula exacta del código (`learning_manager.py`):**
     - `real_external_ai <= 35.0%` → **`+5 pts`** (`Calidad Aprobada`)
     - `35.1% <= real_external_ai <= 45.0%` → **`0 pts`** (`Zona Neutra de Calidad`)
     - `real_external_ai > 45.0%` → **`-5 × ceil((real_external_ai - 45.0) / 10.0)` pts** (`Penalización de Calidad`; ej. `72% IA` → `ceil(27/10) = 3` bloques → `-15 pts`).
3. **Interpretación conjunta en UI:** Si el Juez Interno advirtió `70% IA` y GPTZero confirmó `72% IA`, **Precisión gana `+5 pts`** (el medidor fue exacto) mientras **Calidad pierde `-15 pts`** (el texto aún debe mejorarse). Ambas métricas se muestran separadas en la barra superior (`Precisión | Calidad`) y en la vista `Auditoría`.

### 4.3 Comparador Diff Visual e Interacción con el Mapa de Calor (`app/ui/text_view.py`)
En `TextHumanizerView._render_auditoria_view(orig_text, hum_text, m_aft, diff_breakdown)`:
1. **Extracción y tachado de clichés eliminados (`removed_cliches_wrap`):**
   - Escanea `orig_text` con los patrones precompilados de `TextPostProcessor._COMPILED_AI_CLICHE_REPLACEMENTS` y `_COMPILED_CLICHE_OPENINGS`.
   - Cualquier frase presente en el original que haya desaparecido de `hum_text` se renderiza como chip rojo (`ALERT_AI_BG` / `ALERT_AI_RED`) con ícono de cierre y estilo **`ft.TextDecoration.LINE_THROUGH`** (tachado), mostrando hasta 12 clichés eliminados.
2. **Comparador Lado a Lado por Párrafo (`diff_side_by_side_col`):**
   - Segmenta ambos textos mediante `TextHumanizerEngine.split_paragraphs_strict` y alinea cada `Original — Párrafo #N` (izquierda, tono secundario) frente a `Humanizado — Párrafo #N` (derecha, encabezado verde `SAFE_HUMAN_GREEN` y texto claro `#E6E8EC`) dentro de un panel colapsable (`_toggle_side_by_side_diff`).
3. **Interacción con el Mapa de Calor de Auditoría:**
   - En la vista **Texto**, el switch **Mapa de Calor** resalta oraciones individuales según su nivel de riesgo (`HEATMAP_LOW_BG`, `HEATMAP_MED_BG`, `HEATMAP_HIGH_BG`).
   - En la vista **Auditoría**, el mismo desglose `m_aft["paragraph_scores"]` alimenta las tarjetas colapsables por párrafo debajo del Diff Visual: las tarjetas que cumplen (`<= 45% IA` y sin veto) nacen colapsadas para mantener limpieza visual, mientras que las tarjetas con **Veto individual (`> per_paragraph_veto_threshold`), `> 45% IA` o fallo de integridad** se auto-expanden automáticamente con chips rápidos de calificación (`0 / 25 / 50 / 75 / 100%`).

### 4.4 Estados Operativos (Evolución por Rangos de Puntos)
El método `LearningManager.get_evolution_tier(points)` adapta automáticamente el comportamiento del motor según los puntos acumulados (`ai_accuracy_points`):

| Estado Operativo | Rango de Puntos | Color en UI | Umbral Gatekeeper Base | Meta Realista (`realistic_ai_target_threshold`) | Comportamiento Automático del Motor |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Modo Crítico** (`critico`) | `< 80 pts` | Rojo (`#EF4444`) | `8.0%` | `≤ 45.0% IA` | Activa variación estructural máxima, inversión de orden de ideas (`force_idea_inversion: True`), `repeat_penalty_boost: +0.04` y priorización estricta de todas las reglas del usuario. |
| **Modo Estándar** (`estandar`) | `80 – 119 pts` | Ámbar (`#F59E0B`) | `8.5%` | `≤ 45.0% IA` | Balance calibrado entre naturalidad y velocidad con selección dinámica de reglas 3 Positivas + 3 Negativas por tipo de texto. |
| **Modo Optimizado / Maestro** (`maestro`) | `>= 120 pts` | Verde (`#10B981`) | `9.5%` | `≤ 45.0% IA` | Inyecta ejemplos humanos reales (*Few-Shot*) de máxima calificación (`use_master_templates: True`) y convergencia rápida con *Early Stopping*. |

---

## 5. Secciones Vivas para Mantenimiento Futuro

- **[ACTUALIZAR AQUÍ — Nuevos Patrones en `config/patrones_ia.json`]:** Cuando se identifiquen nuevas estructuras recurrentes en las Familias A, B o C, documentar su expresión regular y su penalización (`-10` a `-15` pts) en la tabla de la Sección 2.3.
- **[ACTUALIZAR AQUÍ — Ajustes de Pesos Estadísticos]:** Registrar cualquier ajuste futuro en los coeficientes de `detector_calibration_bias` o `uncertain_calibration_bias`.
