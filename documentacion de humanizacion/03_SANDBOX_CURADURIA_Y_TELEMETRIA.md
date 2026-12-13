# 03 — Sandbox A/B, Curaduría en 2 Etapas y Telemetría de Depuración (`config/learning_data.json` y `logs/debug_candidatas.json`)

> **Módulos Principales:** `app/core/learning_manager.py`, `app/config/learning_data.json`, `app/config/patrones_ia.json`, `app/logs/debug_candidatas.json`

---

## 1. Esquema Comentado de `config/learning_data.json`

El archivo `app/config/learning_data.json` (respaldado automáticamente en `learning_data.backup.json` en cada guardado atómico) almacena la memoria evolutiva del sistema. Si el archivo proviene de una versión anterior, `LearningManager._deep_fill_defaults()` rellena automáticamente cualquier llave nueva sin perder el progreso del usuario.

```jsonc
{
  "ai_accuracy_points": 100,                    // Puntaje de Precisión del Medidor (<80 Crítico, 80-119 Estándar, >=120 Maestro)
  "humanization_quality_points": 100,           // Puntaje independiente de Calidad de Humanización (<=35% IA gana +5, >45% penaliza)
  "scale_version": 10,                          // Versión actual del esquema JSON para migración automática sin KeyError
  "ollama_model": "versa-3b-v2",                // Modelo local único principal para destilación y narración
  "modelo_destilacion": "versa-3b-v2",          // Unificado al modelo local único (sincronizado automáticamente con ollama_model)
  "duel_contender_a": "versa-3b-v2",            // Contendiente A en Modo Duelo (configurable desde Laboratorio > Motor & Debug)
  "duel_contender_b": "versa-3b",               // Contendiente B en Modo Duelo (configurable desde Laboratorio > Motor & Debug)
  "realistic_ai_target_threshold": 45.0,        // Techo estricto de aprobación (<= 45.0% IA global y por párrafo)
  "binoculars_enabled": false,                  // Detector Binoculars desactivado por defecto para mantener velocidad
  "debug_telemetry_enabled": false,             // Bandera del Switch de Laboratorio (apagada por defecto en producción)
  "patrones_ia_config": "config/patrones_ia.json", // Fuente sincronizada de patrones compuestos Capa 3
  "evaluator_endpoint_url": "",                 // Endpoint HTTP opcional para evaluación híbrida Cliente-Servidor
  "sandbox_daily_quota": {                      // Presupuesto fijo diario de exploración en Sandbox A/B
    "max_daily_tests": 5,                       // Máximo N textos de prueba con reglas del Sandbox por día
    "used_today": 0,                            // Pruebas consumidas en la ventana actual
    "last_reset_timestamp": "2026-11-21 21:54:59", // Reinicio automático cada 24 horas
    "window_hours": 24
  },
  "min_calibration_words": 40,                  // Mínimo de palabras exigido por el Filtro Anti-Outliers
  "total_tests_recorded": 19,                   // Total histórico de calibraciones válidas
  "exact_hits_count": 3,                        // Calibraciones con error < 5% (+5 pts Precisión)
  "neutral_zone_count": 1,                      // Calibraciones con error entre 5% y 9.9% (0 pts)
  "penalties_count": 15,                        // Calibraciones con error >= 10% (-5 pts c/10%)
  "learned_parameters": {
    "temperature_offset": -0.02,
    "repeat_penalty_offset": 0.14,
    "detector_calibration_bias": 14.0,          // Sesgo acumulado de sincronización con el perfil de detector activo
    "uncertain_calibration_bias": 10.0,         // Sesgo para reducir la zona mixta/incierta
    "gatekeeper_threshold": 8.0,
    "max_lexical_similarity": 65.0,             // Tope máximo de similitud léxica permitido con el original
    "triage_skip_threshold": 45.0,              // Párrafos con < 45% IA en triaje se conservan intactos
    "early_stopping_min_delta": 4.0,            // Detiene la 2ª pasada si la mejora es < 4.0 puntos
    "per_paragraph_veto_threshold": 45.0,       // Umbral de veto individual por párrafo (rango 25.0–45.0; default 45.0): si cualquier párrafo supera este % IA, el Juez veta el documento y dispara reescritura focalizada solo en ese párrafo
    "realistic_ai_target_threshold": 45.0
  },
  "reglas_positivas": [ /* Lote de reglas "Qué hacer" con puntajes por tipo: academico, narrativo, descriptivo */ ],
  "reglas_negativas": [ /* Lote de reglas "Qué evitar" con puntajes por tipo: academico, narrativo, descriptivo */ ],
  "ejemplos_humanos_reales": [ /* Pool Few-Shot limpio: SOLO textos finales aprobados con 0 patrones Capa 3 */ ],
  "sandbox_rules": [ /* Reglas experimentales en pruebas A/B (requieren 3 ensayos antes de decisión) */ ],
  "colaboradores_reputacion": {                 // Sistema de reputación por autor (inicia en 50 pts)
    "usuario_local": {
      "author_id": "usuario_local",
      "points": 50,
      "promoted_count": 0,
      "discarded_count": 0,
      "consecutive_failures": 0,
      "priority_speed": "Normal (1.0x)"
    }
  },
  "mode_transition_snapshots": [ /* Snapshots automáticos al cambiar entre Crítico/Estándar/Maestro (ventana 24h) */ ],
  "outlier_rejected_log": [ /* Registro de calibraciones bloqueadas por < 40 palabras o Z-score > 2.6 */ ],
  "historial_versiones": [ /* Versiones de reglas en producción para Rollback manual o automático */ ],
  "rollback_log": [ /* Bitácora de reversiones automáticas o manuales ejecutadas */ ],
  "banned_custom_phrases": [ /* Muletillas de IA bloqueadas (separadas de sustantivos temáticos válidos) */ ],
  "valid_thematic_nouns": ["mundos", "niveles", "escenarios"], // Sustantivos protegidos que jamás se bloquean
  "feedback_history": [ /* Historial detallado de calibraciones con detectores externos */ ]
}
```

---

## 2. Filtro de Curaduría en 2 Etapas (`filter_and_classify_proposal`)

Cuando el usuario propone una recomendación o regla nueva (desde el cuadro de calibración o desde la pestaña **Laboratorio**), el sistema no la inyecta a ciegas en producción; la pasa por el **Curador en 2 Etapas** (`LearningManager.filter_and_classify_proposal`):

### Etapa 1: Rechazo Duro de Basura Técnica (`accepted: False`)
Descarta de inmediato propuestas que dañarían la gramática o saturarían al modelo 3B:
- Textos demasiado cortos ($< 12$ caracteres o $< 3$ palabras) o demasiado extensos ($> 260$ caracteres en una sola regla atómica).
- Instrucciones destructivas detectadas por `DESTRUCTIVE_RULE_PATTERNS` (ej. *"borra todos los artículos"*, *"escribe con faltas de ortografía"*, *"elimina todos los verbos"*, *"agrega asteriscos"*).
- Ruido sin contenido lingüístico (cadenas numéricas o símbolos sueltos).

### Etapa 2: Clasificación de Polaridad, Contradicción y Novedad (`accepted: True` $\rightarrow$ Sandbox A/B)
Si la regla supera la Etapa 1:
1. **Clasificación de Polaridad (`positiva` vs. `negativa`):** Determina si es una instrucción constructiva (*qué hacer*) o restrictiva (*qué prohibir*).
2. **Detección de Contradicción (`is_contradictory`):** Compara la propuesta contra las reglas consolidadas en producción (`CONSOLIDATED_RULE_ANTONYMS`). Si contradice una regla actual (por ejemplo, pedir oraciones muy largas cuando una regla base pide oraciones cortas), **no se descarta**: se etiqueta como `is_contradictory: True` para probarla empíricamente en el Sandbox y exigir **Revisión Humana** si obtiene buenos números.
3. **Cálculo de Novedad (`novelty_score`):** Calcula la distancia léxica Jaccard frente a las reglas existentes. Si `novelty_score >= 0.72`, se marca como hipótesis de **Alta Novedad (`is_high_novelty: True`)**.

---

## 3. Sandbox A/B con Cupo Fijo Diario, Reputación y Rollback Automático

```text
[ Propuesta de Regla ] --> [ Curador 2 Etapas ] --> [ Entra a sandbox_rules (0/3 ensayos) ]
                                                            |
                     (Cupo Fijo Diario: máx. N pruebas cada 24h en check_and_consume_daily_sandbox_quota)
                                                            |
                                                            v
                                           [ Completa 3 Ensayos Reales A/B ]
                                                            |
                 +------------------------------------------+------------------------------------------+
                 |                                          |                                          |
                 v                                          v                                          v
   (Promedio >= Base + 3.0%                   (Caso Límite: contradice regla             (Promedio < Base o empeora
    y sin contradicción)                       actual, alta novedad o delta 0..+2.9%)     el % Humano)
                 |                                          |                                          |
                 v                                          v                                          v
   [ PROMOVIDA A PRODUCCIÓN ]                 [ PENDIENTE DE REVISIÓN HUMANA ]           [ DESCARTADA AUTOMÁTICAMENTE ]
   - Pasa al lote 3+3 activo                  - Muestra tarjeta ámbar en Laboratorio     - Autor pierde -5 pts reputación
   - Guarda Snapshot en historial_versiones   - Botones: "Aprobar" / "Descartar"
   - Autor gana +10 pts reputación
```

### 3.1 Presupuesto Fijo Diario (`sandbox_daily_quota`)
Para evitar que un volumen alto de uso contamine textos de producción con reglas experimentales no probadas, el método `LearningManager.check_and_consume_daily_sandbox_quota` aplica un **cupo fijo diario** (configurable en Laboratorio: `3`, `5` o `10` textos por día) que se reinicia automáticamente cada **24 horas**.

### 3.2 Sistema de Reputación de Colaboradores (`colaboradores_reputacion`)
- Cada autor (`usuario_local`) inicia con **50 puntos de reputación**.
- **Regla promovida a producción:** `+10 puntos` de reputación (`Prioridad Alta (1.5x)` en la cola del Sandbox cuando supera $\ge 70$ pts).
- **Regla descartada por bajo rendimiento:** `-5 puntos` de reputación. Si acumula 3 fallos consecutivos o cae de 35 pts, su velocidad de cola pasa a `Reducida (0.5x — En enfriamiento)`.

### 3.3 Snapshot Automático por Cambio de Modo y Rollback en 24 Horas
El sistema cuenta con **dos niveles de Rollback Automático**:
1. **Rollback por Regresión de Versión (`_check_auto_rollback_on_regression`):** Cuando una regla del Sandbox es promovida a producción, se crea una nueva versión en `historial_versiones`. Si en las siguientes 2 pruebas reales el porcentaje de `% Humano` cae más de 5 puntos respecto a la línea base previa, el sistema revierte automáticamente las reglas al snapshot anterior y envía la regla causante a `revertida_cuarentena`.
2. **Snapshot y Rollback de 24h por Transición de Modo (`_create_mode_transition_snapshot` y `_check_24h_mode_transition_rollback`):** Cada vez que el puntaje provoca un cambio de estado operativo (ej. *Modo Estándar* $\rightarrow$ *Modo Crítico* o *Estándar* $\rightarrow$ *Maestro*), se guarda un snapshot en `mode_transition_snapshots` con `timestamp` y todos los parámetros previos. Durante las siguientes **24 horas**, si el promedio de `% Humano` cae más de 2.5 puntos respecto al modo anterior, se ejecuta un **rollback automático** sin intervención manual.

---

## 4. Archivo de Depuración (`logs/debug_candidatas.json`) y Refuerzo Dinámico (Pasos 7 y 8)

### 4.1 Interruptor en `Configuración > Modo Avanzado` (Paso 7)
En `VERSA v1.0`, todo el bloque técnico de **Laboratorio, Reglas & Sandbox A/B, Benchmark & Rollback, Sesgos por Detector y Motor & Debug** vive encapsulado dentro de **`Configuración > Modo Avanzado`** (`advanced_mode_switch`, **apagado `False` por defecto** para ofrecer una experiencia limpia al usuario común). Dentro de `Motor & Debug`, el interruptor **"Activar Telemetría de Rechazos (Debug)"** (`self.debug_telemetry_switch`) también nace **apagado (`False`) por defecto**.

Cuando el usuario lo enciende manualmente, cada vez que el Juez Interno rechaza una candidata o detecta un patrón sintáctico compuesto de la Capa 3, `LearningManager.log_debug_candidate_rejection` escribe una entrada en `app/logs/debug_candidatas.json` con **exactamente tres datos**:

```json
[
  {
    "patron": "Familia A: no solo X sino que también Y",
    "fragmento": "no solo reduce costos sino que también mejora la velocidad",
    "puntaje_juez": {
      "antes": 82.0,
      "despues": 67.0
    }
  }
]
```

> **Aislamiento Estricto Anti-Contaminación:** El archivo `logs/debug_candidatas.json` es **100% independiente** de `config/learning_data.json` y de `config/history.json`. Nunca se lee como fuente de ejemplos *Few-Shot* (`ejemplos_humanos_reales`) ni entra en el cálculo de calibración de puntos, garantizando que los patrones negativos jamás contaminen el aprendizaje positivo.

### 4.2 Refuerzo Dinámico de Prompts con el Top-3 de Rechazos (Paso 8)
Los modelos ligeros como `qwen2.5:3b` responden mucho mejor a **ejemplos directos contrastados** que a reglas gramaticales abstractas. Por ello, antes de construir los prompts de `narracion_A()` y `narracion_B()`:

1. `LearningManager.get_top_frequent_debug_patterns(top_n=3)` inspecciona `logs/debug_candidatas.json` (cuando existe y tiene registros) y cuenta la frecuencia de cada `"patron"` rechazado.
2. Toma los **3 patrones más frecuentes** y, mediante `build_dynamic_debug_prohibitions_block(top_n=3)`, genera un ejemplo concreto de lo que **no debe escribir** seguido de **cómo suena ese mismo contenido sin esa construcción**:
   ```text
   Evita especialmente estos giros detectados en rechazos recientes (usa la forma natural):
   - No escribas: «no solo reduce costos sino que también mejora la velocidad» → Escribe así sin esa estructura: «reduce costos y además mejora la velocidad».
   - No escribas: «creando un impacto positivo en la industria» → Escribe así sin esa estructura: «y mejora el resultado positivo en la industria».
   - No escribas: «abrió nuevas puertas para el equipo técnico» → Escribe así sin esa estructura: «permite avanzar en el equipo técnico».
   ```
3. Este bloque se inyecta dinámicamente en la sección de prohibiciones de `narracion_A` y `narracion_B`.

---

## 5. Secciones Vivas para Mantenimiento Futuro

- **[ACTUALIZAR AQUÍ — Nuevas Reglas Promovidas del Sandbox a Producción]:**
  - Reglas actualmente en pruebas A/B (`sandbox_rules` en `learning_data.json`):
    - `sbx_1795328168_0`: Prohibición de filtrar frases del prompt en la salida (*"Sí, acabo de leer estos puntos..."*).
    - `sbx_1795328168_1`: Traducción de vocabulario corporativo/académico denso (*"implicaciones sustanciales"*, *"transferencia tecnológica"*) a explicaciones cotidianas conservando términos técnicos reales.
    - `sbx_1795328168_2`: Penalización de cierres moralizantes y exigencia de artículos definidos.
    - `sbx_1795327609_2`: Validación contra palabras duplicadas seguidas (*"código de código"*) y exigencia de sujeto y predicado completos.
- **[ACTUALIZAR AQUÍ — Estadísticas del Top-3 de `logs/debug_candidatas.json`]:** Documentar aquí los patrones que más se repitan durante las sesiones de prueba con el Switch encendido.


---

## 6. Estado de Fábrica y Privacidad para Release (`VERSA v1.0`)
- **Modelo y telemetría de fábrica:** `ollama_model: "versa-3b-v2"` (con soporte seleccionable para `versa-3b` y fallback automático a `qwen2.5:3b`), `debug_telemetry_enabled: false`, `binoculars_enabled: false`, `multi_model_duel_enabled: false`, `banned_custom_phrases` depuradas a 17 muletillas reales de IA y exclusión total de `app/logs/` (`*.log`, `*.jsonl`) en el empaquetado.
- **Limpieza de fábrica verificada:** `learning_data.json` sin historiales ni textos de pruebas (`total_tests_recorded: 0`, `feedback_history: []`, `ejemplos_humanos_reales: []`), `history.json: []`, `draft_autosave.json` vacío, `human_reference_examples.json` vacío y `learning_data.backup.json` eliminado.
- **Encapsulado UX:** Laboratorio, Sandbox A/B, Sesgos por Detector, `Cargar texto de muestra` y Telemetría de depuración permanecen ocultos bajo `Configuración > Modo Avanzado` (apagado por defecto).
