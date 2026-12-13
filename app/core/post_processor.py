import re
import random
import difflib
from .nlp_guard import SpacyNLPGuard


class TextPostProcessor:
    """
    Capa de Limpieza de Formato y Validación de Calidad Real en Python (Sin Parches Mecánicos):
    1. Limpieza exclusiva de formato: elimina prefijos de asistente, Markdown (*, **, #, `),
       saltos de línea internos, preguntas inventadas y signos raros (; — –).
       PROHIBIDO inyectar frases prefabricadas o reemplazar palabras con muletillas fijas.
    2. Cálculo de Similitud Léxica Real (`compute_lexical_similarity`): detecta tanto copia
       directa como reordenamiento de oraciones copiadas (rechaza si > 65%).
    3. Detectores puros de fallos lingüísticos (gerundio inicial, 'De + infinitivo' sin sentido,
       calcos del inglés como 'riesga', palabras deformes como 'mundoides', exceso de adjetivos
       o falta de variación de longitud de oraciones).
    """

    ASSISTANT_PREFIX_PATTERNS = [
        r"^\s*(?:siguiendo|según|con\s+base\s+en)\s+los\s+(?:datos|puntos)[^,.:]*[,:\s]+",
        r"^\s*(?:sí,\s*acabo\s+de\s+leer[^.!?\n]*[.!?:]\s*)",
        r"^\s*(?:acabo\s+de\s+leer[^.!?\n]*[.!?:]\s*)",
        r"^\s*(?:aquí tienes|claro[,:]?|sí[,:]?|por supuesto[,:]?|a continuación[,:]?|texto reescrito[,:]?|párrafo reescrito[,:]?|versión humanizada[,:]?|resultado[,:]?|reescritura[,:]?|paso\s*\d+[,:]?|viñetas[,:]?|datos importantes[,:]?|datos clave[,:]?|nota[,:]?|explicación[,:]?)[^:\n]{0,45}:\s*",
        r"^\s*(?:sí,\s+|claro,\s+)(?=[A-ZÁÉÍÓÚÑa-záéíóúñ])",
        r"^\s*(?:aquí está(?:n)?|te presento)[^:\n]{0,40}:\s*",
    ]

    PROMPT_LEAK_REGEX = re.compile(
        r"(?:^\s*(?:s[ií]|claro)\s*,|\bacabo\s+de\s+leer\b|^\s*(?:siguiendo|seg[uú]n|con\s+base\s+en)\s+los\s+(?:datos|puntos)[^,.:]*[,:\s]+)",
        flags=re.IGNORECASE,
    )
    # Blindaje anti-fugas de decisiones del Juez / meta-comentarios e instrucciones internas (precompilado)
    JUDGE_META_LEAK_REGEX = re.compile(
        r"(?:"
        r"\bel\s+juez\s+(?:rechaz[oó]|indic[oó]|se[ñn]al[oó]|marc[oó]|detect[oó]|exigi[oó]|pidi[oó]|advirti[oó]|vet[oó]|evalu[oó]|aprob[oó]|descart[oó])|"
        r"\b(?:rechazad[oa]\s+por\s+el\s+juez|seg[uú]n\s+el\s+juez|fallo\s+del\s+juez|decisi[oó]n\s+del\s+juez|juez\s+interno)\b|"
        r"\bpresencia\s+de\s+errores\b|"
        r"\b(?:estos\s+|los\s+)?datos\s+clave(?:\s+sobre\s+el\s+tema|\s+indican|\s+muestran|\s+mencionados|\s+anteriores)?\b|"
        r"\b(?:siguiendo|seg[uú]n|conforme\s+a)\s+las\s+instrucciones(?:\s+del\s+sistema)?\b|"
        r"\bdirectiva\s+de\s+apertura\b|"
        r"\ben\s+la\s+rotaci[oó]n\s*\d*\b|"
        r"\brotaci[oó]n\s+\d+\b|"
        r"\bencuadre\s+[ab]\b|"
        r"\binstrucciones\s+del\s+sistema\b|"
        r"\b(?:versi[oó]n\s+corregida|p[aá]rrafo\s+corregido|intento\s+(?:anterior|previo)|correcci[oó]n\s+obligatoria|penalizaci[oó]n\s+de\s+capa)\b"
        r")",
        flags=re.IGNORECASE,
    )
    DUPLICATE_WORD_REGEX = re.compile(
        r"\b([a-záéíóúüñA-ZÁÉÍÓÚÜÑ]{3,})\s+(?:de\s+)?\1\b",
        flags=re.IGNORECASE,
    )

    # Punto 12: Detector de citas académicas APA (Autor, 2024) / (Autor et al., 2023) y referencias IEEE [1] / [1, 2]
    ACADEMIC_CITATION_REGEX = re.compile(
        r"(?:\(\s*[A-ZÁÉÍÓÚÜÑ][A-Za-zÁÉÍÓÚÜÑáéíóúüñ\s&.,;-]{0,48}?(?:et\s+al\.?,?\s*)?(?:19|20)\d{2}[a-z]?(?:\s*,\s*p{1,2}\.?\s*\d+(?:-\d+)?)?\s*\)|\[\s*\d+(?:\s*[-,]\s*\d+)*\s*\])"
    )

    # Candado de Persona Gramatical (modos estándar y académico): detecta intrusión de 1ª persona
    FIRST_PERSON_MARKERS_RE = re.compile(
        r"(?:"
        r"\b(?:en\s+mi\s+opini[oó]n|a\s+mi\s+parecer|a\s+mi\s+juicio|desde\s+mi\s+punto\s+de\s+vista|"
        r"personalmente|para\s+m[ií]|por\s+mi\s+parte|seg[uú]n\s+mi\s+experiencia|mi\s+experiencia|mi\s+punto\s+de\s+vista)\b|"
        r"\bme\s+(?:preocupa|parece|interesa|sorprende|llama\s+la\s+atenci[oó]n|gustar[ií]a|pregunto|resulta|doy\s+cuenta|consta|encanta|molesta)\b|"
        r"\b(?:creo|pienso|opino|considero|siento|estimo|entiendo|supongo|dir[ií]a|encuentro|observo|noto|percibo)\s+que\b|"
        r"\b(?:he\s+(?:visto|notado|observado|encontrado|comprobado|aprendido)|puedo\s+(?:decir|ver|afirmar|asegurar))\b|"
        r"\b(?:yo|conmigo)\b|"
        r"\b(?:nosotros|nosotras|nuestr[oa]s?|nos\s+(?:preocupa|parece|interesa|resulta)|"
        r"creemos\s+que|pensamos\s+que|consideramos\s+que|vemos\s+que|podemos\s+ver)\b"
        r")",
        flags=re.IGNORECASE,
    )

    # Punto 10: Calcos sintácticos literales del inglés y trigramas estadísticos frecuentes de IA
    ENGLISH_SYNTACTIC_CALQUES = [
        (r"\b(?:jueg(?:a|an|ue|uen)|jug(?:ar|[oó]|ando|ado))\s+un\s+rol\b", "jugar un rol"),
        (r"\bhac(?:er|e|en|iendo|ía|erle)\s+sentido\b", "hacer sentido"),
        (r"\bbasad[oa]s?\s+en\s+esto\b", "basado en esto"),
        (r"\baplic(?:ar|a|an|[oó]|ando)\s+para\b", "aplicar para"),
        (r"\btom(?:ar|a|an|[oó]|ando)\s+lugar\b", "tomar lugar"),
        (r"\ben\s+orden\s+a\b", "en orden a"),
        (r"\bdireccion(?:ar|a|an|[oó])\s+(?:el\s+)?problema\b", "direccionar el problema"),
    ]

    AI_STATISTICAL_TRIGRAMS = (
        "un papel crucial",
        "un papel fundamental",
        "en el ámbito",
        "una amplia gama",
        "de manera significativa",
        "de forma significativa",
        "en última instancia",
        "un enfoque integral",
        "en constante evolución",
        "de vital importancia",
        "un impacto significativo",
        "a lo largo de",
    )

    # Calcos del inglés, palabras inventadas/deformes o alucinaciones reportadas
    NONSENSE_AND_CALQUE_PATTERNS = [
        r"\briesga\b",
        r"\briesgan\b",
        r"\bmundoides\b",
        r"\bcaldificativo\b",
        r"\bpreceptibles\b",
        r"\bnucelares\b",
        r"\bmicrotúbululos\b",
        r"\bprocrastinativa\b",
        r"\bprincipalito\b",
        r"\bcámarones\b",
        r"\bnintendillo\b",
        r"\bcuartecinco\b",
        r"\bmiedos\s+musculares\b",
        r"\bardor\s+articulares\b",
        r"\bdolor\s+articulares\b",
        r"\bfatiga\s+extremada\b",
        r"\basco\s+mecánico\b",
        r"\blugar\s+suelto\b",
        r"\baquí\s+y\s+now\b",
        r"\b(?:however|furthermore|moreover|therefore|nevertheless|although|while\s+the)\b",
        r"[\u4e00-\u9fff\u3040-\u30ff\u0400-\u04ff]",
    ]

    # Frases genéricas prefabricadas prohibidas (por si aparecieran en algún texto)
    BANNED_INJECTED_FILLERS = [
        "el resultado cambió toda esa etapa",
        "su impacto se nota de inmediato",
        "esa decisión transformó todo el conjunto",
        "ese cambio marcó una diferencia clara",
        "así funciona este proceso en conjunto",
        "el cambio ya se nota",
        "ahí está la diferencia real",
        "no basta con la teoría",
        "la práctica exige otro ritmo",
        "nadie quiere perder el paso",
        "los hechos lo confirman hoy",
        "ese detalle lo cambia todo",
    ]

    GRAMMAR_DISCORDANCE_PATTERNS = [
        r"\b(?:el|un|este|ese)\s+[a-záéíóúñ]+(?:or|ar|ón|al)\s+[a-záéíóúñ]+(?:ares|ores|ales|ibles)\b",
        r"\b(?:ardor|dolor|temor|miedo|factor|nivel|riesgo|proceso|sistema|efecto)\s+(?:musculares|articulares|corporales|cerebrales|digitales|sociales|globales|naturales)\b",
        r"\b(?:una|la|esta)\s+[a-záéíóúñ]+(?:ión|dad|tud)\s+(?:completo|intenso|preciso|continuo|directo)\b",
        r"(?:^|[.!?]\s+)De\s+[a-záéíóúñ]+(?:ar|er|ir)\s+[^.!?]{5,},\s*(?:funciona|es|son|permite|logra)\b",
        r"\bfunciona\s+como\s+un\s+en\s+el\b",
        r"\balrededor\s+de\s+su\s+de\s+forma\b",
    ]

    GRANDILOQUENT_PAIR_PATTERNS = [
        r"\batemporal\s+y\s+revolucionari[oa]s?\b",
        r"\brevolucionari[oa]s?\s+y\s+atemporal(?:es)?\b",
        r"\búnic[oa]s?\s+e\s+intrincad[oa]s?\b",
        r"\bintrincad[oa]s?\s+y\s+únic[oa]s?\b",
        r"\bobra\s+maestra\s+atemporal\b",
        r"\btrabajo\s+maestro\s+atemporal\b",
        r"\bpuente\s+social\s+indiscutible\b",
        r"\buniverso\s+sensorial\b",
        r"\bcalidez\s+inconfundible\b",
        r"\bsu\s+magia\s+comienza\b",
    ]

    GRANDILOQUENT_SINGLE_ADJECTIVES = {
        "atemporal", "revolucionario", "revolucionaria", "intrincado", "intrincada",
        "trascendental", "invaluable", "meticuloso", "meticulosa", "multifacético",
        "multifacética", "catalizador", "paradigma", "sinergia", "inigualables",
        "proeza", "exhaustivo", "exhaustiva", "indiscutible", "inconfundible",
    }

    GERUND_REGEX = re.compile(r"^[A-ZÁÉÍÓÚÜÑa-záéíóúüñ]+(?:ando|iendo|yendo)\b", re.IGNORECASE)

    # =========================================================================
    # PUNTO 1: DOBLE FILTRO DE PALABRAS Y CLICHÉS PROHIBIDOS (ENTRADA Y SALIDA)
    # =========================================================================
    CLICHE_OPENING_STRIP_PATTERNS = [
        r"(?:^|(?<=[.!?]\s))(?:en\s+el\s+(?:vertiginoso\s+)?mundo\s+actual|en\s+la\s+era\s+digital|en\s+un\s+panorama\s+en\s+constante\s+evoluci[oó]n)\s*,\s*",
        r"(?:^|(?<=[.!?]\s))(?:en\s+conclusi[oó]n|en\s+resumen|en\s+[uú]ltima\s+instancia|sin\s+lugar\s+a\s+dudas|en\s+este\s+contexto|en\s+este\s+sentido|por\s+consiguiente|asimismo|finalmente|igualmente\s+trascendental)\s*,\s*",
        r"(?:^|(?<=[.!?]\s))(?:adem[aá]s\s*,\s*|por\s+otro\s+lado\s*,\s*)?(?:cabe\s+(?:destacar|se[ñn]alar|mencionar|resaltar)|es\s+(?:importante|fundamental|esencial)\s+(?:destacar|mencionar|se[ñn]alar|resaltar))\s+que\s+",
    ]

    AI_CLICHE_REPLACEMENTS = [
        (r"\bva\s+m[aá]s\s+all[aá]\s+de\s+las\s+estad[ií]sticas\b", "supera los registros numéricos"),
        (r"\bexcelencia\s+sostenida\b", "regularidad constante"),
        (r"\bleyenda\s+absoluta\b", "referente histórico"),
        (r"\bgloria\s+m[aá]xima\b", "mayor título"),
        (r"\bcap[ií]tulo\s+m[aá]s\s+conmovedor\b", "momento decisivo"),
        (r"\bimplicaciones\s+sustanciales\b", "efectos directos"),
        (r"\batemporal\s+y\s+revolucionari[oa]s?\b", "influyente"),
        (r"\brevolucionari[oa]s?\s+y\s+atemporal(?:es)?\b", "influyente"),
        (r"\b[uú]nic[oa]s?\s+e\s+intrincad[oa]s?\b", "detallada"),
        (r"\bobra\s+maestra\s+atemporal\b", "obra destacada"),
        (r"\bpuente\s+social\s+indiscutible\b", "punto de encuentro"),
        (r"\buniverso\s+sensorial\b", "conjunto de aromas y sabores"),
        (r"\bcalidez\s+inconfundible\b", "ambiente agradable"),
        (r"\bsu\s+magia\s+comienza\b", "el proceso empieza"),
        (r"\bsin\s+precedentes\b", "notable"),
        (r"\beficiencia\s+operativa\b", "trabajo diario"),
        (r"\bsoluciones\s+integrales\b", "herramientas prácticas"),
        (r"\bnavegar\s+(?:con\s+[eé]xito\s+)?hacia\s+el\s+futuro\b", "avanzar a largo plazo"),
        (r"\ben\s+un\s+panorama\s+en\s+constante\s+evoluci[oó]n\b", "actualmente"),
        (r"\ben\s+el\s+(?:vertiginoso\s+)?mundo\s+actual\b", "hoy"),
        (r"\ben\s+la\s+era\s+digital\b", "hoy"),
        (r"\bcabe\s+(?:destacar|se[ñn]alar|mencionar|resaltar)\s+que\b", ""),
        (r"\bes\s+(?:importante|fundamental)\s+(?:destacar|mencionar|se[ñn]alar)\s+que\b", ""),
        (r"\ben\s+[uú]ltima\s+instancia\s*,?\b", ""),
        (r"\bsin\s+lugar\s+a\s+dudas\s*,?\b", ""),
        (r"\ben\s+conclusi[oó]n\s*,?\b", ""),
        (r"\ben\s+resumen\s*,?\b", ""),
        (r"\ben\s+este\s+contexto\s*,?\b", ""),
        (r"\bigualmente\s+trascendental\b", "también relevante"),
        (r"\bun\s+catalizador\s+crucial\b", "un impulso directo"),
        (r"\bcatalizador\b", "impulso"),
        (r"\bparadigma\s+multifac[eé]tico\b", "escenario complejo"),
        (r"\bparadigma\b", "modelo"),
        (r"\bsinergia\s+fundamental\b", "colaboración directa"),
        (r"\bsinergia\b", "colaboración"),
        (r"\bmultifac[eé]tic([oa]s?)\b", r"complej\1"),
        (r"\bmeticulos([oa]s?)\b", r"cuidados\1"),
        (r"\binvaluable\b", "muy útil"),
        (r"\bmundoides\b", "mundos"),
        (r"\bpreceptibles\b", "visibles"),
        (r"\bcaldificativo\b", "calificativo"),
        (r"\briesga\b", "corre el riesgo de"),
        (r"\briesgan\b", "corren el riesgo de"),
        (r"\b(?:jueg(?:a|an|ue|uen)|jug(?:ar|[oó]|ando|ado))\s+un\s+rol\b", "cumplir una función"),
        (r"\bhac(?:er|e|en|iendo|ía|erle)\s+sentido\b", "tener sentido"),
        (r"\bbasad[oa]s?\s+en\s+esto\b", "con estos datos"),
        (r"\baplic(?:ar|a|an|[oó]|ando)\s+para\b", "solicitar"),
        (r"\bun\s+papel\s+crucial\b", "una función importante"),
        (r"\bun\s+papel\s+fundamental\b", "una parte central"),
        (r"\ben\s+el\s+[aá]mbito\s+de\b", "en"),
        (r"\buna\s+amplia\s+gama\s+de\b", "varios"),
        (r"\bde\s+manera\s+significativa\b", "de forma clara"),
        (r"\bde\s+forma\s+significativa\b", "de forma clara"),
    ]

    # =========================================================================
    # PUNTO 5: MAPA DE REPARACIÓN AUTOMÁTICA DE GERUNDIOS DE COLA TRAS COMA
    # =========================================================================
    TAIL_GERUND_CONJUGATION_MAP = {
        "ganando": ("Así gana", "Así ganó"),
        "rompiendo": ("Con ello rompe", "Con ello rompió"),
        "consolidando": ("Así consolida", "Así consolidó"),
        "demostrando": ("Con esto demuestra", "Con eso demostró"),
        "permitiendo": ("Esto permite", "Eso permitió"),
        "destacando": ("Allí destaca", "Allí destacó"),
        "garantizando": ("Así asegura", "Así aseguró"),
        "fomentando": ("Con ello impulsa", "Con ello impulsó"),
        "impulsando": ("Esto impulsa", "Eso impulsó"),
        "logrando": ("Así logra", "Así logró"),
        "facilitando": ("Esto facilita", "Eso facilitó"),
        "asegurando": ("Así asegura", "Así aseguró"),
        "promoviendo": ("Con ello promueve", "Con ello promovió"),
        "estableciendo": ("Así establece", "Así estableció"),
        "sentando": ("Con ello sienta", "Con ello sentó"),
        "haciendo": ("Esto hace", "Eso hizo"),
        "convirtiendo": ("Así convierte", "Así convirtió"),
        "convirtiéndose": ("Así se convierte", "Así se convirtió"),
        "eliminando": ("Con ello elimina", "Con ello eliminó"),
        "completando": ("Así completa", "Así completó"),
        "marcando": ("Con esto marca", "Con eso marcó"),
        "dejando": ("Así deja", "Así dejó"),
        "alcanzando": ("Con ello alcanza", "Con ello alcanzó"),
        "superando": ("Así supera", "Así superó"),
        "obteniendo": ("Con ello obtiene", "Con ello obtuvo"),
        "generando": ("Esto genera", "Eso generó"),
        "creando": ("Esto crea", "Eso creó"),
        "reduciendo": ("Así reduce", "Así redujo"),
        "formando": ("Con ello forma", "Con ello formó"),
        "teniendo": ("Además tiene", "Además tuvo"),
        "utilizando": ("Para ello utiliza", "Para ello utilizó"),
        "aplicando": ("Así aplica", "Así aplicó"),
        "desarrollando": ("Con esto desarrolla", "Con eso desarrolló"),
        "produciendo": ("Esto produce", "Eso produjo"),
        "manteniendo": ("Así mantiene", "Así mantuvo"),
        "ofreciendo": ("Además ofrece", "Además ofreció"),
        "mejorando": ("Con ello mejora", "Con ello mejoró"),
        "aumentando": ("Así aumenta", "Así aumentó"),
        "evitando": ("De ese modo evita", "De ese modo evitó"),
    }

    # Precompilación única de expresiones regulares al cargar la clase (Optimización de rendimiento)
    _COMPILED_ASSISTANT_PREFIXES = [re.compile(p, flags=re.IGNORECASE) for p in ASSISTANT_PREFIX_PATTERNS]
    _COMPILED_ENGLISH_CALQUES = [(re.compile(p, flags=re.IGNORECASE), lbl) for p, lbl in ENGLISH_SYNTACTIC_CALQUES]
    _COMPILED_NONSENSE = [re.compile(p, flags=re.IGNORECASE) for p in NONSENSE_AND_CALQUE_PATTERNS]
    _COMPILED_GRAMMAR = [re.compile(p, flags=re.IGNORECASE) for p in GRAMMAR_DISCORDANCE_PATTERNS]
    _COMPILED_GRANDILOQUENT = [re.compile(p, flags=re.IGNORECASE) for p in GRANDILOQUENT_PAIR_PATTERNS]
    _COMPILED_CLICHE_OPENINGS = [re.compile(p, flags=re.IGNORECASE) for p in CLICHE_OPENING_STRIP_PATTERNS]
    _COMPILED_AI_CLICHE_REPLACEMENTS = [(re.compile(p, flags=re.IGNORECASE), repl) for p, repl in AI_CLICHE_REPLACEMENTS]
    _COMPILED_BANNED_FILLERS = [
        re.compile(rf"(?:^|(?<=[.!?])\s+){re.escape(f)}[.!?]?", flags=re.IGNORECASE)
        for f in BANNED_INJECTED_FILLERS
    ]

    # =========================================================================
    # ARQUITECTURA HÍBRIDA: TABLAS DETERMINISTAS CON ROTACIÓN (CAPA 2, CAPA 3, COMODINES Y MORALEJAS)
    # =========================================================================
    _CONNECTOR_ROTATION_RULES = [
        (re.compile(r"(?:^|(?<=[.!?]\s))sin\s+embargo\s*,", re.IGNORECASE), ["Pero", "Aun así,", "Con todo,", "Ahora bien,"]),
        (re.compile(r"(?:^|(?<=[.!?]\s))adem[aá]s\s*,", re.IGNORECASE), ["También,", "Aparte de eso,", "Junto a esto,", "Sumado a esto,"]),
        (re.compile(r"(?:^|(?<=[.!?]\s))por\s+otro\s+lado\s*,", re.IGNORECASE), ["En cambio,", "Por su parte,", "A la vez,", "En otro plano,"]),
        (re.compile(r"(?:^|(?<=[.!?]\s))por\s+lo\s+tanto\s*,", re.IGNORECASE), ["Por eso,", "Así que", "De ese modo,", "Con ello,"]),
        (re.compile(r"(?:^|(?<=[.!?]\s))asimismo\s*,", re.IGNORECASE), ["También,", "De igual forma,", "Del mismo modo,"]),
        (re.compile(r"(?:^|(?<=[.!?]\s))en\s+consecuencia\s*,", re.IGNORECASE), ["Por eso,", "Como resultado,", "Así,"]),
        (re.compile(r"(?:^|(?<=[.!?]\s))finalmente\s*,", re.IGNORECASE), ["Por último,", "Al final,", "Para cerrar,"]),
        (re.compile(r"(?:^|(?<=[.!?]\s))no\s+obstante\s*,", re.IGNORECASE), ["Pero", "Aun así,", "Pese a eso,"]),
    ]

    _LAYER3_SEMANTIC_ROTATION_RULES = [
        (
            re.compile(r"\bno\s+solo\s+([^.;!?]{3,90}?)(?:,\s*|\s+)sino\s+(?:que\s+)?(?:tambi[eé]n\s+)?([^.;!?]{3,90})", re.IGNORECASE),
            [r"\1 y además \2", r"\1, junto con \2", r"\1 y también \2"],
        ),
        (
            re.compile(r"\btanto\s+([^.;!?]{2,60}?)\s+como\s+([^.;!?]{2,60})", re.IGNORECASE),
            [r"\1 y \2", r"\1 junto con \2", r"\1 además de \2"],
        ),
        (
            re.compile(r"\babr(?:i[oó]|e|en|iendo)\s+nuevas\s+puertas\b", re.IGNORECASE),
            ["crea opciones nuevas", "permite otros caminos", "da paso a nuevos enfoques"],
        ),
        (
            re.compile(r"\b(?:enfrentar|abordar|superar)\s+los\s+(?:retos|desaf[ií]os)\s+actuales\b", re.IGNORECASE),
            ["resolver los problemas de hoy", "atender las fallas actuales", "responder a las exigencias actuales"],
        ),
        (
            re.compile(r"\b(?:transformar|redefinir)\s+el\s+panorama\b", re.IGNORECASE),
            ["cambiar la situación", "modificar el escenario", "alterar el estado actual"],
        ),
        (
            re.compile(r"\bmarcar\s+un\s+hito\b", re.IGNORECASE),
            ["abrir una etapa distinta", "señalar un punto clave", "dejar una referencia clara"],
        ),
        (
            re.compile(r"\b(?:creando|generando)\s+un\s+impacto(?:\s+(?:positivo|duradero|profundo|significativo))?\b", re.IGNORECASE),
            ["con un efecto directo", "con resultados visibles", "con consecuencias claras"],
        ),
    ]

    # Tabla determinista de "palabras comodín de IA" con rotación y soporte de género/número
    _AI_WILDCARD_ROTATION_RULES = [
        (re.compile(r"\bcrucial(?:es)?\b", re.IGNORECASE), ["clave", "central", "decisivo", "importante"]),
        (re.compile(r"\bfundamental(?:es)?\b", re.IGNORECASE), ["básico", "esencial", "central", "necesario"]),
        (re.compile(r"\brobust[oa]s?\b", re.IGNORECASE), ["sólido", "firme", "estable", "confiable"]),
        (re.compile(r"\bpanorama\b", re.IGNORECASE), ["escenario", "situación", "contexto", "cuadro"]),
        (re.compile(r"\b[aá]mbito\b", re.IGNORECASE), ["campo", "sector", "terreno", "entorno"]),
        (re.compile(r"\boptimizar\b", re.IGNORECASE), ["mejorar", "ajustar", "aprovechar mejor", "agilizar"]),
        (re.compile(r"\bimplementar\b", re.IGNORECASE), ["aplicar", "poner en marcha", "adoptar", "usar"]),
        (re.compile(r"\bmultifac[eé]tic[oa]s?\b", re.IGNORECASE), ["complejo", "variado", "amplio"]),
        (re.compile(r"\bsignificativ[oa]s?\b", re.IGNORECASE), ["claro", "notable", "marcado", "visible"]),
    ]

    # Detector de "cierres de moraleja" vacíos (Anti-Resumen)
    _MORAL_CLOSING_PATTERNS = [
        re.compile(r"\bse\s+considera\s+una\s+base\s+s[oó]lida\s+para\b", re.IGNORECASE),
        re.compile(r"\blo\s+que\s+permite\s+mejorar\b", re.IGNORECASE),
        re.compile(r"\bva\s+m[aá]s\s+all[aá]\s+de\b[^.!?]{0,80}\b(?:se\s+transforma\s+en|se\s+convierte\s+en)\b", re.IGNORECASE),
        re.compile(r"\bsienta\s+las\s+bases\s+para\s+un\s+futuro\b", re.IGNORECASE),
        re.compile(r"\babre\s+el\s+camino\s+hacia\b", re.IGNORECASE),
        re.compile(r"\brepresenta\s+un\s+paso\s+(?:clave|decisivo|importante)\s+hacia\b", re.IGNORECASE),
        re.compile(r"\bdemuestra\s+la\s+importancia\s+de\b", re.IGNORECASE),
        re.compile(r"\bresulta\s+(?:esencial|clave|vital)\s+para\s+el\s+futuro\b", re.IGNORECASE),
    ]

    @classmethod
    def _apply_semantic_rotations(cls, text: str, rng: random.Random | None = None) -> tuple[str, int]:
        """Sustitución semántica determinista con rotación aleatoria de Capa 2 y Capa 3."""
        if not text:
            return "", 0
        r = rng or random.Random()
        w = text
        patches = 0

        for rx_c, alts in cls._CONNECTOR_ROTATION_RULES:
            if rx_c.search(w):
                def _repl_c(m: re.Match, options=alts) -> str:
                    nonlocal patches
                    patches += 1
                    chosen = r.choice(options)
                    return chosen
                w = rx_c.sub(_repl_c, w)

        for rx_l3, alts in cls._LAYER3_SEMANTIC_ROTATION_RULES:
            if rx_l3.search(w):
                chosen_tpl = r.choice(alts)
                new_w, n_sub = rx_l3.subn(chosen_tpl, w)
                if n_sub > 0:
                    w = new_w
                    patches += n_sub

        w = re.sub(r"\s{2,}", " ", w).strip()
        return w, patches

    @classmethod
    def replace_ai_wildcard_words(cls, text: str, rng: random.Random | None = None) -> tuple[str, int]:
        """Sustituye palabras comodín de IA con rotación cotidiana respetando género y número."""
        if not text:
            return "", 0
        r = rng or random.Random()
        w = text
        patches = 0
        for rx_w, alts in cls._AI_WILDCARD_ROTATION_RULES:
            if rx_w.search(w):
                def _repl_w(m: re.Match, options=alts) -> str:
                    nonlocal patches
                    patches += 1
                    orig_tok = m.group(0)
                    chosen = r.choice(options)
                    return SpacyNLPGuard.inflect_replacement_for_word(orig_tok, chosen)
                w = rx_w.sub(_repl_w, w)
        return w, patches

    @classmethod
    def detect_and_trim_moral_closing(
        cls,
        text: str,
        distillation_terms: list[str] | None = None,
        trim: bool = True,
    ) -> dict:
        """
        Detector de 'cierres de moraleja' (Anti-Resumen):
        Revisa la última oración del párrafo; si coincide con una plantilla genérica optimista
        y NO aporta cifras, fechas ni términos clave de la destilación, la marca y (si hay >= 2
        oraciones y `trim=True`) la recorta limpiamente.
        """
        if not text or not text.strip():
            return {"text": "", "moral_closing_detected": False, "trimmed": False, "matched_sentence": ""}
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
        if not sents:
            return {"text": text.strip(), "moral_closing_detected": False, "trimmed": False, "matched_sentence": ""}

        last_s = sents[-1]
        is_moral = any(rx.search(last_s) for rx in cls._MORAL_CLOSING_PATTERNS)
        if not is_moral:
            return {"text": text.strip(), "moral_closing_detected": False, "trimmed": False, "matched_sentence": ""}

        # Verificar si aporta datos numéricos o términos técnicos clave de la destilación
        has_numbers = bool(re.search(r"\b\d+(?:[.,]\d+)?%?\b", last_s))
        last_low = last_s.lower()
        has_key_term = any(
            str(t).strip().lower() in last_low
            for t in (distillation_terms or [])
            if str(t).strip() and len(str(t).strip()) >= 4
        )
        if has_numbers or has_key_term:
            return {"text": text.strip(), "moral_closing_detected": False, "trimmed": False, "matched_sentence": ""}

        if trim and len(sents) >= 2:
            return {
                "text": " ".join(sents[:-1]).strip(),
                "moral_closing_detected": True,
                "trimmed": True,
                "matched_sentence": last_s,
            }
        return {
            "text": text.strip(),
            "moral_closing_detected": True,
            "trimmed": False,
            "matched_sentence": last_s,
        }

    @classmethod
    def preprocess_hybrid_deterministic(
        cls,
        text: str,
        protected_terms: list[str] | None = None,
        rng: random.Random | None = None,
    ) -> dict:
        """
        Pre-procesador determinista (antes de enviar a Ollama):
        1) Blinda citas y términos protegidos (`XCITA1X` / `XTERM1X`).
        2) Sustitución semántica rotada de conectores Capa 2 y patrones marca de agua Capa 3.
        3) Rompe oraciones >30 palabras usando el corte seguro de spaCy (`VerbForm=Fin`).
        """
        if not text or not text.strip():
            return {"text": "", "placeholder_map": {}, "patch_count": 0, "splits_applied": 0}
        shielded, pmap = SpacyNLPGuard.shield_placeholders(text.strip(), protected_terms=protected_terms)
        rotated, p_rot = cls._apply_semantic_rotations(shielded, rng=rng)
        split_txt, splits_n = SpacyNLPGuard.safe_split_long_sentences(rotated, max_words=30)
        return {
            "text": split_txt,
            "placeholder_map": pmap,
            "patch_count": p_rot + splits_n,
            "splits_applied": splits_n,
        }

    @classmethod
    def postprocess_hybrid_deterministic(
        cls,
        text: str,
        original_paragraph: str = "",
        protected_terms: list[str] | None = None,
        banned_phrases: list[str] | None = None,
        distillation_terms: list[str] | None = None,
        placeholder_map: dict[str, str] | None = None,
        recent_openings: list[str] | None = None,
        recent_connectors: list[str] | None = None,
        rng: random.Random | None = None,
    ) -> dict:
        """
        Post-procesador determinista de doble capa (después de Ollama):
        - Blinda placeholders (`XCITA1X`/`XTERM1X`), limpia clichés/fugas/Capa 2/Capa 3,
          sustituye palabras comodín de IA con rotación y género/número, verifica repetición
          a nivel documento, aplica Guardián DET+NOUN y corte seguro de spaCy, recorta cierres
          de moraleja vacíos, cuenta `patch_count` (bandera `excess_patches` si > 4) y restaura placeholders.
        """
        if not text or not text.strip():
            return {
                "text": "",
                "patch_count": 0,
                "excess_patches": False,
                "det_noun_fixes": 0,
                "splits_applied": 0,
                "moral_closing_detected": False,
                "doc_repetition_detected": False,
            }
        r = rng or random.Random()
        working = text.strip()
        local_pmap = dict(placeholder_map or {})
        if not local_pmap:
            working, local_pmap = SpacyNLPGuard.shield_placeholders(working, protected_terms=protected_terms)

        patch_count = 0

        # 1. Limpiar fugas del Juez/prompt y clichés/prohibidas
        working, leaks = cls.strip_judge_meta_leaks(working)
        patch_count += len(leaks)
        before_cl = working
        working = cls.clean_ai_cliches_and_banned(working, banned_phrases=banned_phrases, protected_terms=protected_terms)
        if working != before_cl:
            patch_count += 1

        # 2. Sustitución semántica rotada de conectores Capa 2 y patrones Capa 3
        working, p_sem = cls._apply_semantic_rotations(working, rng=r)
        patch_count += p_sem

        # 3. Tabla determinista de palabras comodín de IA con rotación y concordancia
        working, p_wild = cls.replace_ai_wildcard_words(working, rng=r)
        patch_count += p_wild

        # 4. Memoria anti-repetición a nivel documento (primeras 3 palabras o conector repetido)
        doc_rep = False
        first3 = " ".join(re.findall(r"[a-záéíóúüñ]+", working.lower())[:3])
        if first3 and recent_openings and first3 in recent_openings:
            doc_rep = True
            # Intentar variar si inicia con conector repetido
            m_lead = re.match(r"^([A-ZÁÉÍÓÚÜÑ][a-záéíóúüñ]+(?:\s+[a-záéíóúüñ]+)?)\s*,\s*", working)
            if m_lead:
                working = working[m_lead.end():].strip()
                if working and working[0].islower():
                    working = working[0].upper() + working[1:]
                patch_count += 1
        if recent_connectors:
            for rc in recent_connectors:
                if rc and re.match(rf"^{re.escape(rc)}\b", working, flags=re.IGNORECASE):
                    doc_rep = True
                    working = re.sub(rf"^{re.escape(rc)}\s*,?\s*", "", working, count=1, flags=re.IGNORECASE).strip()
                    if working and working[0].islower():
                        working = working[0].upper() + working[1:]
                    patch_count += 1
                    break

        # 5. Guardián de concordancia DET + NOUN y corte seguro de oraciones >30 palabras (spaCy)
        working, det_fixes, _det_details = SpacyNLPGuard.fix_det_noun_agreement(working)
        patch_count += det_fixes
        working, splits_n = SpacyNLPGuard.safe_split_long_sentences(working, max_words=30)
        patch_count += splits_n

        # 6. Detector de cierres de moraleja vacíos (Anti-Resumen)
        moral_res = cls.detect_and_trim_moral_closing(working, distillation_terms=distillation_terms, trim=True)
        working = moral_res["text"]
        if moral_res["moral_closing_detected"]:
            patch_count += 1

        # 7. Restaurar placeholders XCITA1X / XTERM1X
        working = SpacyNLPGuard.restore_placeholders(working, local_pmap)
        working = re.sub(r"\s{2,}", " ", working).strip()

        return {
            "text": working,
            "patch_count": patch_count,
            "excess_patches": patch_count > 4,
            "det_noun_fixes": det_fixes,
            "splits_applied": splits_n,
            "moral_closing_detected": bool(moral_res["moral_closing_detected"]),
            "moral_closing_trimmed": bool(moral_res["trimmed"]),
            "doc_repetition_detected": doc_rep,
        }

    @classmethod
    def detect_judge_meta_leaks(cls, text: str) -> list[str]:
        """Detecta cualquier fuga de decisiones del Juez o meta-comentarios del motor en el texto."""
        if not text or not text.strip():
            return []
        hits: list[str] = []
        for m in cls.JUDGE_META_LEAK_REGEX.finditer(text):
            frag = re.sub(r"\s+", " ", m.group(0)).strip()
            if frag and frag.lower() not in {h.lower() for h in hits}:
                hits.append(frag)
        return hits

    @classmethod
    def strip_judge_meta_leaks(cls, text: str) -> tuple[str, list[str]]:
        """
        Elimina cualquier oración o cláusula que filtre meta-comentarios del Juez o del prompt
        (ej. 'el juez rechazó...', 'presencia de errores', 'datos clave', 'siguiendo las instrucciones').
        """
        if not text or not text.strip():
            return "", []
        leaks = cls.detect_judge_meta_leaks(text)
        if not leaks:
            return text.strip(), []
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
        kept = [s for s in sents if not cls.JUDGE_META_LEAK_REGEX.search(s)]
        if kept:
            return " ".join(kept).strip(), leaks
        # Si todas las oraciones tenían fuga, purgar al menos las frases exactas
        cleaned = cls.JUDGE_META_LEAK_REGEX.sub("", text)
        cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,;:")
        return cleaned, leaks

    @classmethod
    def check_reference_example_contamination(
        cls,
        candidate_text: str,
        original_paragraph: str,
        reference_examples: list[str] | None,
    ) -> dict:
        """
        Validador anti-contaminación de ejemplos Few-Shot humanos:
        Verifica que ninguna palabra distintiva (>= 6 letras, no stopword), nombre propio
        ni trigrama exclusivo del ejemplo de referencia se haya filtrado dentro del párrafo generado.
        """
        cand = (candidate_text or "").strip()
        orig = (original_paragraph or "").strip()
        refs = [str(r or "").strip() for r in (reference_examples or []) if str(r or "").strip()]
        if not cand or not refs:
            return {"contaminated": False, "leaked_tokens": [], "leaked_ngrams": []}

        stop_es = getattr(cls, "STOPWORDS_ES", set()) | {
            "cuando", "porque", "aunque", "mientras", "después", "antes", "también", "todavía",
            "siempre", "nunca", "mucho", "muchos", "muchas", "donde", "quienes", "sobre", "entre",
            "puede", "pueden", "hacer", "tiene", "tienen", "forma", "manera", "tiempo", "parte",
            "ejemplo", "cambio", "trabajo", "hecho", "mejor", "mayor", "menor", "mismo", "misma",
        }

        orig_words = set(re.findall(r"\b[a-záéíóúüñ]{4,}\b", orig.lower()))
        cand_words_list = re.findall(r"\b[a-záéíóúüñ]{4,}\b", cand.lower())
        cand_words_set = set(cand_words_list)

        # Nombres propios intermedios en los ejemplos de referencia que NO existen en el original
        ref_proper = set()
        for r_txt in refs:
            for m in re.finditer(r"(?<![.!?]\s)(?<!^)\b([A-ZÁÉÍÓÚÜÑ][a-záéíóúüñ]{3,})\b", r_txt):
                w_low = m.group(1).lower()
                if w_low not in orig_words and w_low not in stop_es:
                    ref_proper.add(w_low)

        ref_distinctive = set()
        ref_trigrams = set()
        for r_txt in refs:
            rw = re.findall(r"\b[a-záéíóúüñ]{4,}\b", r_txt.lower())
            for w in rw:
                if len(w) >= 6 and w not in orig_words and w not in stop_es:
                    ref_distinctive.add(w)
            for i in range(max(0, len(rw) - 2)):
                tri = " ".join(rw[i:i + 3])
                if tri not in orig.lower():
                    ref_trigrams.add(tri)

        leaked_proper = sorted(w for w in ref_proper if w in cand_words_set)
        leaked_distinctive = sorted(w for w in ref_distinctive if w in cand_words_set)
        cand_joined = " ".join(cand_words_list)
        leaked_ngrams = [tri for tri in ref_trigrams if tri in cand_joined][:3]

        contaminated = bool(leaked_proper) or bool(leaked_ngrams) or (len(leaked_distinctive) >= 3)
        return {
            "contaminated": contaminated,
            "leaked_tokens": (leaked_proper + leaked_distinctive)[:5],
            "leaked_ngrams": leaked_ngrams,
        }

    @classmethod
    def clean_ai_cliches_and_banned(
        cls,
        texto: str,
        banned_phrases: list[str] | None = None,
        thematic_whitelist: set[str] | list[str] | None = None,
        protected_terms: list[str] | None = None,
    ) -> str:
        """
        Punto 1 — Doble filtro de palabras y clichés prohibidos (Entrada y Salida):
        Elimina o neutraliza:
        a) Muletillas y cierres cliché de IA (HIGH_SEVERITY_PATTERNS y cierres como
           'va más allá de las estadísticas', 'excelencia sostenida', 'leyenda absoluta',
           'gloria máxima', 'capítulo más conmovedor', 'implicaciones sustanciales').
        b) Frases personalizadas de `banned_custom_phrases` en `config/learning_data.json`,
           respetando siempre `COMMON_THEMATIC_NOUNS_WHITELIST` y los términos técnicos protegidos.
        """
        if not texto or not texto.strip():
            return ""

        w = texto.strip()
        whitelist_low = {str(x).strip().lower() for x in (thematic_whitelist or []) if str(x).strip()}
        whitelist_low.update({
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
        })
        protected_low = {str(p).strip().lower() for p in (protected_terms or []) if str(p).strip()}

        # 1. Limpiar aperturas de plantilla IA al inicio de oración (regex precompilados)
        for op_rx in cls._COMPILED_CLICHE_OPENINGS:
            w = op_rx.sub("", w)

        # 2. Reemplazar o neutralizar clichés de alta severidad y cierres grandilocuentes
        for rx_comp, repl_val in cls._COMPILED_AI_CLICHE_REPLACEMENTS:
            w = rx_comp.sub(repl_val, w)

        # 3. Limpiar frases personalizadas de banned_custom_phrases (respetando whitelist y términos técnicos)
        if banned_phrases:
            for bp in banned_phrases:
                bp_clean = str(bp or "").strip().strip("\"'“”‘’.,;:")
                if not bp_clean or len(bp_clean) < 3:
                    continue
                bp_low = bp_clean.lower()
                if bp_low in whitelist_low or bp_low in protected_low:
                    continue
                if any(bp_low in p_term for p_term in protected_low):
                    continue
                if bp_low in ("de + infinitivo", "error crítico"):
                    continue
                # Si la frase bloqueada está seguida de coma al inicio, quitar con la coma
                w = re.sub(
                    rf"(?:^|(?<=[.!?]\s)){re.escape(bp_clean)}\s*,\s*",
                    "",
                    w,
                    flags=re.IGNORECASE,
                )
                w = re.sub(
                    rf"(?<!\w){re.escape(bp_clean)}(?!\w)",
                    "",
                    w,
                    flags=re.IGNORECASE,
                )

        # 4. Normalizar espacios, comas huérfanas y mayúsculas tras punto
        w = re.sub(r"\s+([.,;:!?])", r"\1", w)
        w = re.sub(r",\s*,+", ",", w)
        w = re.sub(r"(?:^|(?<=[.!?]\s)),\s*", "", w)
        w = re.sub(r"\s{2,}", " ", w).strip(" ,;")

        # Asegurar mayúscula inicial en cada oración tras limpiar aperturas
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", w) if s.strip()]
        fixed_sents = []
        for s in sents:
            s_c = s.lstrip(" ,;:-")
            if s_c:
                s_c = s_c[0].upper() + s_c[1:]
                fixed_sents.append(s_c)
        return " ".join(fixed_sents) if fixed_sents else w

    _COMPILED_PAST_MARKERS = re.compile(
        r"\b(?:fue|fueron|era|eran|estuvo|tuvo|hizo|logró|ganó|permitió|comenzó|lanzó|creó|llegó|marcó|dejó|pasó|convirtió|alcanzó|superó|obtuvo|19\d\d|20[0-2]\d)\b",
        flags=re.IGNORECASE,
    )
    _COMPILED_TAIL_GERUND_KNOWN = re.compile(
        r",\s+(" + "|".join(sorted(TAIL_GERUND_CONJUGATION_MAP.keys(), key=len, reverse=True)) + r")\b(\s+que\b)?",
        flags=re.IGNORECASE,
    )
    _COMPILED_TAIL_GERUND_GENERIC = re.compile(
        r",\s+([a-záéíóúüñ]{3,})(ando|iendo)\b",
        flags=re.IGNORECASE,
    )

    @classmethod
    def repair_tail_gerunds(cls, text: str) -> dict:
        """
        Punto 5 — Reparación automática de gerundios de cola tras coma:
        Detecta gerundios de cola tras coma (', ganando...', ', rompiendo...', ', consolidando...',
        ', demostrando...', ', permitiendo...', etc.), corta la coma en punto ('. ') y transforma
        el gerundio en un verbo conjugado coherente con el tiempo verbal de la oración previa.
        """
        if not text or not text.strip():
            return {"text": "", "repaired_count": 0, "repairs": []}

        w = text.strip()
        repairs: list[str] = []

        # Detectar si el párrafo predomina en pasado (pretérito/imperfecto o fechas históricas)
        use_past = bool(cls._COMPILED_PAST_MARKERS.search(w))

        def _repl_known(match: re.Match) -> str:
            g_word = match.group(1).lower()
            has_que = bool(match.group(2))
            pres_v, past_v = cls.TAIL_GERUND_CONJUGATION_MAP.get(g_word, ("Así logra", "Así logró"))
            chosen_v = past_v if use_past else pres_v
            if has_que and not chosen_v.lower().endswith(" que"):
                chosen_v = f"{chosen_v} que"
            repairs.append(f"«, {g_word}» → «. {chosen_v}»")
            return f". {chosen_v}"

        w = cls._COMPILED_TAIL_GERUND_KNOWN.sub(_repl_known, w)

        # Regla genérica de respaldo para cualquier otro gerundio de cola tras coma (', <raíz>ando' / ', <raíz>iendo')
        def _repl_generic(match: re.Match) -> str:
            stem = match.group(1).lower()
            suffix = match.group(2).lower()
            full_g = stem + suffix
            if full_g in {"cuando", "mando", "bando", "blando", "comando"}:
                return match.group(0)
            if suffix == "ando":
                conj = (stem + "ó") if use_past else (stem + "a")
            else:
                conj = (stem + "ió") if use_past else (stem + "e")
            repairs.append(f"«, {full_g}» → «. Además, {conj}»")
            return f". Además, {conj}"

        w = cls._COMPILED_TAIL_GERUND_GENERIC.sub(_repl_generic, w)

        # Limpiar puntuación doble si quedó algún '..'
        w = re.sub(r"\.\s*\.", ".", w)
        w = re.sub(r"\s{2,}", " ", w).strip()
        return {
            "text": w,
            "repaired_count": len(repairs),
            "repairs": repairs,
        }

    STOPWORDS_ES = {
        "el", "la", "los", "las", "un", "una", "unos", "unas", "de", "del", "a", "al",
        "en", "con", "por", "para", "sin", "sobre", "entre", "hacia", "hasta", "desde",
        "y", "e", "o", "u", "ni", "que", "como", "cuando", "donde", "quien", "quienes",
        "cual", "cuales", "cuyo", "cuya", "se", "su", "sus", "mi", "tu", "nos", "le",
        "les", "lo", "es", "son", "fue", "era", "eran", "ser", "está", "están", "este",
        "esta", "estos", "estas", "ese", "esa", "esos", "esas", "aquel", "aquella",
        "más", "menos", "muy", "ya", "no", "sí", "también", "solo", "pero", "sino",
        "porque", "ya", "así", "cada", "todo", "toda", "todos", "todas", "otro", "otra",
    }

    @classmethod
    def strip_markdown_clean(cls, text: str, keep_bullets: bool = False) -> str:
        """
        Limpiador de símbolos por código (Regex):
        Elimina asteriscos (*, **), almohadillas (#), viñetas y prefijos de chat
        antes y después de llamar a Ollama para que nunca pasen símbolos Markdown al texto final.
        """
        if not text:
            return ""
        w = text.strip()
        for pat_rx in cls._COMPILED_ASSISTANT_PREFIXES:
            w = pat_rx.sub("", w)
        w = re.sub(r"```[a-zA-Z]*\n?", "", w)
        w = w.replace("```", "").replace("`", "")
        w = re.sub(r"\*\*([^*]+)\*\*", r"\1", w)
        w = re.sub(r"\*([^*]+)\*", r"\1", w)
        w = re.sub(r"__([^_]+)__", r"\1", w)
        w = re.sub(r"(?<!\w)_([^_]+)_(?!\w)", r"\1", w)
        w = re.sub(r"(?m)^\s*#+\s*", "", w)
        if keep_bullets:
            # Conservar saltos de línea de viñetas pero eliminar *, ** y #
            w = w.replace("*", "").replace("#", "")
            lines = []
            for ln in w.splitlines():
                clean_ln = re.sub(r"^\s*(?:[-•+]|\d+[.)])\s*", "", ln.strip()).strip()
                for pat_rx in cls._COMPILED_ASSISTANT_PREFIXES:
                    clean_ln = pat_rx.sub("", clean_ln).strip()
                if clean_ln:
                    lines.append(f"- {clean_ln}")
            return "\n".join(lines)
        w = re.sub(r"(?m)^\s*(?:[-*•+]|\d+[.)])\s+", "", w)
        w = re.sub(r"(?<=[.!?])\s+[-•]\s+", " ", w)
        w = w.replace("*", "").replace("#", "").replace("•", "")
        # Limpiar palabras duplicadas seguidas accidentales (ej. "código de código", "roles de roles")
        w = cls.DUPLICATE_WORD_REGEX.sub(r"\1", w)
        w = re.sub(r"\s+", " ", w).strip()
        if w and w[0].islower():
            w = w[0].upper() + w[1:]
        return w

    @staticmethod
    def split_paragraphs(text: str) -> list[str]:
        raw = re.split(r"\r?\n\s*\r?\n", (text or "").strip())
        return [p.strip() for p in raw if p.strip()]

    @classmethod
    def starts_with_gerund(cls, text: str) -> tuple[bool, str]:
        """
        Detecta si el párrafo o cualquiera de sus oraciones empieza con un gerundio (-ando, -iendo, -yendo)
        o con una construcción truncada 'De + infinitivo'.
        """
        non_gerunds = {"mando", "cuando", "bando", "blando", "comando", "contrabando", "vando"}
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", (text or "").strip()) if s.strip()]
        for s in sents:
            words = s.split()
            if not words:
                continue
            first_w = re.sub(r"^[^A-Za-zÁÉÍÓÚÜÑáéíóúüñ]+", "", words[0])
            first_clean = first_w.strip(".,;:¡!¿?\"'()").lower()
            if first_clean and first_clean not in non_gerunds and cls.GERUND_REGEX.match(first_clean):
                return True, first_w.strip(".,;:")
            # Detectar inicio truncado "De + infinitivo..." ("De estimular la concentración...")
            if first_clean == "de" and len(words) >= 2:
                second_clean = words[1].strip(".,;:¡!¿?\"'()").lower()
                if re.match(r"^[a-záéíóúüñ]{4,}(?:ar|er|ir)$", second_clean):
                    return True, f"De {second_clean}"
        return False, ""

    @classmethod
    def count_adjective_and_adverb_saturation(cls, text: str) -> dict:
        """Detecta exceso de adjetivos grandilocuentes/poéticos y adverbios en -mente."""
        low = (text or "").lower()
        words = re.findall(r"\b[a-záéíóúüñ]+\b", low)
        grand_hits = [w for w in words if w in cls.GRANDILOQUENT_SINGLE_ADJECTIVES]
        mente_hits = [
            w for w in words
            if w.endswith("mente") and w not in {
                "mente", "elemente", "implemente", "alimente", "experimente", "comente", "fomente", "aumente"
            }
        ]
        pair_hits = []
        for pat_rx in cls._COMPILED_GRANDILOQUENT:
            m = pat_rx.findall(low)
            if m:
                pair_hits.extend(m)
        is_saturated = len(pair_hits) > 0 or len(grand_hits) >= 2 or len(mente_hits) >= 3
        return {
            "is_saturated": is_saturated,
            "grandiloquent_hits": grand_hits,
            "mente_hits": mente_hits,
            "pair_hits": pair_hits,
        }

    @classmethod
    def check_burstiness_and_lengths(cls, paragraph_text: str) -> dict:
        """
        Verifica la variación real de tamaño de oraciones dentro del párrafo:
        - Al menos 2 oraciones si el párrafo tiene >= 16 palabras.
        - Una oración corta/directa (<= 10 palabras, ideal 5 a 8) y una desarrollada (>= 14 palabras)
          con diferencia mínima de 6 palabras entre la más corta y la más larga.
        - Ninguna oración gigante (> 36 palabras) ni estilo telegráfico (todas < 9 palabras).
        """
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", (paragraph_text or "").strip()) if s.strip()]
        if not sents:
            return {"passed": False, "min_len": 0, "max_len": 0, "lengths": [], "reason": "Párrafo vacío"}
        lengths = [len(s.split()) for s in sents]
        min_l = min(lengths)
        max_l = max(lengths)
        total_w = sum(lengths)

        if total_w < 16:
            return {
                "passed": True,
                "min_len": min_l,
                "max_len": max_l,
                "lengths": lengths,
                "sentence_count": len(sents),
                "reason": "",
            }

        has_short = (total_w < 45) or (min_l <= 10) or (min_l <= 12 and (max_l - min_l) >= 10)
        has_long = max_l >= 14
        has_diff = (max_l - min_l) >= 6 and len(sents) >= 2
        no_giant = max_l <= 40

        passed = has_short and has_long and has_diff and no_giant
        reason = ""
        if not passed:
            if len(sents) < 2:
                reason = f"Párrafo en 1 sola oración ({max_l} pal.): debe dividirse en frases de distinto tamaño"
            elif not no_giant:
                reason = f"Oración demasiado larga ({max_l} pal., máximo recomendado 36 palabras)"
            elif not has_short:
                reason = f"Oraciones muy largas/parejas (la más corta tiene {min_l} pal., se requiere una de 5–10 palabras)"
            elif not has_long:
                reason = f"Oraciones demasiado cortas/telegráficas (máxima: {max_l} pal., se requiere explicación de ≥14 palabras)"
            else:
                reason = f"Oraciones de longitud uniforme (rango {min_l}–{max_l} pal.)"

        return {
            "passed": passed,
            "min_len": min_l,
            "max_len": max_l,
            "lengths": lengths,
            "sentence_count": len(sents),
            "reason": reason,
        }

    @classmethod
    def compute_lexical_similarity(
        cls,
        original_paragraph: str,
        candidate_text: str,
        protected_words: list[str] | None = None,
    ) -> dict:
        """
        Punto 3: Calcula el porcentaje real de similitud léxica (0 a 100%) entre el párrafo original
        y el texto generado. Detecta tanto copia en el mismo orden como el truco de copiar las
        oraciones originales cambiando únicamente su orden.
        Si `similarity_pct > 65.0`, el Gatekeeper rechaza el texto.
        """
        orig_clean = cls.strip_markdown_clean((original_paragraph or "").strip())
        cand_clean = cls.strip_markdown_clean((candidate_text or "").strip())
        if not orig_clean or not cand_clean:
            return {"similarity_pct": 0.0, "is_too_similar": False, "copied_phrases": []}

        # Excluir términos protegidos y nombres propios para no penalizar fidelidad de entidades
        ignored_tokens = set(cls.STOPWORDS_ES)
        if protected_words:
            for pw in protected_words:
                for tok in re.findall(r"\b[a-záéíóúüñ0-9]+\b", pw.lower()):
                    ignored_tokens.add(tok)
        # Detectar nombres propios con mayúscula en el original (ej. Nintendo, Miyamoto, Lakitu, Etiopía)
        for m_prop in re.finditer(r"(?<![.!?]\s)(?<!^)\b([A-ZÁÉÍÓÚÜÑ][a-záéíóúüñ]{2,})\b", orig_clean):
            ignored_tokens.add(m_prop.group(1).lower())

        orig_low = orig_clean.lower()
        cand_low = cand_clean.lower()

        # 1. Similitud global de secuencia
        full_seq_ratio = difflib.SequenceMatcher(None, orig_low, cand_low).ratio()

        # 2. Similitud oración por oración sin importar el orden (detecta cuando solo se invirtió el orden de oraciones)
        orig_sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", orig_low) if len(s.split()) >= 4]
        cand_sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cand_low) if len(s.split()) >= 3]
        if orig_sents and cand_sents:
            weighted_sum = 0.0
            total_weight = 0.0
            for o_s in orig_sents:
                w_o = len(o_s.split())
                best_s_sim = max(difflib.SequenceMatcher(None, o_s, c_s).ratio() for c_s in cand_sents)
                weighted_sum += best_s_sim * w_o
                total_weight += w_o
            sentence_best_match = weighted_sum / max(1.0, total_weight)
        else:
            sentence_best_match = full_seq_ratio

        # 3. Solapamiento de vocabulario de contenido (palabras >= 4 letras no stopwords) y bigramas
        orig_words = [
            w for w in re.findall(r"\b[a-záéíóúüñ]{4,}\b", orig_low)
            if w not in ignored_tokens
        ]
        cand_words = [
            w for w in re.findall(r"\b[a-záéíóúüñ]{4,}\b", cand_low)
            if w not in ignored_tokens
        ]
        if orig_words:
            orig_set = set(orig_words)
            cand_set = set(cand_words)
            word_overlap = len(orig_set & cand_set) / float(len(orig_set))
        else:
            word_overlap = 0.0

        orig_all_tokens = re.findall(r"\b[a-záéíóúüñ]{3,}\b", orig_low)
        cand_all_tokens = re.findall(r"\b[a-záéíóúüñ]{3,}\b", cand_low)
        orig_bigrams = {
            (orig_all_tokens[i], orig_all_tokens[i + 1])
            for i in range(len(orig_all_tokens) - 1)
            if orig_all_tokens[i] not in ignored_tokens or orig_all_tokens[i + 1] not in ignored_tokens
        }
        cand_bigrams = {
            (cand_all_tokens[i], cand_all_tokens[i + 1])
            for i in range(len(cand_all_tokens) - 1)
        }
        bigram_overlap = (len(orig_bigrams & cand_bigrams) / float(len(orig_bigrams))) if orig_bigrams else 0.0

        # Combinar métricas para capturar tanto copia literal como cambio de orden de oraciones
        combined_ratio = max(
            full_seq_ratio,
            (sentence_best_match * 0.62) + (word_overlap * 0.38),
            (word_overlap * 0.55) + (bigram_overlap * 0.45),
        )
        similarity_pct = round(min(100.0, combined_ratio * 100.0), 1)

        # Extraer fragmentos literales copiados (4+ palabras seguidas idénticas) para indicarle al LLM qué cambiar
        copied_phrases = []
        matcher = difflib.SequenceMatcher(None, orig_all_tokens, cand_all_tokens)
        for block in matcher.get_matching_blocks():
            if block.size >= 4:
                frag = " ".join(orig_all_tokens[block.a:block.a + block.size])
                if len(frag) >= 16 and frag not in copied_phrases:
                    copied_phrases.append(frag)

        return {
            "similarity_pct": similarity_pct,
            "is_too_similar": similarity_pct > 65.0,
            "word_overlap_pct": round(word_overlap * 100.0, 1),
            "bigram_overlap_pct": round(bigram_overlap * 100.0, 1),
            "sentence_match_pct": round(sentence_best_match * 100.0, 1),
            "copied_phrases": copied_phrases[:4],
        }

    @classmethod
    def clean_format_and_punctuation(
        cls,
        generated_text: str,
        original_paragraph: str,
        skill_mode: str = "Estándar Natural",
        protected_words: list[str] | None = None,
    ) -> dict:
        """
        Limpia ÚNICAMENTE artefactos de formato del modelo (prefijos de chat, Markdown,
        saltos de línea, signos raros ; — y frases prefabricadas residuales si existieran).
        NO realiza reemplazos mecánicos de vocabulario con muletillas fijas.
        """
        if not generated_text or not generated_text.strip():
            return {
                "cleaned_text": "",
                "removed_questions": 0,
                "replaced_rare_punct": 0,
                "fixed_mid_caps": 0,
                "markdown_stripped": False,
            }

        w = generated_text.strip()
        orig = (original_paragraph or "").strip()

        for p_rx in cls._COMPILED_ASSISTANT_PREFIXES:
            w = p_rx.sub("", w)

        before_md = w
        w = cls.strip_markdown_clean(w)
        md_stripped = w != before_md

        w = re.sub(r"\s*\n+\s*", " ", w).strip().strip("\"'«»“”")

        # Eliminar cualquier frase prefabricada residual si estuviera pegada en el texto
        for filler_rx in cls._COMPILED_BANNED_FILLERS:
            w = filler_rx.sub("", w).strip()

        # Blindaje anti-fugas del Juez / meta-comentarios del motor
        w, _leaks_removed = cls.strip_judge_meta_leaks(w)

        # Si el original no tenía signos de interrogación, eliminar preguntas retóricas inventadas
        orig_has_question = ("?" in orig) or ("¿" in orig)
        removed_questions = 0
        if not orig_has_question and ("?" in w or "¿" in w):
            raw_parts = re.split(r"(?<=[.!?])\s+", w)
            kept_parts = []
            for part in raw_parts:
                p_str = part.strip()
                if not p_str:
                    continue
                if "?" in p_str or "¿" in p_str:
                    removed_questions += 1
                    clean_q = re.sub(r"[¿?]", "", p_str).strip()
                    if len(clean_q.split()) <= 9:
                        continue
                    if clean_q:
                        clean_q = clean_q[0].upper() + clean_q[1:]
                        if clean_q[-1] not in ".!":
                            clean_q += "."
                        kept_parts.append(clean_q)
                else:
                    kept_parts.append(p_str)
            w = " ".join(kept_parts).strip()
            w = w.replace("¿", "").replace("?", ".")

        # Normalizar rayas y puntos y comas a puntuación cotidiana (. y ,)
        rare_count = 0
        for dash_ch in ("—", "–", "―"):
            c_d = w.count(dash_ch)
            if c_d > 0:
                rare_count += c_d
                w = re.sub(rf"\s*{re.escape(dash_ch)}\s*", ", ", w)
        w_spaced_hyphen = len(re.findall(r"\s+-\s+", w))
        if w_spaced_hyphen > 0:
            rare_count += w_spaced_hyphen
            w = re.sub(r"\s+-\s+", ", ", w)

        if ";" in w:
            semi_parts = w.split(";")
            rare_count += len(semi_parts) - 1
            rebuilt = [semi_parts[0].strip()]
            for nxt_p in semi_parts[1:]:
                np_clean = nxt_p.strip()
                if not np_clean:
                    continue
                if len(np_clean.split()) >= 6:
                    cap_np = np_clean[0].upper() + np_clean[1:] if len(np_clean) > 1 else np_clean.upper()
                    rebuilt[-1] = rebuilt[-1].rstrip("., ") + "."
                    rebuilt.append(cap_np)
                else:
                    low_np = np_clean[0].lower() + np_clean[1:] if len(np_clean) > 1 else np_clean.lower()
                    rebuilt[-1] = rebuilt[-1].rstrip("., ") + ", " + low_np
            w = " ".join(rebuilt)

        if ":" in w and not re.search(r"\d:\d", w):
            colon_parts = w.split(":")
            rare_count += len(colon_parts) - 1
            rebuilt_c = [colon_parts[0].strip()]
            for nxt_c in colon_parts[1:]:
                nc_clean = nxt_c.strip()
                if not nc_clean:
                    continue
                prev_clause = rebuilt_c[-1].split(".")[-1].strip()
                if len(prev_clause.split()) >= 4 and len(nc_clean.split()) >= 5:
                    cap_nc = nc_clean[0].upper() + nc_clean[1:] if len(nc_clean) > 1 else nc_clean.upper()
                    rebuilt_c[-1] = rebuilt_c[-1].rstrip("., ") + "."
                    rebuilt_c.append(cap_nc)
                else:
                    low_nc = nc_clean[0].lower() + nc_clean[1:] if len(nc_clean) > 1 else nc_clean.lower()
                    rebuilt_c[-1] = rebuilt_c[-1].rstrip("., ") + ", " + low_nc
            w = " ".join(rebuilt_c)

        w = re.sub(r"([a-záéíóúüñ])\.([A-ZÁÉÍÓÚÜÑ])", r"\1. \2", w)

        # Corregir mayúsculas accidentales a mitad de oración que no sean nombres propios del original
        orig_cap_words = set(re.findall(r"\b[A-ZÁÉÍÓÚÜÑ][a-záéíóúüñA-ZÁÉÍÓÚÜÑ]*\b", orig))
        prot_cap_words = set()
        if protected_words:
            for pw in protected_words:
                for sub_w in pw.split():
                    prot_cap_words.add(sub_w.strip())

        fixed_caps = 0

        def _check_mid_cap(match: re.Match) -> str:
            nonlocal fixed_caps
            prev_word = match.group(1)
            cap_word = match.group(2)
            if cap_word in orig_cap_words or cap_word in prot_cap_words or cap_word.isupper():
                return f"{prev_word} {cap_word}"
            fixed_caps += 1
            return f"{prev_word} {cap_word.lower()}"

        w = re.sub(r"\b([a-záéíóúüñ]{2,})\s+([A-ZÁÉÍÓÚÜÑ][a-záéíóúüñ]{2,})\b", _check_mid_cap, w)

        w = re.sub(r",\s*,+", ",", w)
        w = re.sub(r",\s*\.", ".", w)
        w = re.sub(r"\.\s*,", ".", w)
        w = re.sub(r"\.{2,}", ".", w)
        w = re.sub(r"\s+([.,])", r"\1", w)
        w = re.sub(r"[ \t]{2,}", " ", w).strip()
        w, _sub_period_repairs = SpacyNLPGuard.repair_broken_subordinate_periods(w)

        if w and w[-1] not in ".!?" and skill_mode == "Estándar Natural":
            w += "."
        if w:
            w = w[0].upper() + w[1:]

        return {
            "cleaned_text": w,
            "removed_questions": removed_questions,
            "replaced_rare_punct": rare_count,
            "fixed_mid_caps": fixed_caps,
            "markdown_stripped": md_stripped,
        }

    @classmethod
    def validate_candidate_integrity(
        cls,
        candidate_text: str,
        original_paragraph: str,
        raw_before_clean: str = "",
        protected_words: list[str] | None = None,
        min_word_ratio: float = 0.80,
        max_word_ratio: float = 1.22,
    ) -> dict:
        """
        Bloque 3.2 y Parte 1 (Puntos 1 y 3) — Validador de Integridad:
        - Mantiene el rango aceptable del texto final entre 80% y 122% del original en palabras.
        - Descarta automáticamente cualquier candidata que empiece con "Sí,", "Claro,", contenga
          "acabo de leer" o tenga palabras duplicadas seguidas (Regex: \\b(\\w+)\\s+(?:de\\s+)?\\1\\b).
        """
        reasons = []
        cand = (candidate_text or "").strip()
        raw_cand = (raw_before_clean or cand).strip()
        orig_clean = cls.strip_markdown_clean((original_paragraph or "").strip())

        orig_words = orig_clean.split()
        cand_words = cand.split()
        n_orig = max(1, len(orig_words))
        n_cand = len(cand_words)
        word_ratio = round(n_cand / float(n_orig), 3)

        if n_cand < 4:
            return {
                "is_valid": False,
                "word_ratio": word_ratio,
                "reasons": ["Candidata vacía o truncada (< 4 palabras)"],
            }

        # 1. Control estricto de extensión (80% a 122% de palabras respecto al párrafo original)
        if n_orig >= 10:
            if word_ratio < min_word_ratio or word_ratio > max_word_ratio:
                reasons.append(
                    f"Extensión fuera de rango ({int(word_ratio * 100)}% de palabras vs {int(min_word_ratio*100)}%–{int(max_word_ratio*100)}% exigido: {n_cand}/{n_orig} pal.)"
                )

        # 1b. Detectar fuga de prompt ("Sí,", "Claro,", "acabo de leer"), fugas del Juez o palabras duplicadas seguidas
        m_leak = cls.PROMPT_LEAK_REGEX.search(cand) or cls.PROMPT_LEAK_REGEX.search(raw_cand)
        if m_leak:
            reasons.append(f"Fuga conversacional de prompt detectada («{m_leak.group(0).strip()}»)")

        judge_leaks = cls.detect_judge_meta_leaks(cand) or cls.detect_judge_meta_leaks(raw_cand)
        if judge_leaks:
            reasons.append(f"Fuga de decisión del Juez o meta-comentario detectada («{judge_leaks[0]}»)")

        m_dup = cls.DUPLICATE_WORD_REGEX.search(cand) or cls.DUPLICATE_WORD_REGEX.search(raw_cand)
        if m_dup:
            reasons.append(f"Palabras duplicadas seguidas detectadas («{m_dup.group(0).strip()}»)")

        # 2. Asteriscos (*), preguntas inventadas (¿?), gerundios iniciales (-ando/-iendo) o palabras deformes
        if "*" in cand or "*" in raw_cand:
            reasons.append("Contiene asteriscos (*) de formato Markdown sin limpiar")

        orig_has_q = ("?" in orig_clean) or ("¿" in orig_clean)
        if not orig_has_q and (("?" in cand) or ("¿" in cand) or ("?" in raw_cand) or ("¿" in raw_cand)):
            reasons.append("Contiene preguntas inventadas (¿?) ausentes en el original")

        has_ger, ger_word = cls.starts_with_gerund(cand)
        if has_ger:
            reasons.append(f"Gerundio o infinitivo inicial prohibido («{ger_word}»)")

        for n_rx in cls._COMPILED_NONSENSE:
            m_n = n_rx.search(cand) or n_rx.search(raw_cand)
            if m_n:
                reasons.append(f"Palabra deforme o calco prohibido («{m_n.group(0)}»)")

        cand_low = cand.lower()
        for filler in cls.BANNED_INJECTED_FILLERS:
            if filler in cand_low:
                reasons.append(f"Frase genérica de relleno detectada («{filler}»)")

        # 3. Preservación de fechas/cifras, nombres propios y conceptos clave del original
        # 3a. Fechas y números del original (ej. 1996, 64, 360, 24, 60)
        orig_numbers = set(re.findall(r"\b\d+(?:[.,]\d+)?\b", orig_clean))
        missing_numbers = [num for num in orig_numbers if num not in cand]
        if missing_numbers:
            reasons.append(f"Perdió fechas o cifras del original ({', '.join(missing_numbers[:3])})")

        # 3b. Nombres propios (palabras con mayúscula intermedia en el original) y términos protegidos
        proper_entities = set()
        for m_prop in re.finditer(r"(?<![.!?]\s)(?<!^)\b([A-ZÁÉÍÓÚÜÑ][a-záéíóúüñA-ZÁÉÍÓÚÜÑ0-9]{2,})\b", orig_clean):
            pw_cand = m_prop.group(1)
            if pw_cand.lower() not in cls.STOPWORDS_ES:
                proper_entities.add(pw_cand)
        if protected_words:
            for pw in protected_words:
                if pw and pw.strip() and pw.lower() in orig_clean.lower():
                    proper_entities.add(pw.strip())

        if proper_entities:
            missing_entities = [ent for ent in proper_entities if ent.lower() not in cand_low]
            # Permitir que como máximo se omita un conector, pero no las entidades principales
            if len(missing_entities) > 0 and (len(missing_entities) == len(proper_entities) or len(proper_entities) <= 3):
                reasons.append(f"Perdió nombres propios o entidades clave ({', '.join(missing_entities[:3])})")

        # 3c. Conceptos clave del párrafo (raíces temáticas >= 5 letras)
        orig_roots = {
            w[:5].lower()
            for w in re.findall(r"\b[a-záéíóúüñA-ZÁÉÍÓÚÜÑ]{5,}\b", orig_clean)
            if w.lower() not in cls.STOPWORDS_ES
        }
        if len(orig_roots) >= 3:
            matched_roots = sum(1 for r_stem in orig_roots if r_stem in cand_low)
            if matched_roots == 0:
                reasons.append("Alteración de significado: perdió todos los conceptos clave del párrafo")

        # 4. Punto 6: Auditor de fidelidad semántica (Anti-Alucinación de cifras, negaciones y polaridad)
        sem_fid = cls.audit_semantic_fidelity(orig_clean, cand)
        if not sem_fid["passed"]:
            for r_sem in sem_fid["reasons"]:
                if r_sem not in reasons:
                    reasons.append(r_sem)

        # 5. Punto 7: Detector de oración interminable (>30 palabras en 1 sola oración) y Párrafo Hamburguesa
        hamb_check = cls.check_hamburger_and_endless_sentences(cand)
        if hamb_check["is_single_endless_sentence"] or hamb_check["is_hamburger_paragraph"]:
            for r_h in hamb_check["reasons"]:
                if r_h not in reasons:
                    reasons.append(r_h)

        return {
            "is_valid": len(reasons) == 0,
            "word_ratio": word_ratio,
            "word_count_orig": n_orig,
            "word_count_cand": n_cand,
            "semantic_fidelity": sem_fid,
            "hamburger_check": hamb_check,
            "reasons": reasons,
        }

    # =========================================================================
    # PUNTO 6: AUDITOR DE FIDELIDAD SEMÁNTICA (ANTI-ALUCINACIÓN EN PYTHON)
    # =========================================================================
    @classmethod
    def audit_semantic_fidelity(cls, original_paragraph: str, candidate_text: str) -> dict:
        """
        Punto 6 — Auditor de fidelidad semántica (Anti-Alucinación en Python):
        Verifica automáticamente que las cifras, fechas, citas académicas y negaciones críticas
        ('no', 'nunca', 'sin', 'disminuye/aumenta') del párrafo original no se hayan invertido
        ni eliminado en la candidata. Penaliza o rechaza si detecta inversión de sentido.
        """
        orig = (original_paragraph or "").strip()
        cand = (candidate_text or "").strip()
        if not orig or not cand:
            return {
                "passed": True,
                "penalty": 0.0,
                "missing_numbers": [],
                "missing_citations": [],
                "negation_inverted": False,
                "polarity_inverted": False,
                "reasons": [],
            }

        orig_low = orig.lower()
        cand_low = cand.lower()
        reasons: list[str] = []
        penalty = 0.0

        # 1. Cifras y fechas exactas
        orig_nums = re.findall(r"\b\d+(?:[.,]\d+)?%?\b", orig)
        missing_nums = [n for n in orig_nums if n not in cand]
        if missing_nums:
            penalty += 14.0
            reasons.append(f"Fidelidad semántica: se omitieron cifras/fechas críticas ({', '.join(missing_nums[:3])})")

        # 2. Citas académicas APA / IEEE (Punto 12)
        orig_cits = cls.extract_academic_citations(orig)
        missing_cits = [c for c in orig_cits if c.lower() not in cand_low]
        if missing_cits:
            penalty += 15.0
            reasons.append(f"Fidelidad académica: se alteró o perdió cita APA/IEEE ({', '.join(missing_cits[:2])})")

        # 3. Negaciones críticas ("no", "nunca", "jamás", "sin", "ningún", "ninguna", " carece ")
        neg_tokens = r"\b(?:no|nunca|jam[aá]s|sin|ning[uú]n|ninguna|tampoco|carece|imposible)\b"
        orig_negs = re.findall(neg_tokens, orig_low)
        cand_negs = re.findall(neg_tokens, cand_low)
        negation_inverted = False
        # Si el original tenía negaciones explícitas (ej. "no permite", "sin riesgo", "nunca falla") y la candidata tiene 0 negaciones
        # ni verbos privativos equivalentes ("evita", "impide", "prohíbe", "elimina", "descarta", "reduce", "falta"):
        privative_equivalents = r"\b(?:evit\w+|impid\w+|proh[ií]b\w+|elimin\w+|descart\w+|bloqu\w+|fren\w+|falt\w+|ausencia)\b"
        if len(orig_negs) >= 1 and len(cand_negs) == 0 and not re.search(privative_equivalents, cand_low):
            negation_inverted = True
            penalty += 16.0
            reasons.append(
                f"Inversión de sentido: el original contiene negación crítica («{orig_negs[0]}») que desapareció en la candidata"
            )

        # 4. Polaridad direccional ("aumenta/incrementa/sube" vs "disminuye/reduce/baja")
        increase_rx = r"\b(?:aument\w+|increment\w+|sub(?:e|en|i[oó])|crec(?:e|en|i[oó])|elev\w+|ampl[ií]\w+|maxim\w+)\b"
        decrease_rx = r"\b(?:disminuy\w+|reduc\w+|baj(?:a|an|[oó])|ca(?:e|en|y[oó])|merm\w+|acort\w+|minim\w+|fren\w+)\b"
        orig_inc = bool(re.search(increase_rx, orig_low))
        orig_dec = bool(re.search(decrease_rx, orig_low))
        cand_inc = bool(re.search(increase_rx, cand_low))
        cand_dec = bool(re.search(decrease_rx, cand_low))

        polarity_inverted = False
        if orig_inc and not orig_dec and cand_dec and not cand_inc and len(orig_negs) == len(cand_negs):
            polarity_inverted = True
            penalty += 18.0
            reasons.append("Inversión de sentido: el original indica aumento/incremento y la candidata indica disminución/reducción")
        elif orig_dec and not orig_inc and cand_inc and not cand_dec and len(orig_negs) == len(cand_negs):
            polarity_inverted = True
            penalty += 18.0
            reasons.append("Inversión de sentido: el original indica disminución/reducción y la candidata indica aumento/incremento")

        return {
            "passed": len(reasons) == 0,
            "penalty": round(min(30.0, penalty), 1),
            "missing_numbers": missing_nums,
            "missing_citations": missing_cits,
            "negation_inverted": negation_inverted,
            "polarity_inverted": polarity_inverted,
            "reasons": reasons,
        }

    # =========================================================================
    # PUNTO 7: DETECTOR DE "PÁRRAFO HAMBURGUESA" Y ORACIONES INTERMINABLES
    # =========================================================================
    @classmethod
    def check_hamburger_and_endless_sentences(cls, paragraph_text: str) -> dict:
        """
        Punto 7 — Detector de "Párrafo Hamburguesa" y oraciones interminables:
        - Penaliza o rechaza párrafos compuestos por una sola oración de más de 30 palabras sin puntos intermedios.
        - Penaliza párrafos que sigan la plantilla rígida de LLM (idea principal + apoyos con conectores +
          frase de cierre resumen grandilocuente).
        """
        clean = (paragraph_text or "").strip()
        if not clean:
            return {
                "is_single_endless_sentence": False,
                "has_long_sentence_over_35": False,
                "is_hamburger_paragraph": False,
                "penalty": 0.0,
                "reasons": [],
            }

        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean) if s.strip()]
        sent_lens = [len(s.split()) for s in sents]
        total_w = sum(sent_lens)
        reasons: list[str] = []
        penalty = 0.0

        is_single_endless = len(sents) == 1 and total_w > 30
        if is_single_endless:
            penalty += 16.0
            reasons.append(f"Oración interminable única: párrafo de {total_w} palabras en 1 sola oración (> 30 palabras sin punto intermedio)")

        has_long_35 = any(l > 36 for l in sent_lens)
        if has_long_35 and not is_single_endless:
            max_s_w = max(sent_lens)
            penalty += 10.0
            reasons.append(f"Oración excesivamente larga sin pausa ({max_s_w} palabras > 36 recomendadas)")

        # Detectar plantilla "Párrafo Hamburguesa" (3+ oraciones: apertura definitoria + apoyo conector + cierre resumen grandilocuente)
        is_hamburger = False
        if len(sents) >= 3:
            last_s_low = sents[-1].lower()
            mid_low = " ".join(sents[1:-1]).lower()
            hamburger_closers = (
                r"\b(?:en\s+resumen|en\s+conclusi[oó]n|en\s+definitiva|por\s+todo\s+(?:ello|lo\s+anterior)|de\s+esta\s+manera\s*,?\s*se\s+consolida|as[ií]\s*,?\s*resulta\s+(?:fundamental|esencial|crucial|indispensable|clave)|garantizando\s+as[ií]\s+el\s+[eé]xito|posicion[aá]ndose\s+como\s+un\s+pilar)\b"
            )
            mid_additive = r"\b(?:adem[aá]s|asimismo|por\s+otro\s+lado|igualmente|de\s+igual\s+modo|en\s+segundo\s+lugar)\b"
            if re.search(hamburger_closers, last_s_low) and (re.search(mid_additive, mid_low) or len(sents) >= 3):
                is_hamburger = True
                penalty += 14.0
                reasons.append("Plantilla 'Párrafo Hamburguesa' de IA detectada (tesis + conector aditivo + oración final de cierre grandilocuente)")

        return {
            "is_single_endless_sentence": is_single_endless,
            "has_long_sentence_over_35": has_long_35,
            "endless_count": sum(1 for l in sent_lens if l > 30),
            "is_hamburger_paragraph": is_hamburger,
            "penalty": round(penalty, 1),
            "reasons": reasons,
        }

    # =========================================================================
    # PUNTO 11: ÍNDICE DE LEGIBILIDAD (INFLESZ / FLESCH-SZIGRISZT)
    # =========================================================================
    @classmethod
    def _count_syllables_word_es(cls, word: str) -> int:
        w = re.sub(r"[^a-záéíóúüñ]", "", (word or "").lower())
        if not w:
            return 1
        w = re.sub(r"([qg])u([eiéí])", r"\1\2", w)
        groups = re.findall(r"[aeiouáéíóúü]+", w)
        return max(1, len(groups))

    @classmethod
    def calculate_inflesz_readability(cls, text: str) -> dict:
        """
        Punto 11 — Índice de legibilidad Flesch-Szigriszt / Escala INFLESZ para español:
        Fórmula: INFLESZ = 206.835 - 62.3 * (sílabas / palabras) - (palabras / oraciones)
        """
        clean = (text or "").strip()
        words = re.findall(r"\b[a-záéíóúüñA-ZÁÉÍÓÚÜÑ]+\b", clean)
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean) if s.strip()]
        if not words:
            return {"score": 65.0, "scale": "Normal (55–65)", "syllables_per_word": 2.0, "words_per_sentence": 15.0}

        n_words = max(1, len(words))
        n_sents = max(1, len(sents))
        n_syllables = sum(cls._count_syllables_word_es(w) for w in words)

        spw = n_syllables / float(n_words)
        wps = n_words / float(n_sents)
        inflesz = 206.835 - (62.3 * spw) - wps
        inflesz = round(max(5.0, min(100.0, inflesz)), 1)

        if inflesz < 40.0:
            scale = "Muy difícil (<40)"
        elif inflesz < 55.0:
            scale = "Algo difícil (40–55)"
        elif inflesz <= 65.0:
            scale = "Normal (55–65)"
        elif inflesz <= 80.0:
            scale = "Bastante fácil (65–80)"
        else:
            scale = "Muy fácil (>80)"

        return {
            "score": inflesz,
            "scale": scale,
            "grade_label": scale,
            "syllables_per_word": round(spw, 2),
            "words_per_sentence": round(wps, 1),
        }

    @classmethod
    def compare_readability(cls, original_text: str, candidate_text: str) -> dict:
        """
        Compara la legibilidad INFLESZ del texto original frente al humanizado
        y alerta/penaliza si la reescritura vuelve el texto artificialmente infantil o ilegible.
        """
        r_orig = cls.calculate_inflesz_readability(original_text)
        r_cand = cls.calculate_inflesz_readability(candidate_text)
        delta = round(r_cand["score"] - r_orig["score"], 1)
        penalty = 0.0
        alert = ""

        n_w = len((candidate_text or "").split())
        if n_w >= 14:
            if r_cand["score"] < 32.0 or delta < -22.0:
                penalty = 8.0
                alert = f"Legibilidad INFLESZ degradada/ilegible ({r_orig['score']:.1f} → {r_cand['score']:.1f} [{r_cand['scale']}])"
            elif r_cand["score"] > 88.0 and delta > 28.0:
                penalty = 7.0
                alert = f"Simplificación excesiva / infantilización INFLESZ ({r_orig['score']:.1f} → {r_cand['score']:.1f} [{r_cand['scale']}])"

        return {
            "original_inflesz": r_orig["score"],
            "candidate_inflesz": r_cand["score"],
            "original_scale": r_orig["scale"],
            "candidate_scale": r_cand["scale"],
            "delta": delta,
            "penalty": penalty,
            "alert": alert,
        }

    @classmethod
    def detect_first_person_markers(cls, text: str) -> list[str]:
        """Detecta marcadores explícitos de primera persona (yo / me preocupa / creo que / nosotros)."""
        if not text or not text.strip():
            return []
        found: list[str] = []
        for m in cls.FIRST_PERSON_MARKERS_RE.finditer(text):
            val = re.sub(r"\s+", " ", m.group(0)).strip()
            if val and val.lower() not in [x.lower() for x in found]:
                found.append(val)
        return found

    @classmethod
    def check_grammatical_person_lock(
        cls,
        original_text: str,
        candidate_text: str,
        modality: str | None = None,
    ) -> dict:
        """
        Candado de Persona Gramatical para modos `estandar` y `academico`:
        Si el original está en tercera persona o forma impersonal (sin marcadores de 1ª persona)
        y la candidata introduce marcadores de 1ª persona ('me preocupa', 'creo que', 'en mi opinión', etc.),
        devuelve violated=True con penalización directa para el Juez Interno.
        """
        mod_low = str(modality or "").strip().lower()
        is_locked_mod = (
            mod_low in ("estandar", "estándar", "estándar natural", "academico", "académico", "académico / explicativo")
            or "estándar" in mod_low
            or "estandar" in mod_low
            or "académic" in mod_low
            or "academic" in mod_low
        )
        if not is_locked_mod or not original_text or not candidate_text:
            return {"violated": False, "leaked_markers": [], "penalty": 0.0, "reason": ""}

        orig_markers = cls.detect_first_person_markers(original_text)
        if orig_markers:
            # El original ya usaba 1ª persona; respetar la persona del autor
            return {"violated": False, "leaked_markers": [], "penalty": 0.0, "reason": ""}

        cand_markers = cls.detect_first_person_markers(candidate_text)
        if cand_markers:
            preview = ", ".join(f"«{x}»" for x in cand_markers[:4])
            return {
                "violated": True,
                "leaked_markers": cand_markers[:5],
                "penalty": 22.0,
                "reason": f"Fuga de 1ª persona en texto impersonal/3ª persona ({preview})",
            }
        return {"violated": False, "leaked_markers": [], "penalty": 0.0, "reason": ""}

    # =========================================================================
    # PUNTO 12: PROTECCIÓN AUTOMÁTICA DE CITAS ACADÉMICAS (APA / IEEE)
    # =========================================================================
    @classmethod
    def extract_academic_citations(cls, text: str) -> list[str]:
        """
        Extrae todas las citas académicas APA —ej. (Autor, 2024), (García et al., 2023)—
        y referencias numeradas IEEE —ej. [1], [2, 3]— presentes en el texto.
        """
        if not text:
            return []
        found = []
        for m in cls.ACADEMIC_CITATION_REGEX.finditer(text):
            c_str = re.sub(r"\s+", " ", m.group(0)).strip()
            if c_str and c_str not in found:
                found.append(c_str)
        return found

    @classmethod
    def shield_academic_citations(cls, text: str) -> tuple[str, dict[str, str]]:
        """
        Reemplaza temporalmente las citas APA/IEEE por marcadores inalterables <<CITA_1>>
        y devuelve el mapa de restauración para que nunca se modifiquen ni se pierdan.
        """
        if not text:
            return "", {}
        citations = cls.extract_academic_citations(text)
        citation_map: dict[str, str] = {}
        shielded = text
        for idx, cit in enumerate(citations):
            token = f"<<CITA_{idx + 1}>>"
            citation_map[token] = cit
            shielded = shielded.replace(cit, token)
        return shielded, citation_map

    @classmethod
    def restore_academic_citations(cls, text: str, citation_map: dict[str, str]) -> str:
        """
        Restaura todas las citas académicas APA/IEEE blindadas y reinyecta al final de la
        última oración cualquier cita que el modelo haya omitido durante la narración.
        """
        if not text:
            return ""
        out = text
        for token, cit in (citation_map or {}).items():
            out = re.sub(re.escape(token), cit, out, flags=re.IGNORECASE)
        for cit in (citation_map or {}).values():
            if cit.lower() not in out.lower():
                out = out.rstrip()
                if out and out[-1] in ".!?":
                    out = f"{out[:-1]} {cit}{out[-1]}"
                else:
                    out = f"{out} {cit}."
        return out

    @classmethod
    def enforce_final_burstiness_pass(cls, text: str) -> dict:
        """
        Punto 1.3 — Pasada final de Burstiness (Post-elección):
        Después de elegir la candidata ganadora y aplicar el post-procesamiento Regex actual,
        detecta si hay 3 o más oraciones seguidas con longitud similar (diferencia menor a 4 palabras)
        y fuerza una variación irregular de longitud entre ellas (dividiendo cláusulas internas o
        uniendo dos oraciones cortas con conectores naturales) sin inyectar frases de relleno.
        """
        if not text or not text.strip():
            return {"text": "", "triplets_detected": 0, "variations_applied": 0, "details": []}

        paragraphs = cls.split_paragraphs(text)
        out_paragraphs = []
        triplets_detected = 0
        variations_applied = 0
        details = []

        for p_idx, para in enumerate(paragraphs):
            sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", para.strip()) if s.strip()]
            if len(sents) < 3:
                out_paragraphs.append(para)
                continue

            i = 0
            while i <= len(sents) - 3:
                l0 = len(sents[i].split())
                l1 = len(sents[i + 1].split())
                l2 = len(sents[i + 2].split())

                # ¿Las 3 oraciones seguidas tienen diferencia menor a 4 palabras entre sí?
                if (max(l0, l1, l2) - min(l0, l1, l2)) < 4 or (abs(l0 - l1) < 4 and abs(l1 - l2) < 4):
                    triplets_detected += 1
                    before_lens = [l0, l1, l2]
                    modified = False

                    # Opción A: Si alguna de las 3 oraciones tiene >= 13 palabras, dividirla por un nexo interno
                    # para producir una oración corta (4 a 8 palabras) y otra mediana
                    for offset in (1, 0, 2):
                        target_idx = i + offset
                        cand_s = sents[target_idx]
                        s_no_dot = cand_s[:-1].strip() if cand_s[-1] in ".!?" else cand_s.strip()
                        if len(s_no_dot.split()) >= 12:
                            # Buscar nexo coordinante seguro (nunca dividir antes de Donde/Que/Cual/Pero/Aunque/Porque)
                            m_split = re.split(
                                r"(?:,\s+y\s+|\s+y\s+)",
                                s_no_dot,
                                maxsplit=1,
                                flags=re.IGNORECASE,
                            )
                            if len(m_split) == 2:
                                left_c = m_split[0].strip().rstrip(",;:")
                                right_c = m_split[1].strip().lstrip(",;:")
                                first_r = re.sub(r"^[^\wáéíóúüñ]+|[^\wáéíóúüñ]+$", "", right_c.lower().split()[0]) if right_c.split() else ""
                                if (
                                    first_r not in SpacyNLPGuard._FORBIDDEN_SPLIT_STARTERS
                                    and 4 <= len(left_c.split()) <= 11
                                    and len(right_c.split()) >= 5
                                    and abs(len(left_c.split()) - l0) >= 4
                                    and SpacyNLPGuard._has_finite_verb(left_c)
                                    and SpacyNLPGuard._has_finite_verb(right_c)
                                ):
                                    s_a = left_c[0].upper() + left_c[1:] + "."
                                    s_b = right_c[0].upper() + right_c[1:] + "."
                                    sents[target_idx:target_idx + 1] = [s_a, s_b]
                                    modified = True
                                    variations_applied += 1
                                    details.append(
                                        f"Párrafo #{p_idx+1}: Triplete uniforme {before_lens} roto por división asimétrica "
                                        f"→ [{len(s_a.split())}, {len(s_b.split())}] pal."
                                    )
                                    break

                    # Opción B: Si no se pudo dividir (o son 3 oraciones cortas/medianas parejas),
                    # fusionar la segunda y tercera con un conector natural para crear asimetría real
                    if not modified:
                        s_mid = sents[i + 1][:-1].strip() if sents[i + 1][-1] in ".!?" else sents[i + 1].strip()
                        s_nxt = sents[i + 2].strip()
                        s_nxt_low = s_nxt[0].lower() + s_nxt[1:] if len(s_nxt) > 1 else s_nxt.lower()
                        # Quitar conector redundante si ya empieza con uno
                        if s_nxt_low.startswith(("y ", "pero ", "mientras ", "porque ", "donde ")):
                            merged_s = f"{s_mid}, {s_nxt_low}"
                        else:
                            merged_s = f"{s_mid}, mientras que {s_nxt_low}"
                        if merged_s[-1] not in ".!?":
                            merged_s += "."
                        sents[i + 1:i + 3] = [merged_s]
                        variations_applied += 1
                        details.append(
                            f"Párrafo #{p_idx+1}: Triplete uniforme {before_lens} roto por enlace asimétrico "
                            f"→ [{l0}, {len(merged_s.split())}] pal."
                        )
                    i += 1
                else:
                    i += 1

            repaired_para, _ = SpacyNLPGuard.repair_broken_subordinate_periods(" ".join(sents))
            out_paragraphs.append(repaired_para)

        return {
            "text": "\n\n".join(out_paragraphs),
            "triplets_detected": triplets_detected,
            "variations_applied": variations_applied,
            "details": details,
        }

    # Limpieza total de micro-marcas de IA (último paso obligatorio antes de UI / copiar / .docx / PDF)
    _COMPILED_INVISIBLE_MARKS = re.compile(
        r"[\u200b\u200c\u200d\u200e\u200f\ufeff\u2060\u00ad\u202a-\u202e]"
    )
    _COMPILED_NONSTANDARD_SPACES = re.compile(
        r"[\u00a0\u2000-\u200a\u202f\u205f\u3000]"
    )
    _COMPILED_AI_DASHES = re.compile(r"\s*[—–]\s*")
    _COMPILED_FANCY_SINGLE_QUOTES = re.compile(r"[‘’‚‛]")
    _COMPILED_FANCY_DOUBLE_QUOTES = re.compile(r"[“”„‟]")

    @classmethod
    def sanitize_final_ai_micro_marks(cls, text: str, preserve_quotes: bool = False) -> str:
        """
        Último paso obligatorio antes de mostrar en UI, copiar, exportar `.docx` o insertar en PDF:
        1. Elimina caracteres invisibles y de ancho cero (ZWSP, ZWNJ, ZWJ, BOM, soft-hyphen, bidi).
        2. Normaliza espacios Unicode no estándar (NBSP, thin/em/en spaces, ideográfico) a espacio ASCII.
        3. Sustituye guiones tipográficos de IA (`—`, `–`) y comillas/apóstrofos raros (salvo citas protegidas).
        4. Colapsa dobles espacios residuales preservando saltos de párrafo (`\\n\\n`).
        """
        if not text:
            return ""
        s = str(text)
        s = cls._COMPILED_INVISIBLE_MARKS.sub("", s)
        s = cls._COMPILED_NONSTANDARD_SPACES.sub(" ", s)
        s = cls._COMPILED_FANCY_SINGLE_QUOTES.sub("'", s)

        if not preserve_quotes:
            s = cls._COMPILED_FANCY_DOUBLE_QUOTES.sub('"', s)
            # Reemplazar guiones tipográficos largos/medios de IA por coma limpia (o guion ASCII si va al inicio de línea)
            lines_out = []
            for ln in s.splitlines():
                if ln.lstrip().startswith(("—", "–")):
                    ln = re.sub(r"^\s*[—–]\s*", "- ", ln)
                ln = cls._COMPILED_AI_DASHES.sub(", ", ln)
                ln = re.sub(r",\s*,", ",", ln)
                ln = re.sub(r"[ \t]{2,}", " ", ln).rstrip()
                lines_out.append(ln)
            s = "\n".join(lines_out)
        else:
            lines_out = [re.sub(r"[ \t]{2,}", " ", ln).rstrip() for ln in s.splitlines()]
            s = "\n".join(lines_out)

        s = re.sub(r"\s+([.,;:!?])", r"\1", s)
        return s.strip()


def clean_ai_cliches_and_banned(
    texto: str,
    banned_phrases: list[str] | None = None,
    thematic_whitelist: set[str] | list[str] | None = None,
    protected_terms: list[str] | None = None,
) -> str:
    return TextPostProcessor.clean_ai_cliches_and_banned(
        texto=texto,
        banned_phrases=banned_phrases,
        thematic_whitelist=thematic_whitelist,
        protected_terms=protected_terms,
    )


def repair_tail_gerunds(text: str) -> dict:
    return TextPostProcessor.repair_tail_gerunds(text)

