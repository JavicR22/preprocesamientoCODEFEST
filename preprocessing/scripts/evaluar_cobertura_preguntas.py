"""
Evalúa si el corpus limpio (chunks_F1/F2/F3.jsonl) tiene cobertura léxica
suficiente para responder las 50 preguntas de `Extracto_Preguntas_50_v2.pdf`.

No es parte del pipeline de preprocesamiento (2.1-2.3 / 3). Es una herramienta
de QA externa, de un solo uso, para decidir si el corpus está listo antes de
que el equipo de encoding/RAG lo consuma. Usa coincidencia léxica (substring,
bilingüe ES/EN) como proxy barato de recuperación — no reemplaza una prueba
real con el encoder BGE-M3, pero es una cota inferior razonable: si ni
siquiera las palabras clave de una pregunta aparecen en el fenómeno que le
corresponde, un retriever denso tampoco va a tener de dónde sacar la
respuesta.

Uso:
    .venv/Scripts/python.exe scripts/evaluar_cobertura_preguntas.py
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
OUT_PATH = Path(__file__).resolve().parent.parent.parent / "docs" / "EVALUACION_cobertura_preguntas_50.md"

# --------------------------------------------------------------------------
# 1. Las 50 preguntas (extraídas de Extracto_Preguntas_50_v2.pdf), mapeadas a
#    su fenómeno por bloque temático (confirmado contra datos_adl/):
#      F1_IA_y_Capacidades_Estrategicas      -> q001-q016
#      F2_Seguridad_Entorno_Espacial          -> q017-q032
#      F3_Dinamicas_Territoriales             -> q033-q050
# --------------------------------------------------------------------------

QUESTIONS: list[tuple[str, int, str]] = [
    ("q001", 1, "¿Cómo está transformando la inteligencia artificial la capacidad de los Estados para prevenir, detectar y contrarrestar amenazas NBQR?"),
    ("q002", 1, "¿Cómo están empleando los sistemas no tripulados potenciados por IA para aumentar la efectividad de las operaciones militares?"),
    ("q003", 1, "¿Qué lecciones dejan los conflictos recientes sobre el empleo de inteligencia artificial en operaciones militares?"),
    ("q004", 1, "¿Qué riesgos representa la escasez de talento especializado en inteligencia artificial para el desarrollo de capacidades de defensa?"),
    ("q005", 1, "¿Qué implicaciones estratégicas tiene la dependencia de tecnologías extranjeras de IA para la autonomía y la seguridad nacional de Colombia?"),
    ("q006", 1, "¿Qué riesgos operacionales y jurídicos implica incorporar inteligencia artificial en inteligencia militar sin una doctrina, políticas y protocolos consolidados?"),
    ("q007", 1, "¿Qué desafíos plantea el empleo de sistemas autónomos o semiautónomos frente al Derecho Internacional Humanitario y la atribución de responsabilidades?"),
    ("q008", 1, "¿Cómo están empleando las fuerzas militares el análisis de inteligencia asistido por IA, el targeting inteligente y los enjambres de drones, y qué oportunidades representan para países con geografías complejas como Colombia?"),
    ("q009", 1, "¿Cómo está redefiniendo la inteligencia artificial las tácticas y conceptos de operación en los conflictos armados contemporáneos?"),
    ("q010", 1, "¿Qué capacidades basadas en IA fortalecen la detección, identificación y neutralización de drones utilizados por actores armados?"),
    ("q011", 1, "¿Cuáles son las principales barreras para incorporar inteligencia artificial en los procesos operacionales y de inteligencia de las Fuerzas Militares?"),
    ("q012", 1, "¿Cómo puede la experiencia operacional acumulada por las Fuerzas Militares convertirse en conocimiento útil para entrenar sistemas de inteligencia artificial?"),
    ("q013", 1, "¿Cuáles son las principales amenazas cibernéticas que afectan el despliegue seguro de sistemas de inteligencia artificial en infraestructuras críticas?"),
    ("q014", 1, "¿Cómo limita la disponibilidad de infraestructura de cómputo avanzado el desarrollo de capacidades nacionales de inteligencia artificial para defensa?"),
    ("q015", 1, "¿Qué riesgos estratégicos genera la dependencia de semiconductores y hardware especializado para el desarrollo de capacidades militares basadas en IA?"),
    ("q016", 1, "¿Qué ventajas estratégicas obtienen los actores que incorporan inteligencia artificial y drones de bajo costo, y cuáles son los riesgos de retrasar la transformación tecnológica en defensa?"),
    ("q017", 2, "¿Qué restricciones impone el Derecho Internacional en el Espacio en la regulación del uso de armas?"),
    ("q018", 2, "¿Qué capacidades contraespaciales representan actualmente la mayor amenaza para los sistemas satelitales?"),
    ("q019", 2, "¿Cómo se está empleando la guerra electrónica para interferir sistemas espaciales y qué incidentes recientes lo evidencian?"),
    ("q020", 2, "¿Qué incidentes recientes de spoofing han comprometido servicios satelitales y qué vulnerabilidades revelan?"),
    ("q021", 2, "¿Qué implicaciones militares tienen las maniobras de proximidad y encuentro (RPO) realizadas por satélites?"),
    ("q022", 2, "¿Qué evidencias existen sobre el desarrollo de armas de energía dirigida con potencial empleo contra activos espaciales?"),
    ("q023", 2, "¿Cuáles son las principales vulnerabilidades cibernéticas de la infraestructura satelital?"),
    ("q024", 2, "¿Qué países están desarrollando capacidades láser con potencial empleo contra sistemas espaciales?"),
    ("q025", 2, "¿Qué implicaciones tendría el despliegue de una capacidad nuclear antisatélite en órbita?"),
    ("q026", 2, "¿Cuál ha sido el impacto de las pruebas antisatélite sobre la generación de desechos orbitales?"),
    ("q027", 2, "¿Qué desafíos plantea el uso de inteligencia artificial en las operaciones espaciales?"),
    ("q028", 2, "¿Qué capacidades estratégicas ha demostrado China mediante operaciones de servicio y reabastecimiento en órbita?"),
    ("q029", 2, "¿Qué capacidades operacionales evidencian las maniobras realizadas recientemente por satélites rusos en órbita GEO?"),
    ("q030", 2, "¿Cómo han evolucionado las operaciones espaciales dinámicas dentro de la estrategia espacial estadounidense?"),
    ("q031", 2, "¿Qué cambios doctrinales han fortalecido el empleo militar de las capacidades espaciales de Corea del Norte?"),
    ("q032", 2, "¿Qué lecciones ha dejado el conflicto entre Rusia y Ucrania sobre el empleo militar del dominio espacial?"),
    ("q033", 3, "¿Cómo utilizan los grupos armados ilegales el control territorial para sustituir funciones del Estado y consolidar su influencia sobre las comunidades?"),
    ("q034", 3, "¿Qué corredores geográficos y territorios estratégicos son priorizados por los grupos armados para fortalecer su control operacional?"),
    ("q035", 3, "¿Cómo contribuyen las economías ilícitas al deterioro ambiental y al fortalecimiento de los grupos armados en América Latina?"),
    ("q036", 3, "¿Qué actividades económicas ilegales convergen con la explotación de recursos naturales en zonas de conflicto?"),
    ("q037", 3, "¿De qué manera el crimen organizado logra fortalecer su capacidad de influencia sobre las instituciones del Estado?"),
    ("q038", 3, "¿Qué innovaciones tácticas recientes han incorporado los grupos armados para aumentar su capacidad operacional?"),
    ("q039", 3, "¿Qué capacidades han fortalecido los grupos armados para consolidar y expandir su control territorial?"),
    ("q040", 3, "¿Cómo utilizan los grupos armados ilegales la imposición de normas de conducta para ejercer control social sobre la población civil en regiones con baja presencia del Estado?"),
    ("q041", 3, "¿Qué corredores de movilidad y territorios estratégicos son priorizados por los Grupos Armados Organizados (GAO), Grupos Armados Organizados Residuales (GAOR) y Grupos Delictivos Organizados (GDO) para asegurar sus economías ilícitas y fortalecer su control territorial?"),
    ("q042", 3, "¿De qué manera la minería ilegal de oro financia el fortalecimiento y la expansión territorial de los Grupos Armados Organizados (GAO), Grupos Armados Organizados Residuales (GAOR) y Grupos Delictivos Organizados (GDO) en departamentos como Chocó, Antioquia y Bolívar?"),
    ("q043", 3, "¿De qué manera el narcotráfico financia el fortalecimiento y la expansión territorial de los Grupos Armados Organizados (GAO), Grupos Armados Organizados Residuales (GAOR) y Grupos Delictivos Organizados (GDO) en departamentos como Norte de Santander, Arauca, Córdoba y el Cauca?"),
    ("q044", 3, "¿Qué factores incrementan el riesgo de reclutamiento, uso y utilización de niños, niñas y adolescentes en zonas de disputa entre grupos armados organizados?"),
    ("q045", 3, "¿Cómo afectan las disputas entre grupos criminales la seguridad de la población civil y el incremento de los homicidios selectivos?"),
    ("q046", 3, "¿Qué minerales estratégicos están siendo utilizados por los grupos armados organizados en Colombia y la región para financiar el conflicto?"),
    ("q047", 3, "¿Cómo la disputa por el control de rutas aéreas incrementa el tráfico de narcóticos, armas y mercancías de contrabando?"),
    ("q048", 3, "¿Cómo influyen las dinámicas de exploración y explotación petrolera en la inserción y fortalecimiento de grupos armados que buscan controlar rentas derivadas de recursos estratégicos?"),
    ("q049", 3, "¿De qué manera el accionar de grupos armados interfiere y obstaculiza el desarrollo de los procesos de restitución de tierras?"),
    ("q050", 3, "¿Cómo adaptan las organizaciones criminales sus estrategias de control territorial frente a las transformaciones políticas, ambientales, tecnológicas y económicas en América Latina?"),
]

FENOMENO_NOMBRE = {
    1: "F1 — IA y Capacidades Estratégicas",
    2: "F2 — Seguridad del Entorno Espacial",
    3: "F3 — Dinámicas Territoriales",
}

# --------------------------------------------------------------------------
# 2. Normalización + stopwords ES (para extraer palabras de contenido)
# --------------------------------------------------------------------------

STOPWORDS_ES = {
    "que", "como", "cual", "cuales", "cuando", "donde", "quien", "quienes",
    "para", "por", "con", "sin", "sobre", "entre", "desde", "hasta", "hacia",
    "los", "las", "del", "las", "una", "unos", "unas", "este", "esta",
    "estos", "estas", "esos", "esas", "ese", "esa", "son", "está", "estan",
    "esta", "han", "hay", "the", "and", "for", "muy", "mas", "más", "pero",
    "sus", "sus", "sus", "sea", "ser", "han", "les", "las", "los", "sus",
    "cómo", "qué", "cuáles", "cuál", "quién", "principales", "recientes",
    "recientemente", "actualmente", "manera", "tienen", "tiene", "existen",
    "afecta", "afectan", "genera", "generan",
}


def normalizar(texto: str) -> str:
    texto = texto.lower()
    texto = unicodedata.normalize("NFD", texto)
    texto = "".join(c for c in texto if unicodedata.category(c) != "Mn")
    return texto


PALABRA_RE = re.compile(r"[a-záéíóúñ]{4,}", re.IGNORECASE)


def extraer_palabras_contenido(texto: str) -> set[str]:
    normal = normalizar(texto)
    palabras = set(re.findall(r"[a-z]{5,}", normal))
    return {p for p in palabras if p not in STOPWORDS_ES}


# --------------------------------------------------------------------------
# 3. Glosario ES->EN de términos de dominio. Si la frase ES aparece
#    (normalizada, sin acentos) en la pregunta, se agregan sus equivalentes
#    en inglés al set de keywords — el corpus F1/F2 es mayoritariamente
#    inglés (AI Index, Atlantic Council, CSIS, SWF, ESA), así que sin esto
#    la búsqueda léxica pura en español subestima la cobertura real.
# --------------------------------------------------------------------------

GLOSARIO_ES_EN: list[tuple[str, list[str]]] = [
    ("inteligencia artificial", ["artificial intelligence"]),
    ("sistemas no tripulados", ["unmanned system", "uav"]),
    ("drones", ["drone", "uas"]),
    ("enjambres de drones", ["drone swarm"]),
    ("drones de bajo costo", ["low-cost drone", "cheap drone"]),
    ("operaciones militares", ["military operation"]),
    ("conflictos armados", ["armed conflict"]),
    ("talento especializado", ["talent shortage", "workforce gap"]),
    ("tecnologias extranjeras", ["foreign technology"]),
    ("doctrina", ["doctrine"]),
    ("derecho internacional humanitario", ["international humanitarian law"]),
    ("sistemas autonomos", ["autonomous system", "autonomous weapon"]),
    ("semiautonomos", ["semi-autonomous"]),
    ("atribucion de responsabilidades", ["accountability", "attribution"]),
    ("targeting inteligente", ["targeting"]),
    ("tacticas", ["tactics"]),
    ("neutralizacion de drones", ["counter-drone", "counter-uas", "c-uas"]),
    ("barreras", ["barriers", "challenges", "obstacles"]),
    ("experiencia operacional", ["operational experience"]),
    ("amenazas ciberneticas", ["cyber threat", "cybersecurity threat"]),
    ("infraestructuras criticas", ["critical infrastructure"]),
    ("infraestructura de computo", ["compute infrastructure", "computing power"]),
    ("semiconductores", ["semiconductor", "chip"]),
    ("hardware especializado", ["specialized hardware"]),
    ("amenazas nbqr", ["cbrn", "chemical biological radiological nuclear"]),
    ("derecho internacional en el espacio", ["space law", "outer space treaty"]),
    ("capacidades contraespaciales", ["counterspace", "counter-space"]),
    ("guerra electronica", ["electronic warfare", "jamming"]),
    ("spoofing", ["spoofing", "gps spoofing"]),
    ("maniobras de proximidad y encuentro", ["rendezvous and proximity operations", "rpo"]),
    ("armas de energia dirigida", ["directed energy weapon", "laser weapon"]),
    ("vulnerabilidades ciberneticas", ["cyber vulnerability"]),
    ("capacidades laser", ["laser capability", "laser weapon"]),
    ("capacidad nuclear antisatelite", ["nuclear asat", "nuclear anti-satellite"]),
    ("pruebas antisatelite", ["asat test", "anti-satellite test"]),
    ("desechos orbitales", ["orbital debris", "space debris"]),
    ("operaciones espaciales", ["space operations"]),
    ("servicio y reabastecimiento en orbita", ["in-orbit servicing", "on-orbit refueling"]),
    ("satelites rusos", ["russian satellite"]),
    ("orbita geo", ["geo orbit", "geostationary orbit"]),
    ("operaciones espaciales dinamicas", ["dynamic space operations"]),
    ("estrategia espacial estadounidense", ["us space strategy", "space force"]),
    ("corea del norte", ["north korea"]),
    ("rusia y ucrania", ["russia ukraine", "russia-ukraine"]),
    ("dominio espacial", ["space domain"]),
    ("grupos armados", ["armed group"]),
    ("control territorial", ["territorial control"]),
    ("economias ilicitas", ["illicit economy", "illicit economies"]),
    ("crimen organizado", ["organized crime"]),
    ("narcotrafico", ["drug trafficking", "narco-trafficking"]),
    ("mineria ilegal", ["illegal mining"]),
    ("reclutamiento", ["child recruitment", "recruitment of children"]),
    ("homicidios selectivos", ["targeted killing"]),
    ("minerales estrategicos", ["strategic mineral", "critical mineral"]),
    ("rutas aereas", ["air route", "air corridor"]),
    ("explotacion petrolera", ["oil exploitation", "oil extraction"]),
    ("restitucion de tierras", ["land restitution"]),
    ("desplazamiento", ["displacement"]),
    ("desechos orbitales", ["space debris"]),
]

BOUNDARY_KEYWORDS = {
    "gao", "gaor", "gdo", "rpo", "asat", "cbrn", "ihl", "uas", "geo", "uav",
}


# Umbral de "genérica": si una keyword aparece en más del 15% de los
# documentos del fenómeno, no distingue nada — cualquier pregunta del mismo
# fenómeno la va a matchear. Solo las keywords por debajo de ese umbral
# ("específicas") cuentan como evidencia real de que el corpus contiene el
# HECHO puntual que pide la pregunta, no solo el tema general.
DF_GENERICA = 0.15


@dataclass
class ResultadoPregunta:
    qid: str
    fenomeno: int
    texto: str
    keywords: set[str]
    keywords_especificas: set[str] = field(default_factory=set)
    docs_matched: set[str] = field(default_factory=set)
    docs_con_especifica: set[str] = field(default_factory=set)
    mejor_score: int = 0
    mejor_score_especificas: int = 0
    top_docs: list[tuple[str, int]] = field(default_factory=list)


def construir_keywords(pregunta: str) -> set[str]:
    kws = extraer_palabras_contenido(pregunta)
    normal = normalizar(pregunta)
    for frase_es, en_terms in GLOSARIO_ES_EN:
        if frase_es in normal:
            for t in en_terms:
                kws.add(normalizar(t))
    return kws


def kw_en_texto(kw: str, texto_normalizado: str) -> bool:
    if kw in BOUNDARY_KEYWORDS or len(kw) <= 3:
        return re.search(rf"\b{re.escape(kw)}\b", texto_normalizado) is not None
    return kw in texto_normalizado


def calcular_df_por_documento(chunks_norm: list[tuple[dict, str]], keywords: set[str]) -> dict[str, float]:
    """Para cada keyword, fracción de documentos (fuente) distintos del fenómeno que la contienen."""
    docs_por_kw: dict[str, set[str]] = defaultdict(set)
    todas_las_fuentes: set[str] = set()
    for chunk, texto_norm in chunks_norm:
        fuente = chunk.get("fuente", "?")
        todas_las_fuentes.add(fuente)
        for kw in keywords:
            if kw_en_texto(kw, texto_norm):
                docs_por_kw[kw].add(fuente)
    total_docs = max(len(todas_las_fuentes), 1)
    return {kw: len(docs_por_kw[kw]) / total_docs for kw in keywords}


def cargar_chunks(fenomeno: int) -> list[dict]:
    path = DATA_DIR / f"chunks_F{fenomeno}.jsonl"
    chunks = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            chunks.append(json.loads(line))
    return chunks


def evaluar() -> tuple[list[ResultadoPregunta], dict[int, Counter]]:
    resultados = []
    idioma_por_fenomeno: dict[int, Counter] = {}

    for fenomeno in (1, 2, 3):
        chunks = cargar_chunks(fenomeno)
        idioma_por_fenomeno[fenomeno] = Counter(c.get("idioma", "?") for c in chunks)
        chunks_norm = [(c, normalizar(c.get("texto", ""))) for c in chunks]
        total_docs = len({c.get("fuente", "?") for c in chunks}) or 1

        preguntas_fenomeno = [q for q in QUESTIONS if q[1] == fenomeno]
        pregunta_kws = {qid: construir_keywords(texto) for qid, _, texto in preguntas_fenomeno}
        union_kws = set().union(*pregunta_kws.values()) if pregunta_kws else set()

        # Un solo barrido: por cada chunk, qué keywords de la unión aparecen.
        # Se reutiliza para todas las preguntas del fenómeno en vez de repetir
        # el escaneo completo del corpus por cada pregunta.
        docs_por_kw: dict[str, set[str]] = defaultdict(set)
        chunk_matches: list[tuple[str, set[str]]] = []
        for chunk, texto_norm in chunks_norm:
            matched = {kw for kw in union_kws if kw_en_texto(kw, texto_norm)}
            if matched:
                fuente = chunk.get("fuente", "?")
                chunk_matches.append((fuente, matched))
                for kw in matched:
                    docs_por_kw[kw].add(fuente)

        df_frac = {kw: len(docs_por_kw[kw]) / total_docs for kw in union_kws}
        especificas_globales = {kw for kw in union_kws if df_frac[kw] <= DF_GENERICA}

        for qid, fen, texto in preguntas_fenomeno:
            kws = pregunta_kws[qid]
            especificas = kws & especificas_globales
            res = ResultadoPregunta(qid=qid, fenomeno=fen, texto=texto, keywords=kws, keywords_especificas=especificas)
            score_por_doc: dict[str, int] = defaultdict(int)

            for fuente, matched in chunk_matches:
                inter = matched & kws
                if len(inter) >= 2:
                    res.docs_matched.add(fuente)
                    score_por_doc[fuente] = max(score_por_doc[fuente], len(inter))
                    res.mejor_score = max(res.mejor_score, len(inter))
                inter_esp = matched & especificas
                if inter_esp:
                    res.docs_con_especifica.add(fuente)
                    res.mejor_score_especificas = max(res.mejor_score_especificas, len(inter_esp))

            res.top_docs = sorted(score_por_doc.items(), key=lambda x: -x[1])[:3]
            resultados.append(res)

    return resultados, idioma_por_fenomeno


def clasificar(res: ResultadoPregunta) -> str:
    if len(res.docs_matched) == 0:
        return "CRITICO"
    if not res.keywords_especificas:
        # La pregunta no generó ninguna keyword distintiva (todo lo que se
        # extrajo es vocabulario genérico del fenómeno) — no se puede fiar
        # el veredicto al matching léxico, hay que leerla a mano.
        return "SIN_SEÑAL_ESPECIFICA"
    if len(res.docs_con_especifica) == 0:
        return "CRITICO"
    if len(res.docs_con_especifica) <= 2:
        return "RIESGO"
    return "OK"


def generar_reporte(resultados: list[ResultadoPregunta], idiomas: dict[int, Counter]) -> str:
    lineas = []
    lineas.append("# Evaluación de cobertura del corpus frente a las 50 preguntas")
    lineas.append("")
    lineas.append(
        "Chequeo de QA externo al pipeline (no forma parte de 2.1-2.3/3). "
        "Mide cobertura léxica bilingüe (ES/EN, por substring normalizado) de "
        "cada pregunta contra los chunks de `Chunk_Total.jsonl` filtrados por "
        "su fenómeno correspondiente. Es una **cota inferior**: un retriever "
        "denso (BGE-M3) puede encontrar más de lo que encuentra este substring "
        "matching, pero difícilmente menos — si aquí no hay señal, ahí tampoco "
        "debería confiarse ciegamente."
    )
    lineas.append("")
    lineas.append(
        f"**Distinción clave:** una keyword se marca `genérica` si aparece en más del "
        f"{DF_GENERICA:.0%} de los documentos del fenómeno (p.ej. \"capacidades\", "
        f"\"sistemas\", \"desarrollo\" — hablan del tema pero no prueban nada puntual). "
        f"Solo cuentan como evidencia real las keywords `específicas` (por debajo de ese "
        f"umbral): términos como \"spoofing\", \"NBQR\", \"reabastecimiento en órbita\" que "
        f"si aparecen, sí indican que el HECHO puntual de la pregunta está en el corpus."
    )
    lineas.append("")
    lineas.append("**Criterio de clasificación por pregunta:**")
    lineas.append("- `CRÍTICO`: 0 documentos con match (ni siquiera vocabulario genérico) — el tema no está.")
    lineas.append("- `SIN_SEÑAL_ESPECÍFICA`: la pregunta no generó ninguna keyword distintiva (todo es vocabulario genérico del fenómeno) — el chequeo léxico no puede opinar, hay que leerla a mano.")
    lineas.append("- `RIESGO`: ≤2 documentos contienen alguna keyword específica — cobertura del hecho puntual débil o concentrada en muy pocas fuentes.")
    lineas.append("- `OK`: ≥3 documentos distintos contienen al menos una keyword específica.")
    lineas.append("")
    lineas.append(
        "Nota sobre las columnas: no son anidadas. \"≥2 kw combinadas\" exige que un "
        "mismo chunk acierte 2 keywords cualesquiera (específicas o genéricas juntas); "
        "\"≥1 kw específica\" solo exige una específica sola. Por eso a veces la segunda "
        "columna es mayor que la primera — no es un error, son dos condiciones distintas."
    )
    lineas.append("")

    contador_global = Counter()
    marcas = {"CRITICO": "🔴", "RIESGO": "🟠", "SIN_SEÑAL_ESPECIFICA": "⚪", "OK": "🟢"}
    for fenomeno in (1, 2, 3):
        nombre = FENOMENO_NOMBRE[fenomeno]
        lineas.append(f"## {nombre}")
        lineas.append("")
        dist_idioma = idiomas[fenomeno]
        total_chunks = sum(dist_idioma.values())
        dist_str = ", ".join(f"{k}={v} ({v/total_chunks:.0%})" for k, v in dist_idioma.most_common())
        lineas.append(f"Distribución de idioma de los chunks de este fenómeno: {dist_str}")
        lineas.append("")
        lineas.append("| Pregunta | Estado | Docs (≥2 kw combinadas) | Docs (≥1 kw específica) | Keywords específicas usadas | Ejemplos de fuente |")
        lineas.append("|---|---|---:|---:|---|---|")

        for res in [r for r in resultados if r.fenomeno == fenomeno]:
            estado = clasificar(res)
            contador_global[estado] += 1
            ejemplos = "; ".join(f"{f} ({s})" for f, s in res.top_docs) or "—"
            if len(ejemplos) > 80:
                ejemplos = ejemplos[:77] + "..."
            especificas_str = ", ".join(sorted(res.keywords_especificas)) or "—"
            if len(especificas_str) > 60:
                especificas_str = especificas_str[:57] + "..."
            marca = marcas[estado]
            lineas.append(
                f"| {res.qid} | {marca} {estado} | {len(res.docs_matched)} | {len(res.docs_con_especifica)} | {especificas_str} | {ejemplos} |"
            )
        lineas.append("")

    lineas.append("## Resumen")
    lineas.append("")
    total = len(resultados)
    for estado in ("CRITICO", "RIESGO", "SIN_SEÑAL_ESPECIFICA", "OK"):
        n = contador_global[estado]
        lineas.append(f"- **{estado}**: {n}/{total} preguntas ({n/total:.0%})")
    lineas.append("")

    criticas = [r for r in resultados if clasificar(r) == "CRITICO"]
    riesgo = [r for r in resultados if clasificar(r) == "RIESGO"]
    sin_senal = [r for r in resultados if clasificar(r) == "SIN_SEÑAL_ESPECIFICA"]
    if criticas:
        lineas.append("### Preguntas CRÍTICAS (posible hueco real de corpus)")
        lineas.append("")
        for r in criticas:
            lineas.append(f"- **{r.qid}** ({FENOMENO_NOMBRE[r.fenomeno]}): {r.texto}")
            lineas.append(f"  - keywords buscadas: {', '.join(sorted(r.keywords))}")
        lineas.append("")
    if riesgo:
        lineas.append("### Preguntas en RIESGO (revisar manualmente)")
        lineas.append("")
        for r in riesgo:
            lineas.append(f"- **{r.qid}** ({FENOMENO_NOMBRE[r.fenomeno]}): {r.texto}")
            lineas.append(
                f"  - {len(r.docs_con_especifica)} doc(s) con kw específica de {len(r.docs_matched)} con match general; "
                f"específicas: {', '.join(sorted(r.keywords_especificas)) or '—'}"
            )
        lineas.append("")
    if sin_senal:
        lineas.append("### Preguntas SIN_SEÑAL_ESPECÍFICA (revisar manualmente, el chequeo léxico no aplica)")
        lineas.append("")
        for r in sin_senal:
            lineas.append(f"- **{r.qid}** ({FENOMENO_NOMBRE[r.fenomeno]}): {r.texto}")
            lineas.append(f"  - keywords extraídas (todas genéricas): {', '.join(sorted(r.keywords))}")
        lineas.append("")

    lineas.append("## Advertencias metodológicas (leer antes de confiar en el 100% OK)")
    lineas.append("")
    lineas.append(
        "1. **Esto es un proxy léxico (substring), no una prueba de recuperación real.** "
        "Un `OK` significa \"el corpus contiene las palabras que hacen falta para responder\", "
        "no \"BGE-M3 va a recuperar el chunk correcto en el top-k\". La prueba definitiva es "
        "correr las 50 preguntas contra el índice real una vez el equipo de encoding lo tenga "
        "armado y revisar a ojo el top-5 de cada una — esto solo evita llegar a esa prueba con "
        "huecos obvios sin detectar."
    )
    lineas.append(
        "2. **El umbral de \"específica\" (DF < 15%) está sesgado por idioma en F1 y F2.** "
        "F1 es 98% inglés y F2 91% inglés (ver tabla de arriba), así que cualquier palabra en "
        "español (p.ej. \"capacidades\", \"armas\") aparece en pocos documentos simplemente "
        "porque casi no hay documentos en español — no porque el concepto sea raro en el corpus. "
        "Eso infla el conteo de \"kw específica\" para el vocabulario en español. No invalida el "
        "resultado (los términos técnicos en inglés del glosario — spoofing, RPO, orbital debris, "
        "directed energy weapon, etc. — sí son específicos por contenido, no por idioma), pero "
        "hay que leerlo con ese matiz."
    )
    lineas.append(
        "3. **Preguntas con conteo bruto bajo, aunque clasifiquen OK — vale la pena mirarlas a mano:**"
    )
    peores = sorted(resultados, key=lambda r: len(r.docs_matched))[:5]
    for r in peores:
        lineas.append(
            f"   - **{r.qid}** ({FENOMENO_NOMBRE[r.fenomeno]}, {len(r.docs_matched)} docs con ≥2 kw): {r.texto}"
        )
    lineas.append("")

    return "\n".join(lineas)


def main() -> None:
    resultados, idiomas = evaluar()
    reporte = generar_reporte(resultados, idiomas)
    OUT_PATH.write_text(reporte, encoding="utf-8")
    print(f"Reporte escrito en {OUT_PATH}")

    contador = Counter(clasificar(r) for r in resultados)
    print(f"CRITICO={contador['CRITICO']}  RIESGO={contador['RIESGO']}  OK={contador['OK']}  total={len(resultados)}")


if __name__ == "__main__":
    main()
