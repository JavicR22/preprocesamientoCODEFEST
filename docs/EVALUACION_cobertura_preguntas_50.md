# Evaluación de cobertura del corpus frente a las 50 preguntas

Chequeo de QA externo al pipeline (no forma parte de 2.1-2.3/3). Mide cobertura léxica bilingüe (ES/EN, por substring normalizado) de cada pregunta contra los chunks de `Chunk_Total.jsonl` filtrados por su fenómeno correspondiente. Es una **cota inferior**: un retriever denso (BGE-M3) puede encontrar más de lo que encuentra este substring matching, pero difícilmente menos — si aquí no hay señal, ahí tampoco debería confiarse ciegamente.

**Distinción clave:** una keyword se marca `genérica` si aparece en más del 15% de los documentos del fenómeno (p.ej. "capacidades", "sistemas", "desarrollo" — hablan del tema pero no prueban nada puntual). Solo cuentan como evidencia real las keywords `específicas` (por debajo de ese umbral): términos como "spoofing", "NBQR", "reabastecimiento en órbita" que si aparecen, sí indican que el HECHO puntual de la pregunta está en el corpus.

**Criterio de clasificación por pregunta:**
- `CRÍTICO`: 0 documentos con match (ni siquiera vocabulario genérico) — el tema no está.
- `SIN_SEÑAL_ESPECÍFICA`: la pregunta no generó ninguna keyword distintiva (todo es vocabulario genérico del fenómeno) — el chequeo léxico no puede opinar, hay que leerla a mano.
- `RIESGO`: ≤2 documentos contienen alguna keyword específica — cobertura del hecho puntual débil o concentrada en muy pocas fuentes.
- `OK`: ≥3 documentos distintos contienen al menos una keyword específica.

Nota sobre las columnas: no son anidadas. "≥2 kw combinadas" exige que un mismo chunk acierte 2 keywords cualesquiera (específicas o genéricas juntas); "≥1 kw específica" solo exige una específica sola. Por eso a veces la segunda columna es mayor que la primera — no es un error, son dos condiciones distintas.

## F1 — IA y Capacidades Estratégicas

Distribución de idioma de los chunks de este fenómeno: en=269829 (98%), es=5825 (2%), zh=943 (0%), de=61 (0%)

| Pregunta | Estado | Docs (≥2 kw combinadas) | Docs (≥1 kw específica) | Keywords específicas usadas | Ejemplos de fuente |
|---|---|---:|---:|---|---|
| q001 | 🟢 OK | 236 | 53 | amenazas, capacidad, cbrn, chemical biological radiologic... | CENIA_memoria-anual-2024.pdf (4); DAIO_study2634-fragmented-efforts-joao-paul... |
| q002 | 🟢 OK | 20 | 77 | aumentar, efectividad, empleando, militares, military ope... | DAIO_beware-the-hype.pdf (3); ILIA_2025.-hallazgos-principales-ia-aplicada-y-... |
| q003 | 🟢 OK | 234 | 73 | conflictos, dejan, empleo, inteligencia, lecciones, milit... | DAIO_study2634-fragmented-efforts-joao-paulo-moralez-santiago-rivas.pdf (4); ... |
| q004 | 🟢 OK | 237 | 50 | capacidades, defensa, desarrollo, escasez, especializado,... | ILIA_2025.-fichas-de-pais-y-aspectos-metodologicos.pdf (7); ILIA_2023.pdf (6)... |
| q005 | 🟢 OK | 21 | 66 | autonomia, colombia, dependencia, estrategicas, extranjer... | ILIA_2023.pdf (4); ILIA_2024-020125-compressed.pdf (4); ILIA_2024.pdf (4) |
| q006 | 🟢 OK | 237 | 84 | consolidados, doctrina, doctrine, incorporar, inteligenci... | DAIO_study2634-fragmented-efforts-joao-paulo-moralez-santiago-rivas.pdf (5); ... |
| q007 | 🟢 OK | 36 | 115 | atribucion, attribution, autonomos, autonomous weapon, de... | ILIA_2024-020125-compressed.pdf (6); ILIA_2024.pdf (6); ILIA_2023.pdf (4) |
| q008 | 🟢 OK | 92 | 80 | analisis, asistido, colombia, complejas, drone swarm, emp... | DAIO_study2316-cautious-data-driven-evolution-sami-jaervinen.pdf (5); ILIA_20... |
| q009 | 🟢 OK | 234 | 87 | armados, armed conflict, conceptos, conflictos, contempor... | CENIA_memoria-anual-2024.pdf (4); DAIO_study2634-fragmented-efforts-joao-paul... |
| q010 | 🟢 OK | 80 | 49 | actores, armados, basadas, c-uas, capacidades, counter-dr... | CENIA_memoria-cenia-2022.pdf (4); DAIO_study2632-from-laggard-to-potential-re... |
| q011 | 🟢 OK | 238 | 77 | barreras, fuerzas, incorporar, inteligencia, militares, o... | AIINDEX_ai-index-report-2026.pdf (5); AIINDEX_ai-index-report-2021.pdf (4); A... |
| q012 | 🟢 OK | 236 | 73 | acumulada, conocimiento, convertirse, entrenar, experienc... | CENIA_memoria-anual-2024.pdf (6); ILIA_2025.-hallazgos-principales-ia-aplicad... |
| q013 | 🟢 OK | 235 | 84 | amenazas, ciberneticas, critical infrastructure, criticas... | ILIA_2025.-hallazgos-principales-ia-aplicada-y-talento-humano-compressed.pdf ... |
| q014 | 🟢 OK | 237 | 82 | avanzado, capacidades, compute infrastructure, computing ... | ILIA_2025.-fichas-de-pais-y-aspectos-metodologicos.pdf (9); ILIA_2023.pdf (7)... |
| q015 | 🟢 OK | 71 | 39 | basadas, capacidades, dependencia, desarrollo, especializ... | AIINDEX_ai-index-report-2026.pdf (4); ILIA_2025.-fichas-de-pais-y-aspectos-me... |
| q016 | 🟢 OK | 237 | 62 | actores, cheap drone, costo, defensa, estrategicas, incor... | ILIA_2025.-hallazgos-principales-ia-aplicada-y-talento-humano-compressed.pdf ... |

## F2 — Seguridad del Entorno Espacial

Distribución de idioma de los chunks de este fenómeno: en=35854 (91%), fr=1077 (3%), pt=592 (2%), es=590 (1%), zh=452 (1%), ru=432 (1%), ar=230 (1%), ja=181 (0%)

| Pregunta | Estado | Docs (≥2 kw combinadas) | Docs (≥1 kw específica) | Keywords específicas usadas | Ejemplos de fuente |
|---|---|---:|---:|---|---|
| q017 | 🟢 OK | 34 | 119 | armas, derecho, espacio, impone, internacional, outer spa... | SWF_685567ae7ac5278ddcb2dc68-copuos-briefing-book-spanish-web.pdf (5); UNOOSA... |
| q018 | 🟢 OK | 22 | 59 | amenaza, capacidades, contraespaciales, counter-space, ma... | SWF_2025-executive-summary-spanish.pdf (5); SWF_gcsr-2026-execsum-spa.pdf (5)... |
| q019 | 🟢 OK | 36 | 118 | electronic warfare, electronica, empleando, espaciales, e... | SWF_2025-executive-summary-spanish.pdf (5); SWF_gcsr-2026-execsum-spa.pdf (5)... |
| q020 | 🟢 OK | 20 | 53 | comprometido, gps spoofing, incidentes, revelan, satelita... | CSIS_2020-03-30-space-threat-assessment-2020.json (2); CSIS_240417-swope-spac... |
| q021 | 🟢 OK | 58 | 108 | encuentro, implicaciones, maniobras, militares, proximida... | SWF_2025-executive-summary-spanish.pdf (4); SWF_gcsr-2026-execsum-spa.pdf (4)... |
| q022 | 🟢 OK | 25 | 66 | activos, armas, desarrollo, directed energy weapon, dirig... | SWF_2025-executive-summary-spanish.pdf (8); SWF_gcsr-2026-execsum-spa.pdf (7)... |
| q023 | 🟢 OK | 3 | 10 | ciberneticas, cyber vulnerability, infraestructura, satel... | SWF_2025-executive-summary-spanish.pdf (3); SWF_gcsr-2026-execsum-por.pdf (2)... |
| q024 | 🟢 OK | 50 | 62 | capacidades, desarrollando, empleo, espaciales, laser cap... | SWF_2025-executive-summary-spanish.pdf (7); SWF_gcsr-2026-execsum-spa.pdf (7)... |
| q025 | 🟢 OK | 74 | 53 | antisatelite, capacidad, despliegue, implicaciones, nucle... | SWF_gcsr-2026-execsum-spa.pdf (5); SWF_2025-executive-summary-spanish.pdf (4)... |
| q026 | 🟢 OK | 86 | 129 | anti-satellite test, antisatelite, asat test, desechos, g... | SWF_68641e5ca00afad730f46a7e-da-asat-statement-march-2025.pdf (4); CSIS_2kait... |
| q027 | 🟢 OK | 60 | 68 | artificial intelligence, desafios, espaciales, inteligenc... | CSIS_032321-harrisonjohnsonyoung-defenseagainstdarkartsinspace-report-update-... |
| q028 | 🟢 OK | 102 | 36 | capacidades, demostrado, estrategicas, in-orbit servicing... | SWF_gcsr-2026-execsum-spa.pdf (6); SWF_2025-executive-summary-spanish.pdf (5)... |
| q029 | 🟢 OK | 83 | 73 | capacidades, evidencian, geo orbit, maniobras, operaciona... | SWF_2025-executive-summary-spanish.pdf (4); SWF_gcsr-2026-execsum-por.pdf (4)... |
| q030 | 🟢 OK | 70 | 47 | dentro, dinamicas, dynamic space operations, espacial, es... | SWF_2025-executive-summary-spanish.pdf (5); SWF_gcsr-2026-execsum-spa.pdf (5)... |
| q031 | 🟢 OK | 79 | 121 | cambios, capacidades, corea, doctrinales, doctrine, emple... | SWF_2025-executive-summary-spanish.pdf (5); SWF_gcsr-2026-execsum-spa.pdf (5)... |
| q032 | 🟢 OK | 74 | 58 | conflicto, dejado, dominio, empleo, espacial, lecciones, ... | SWF_2025-executive-summary-spanish.pdf (5); SWF_gcsr-2026-execsum-spa.pdf (5)... |

## F3 — Dinámicas Territoriales

Distribución de idioma de los chunks de este fenómeno: en=15302 (42%), es=14334 (40%), pt=5631 (16%), de=432 (1%), ko=192 (1%), ca=130 (0%), zh=67 (0%), ar=67 (0%), fr=36 (0%), ro=2 (0%)

| Pregunta | Estado | Docs (≥2 kw combinadas) | Docs (≥1 kw específica) | Keywords específicas usadas | Ejemplos de fuente |
|---|---|---:|---:|---|---|
| q033 | 🟢 OK | 370 | 169 | armed group, consolidar, funciones, influencia, sustituir... | ALERTAS_informes018.pdf (9); MAPPOEA_informe-mappoea-35.pdf (9); MAPPOEA_info... |
| q034 | 🟢 OK | 258 | 191 | armed group, corredores, estrategicos, fortalecer, geogra... | ALERTAS_informes014.pdf (5); ALERTAS_informes050.pdf (5); ALERTAS_informes056... |
| q035 | 🟢 OK | 289 | 239 | ambiental, armed group, contribuyen, deterioro, economias... | ALERTAS_informes023.pdf (6); MAPPOEA_2010-acompanando-una-oportunidad-para-la... |
| q036 | 🟢 OK | 157 | 169 | convergen, economicas, explotacion, naturales, recursos | ALERTAS_informes026.pdf (7); MAPPOEA_informe-mappoea-35.pdf (6); MAPPOEA_xxx-... |
| q037 | 🟢 OK | 212 | 190 | fortalecer, influencia, instituciones, logra, organized c... | CEEEP_issue11-74-radicalizacion-ideologica-crimen-organizado-y-seguridad-naci... |
| q038 | 🟢 OK | 215 | 171 | armed group, aumentar, incorporado, innovaciones, operaci... | ALERTAS_informes018.pdf (4); MAPPOEA_xxx-informe-semestral.pdf (4); RESDAL_19... |
| q039 | 🟢 OK | 323 | 139 | armed group, capacidades, consolidar, expandir, fortaleci... | ALERTAS_011-26-91957.json (5); MAPPOEA_informe-mappoea-35.pdf (5); MAPPOEA_xx... |
| q040 | 🟢 OK | 589 | 168 | armed group, conducta, ejercer, imposicion, normas, regio... | MAPPOEA_xxx-informe-semestral.pdf (11); MAPPOEA_informe-mappoea-35.pdf (10); ... |
| q041 | 🟢 OK | 354 | 233 | armed group, asegurar, corredores, delictivos, economias,... | ALERTAS_informes023.pdf (8); ALERTAS_informes050.pdf (8); ALERTAS_informes054... |
| q042 | 🟢 OK | 338 | 279 | antioquia, armed group, bolivar, choco, delictivos, depar... | MAPPOEA_xxviii-informe-semestral-espanol.pdf (10); MAPPOEA_xxix-informe-semes... |
| q043 | 🟢 OK | 311 | 261 | arauca, armed group, cauca, cordoba, delictivos, departam... | MAPPOEA_informe-semestral-xxxii-mappoea.pdf (10); MAPPOEA_xxv-informe-semestr... |
| q044 | 🟢 OK | 446 | 170 | armed group, child recruitment, factores, incrementan, or... | MAPPOEA_37informesemestralmappoeaesp.pdf (10); MAPPOEA_informe-xxxiv-esp-1.pd... |
| q045 | 🟢 OK | 279 | 137 | criminales, disputas, homicidios, incremento, selectivos,... | MAPPOEA_xxviii-informe-semestral-espanol.pdf (7); ALERTAS_informes039.pdf (6)... |
| q046 | 🟢 OK | 354 | 165 | armed group, critical mineral, estrategicos, financiar, m... | ALERTAS_informes054.pdf (6); CEEEP_issue3-15-grupos-armados-organizados-resid... |
| q047 | 🟢 OK | 213 | 199 | aereas, air corridor, air route, armas, contrabando, incr... | ALERTAS_046-18-91748.json (8); ALERTAS_025-19-91593.json (5); ALERTAS_informe... |
| q048 | 🟢 OK | 230 | 232 | armed group, buscan, controlar, derivadas, dinamicas, est... | ALERTAS_081-18-91724.json (7); ALERTAS_informes026.pdf (7); ALERTAS_informes0... |
| q049 | 🟢 OK | 221 | 171 | accionar, armed group, interfiere, land restitution, obst... | MAPPOEA_2011-diagnostico-de-justicia-y-paz-en-el-marco-de-la-justicia-transic... |
| q050 | 🟢 OK | 325 | 218 | adaptan, ambientales, criminales, economicas, estrategias... | RESDAL_08-esp-caribe.pdf (8); RESDAL_atlas-2024-esp.pdf (8); MAPPOEA_xxiii-in... |

## Resumen

- **CRITICO**: 0/50 preguntas (0%)
- **RIESGO**: 0/50 preguntas (0%)
- **SIN_SEÑAL_ESPECIFICA**: 0/50 preguntas (0%)
- **OK**: 50/50 preguntas (100%)

## Advertencias metodológicas (leer antes de confiar en el 100% OK)

1. **Esto es un proxy léxico (substring), no una prueba de recuperación real.** Un `OK` significa "el corpus contiene las palabras que hacen falta para responder", no "BGE-M3 va a recuperar el chunk correcto en el top-k". La prueba definitiva es correr las 50 preguntas contra el índice real una vez el equipo de encoding lo tenga armado y revisar a ojo el top-5 de cada una — esto solo evita llegar a esa prueba con huecos obvios sin detectar.
2. **El umbral de "específica" (DF < 15%) está sesgado por idioma en F1 y F2.** F1 es 98% inglés y F2 91% inglés (ver tabla de arriba), así que cualquier palabra en español (p.ej. "capacidades", "armas") aparece en pocos documentos simplemente porque casi no hay documentos en español — no porque el concepto sea raro en el corpus. Eso infla el conteo de "kw específica" para el vocabulario en español. No invalida el resultado (los términos técnicos en inglés del glosario — spoofing, RPO, orbital debris, directed energy weapon, etc. — sí son específicos por contenido, no por idioma), pero hay que leerlo con ese matiz.
3. **Preguntas con conteo bruto bajo, aunque clasifiquen OK — vale la pena mirarlas a mano:**
   - **q023** (F2 — Seguridad del Entorno Espacial, 3 docs con ≥2 kw): ¿Cuáles son las principales vulnerabilidades cibernéticas de la infraestructura satelital?
   - **q002** (F1 — IA y Capacidades Estratégicas, 20 docs con ≥2 kw): ¿Cómo están empleando los sistemas no tripulados potenciados por IA para aumentar la efectividad de las operaciones militares?
   - **q020** (F2 — Seguridad del Entorno Espacial, 20 docs con ≥2 kw): ¿Qué incidentes recientes de spoofing han comprometido servicios satelitales y qué vulnerabilidades revelan?
   - **q005** (F1 — IA y Capacidades Estratégicas, 21 docs con ≥2 kw): ¿Qué implicaciones estratégicas tiene la dependencia de tecnologías extranjeras de IA para la autonomía y la seguridad nacional de Colombia?
   - **q018** (F2 — Seguridad del Entorno Espacial, 22 docs con ≥2 kw): ¿Qué capacidades contraespaciales representan actualmente la mayor amenaza para los sistemas satelitales?
