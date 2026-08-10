# CODEFEST AD ASTRA 2026 — Pipeline de Preprocesamiento (Etapa 1, Secciones 2.1–2.3, 3 y 7)

> Este archivo es el punto de entrada para Claude Code. Lee este documento primero,
> luego los archivos en `docs/` en el orden indicado. Tu tarea es **implementar el
> código** siguiendo estas especificaciones — este repositorio de `.md` no contiene
> implementación, solo diseño, contratos de interfaz y decisiones ya tomadas.
>
> **Ampliación de alcance (2026-08-07):** el entregable ahora cubre también la
> Sección 3 del reto (chunking), como siguiente etapa después de 2.1–2.3. Ver
> `docs/06_chunking.md`. Los embeddings (sección 4) y el índice FAISS (sección 5)
> siguen fuera de este repositorio — el chunking se detiene en producir 3 JSONL
> de fragmentos (uno por fenómeno) listos para que un encoder (p. ej.
> `BAAI/bge-m3`) los procese, sin ejecutar el encoder ni construir el índice.
>
> **Ampliación de alcance (2026-08-09):** el entregable ahora cubre también la
> Sección 7 del reto (Grafo de Conocimiento — componente bonus, opcional según
> el PDF oficial pero exigido para este equipo). Ver `docs/07_grafo_conocimiento.md`.
> El grafo se construye a partir de los JSONL de chunks ya producidos (no
> depende de los embeddings ni de FAISS, que un equipo distinto de compañeros
> sigue construyendo fuera de este repositorio). Sigue las tres etapas del PDF
> (§7.2): NER → extracción de relaciones → construcción e integración del
> grafo, con `doc_id`/`chunk_id` como evidencia trazable de cada tripleta. El
> NER usa un modelo encoder (no generativo, ver `docs/07_grafo_conocimiento.md`
> §2); la extracción de relaciones es heurística/basada en patrones y
> co-ocurrencia, coherente con la restricción de la Sección 8.3 del reto (nada
> de LLM generativo en ninguna etapa de este proyecto).

## 1. Qué se está construyendo

El corpus de CODEFEST (ver `Indice_Datos_Codefest.xlsx`) tiene **1826 archivos**
repartidos en 3 fenómenos y 21 observatorios, en los formatos:

| Formato | Cantidad | Notas |
|---|---:|---|
| PDF | 759 | Algunos son **escaneados** (requieren OCR), otros tienen texto nativo |
| JSON | 954 | Artículos/páginas web ya estructurados |
| CSV | 26 | Datasets tabulares |
| XLSX | 4 | Datasets tabulares (AI Index) |
| Imagen (jpg) | 8 | Portadas / figuras — mayoría sin texto relevante |
| Otro (avif, pbf) | 74 | 73 son teselas de mapa vectorial (Amazon_Underworld), 1 es `.avif` |
| Texto (txt) | 1 | Texto plano ya extraído |

El objetivo de este pipeline es cubrir las secciones 2.1 a 2.3 y 3 del
documento `CODEFEST_2026-1.pdf` (Especificación Técnica):

1. **2.1 Extracción de texto** — un extractor por tipo de archivo, con OCR para
   PDFs escaneados e imágenes con texto relevante.
2. **2.2 Limpieza y normalización** — normalización Unicode, eliminación de
   ruido, boilerplate, deshifenación, detección de idioma.
3. **2.3 Identificación de documentos** — asignación/validación de `doc_id`
   trazable hasta el archivo original (`fuente`), usando el inventario oficial.
4. **3. Chunking** — fragmentación del corpus limpio en chunks con completitud
   lingüística garantizada (§3.3), metadata obligatoria (Tabla 1, §3.4), y
   `num_tokens` medido con el tokenizador real del encoder objetivo
   (`BAAI/bge-m3`, ver `docs/06_chunking.md`). Salida: 3 archivos finales,
   uno por fenómeno (`data/chunks_F1.jsonl`, `chunks_F2.jsonl`,
   `chunks_F3.jsonl`), cada uno autocontenido y listo para que la etapa de
   encoding (fuera de este repo) lo procese.
5. **7. Grafo de conocimiento (componente bonus)** — a partir de los mismos
   JSONL de chunks: reconocimiento de entidades nombradas (NER) multilingüe,
   extracción de relaciones por heurísticas/patrones (sin LLM generativo), y
   construcción de un grafo dirigido `G = (E, R, T)` con NetworkX, exportado a
   `grafo.graphml`. Cada tripleta conserva `doc_id`/`chunk_id`/`fenomeno` de
   origen para trazabilidad. Ver `docs/07_grafo_conocimiento.md`.

Los embeddings (sección 4), el índice FAISS (sección 5) y el módulo de
recuperación (sección 8) **no son parte de este entregable** — los construye
un equipo de compañeros aparte, consumiendo los JSONL de chunks que este
repositorio produce. El grafo de conocimiento (sección 7) sí entra en este
repositorio porque se construye directamente sobre el texto de los chunks,
sin depender de ningún encoder ni del índice vectorial.

## 2. Requisitos transversales del reto (no negociables)

- **Multilingüe real**: el corpus contiene español, inglés, coreano, chino y
  portugués (confirmado: p. ej. `AIINDEX_ai-index-2025-chinese-version.pdf`).
  Todo el pipeline (extracción, limpieza, detección de idioma) debe tratar el
  idioma como un dato **por documento y por fragmento**, nunca asumir un único
  idioma global.
- **Trazabilidad**: cada dato extraído debe poder rastrearse hasta su `doc_id`
  y su `fuente` (nombre/ruta del archivo original tal como aparece en
  `Indice_Datos_Codefest.xlsx`, hoja `Inventario de Archivos`). Esa hoja es la
  **fuente de verdad** de identificadores — no se inventan doc_id nuevos.
- **Ruido bajo control**: los informes y artículos científicos en PDF y los
  documentos que pasan por OCR son las fuentes con más ruido potencial
  (encabezados repetidos, números de página, guionado de fin de línea,
  referencias bibliográficas, texto de figuras/tablas mal extraído). La
  limpieza debe ser agresiva ahí y conservadora en JSON/CSV/XLSX (que ya
  vienen estructurados).
- **Nada de generación**: esta etapa (2.1–2.3) es determinística y basada en
  reglas/heurísticas + modelos de extracción (OCR, NER de idioma). **No se usa
  ningún LLM generativo** en este pipeline — coherente con la restricción de
  la Sección 8.3 del reto para todo el sistema.
- **Reanudable e idempotente**: son 1826 archivos, varios GB en PDFs
  escaneados vía OCR. El pipeline debe poder interrumpirse y continuar sin
  reprocesar lo ya hecho (ver `docs/05_configuracion_y_cli.md`).

## 3. Orden de lectura de los documentos de diseño

1. `docs/00_arquitectura.md` — visión general, estructura de carpetas, flujo
   de datos y contratos entre módulos (léelo siempre primero).
2. `docs/01_extraccion_texto.md` — un extractor por formato (2.1).
3. `docs/02_ocr_multilingue.md` — estrategia de OCR, comparación de modelos y
   la decisión tomada (motor principal / fallback).
4. `docs/03_limpieza_normalizacion.md` — limpieza, deshifenación, boilerplate,
   detección de idioma (2.2).
5. `docs/04_identificacion_documentos.md` — registro de documentos, doc_id,
   manifest de trazabilidad (2.3).
6. `docs/05_configuracion_y_cli.md` — configuración, CLI, checkpointing,
   logging, pruebas.
7. `docs/06_chunking.md` — estrategia de chunking (Sección 3), tokenizador
   BGE-M3, metadata obligatoria y formato de los JSONL de salida (uno por
   fenómeno).
8. `docs/07_grafo_conocimiento.md` — grafo de conocimiento (Sección 7):
   taxonomía de entidades, modelo NER elegido, extracción de relaciones,
   esquema del grafo y formato GraphML de salida.

## 4. Convenciones de implementación

- **Lenguaje**: Python 3.11+.
- **Estilo**: Programación orientada a objetos donde hay familias de
  comportamiento intercambiable (extractores, motores OCR, limpiadores) —
  usa clases abstractas (`abc.ABC`) + patrón *Strategy*/*Factory*. Evita OOP
  innecesaria en piezas puramente funcionales (normalizador de texto, por
  ejemplo, puede ser funciones puras dentro de una clase utilitaria simple).
- **Tipado**: usa `dataclasses` y *type hints* en todas las interfaces
  públicas. Evita `dict` sueltos como contrato entre módulos.
- **Nombres**: en español para conceptos del dominio del reto (doc_id,
  fenomeno, fuente) tal como aparecen en el esquema oficial (Tabla 1 y Tabla 2
  del PDF); en inglés estándar para nombres de clases/módulos de
  infraestructura (`Extractor`, `Pipeline`, `Config`).
- **Sin sorpresas de dependencias**: todo lo listado en `docs/02_ocr_multilingue.md`
  y `docs/05_configuracion_y_cli.md` debe quedar fijado en
  `pyproject.toml`/`requirements.txt` con versiones, porque el pipeline corre
  sobre 1826 archivos y necesita reproducibilidad.
- **Logging**, no `print()`, en todos los módulos.
- **Cada módulo debe ser testeable de forma aislada** — los extractores y el
  limpiador no deben requerir GPU ni el corpus completo para sus tests
  unitarios (usa fixtures pequeñas por formato).

## 5. Qué NO hacer

- No implementar embeddings, FAISS ni el módulo de recuperación (secciones 4,
  5 y 8) — eso lo hace el equipo de compañeros aparte. El chunking (sección 3)
  y el grafo de conocimiento (sección 7) sí están en alcance (ver §1,
  `docs/06_chunking.md` y `docs/07_grafo_conocimiento.md`); el chunking se
  detiene en el JSONL de fragmentos y el grafo se detiene en `grafo.graphml`
  — ninguno de los dos invoca un encoder ni genera/consume vectores FAISS.
- No usar modelos generativos (GPT/Claude/Gemini/LLaMA, etc.) en ninguna parte
  de extracción, limpieza, chunking o construcción del grafo. Un tokenizador
  (p. ej. el de `BAAI/bge-m3`, usado solo para contar tokens) o un modelo NER
  tipo encoder (p. ej. GLiNER, ver `docs/07_grafo_conocimiento.md`) no son
  modelos generativos y sí están permitidos. La extracción de relaciones para
  el grafo debe ser heurística/basada en patrones o dependencias sintácticas
  (§7.2 del PDF oficial) — no un LLM.
- No asumir que todo el corpus está en un solo idioma.
- No procesar los `.pbf` como si fueran imágenes o binarios opacos — son
  teselas de mapa vectorial (Mapbox Vector Tile) y su tratamiento está
  definido en `docs/01_extraccion_texto.md §6`.
