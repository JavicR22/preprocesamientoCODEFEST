# CODEFEST AD ASTRA 2026 — Pipeline de Preprocesamiento (Etapa 1, Secciones 2.1–2.3)

> Este archivo es el punto de entrada para Claude Code. Lee este documento primero,
> luego los archivos en `docs/` en el orden indicado. Tu tarea es **implementar el
> código** siguiendo estas especificaciones — este repositorio de `.md` no contiene
> implementación, solo diseño, contratos de interfaz y decisiones ya tomadas.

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

El objetivo de este pipeline es cubrir **exclusivamente** las secciones 2.1 a 2.3
del documento `CODEFEST_2026-1.pdf` (Especificación Técnica):

1. **2.1 Extracción de texto** — un extractor por tipo de archivo, con OCR para
   PDFs escaneados e imágenes con texto relevante.
2. **2.2 Limpieza y normalización** — normalización Unicode, eliminación de
   ruido, boilerplate, deshifenación, detección de idioma.
3. **2.3 Identificación de documentos** — asignación/validación de `doc_id`
   trazable hasta el archivo original (`fuente`), usando el inventario oficial.

El chunking (sección 3), los embeddings (sección 4) y el índice FAISS (sección 5)
**no son parte de este entregable** — el pipeline debe dejar como salida un
corpus de documentos limpios y con metadata suficiente para que un módulo
posterior de chunking los consuma directamente.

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

- No implementar chunking, embeddings, FAISS, grafo de conocimiento ni
  recuperación — eso es de otra etapa del proyecto.
- No usar modelos generativos (GPT/Claude/Gemini/LLaMA, etc.) en ninguna parte
  de extracción o limpieza.
- No asumir que todo el corpus está en un solo idioma.
- No procesar los `.pbf` como si fueran imágenes o binarios opacos — son
  teselas de mapa vectorial (Mapbox Vector Tile) y su tratamiento está
  definido en `docs/01_extraccion_texto.md §6`.
