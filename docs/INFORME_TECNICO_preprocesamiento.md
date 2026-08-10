# Informe técnico — Pipeline de preprocesamiento del corpus CODEFEST AD ASTRA 2026

**Alcance cubierto:** Secciones 2.1 (Extracción de texto), 2.2 (Limpieza y normalización),
2.3 (Identificación de documentos) y 3 (Chunking) de la Especificación Técnica del reto.
**Fuera de alcance:** Sección 4 (Embeddings) y Sección 5 (Índice FAISS / recuperación).

---

## 1. Resumen ejecutivo

El corpus de CODEFEST (`Indice_Datos_Codefest.xlsx`, hoja *"Inventario de Archivos"*)
está compuesto por **1826 archivos** repartidos en **3 fenómenos** (F1, F2, F3) y
**21 observatorios**, en 7 formatos distintos (PDF, JSON, CSV, XLSX, imagen, teselas
vectoriales `.pbf`/`.avif`, texto plano), en **5 idiomas** (español, inglés, coreano,
chino, portugués).

Se construyó un pipeline en Python 3.11+ (`preprocessing/`) que:

1. **Extrae** texto de cada formato con un extractor dedicado, incluyendo OCR
   multilingüe con enrutamiento automático entre motores para PDFs escaneados
   e imágenes.
2. **Limpia y normaliza** el texto extraído en 5 pasos deterministas (sin LLM
   generativo), adaptando la agresividad de la limpieza según el formato de
   origen.
3. **Identifica y traza** cada documento hasta su `doc_id` y `fuente` oficial
   del inventario, produciendo un manifest de trazabilidad completo.
4. **Fragmenta** (*chunking*) el corpus limpio en unidades con completitud
   lingüística garantizada, midiendo `num_tokens` con el tokenizador real del
   encoder objetivo (`BAAI/bge-m3`), y separa la salida en 3 JSONL (uno por
   fenómeno) listos para una etapa posterior de *encoding* (fuera de este
   repositorio).

**Resultado de la corrida más reciente:** 1761 de 1826 documentos procesados
con éxito (96.4%), produciendo **350,312 chunks** distribuidos en
`chunks_F1.jsonl` (276,652), `chunks_F2.jsonl` (39,316) y `chunks_F3.jsonl`
(34,344).

---

## 2. Arquitectura general

```
Indice_Datos_Codefest.xlsx (fuente de verdad de identidad)
            │
            ▼
   DocumentRegistry ──── reconciliación inventario ↔ disco
            │
            ▼
   ExtractorFactory ──── un extractor por formato (Strategy)
            │
     ┌──────┴──────┐
     │  OCRRouter   │ (solo PDF escaneado / imágenes)
     └──────┬──────┘
            ▼
   CleaningPipeline ──── 5 pasos deterministas encadenados
            │
            ▼
   DocumentoLimpio ──── persistido en corpus_procesado/{doc_id}.json
            │              + una línea en manifest.jsonl
            ▼
   ChunkingPipeline ──── EstrategiaHibrida + tokenizador BGE-M3
            │
            ▼
   chunks_F1.jsonl / chunks_F2.jsonl / chunks_F3.jsonl + chunks_manifest.jsonl
```

**Principios de diseño transversales** (no negociables, ver `CLAUDE.md`):

- **El inventario manda sobre el disco.** Un archivo en disco no listado en
  el inventario nunca recibe un `doc_id` improvisado; se reporta aparte.
- **Aislamiento por documento.** Ninguna excepción no controlada tumba la
  corrida completa: cada fallo se captura y se registra con un estado
  apropiado (`archivo_corrupto`, `error`, `excluido`).
- **Reanudable e idempotente.** El pipeline puede interrumpirse (proceso de
  varios GB en PDFs escaneados vía OCR) y continuar sin reprocesar lo ya
  hecho, mediante checkpointing por `doc_id` contra el manifest.
- **Multilingüe por documento y por fragmento**, nunca un idioma global
  asumido.
- **Sin modelos generativos** en ninguna etapa — solo reglas, heurísticas y
  modelos de extracción/tokenización (OCR, `langdetect`, tokenizador BGE-M3).

---

## 3. Etapa 2.1 — Extracción de texto

Arquitectura *Strategy*: `BaseExtractor.puede_procesar(registro)` /
`.extraer(registro, ruta)`. `ExtractorFactory` prueba los extractores en orden
fijo y usa el primero que acepta el registro:

```
PDFExtractor → JSONExtractor → TabularExtractor → TextExtractor
             → PBFExtractor → ImageExtractor
```

### 3.1 PDF (`extractors/pdf_extractor.py`)

Usa **PyMuPDF** (`fitz`). La decisión nativo-vs-OCR se toma **por página**, no
por documento completo:

1. Extrae bloques de texto (`page.get_text("blocks")`) y los reordena por
   columnas: si más del 30% de los bloques cruza el punto medio horizontal de
   la página se asume una sola columna; si no, dos columnas (izquierda,
   luego derecha).
2. Calcula la **densidad de texto** (caracteres alfanuméricos / cm² de
   página).
3. Si hay texto nativo y la densidad ≥ **0.5 char/cm²** → página nativa. Si
   no hay texto y hay imágenes en la página → se renderiza a **250 DPI** y se
   envía al `OCRRouter`. Si no hay texto ni imágenes → `sin_texto_relevante`.

> **Nota de calibración:** el umbral de 0.5 char/cm² es una desviación
> deliberada del valor orientativo del reto (~50 char/cm²), calibrada sobre
> 60 PDFs reales (3094 páginas): el texto nativo genuino del corpus mide
> entre 0.08 y 6.4 char/cm² (mediana 2.7); con un umbral de 50 se habría
> enviado a OCR el 100% del corpus, incluidos documentos con texto nativo
> perfecto.

El hint de idioma para el OCR se infiere primero del nombre de archivo
(patrones como `chinese-version`, `korean-version`) y, si no hay match, de la
coherencia del idioma detectado en el texto nativo ya acumulado del mismo
documento.

### 3.2 JSON (`extractors/json_extractor.py`)

La resolución de "cuál campo contiene el cuerpo del artículo" es
**configurable por observatorio**, nunca hardcodeada: se define en
`config.yaml → extraccion.json_field_map` (default:
`body_text, body_paragraphs, content, text, full_text, description`, con
alias específicos por observatorio, p. ej. `CENIA: [sections, lists]`).
Soporta texto anidado en listas/objetos. Si el esquema no matchea ningún
alias conocido, el documento queda con texto vacío + advertencia trazable
(no se trata como error fatal).

### 3.3 CSV / XLSX (`extractors/tabular_extractor.py`)

Un único extractor para ambos formatos, vía `pandas`. Cada **fila se
convierte en una página independiente**, serializada como
`columna: valor | columna: valor | ...`. En XLSX multi-hoja, el nombre de la
hoja se antepone a cada fila de esa hoja. Encoding con reintento
UTF-8 → `latin-1` (CSV) o `charset_normalizer` (JSON/TXT).

### 3.4 Imagen (`extractors/image_extractor.py`)

`.jpg/.jpeg/.avif/.png`. Corre el OCR principal directamente y descarta el
resultado si la confianza es menor a 0.3 o el ratio de ruido supera 0.6. No
usa un detector de texto dedicado (la mayoría de las imágenes del corpus son
portadas sin texto relevante).

### 3.5 Teselas vectoriales `.pbf` (`extractors/pbf_extractor.py`)

Decodificadas con `mapbox_vector_tile`. El corpus (`Amazon_Underworld`, 73
archivos) tiene **features geográficas repetidas entre niveles de zoom**
(1409 features únicas repetidas en 2–8 teselas de zoom 3–6): el extractor
deduplica construyendo un índice `clave_feature → doc_id ganador` (gana el
mayor zoom; en empate, el `doc_id` menor), evitando triplicar el mismo texto.

### 3.6 Texto plano (`extractors/text_extractor.py`)

UTF-8 con fallback a `charset_normalizer`.

---

## 4. OCR multilingüe (`preprocessing/ocr/`)

Tres motores implementados tras una interfaz común (`BaseOCREngine`):

| Motor | Rol | Idiomas | Notas |
|---|---|---|---|
| `PaddleOCRVLEngine` (PaddleOCR-VL) | Principal (con GPU) | es, en, ko, zh, pt | `use_angle_cls=True` |
| `UnlimitedOCREngine` (baidu/Unlimited-OCR) | Alterno (con GPU) | — | Confianza simulada (0.9 si produce texto, 0.0 si no — el modelo no reporta confianza nativa) |
| `TesseractEngine` | Fallback automático **sin GPU** | spa, eng, por, kor, chi_sim, chi_tra | Requiere binario de sistema `tesseract-ocr` |

`OCRRouter`:

- Serializa el acceso al motor principal con un `threading.Lock` para no
  saturar VRAM cuando varios workers procesan documentos en paralelo.
- Si la confianza del motor principal es menor a **0.55**, reintenta **una
  sola vez** con el motor alterno y se queda con el resultado de mayor
  confianza (nunca escala a un tercer motor ni reintenta en bucle).
- `construir_router_desde_config`: si `ocr.usar_gpu=True` pero no hay GPU
  real disponible, cae automáticamente a `TesseractEngine` sin motor
  alterno, con warning — el pipeline nunca falla por falta de GPU.

---

## 5. Etapa 2.2 — Limpieza y normalización

`CleaningPipeline` encadena **5 pasos deterministas** en orden fijo:

```
1. NormalizadorUnicode
2. RemovedorBoilerplate
3. Deshifenador
4. FiltroRuido
5. IdentificadorIdioma
```

### 5.1 NormalizadorUnicode

`ftfy.fix_text` (repara *mojibake*) → normalización NFC → uniforma saltos de
línea (`\r\n`, `\r` → `\n`) → elimina caracteres de control → colapsa
espacios repetidos (preservando párrafos) → colapsa 3+ saltos de línea a
`\n\n`. Se aplica a **todos** los formatos sin excepción.

### 5.2 RemovedorBoilerplate

**Solo aplica a PDF** (evita falsos positivos en datos ya estructurados como
JSON/CSV). Detecta líneas repetidas entre páginas de un mismo documento
(normalizando dígitos a `#` para agrupar variantes como números de página) y
las elimina si aparecen en ≥60% de las páginas. La numeración de página se
elimina **solo dentro de la zona de encabezado/pie** (las 2 primeras/últimas
líneas no vacías de cada página) — restricción añadida tras detectar que sin
ella se borraba el 16.5% de las líneas del AI Index (celdas numéricas de
tabla confundidas con folios).

### 5.3 Deshifenador

Reconstruye palabras cortadas por guion de fin de línea, con heurística
conservadora (fragmentos alfabéticos, longitud mínima 2, palabra unida ≤25
caracteres). Detecta y excluye páginas predominantemente en escritura CJK
(el chino/coreano no usa guionado de corte de palabra). También empalma
guiones **entre páginas consecutivas**.

### 5.4 FiltroRuido

Descarta líneas (no caracteres sueltos) cuya proporción de caracteres no
alfanuméricos supera 0.5 — umbral que se endurece (×0.7) si la confianza de
OCR de esa página es menor a 0.55. No corrige errores de OCR carácter por
carácter, solo descarta líneas ilegibles. Aplica a todos los formatos.

### 5.5 IdentificadorIdioma

Usa **`langdetect`** (`DetectorFactory.seed = 0` fijo, para reproducibilidad),
en vez de *fastText lid.176* — decisión documentada por peso de dependencia
(~130 MB) y suficiencia de texto por página. Produce `idioma_predominante`
(el de mayor proporción de caracteres) e `idiomas_detectados` (proporción por
idioma). `langdetect` no es *thread-safe*: se serializa con un
`threading.Lock` global, tras verificar empíricamente corrupción de
resultados (`"en"` → `"af"/"ca"`) al correr con 4 workers sin el lock.

### 5.6 Ensamblaje del texto completo

Punto más delicado de la limpieza: unir las páginas con `"\n\n".join(...)`
de forma ingenua fabrica fronteras de párrafo falsas cuando una página corta
a mitad de oración (medido en **49.5% de las páginas del corpus**), lo cual
violaba el requisito duro de completitud lingüística del chunking (§3.3). La
corrección: para PDF, el separador entre páginas se decide según si la
página anterior cierra oración y la siguiente no empieza en minúscula
(`\n\n` si sí, espacio simple si no). Para el resto de formatos (JSON, CSV,
XLSX, TXT) siempre se usa `\n\n`, porque cada "página" ya es una unidad
completa (fila de tabla, artículo, archivo).

**No hay paso de remoción de referencias bibliográficas** — no fue necesario
implementarlo como paso independiente; el filtro de ruido y el de
boilerplate cubren el ruido dominante observado.

---

## 6. Etapa 2.3 — Identificación de documentos y trazabilidad

`DocumentRegistry` lee la hoja *"Inventario de Archivos"* de
`Indice_Datos_Codefest.xlsx` (vía `openpyxl`), tolerando *mojibake* real en
los encabezados de columna (p. ej. `"Fenómeno"` corrupto). Valida columnas
obligatorias y unicidad de `doc_id` (`InventarioInvalidoError` si hay
duplicados).

**Principio rector:** el inventario manda sobre el disco. `reconciliar()`
cruza inventario↔disco y produce un estado por archivo:
`ok | archivo_faltante | archivo_corrupto | no_en_inventario`.

### 6.1 Campo `fuente` vs. `ruta_relativa`

Se detectó que usar solo el nombre de archivo como `fuente` generaba **186
documentos ambiguos** (59 nombres duplicados entre carpetas — caso notable:
CSET publica el mismo nombre de archivo para el original y su traducción, en
carpetas distintas). Se decidió **mantener `fuente` idéntica al "Nombre
estandarizado"** del inventario sin modificar (porque el ground truth de
evaluación del reto empareja por ese campo literal) y añadir un campo nuevo,
`ruta_relativa` (`carpeta/nombre_estandarizado`), solo para desambiguación
interna. Esta es una decisión distinta de la sugerida en la revisión inicial
de limpieza (que proponía cambiar `fuente` directamente).

### 6.2 Manifest de trazabilidad (`data/manifest.jsonl`)

Una línea por documento, escrita **inmediatamente** tras procesarlo (no al
final de la corrida), con los campos:

```
doc_id, fuente, ruta_relativa, fenomeno, formato, advertencias,
timestamp_procesamiento, estado, metodo_extraccion_resumen,
idioma_predominante, num_paginas, num_caracteres_texto_limpio,
ruta_salida (solo si estado="ok")
```

Estados válidos: `ok | error | archivo_faltante | archivo_corrupto | excluido`.
`excluido` = la extracción y limpieza corrieron sin excepción pero el texto
resultante quedó vacío (se descarta del corpus pero queda trazado).
`archivo_corrupto` cubre tanto archivos de 0 bytes como excepciones de
parseo reconocidas (`JSONDecodeError`, `UnidentifiedImageError`,
`ParserError`, `BadZipFile`, `FileDataError`). Cualquier otra excepción no
prevista se registra como `error`, sin tumbar la corrida.

---

## 7. Etapa 3 — Chunking

### 7.1 Estrategia híbrida (`chunking/hybrid.py`)

Combina **párrafo como frontera preferida**, **oración como unidad
indivisible**, y **empaquetado por tamaño de tokens con solapamiento**.
Parámetros por defecto (`config.yaml`):

| Parámetro | Valor |
|---|---:|
| `max_tokens_chunk` | 400 |
| `min_tokens_chunk` | 100 |
| `oraciones_solapamiento` | 1 |

Algoritmo: se acumulan oraciones en un buffer hasta que añadir la siguiente
excedería `max_tokens_chunk`, momento en el que se cierra el chunk. Si ya se
alcanzó `min_tokens_chunk` al llegar a un fin de párrafo, se cierra ahí
(frontera preferida). **Requisito duro:** ninguna oración se parte nunca —
si una sola oración excede `max_tokens_chunk` (*oración huérfana*), se emite
como su propio chunk aunque exceda el límite, priorizando completitud
lingüística sobre tamaño estricto. Al cerrar un chunk, la última oración
(`oraciones_solapamiento=1`) se retiene como inicio del siguiente, salvo que
ese solapamiento por sí solo supere el 30% de `max_tokens_chunk`.

### 7.2 Segmentación de oraciones (`chunking/sentence_splitter.py`)

Basada en reglas (sin NER ni LLM). Rama latina (protege abreviaturas como
`sr., dr., etc.` antes de partir por puntuación de cierre + mayúscula
siguiente) y rama CJK (para texto con ≥15% de caracteres Han/Hangul). Si no
encuentra ningún límite reconocible, devuelve el texto completo como una
sola unidad en vez de partir arbitrariamente.

### 7.3 Conteo de tokens (`chunking/tokenizer.py`)

`ContadorTokens` usa `transformers.AutoTokenizer.from_pretrained("BAAI/bge-m3")`
real (no una aproximación) para medir `num_tokens` de cada chunk, cumpliendo
el requisito del reto de contar con el tokenizador del encoder objetivo.
Se opera con `max_tokens_chunk=400`, muy por debajo del `model_max_length`
real del encoder (8192).

### 7.4 Metadata obligatoria por chunk (Tabla 1 del reto)

```python
doc_id: str
chunk_id: str        # f"{doc_id}-chunk-{posicion:03d}"
fuente: str           # idéntico al DocumentoLimpio.fuente, sin modificar
formato: str
fenomeno: int         # 1, 2 o 3
posicion: int         # índice ordinal, empieza en 0
num_tokens: int       # medido con BAAI/bge-m3
texto: str
idioma: str
```

### 7.5 Salida

`ChunkingPipeline` procesa todos los `corpus_procesado/*.json` y escribe
**un JSONL final por fenómeno** — `chunks_F1.jsonl`, `chunks_F2.jsonl`,
`chunks_F3.jsonl` — más `chunks_manifest.jsonl` (una entrada por documento:
`doc_id, estado, num_chunks, num_tokens_total, oraciones_huerfanas,
timestamp_procesamiento`). Escritura atómica (`.tmp` + `replace`). A
diferencia de la etapa de extracción/limpieza, el chunking **no tiene
checkpointing por documento**: es determinista y CPU-only sobre corpus ya
limpio, así que cada corrida recalcula todo desde cero.

---

## 8. Orquestación: pipeline, CLI, configuración

### 8.1 `Pipeline` (`pipeline.py`)

- Se construye una instancia **nueva de `CleaningPipeline` por cada
  documento** (no compartida entre hilos), porque los pasos de limpieza
  guardan estado mutable (`ultimas_advertencias`, `idioma_predominante`) que
  se contaminaría entre documentos si se compartiera la instancia.
- **Checkpointing:** `cargar_doc_ids_completados` lee el manifest existente
  y filtra del trabajo pendiente los `doc_id` con `estado="ok"`, si
  `ejecucion.reanudar=True` (default). El CLI expone `reprocesar --doc-id`
  para forzar el reproceso puntual.
- **Paralelismo:** `ThreadPoolExecutor` con `num_workers=4` (default). Se
  usó hilos en vez del multiproceso sugerido originalmente, porque el
  `OCRRouter` ya serializa el acceso a los motores con un lock dentro del
  mismo proceso, logrando el objetivo real (no saturar VRAM) sin la
  complejidad de coordinar una cola entre procesos.
- Escritura atómica de cada `{doc_id}.json` (`.tmp` + `replace`).

### 8.2 CLI (`cli.py`, Typer)

| Comando | Función |
|---|---|
| `validar-inventario --config` | Reconcilia inventario↔disco sin procesar nada |
| `procesar --config --fenomeno --doc-id --limite` | Corre extracción + limpieza + identificación |
| `estado --config` | Resume el manifest actual por estado/fenómeno/formato |
| `reprocesar --doc-id --config` | Fuerza el reproceso de un documento puntual |
| `fragmentar --config` | Corre el chunking sobre el corpus limpio |

### 8.3 Configuración (`config.yaml` + `config.py`, Pydantic)

Secciones principales y valores por defecto:

- `corpus`: rutas de inventario, datos crudos y salida.
- `extraccion.pdf`: `umbral_densidad_texto=0.5`, `dpi_render_para_ocr=250`.
- `extraccion.json_field_map`: alias de campo de cuerpo por observatorio.
- `ocr`: `motor_principal="paddleocr_vl"`, `motor_alterno="unlimited_ocr"`,
  `usar_gpu=True`, `umbral_confianza_reintento=0.55`.
- `limpieza`: `boilerplate.umbral_repeticion=0.6`, `umbral_ratio_ruido=0.5`,
  `idiomas_esperados=[es,en,ko,zh,pt]` (solo para validación).
- `ejecucion`: `num_workers=4`, `reanudar=True`, `log_level="INFO"`.
- `chunking`: `modelo_tokenizer="BAAI/bge-m3"`, `max_tokens_chunk=400`,
  `min_tokens_chunk=100`, `oraciones_solapamiento=1`.

### 8.4 Logging

`logging` estándar (nunca `print()`), configurado desde `ejecucion.log_level`,
con `logger = logging.getLogger(__name__)` por módulo.

---

## 9. Pruebas

| Archivo | Cobertura |
|---|---|
| `test_registry.py` | Carga de inventario, reconciliación, mojibake en encabezados, `doc_id` duplicado |
| `test_extractors.py` | Extracción por formato contra fixtures pequeñas (sin GPU ni corpus completo) |
| `test_cleaning.py` | Los 5 pasos de limpieza de forma aislada |
| `test_cleaning_pipeline.py` | `CleaningPipeline` end-to-end: unión de páginas, `fuente` vs `ruta_relativa`, orden Boilerplate→Deshifenador |
| `test_sentence_splitter.py` | Segmentación latina y CJK, casos borde |
| `test_chunking_hybrid.py` | Empaquetado de `EstrategiaHibrida` con contador de tokens simulado |
| `test_chunking_pipeline.py` | `ChunkingPipeline` end-to-end sobre fixtures |
| `test_tokenizer_bge_m3.py` (`slow`) | Tokenizador real BGE-M3, `model_max_length == 8192` |
| `test_pipeline_smoke.py` (`slow`) | Integración completa end-to-end con fixtures reales |

Los tests marcados `slow` (requieren red/caché de HuggingFace) se excluyen
de la corrida rápida con `pytest -m "not slow"`.

---

## 10. Resultados de la corrida más reciente

### 10.1 Extracción y limpieza (`manifest.jsonl`)

| Estado | Documentos |
|---|---:|
| `ok` | 1761 |
| `excluido` (texto vacío tras limpieza) | 73 |
| `archivo_corrupto` | 5 |

Por formato: JSON 960, PDF 759, otro (`.pbf`/`.avif`) 75, CSV 28, imagen 12,
XLSX 4, texto 1.

### 10.2 Chunking

| Fenómeno | Documentos fuente | Chunks | Peso JSONL |
|---|---:|---:|---:|
| F1 | 465 | 276,652 | 249 MB |
| F2 | 486 | 39,316 | 56.5 MB |
| F3 | 888 | 34,344 | 43.7 MB |
| **Total** | **1839\*** | **350,312** | **349 MB** |

\* documentos con línea en el manifest de chunking (uno por documento con
`estado="ok"` en el manifest de extracción).

**Nota relevante para el informe:** el peso del JSONL de salida **no es
proporcional a la cantidad de documentos** por fenómeno. F3 tiene el mayor
número de archivos fuente (888) pero produce el JSONL más liviano, porque:

- F1 está dominado por CSV tabulares masivos (datasets de AI Index /
  clinical trials): 21 archivos CSV aportan el 80% de los caracteres totales
  de F1 (110.6M de 137.5M), con un promedio de ~295,700 caracteres/documento.
- F3 tiene 519 archivos JSON que en conjunto solo suman ~636K caracteres
  (~1225 caracteres/documento en promedio — artículos web breves), y 73
  teselas `.pbf` que aportan texto mínimo. Promedio general de F3:
  ~34,300 caracteres/documento, el más bajo de los tres fenómenos.

---

## 11. Desviaciones documentadas respecto al diseño original

| # | Diseño original | Implementación | Motivo |
|---|---|---|---|
| 1 | Umbral de densidad de texto ~50 char/cm² | 0.5 char/cm² | Calibrado sobre 3094 páginas reales; 50 mandaba a OCR el 100% del corpus nativo |
| 2 | Orden Deshifenación → Boilerplate | Boilerplate → Deshifenación | El orden original dejaba el empalme de guion inoperante en ~93% de los casos |
| 3 | Detección de idioma con fastText `lid.176` | `langdetect` | ~130 MB de dependencia extra sin beneficio medible dado el volumen de texto por página |
| 4 | Multiproceso con worker dedicado a OCR | `ThreadPoolExecutor` + lock en `OCRRouter` | Mismo objetivo (no saturar VRAM) sin coordinar una cola entre procesos; no hay GPU real en el entorno de desarrollo para validar la variante multiproceso |
| 5 | `fuente` = ruta relativa completa (para resolver 186 documentos ambiguos) | `fuente` intacta = nombre estandarizado del inventario + campo nuevo `ruta_relativa` | El ground truth de evaluación del reto empareja por el nombre de archivo literal; cambiarlo rompería esa evaluación |

---

## 12. Limitaciones conocidas

- El umbral de boilerplate (60% de páginas) puede ser demasiado laxo en
  documentos muy cortos (con solo 3 páginas, 2 apariciones ya disparan el
  umbral).
- El lock global de `langdetect` es un punto de serialización; no se ha
  medido su impacto como cuello de botella a la escala completa del corpus
  (~34,000 páginas).
- El filtro de ruido no incluye comillas tipográficas (`" " ' '`) en su
  conjunto de caracteres válidos (detalle cosmético, impacto marginal:
  descarta solo el 0.13% de las líneas evaluadas).
- No existe un paso dedicado de remoción de referencias bibliográficas; se
  apoya en el filtro de ruido y boilerplate para ese ruido.
- El chunking no tiene checkpointing propio (recalcula todo en cada corrida),
  aceptable porque es determinista y CPU-only sobre el corpus ya limpio.

---

## 13. Anexo — Esquema de salida

**Línea de `manifest.jsonl`:**
```json
{
  "doc_id": "F1-AIINDEX-024",
  "fuente": "AIINDEX_clinicaltrials-artificial-intelligence-csv.csv",
  "fenomeno": 1,
  "formato": "csv",
  "advertencias": [],
  "timestamp_procesamiento": "2026-08-04T03:48:41Z",
  "estado": "ok",
  "metodo_extraccion_resumen": {"texto_nativo": 313},
  "idioma_predominante": "en",
  "num_paginas": 313,
  "num_caracteres_texto_limpio": 420080,
  "ruta_salida": "preprocessing/data/corpus_procesado/F1-AIINDEX-024.json"
}
```

**Línea de `chunks_F{n}.jsonl`:**
```json
{
  "doc_id": "F1-AIINDEX-001",
  "chunk_id": "F1-AIINDEX-001-chunk-000",
  "fuente": "AIINDEX_...",
  "formato": "pdf",
  "fenomeno": 1,
  "posicion": 0,
  "num_tokens": 252,
  "texto": "...",
  "idioma": "en"
}
```

---

**Archivos fuente del pipeline** (`preprocessing/preprocessing/`):
`extractors/` (base, factory, pdf, json, tabular, image, pbf, text),
`ocr/` (base, router, paddleocr_engine, unlimited_ocr_engine,
tesseract_engine), `cleaning/` (base, normalizer, boilerplate, dehyphenate,
noise_filter, language_id, `__init__`), `chunking/` (hybrid, tokenizer,
sentence_splitter, pipeline), `models.py`, `registry.py`, `pipeline.py`,
`cli.py`, `config.py`, `config.yaml`.
