# 06 — Chunking: fragmentación del texto (Sección 3 del reto)

Ampliación de alcance del 2026-08-07 (ver `CLAUDE.md`). Este módulo consume
`data/corpus_procesado/{doc_id}.json` (salida de 2.1–2.3, ya limpio y con
`\n\n` como frontera de párrafo real — ver `docs/REVISION_limpieza_P1.md #1`)
y produce **3 archivos finales, uno por fenómeno** —
`data/chunks_F1.jsonl`, `data/chunks_F2.jsonl`, `data/chunks_F3.jsonl` (ver
§5), reflejando la organización del corpus provisto por ADL en
`datos_adl/F1_.../F2_.../F3_...`—: un objeto JSON por fragmento, con los
campos obligatorios de la Tabla 1 del PDF del reto, listo para que la etapa
de encoding (fuera de este repo) lo procese con `BAAI/bge-m3`.

## 1. Encoder objetivo y su límite de tokens

El PDF del reto (§4.3) advierte que los encoders "comúnmente" aceptan 512
tokens y que ese límite condiciona la estrategia de chunking. El encoder
elegido para este entregable, `BAAI/bge-m3` (HuggingFace, licencia MIT), es
una excepción: usa un tokenizador XLM-RoBERTa y soporta hasta **8192 tokens**
de entrada, con 1024 dimensiones de salida y cobertura de >100 idiomas
(confirmado contra la tarjeta del modelo en HuggingFace).

Aun así, **no se fragmenta al límite de 8192**. Un chunk grande diluye la
señal semántica que un embedding puede capturar (§3.1 del PDF: "un fragmento
bien delimitado contiene una idea o argumento cohesivo") y complica el
recorte a 250 palabras exigido en la respuesta final (§9.2.1). Se usa un
presupuesto mucho más conservador (`max_tokens_chunk = 400`, configurable),
alineado con el orden de magnitud "512" que el propio PDF cita como típico,
con margen de sobra respecto al límite real del encoder.

`num_tokens` (campo obligatorio de la Tabla 1) se mide con el tokenizador
real de `BAAI/bge-m3` (`transformers.AutoTokenizer.from_pretrained`,
`add_special_tokens=True`), no con una aproximación por palabras — es la
única forma de que el número sea correcto para el encoder que efectivamente
va a consumir el chunk.

## 2. Estrategia elegida: híbrida (párrafo + oración + tamaño fijo + solapamiento)

El PDF (§3.2) permite estrategias híbridas si se justifican. Se combinan tres
de las cinco descritas:

1. **Oración como unidad atómica** (nunca se corta — ver §3 de este documento
   sobre el requisito §3.3). Es la base de todo el empaquetado.
2. **Tamaño fijo de tokens con retroceso a la última oración completa**: se
   empaquetan oraciones consecutivas hasta que la siguiente haría superar
   `max_tokens_chunk`; en ese punto se cierra el chunk. Así se cumple
   literalmente la instrucción del PDF (§3.3): *"si se fija un tamaño máximo
   de n tokens, el corte efectivo debe retroceder al final de la última
   oración completa que quepa dentro de ese límite"*.
3. **Párrafo como frontera preferida, no forzada**: cuando se cierra una
   oración que además es el final de un párrafo (`\n\n` real, gracias al
   arreglo de la unión de páginas) y el chunk acumulado ya tiene al menos
   `min_tokens_chunk` tokens, se cierra ahí en vez de seguir empaquetando el
   párrafo siguiente. Esto evita fragmentos que mezclan dos ideas de
   secciones distintas cuando el documento está bien estructurado, sin
   generar un chunk nuevo por cada párrafo corto (frecuente en PDFs con
   mucho ruido de layout, donde un párrafo puede ser una sola línea).
4. **Solapamiento de oraciones** (`oraciones_solapamiento = 1`, por defecto):
   al cerrar un chunk, la(s) última(s) oración(es) se repiten al inicio del
   siguiente. Reduce el riesgo de que una idea que depende de la oración
   anterior quede "huérfana" de contexto en la frontera — la variante
   "semántica con superposición" del PDF (§3.2). El solapamiento se descarta
   si por sí solo ya supera ~30% del presupuesto de tokens (evita que un
   solapamiento grande empuje sistemáticamente el chunk siguiente por encima
   de `max_tokens_chunk`).

No se usa **tamaño fijo puro** (corta a mitad de oración, prohibido por
§3.3) ni **jerárquica/estructural pura** (el corpus mezcla PDF, JSON, CSV,
XLSX, imágenes y PBF — no todos tienen encabezados explotables; ver
`docs/01_extraccion_texto.md`). Tampoco únicamente **por párrafo puro**:
sobre el corpus real hay párrafos de 1 palabra (líneas de tabla mal
extraídas) y párrafos de 3000 tokens (secciones completas de informes) — un
corte 1:1 con el párrafo produciría chunks demasiado desiguales.

## 3. Requisito de completitud lingüística (§3.3)

Se cumple por construcción: el empaquetado solo agrega **oraciones enteras**
al buffer del chunk; nunca se trunca una oración a mitad de camino.

Caso límite manejado explícitamente: una "oración" (según el segmentador,
`chunking/sentence_splitter.py`) que por sí sola excede `max_tokens_chunk`
— p. ej. un párrafo sin puntuación reconocible tras una extracción/OCR
ruidosa. En ese caso se prioriza el requisito duro §3.3 sobre el límite de
tamaño: la oración se emite como su propio chunk aunque supere el
presupuesto (nunca se parte), y se registra una advertencia en
`data/chunks_manifest.jsonl`. Esto es infrecuente y, aun en el peor caso
observado, queda muy por debajo del límite real de 8192 tokens del encoder.

### Segmentador de oraciones multilingüe (`chunking/sentence_splitter.py`)

Sin dependencia de un modelo de NER/LLM (prohibido, ver `CLAUDE.md §5`):
heurística basada en reglas, igual que el resto de `cleaning/`:

- **CJK** (zh/ko, mismo detector de rango Unicode que
  `cleaning/dehyphenate.py::_es_predominantemente_cjk`, para no duplicar el
  umbral): corta después de `。`, `！`, `？` (o sus equivalentes ASCII) sin
  exigir espacio posterior — el chino/coreano no usa espacio entre
  oraciones.
- **Latino** (es/en/pt): corta después de `.`, `!`, `?` cuando le sigue un
  espacio y luego mayúscula/dígito/comilla/paréntesis de apertura. Antes de
  cortar, protege un conjunto de abreviaturas comunes en los tres idiomas
  (`Sr.`, `Dr.`, `etc.`, `vs.`, `Fig.`, `pág.`, `no.`, ...) para no partir
  después de ellas. Es una heurística conservadera, no un tokenizador de
  oraciones entrenado — igual que el deshifenador (`docs/03 §2`), prioriza
  no cortar mal sobre cortar siempre bien; casos ambiguos no cubiertos por
  la lista de abreviaturas pueden producir una "oración" de facto más larga
  de lo ideal, lo cual es seguro (no viola §3.3, solo produce un chunk algo
  más grande de lo óptimo).

## 4. Metadata por fragmento (Tabla 1)

| Campo | Origen |
|---|---|
| `doc_id` | `DocumentoLimpio.doc_id` (igual que en `corpus_procesado`) |
| `chunk_id` | `f"{doc_id}-chunk-{posicion:03d}"` (formato del ejemplo del PDF, §9.3.1: `DOC-042-chunk-007`) |
| `fuente` | `DocumentoLimpio.fuente` — **sin modificar**, mismo valor exacto que en 2.3 (docs/04 §2: el ground truth empareja por este campo) |
| `formato` | `DocumentoLimpio.formato` (valores reales del corpus: `pdf/json/csv/xlsx/imagen/texto/pbf` — la Tabla 1 del PDF menciona "pdf, html o md" a modo de ejemplo; el corpus provisto no tiene html/md, ver `CLAUDE.md §1`) |
| `fenomeno` | `DocumentoLimpio.fenomeno` (entero 1/2/3) |
| `posicion` | índice ordinal del chunk dentro del documento, empieza en 0 |
| `num_tokens` | tokens reales del tokenizador de `BAAI/bge-m3` |
| `texto` | texto del chunk, sin modificaciones adicionales tras el empaquetado |

Campo adicional (permitido por §3.4, "los equipos pueden añadir campos
adicionales"): `idioma` — `DocumentoLimpio.idioma_predominante`, útil para
post-filtros de recuperación (§8.7 del PDF).

## 5. Salida

- `data/chunks_F1.jsonl`, `data/chunks_F2.jsonl`, `data/chunks_F3.jsonl`: un
  objeto JSON por línea, un chunk por línea, **separado por fenómeno** en vez
  de un único `chunks.jsonl` para todo el corpus. Cada archivo es
  autocontenido — trae todos los campos de la Tabla 1 (`doc_id`, `chunk_id`,
  `fuente`, `formato`, `fenomeno`, `posicion`, `num_tokens`, `texto` +
  `idioma`) por fragmento, así que el módulo de encoding (fuera de este
  repo) puede consumir cualquiera de los 3 de forma independiente sin
  necesitar los otros ni un archivo adicional de metadata. `Fragmento.fenomeno`
  (entero 1/2/3, ver `models.py`) decide a qué archivo va cada chunk. Los 3
  archivos se crean siempre, aunque alguno quede vacío. Escritura atómica
  (write-then-rename) por archivo, igual que `corpus_procesado/{doc_id}.json`.
- `data/chunks_manifest.jsonl`: una línea por documento fragmentado —
  `doc_id`, `num_chunks`, `num_tokens_total`, `oraciones_huerfanas` (conteo
  del caso límite de §3), `timestamp_procesamiento`. Un solo archivo para
  todo el corpus (no se separa por fenómeno: es auditoría interna del
  pipeline, no un insumo del encoder). No es checkpointing: fragmentar es
  CPU-only y determinista sobre el corpus ya limpio (sin OCR, sin red salvo
  la primera carga del tokenizador, que `transformers` cachea localmente),
  así que no hace falta reanudar por documento como en 2.1–2.3 — cada
  corrida completa recalcula los `chunks_F{n}.jsonl` desde cero de forma
  reproducible.

## 6. Dependencias nuevas

- `transformers==4.46.3` (ya presente como opcional para `ocr-unlimited`;
  aquí pasa a dependencia base — se usa solo el tokenizador, sin `torch`:
  `AutoTokenizer.from_pretrained` funciona sin ningún framework de deep
  learning instalado).
- `sentencepiece==0.2.0` (requerido por el tokenizador XLM-RoBERTa de
  `BAAI/bge-m3`).

## 7. CLI

```
python -m preprocessing.cli fragmentar --config config.yaml
```

Lee todos los `data/corpus_procesado/*.json` presentes (documentos con
`estado: "ok"` en `manifest.jsonl`), los fragmenta, y escribe
`data/chunks_F1.jsonl` + `data/chunks_F2.jsonl` + `data/chunks_F3.jsonl` +
`data/chunks_manifest.jsonl`.
