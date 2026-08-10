# 07 — Grafo de conocimiento (Sección 7 del reto, componente bonus)

Ampliación de alcance del 2026-08-09 (ver `CLAUDE.md`). Este módulo consume
los mismos `data/chunks_F1.jsonl` / `chunks_F2.jsonl` / `chunks_F3.jsonl` que
produce el chunking (Sección 3, `docs/06_chunking.md`) y produce **un único
`data/grafo/grafo.graphml`** combinando los tres fenómenos, más
`data/grafo_manifest.jsonl` (auditoría por chunk). No depende de ningún
encoder ni de FAISS — el equipo de compañeros que construye la base vectorial
(secciones 4, 5, 8) es un proceso completamente aparte que consume los mismos
JSONL de chunks, no este grafo.

Sigue las tres etapas que exige el PDF (§7.2):

1. **NER** (`grafo/ner.py`) — reconocimiento de entidades.
2. **RE** (`grafo/relaciones.py`) — extracción de relaciones.
3. **Construcción e integración del grafo** (`grafo/grafo.py`) — acumulación
   en un `networkx.MultiDiGraph` y exportación a GraphML.

Orquestado por `grafo/pipeline.py::GrafoPipeline`.

## 1. Taxonomía de entidades (paso previo a correr el NER)

El PDF (§7.2, paso 1) pide clasificar "personas, organizaciones, países,
tecnologías, eventos, etc." — no da una lista cerrada. Antes de correr
cualquier modelo, `grafo/taxonomia.py` fija los tipos que puede tener un nodo
del grafo:

| Código | Descripción (prompt que recibe GLiNER) |
|---|---|
| `PERSONA` | persona, individuo nombrado |
| `ORGANIZACION` | organización, empresa, institución, agencia gubernamental u observatorio |
| `PAIS` | país o nación |
| `UBICACION` | lugar geográfico específico: región, departamento, ciudad, corredor o zona |
| `GRUPO_ARMADO` | grupo armado ilegal, organización criminal, guerrilla o disidencia |
| `TECNOLOGIA` | tecnología, sistema de armas, arma, plataforma militar, satélite o herramienta de IA |
| `EVENTO` | evento, incidente, conflicto armado u operación militar puntual |

`GRUPO_ARMADO` y `UBICACION` responden directamente al vocabulario de F3
(GAO/GAOR/GDO, corredores, departamentos — ver
`docs/EVALUACION_cobertura_preguntas_50.md`, preguntas q033-q050);
`TECNOLOGIA` cubre tanto sistemas de armas de F1/F2 como herramientas de IA.

**Una sola taxonomía para los tres fenómenos**, no una por fenómeno: un
modelo NER zero-shot simplemente no encuentra menciones de un tipo ausente
del texto, así que no hace falta variarla, y mantener una sola lista es lo
que permite combinar los tres grafos en un `grafo.graphml` único (§4). El
`fenomeno` de origen queda como atributo de cada nodo/arista para filtrar
después si hace falta.

## 2. Modelo NER: GLiNER multilingüe zero-shot

**Elegido:** [`urchade/gliner_multi-v2.1`](https://huggingface.co/urchade/gliner_multi)
(HuggingFace, encoder bidireccional tipo BERT — no genera texto).

**Por qué GLiNER y no un NER clásico de etiquetas fijas** (p.ej.
`Babelscape/wikineural-multilingual-ner`, `Davlan/xlm-roberta-base-ner-hrl`):
esos modelos vienen entrenados con una taxonomía cerrada, típicamente
`PER/ORG/LOC/MISC`. La taxonomía de §1 necesita `TECNOLOGIA`, `EVENTO` y
`GRUPO_ARMADO`, que no son categorías estándar de NER. GLiNER es zero-shot:
las etiquetas se pasan en `predict_entities(texto, etiquetas, threshold=...)`
en tiempo de inferencia — sin reentrenar nada — así que la taxonomía de
`taxonomia.py` *es* la configuración del modelo, no un mapeo posterior
aproximado desde `MISC`.

**Por qué no viola la Sección 8.3 (restricción sobre generativos):** GLiNER
clasifica spans de texto contra los embeddings de las etiquetas (arquitectura
encoder, familia BERT — ver PDF §4.2, "los encoders son la herramienta
natural... su objetivo de entrenamiento consiste en comprender el contexto
completo"). No predice el siguiente token ni genera texto libre.

**Cobertura multilingüe real:** GLiNER multi cubre bien es/en/pt/fr/de/it/ru
— el núcleo del corpus (>95% de los chunks entre es/en/pt en los tres
fenómenos, ver `docs/EVALUACION_cobertura_preguntas_50.md`). La cola larga
(zh/ko/ja/ar, ~1% cada uno) tendrá recall más débil; es un costo aceptado
dado su peso marginal, no una falla de diseño.

`umbral_confianza = 0.4` por defecto (`config.yaml: grafo.umbral_confianza`)
— más bajo que el 0.5 típico de GLiNER porque el corpus mezcla idiomas y
dominios técnicos poco frecuentes en el preentrenamiento (nombres de sistemas
de armas, siglas como GAO/GAOR/GDO); subirlo reduce ruido a costa de recall.

## 3. Extracción de relaciones: heurística de patrones + co-ocurrencia

`grafo/relaciones.py::RelacionesPorPatrones`, sin modelo de clasificación de
relaciones ni LLM (PDF §7.2, paso 2, permite explícitamente "heurísticas
basadas en patrones lingüísticos"; CLAUDE.md §5 prohíbe cualquier generativo
en todo el proyecto). Dos capas sobre cada par de entidades del mismo chunk:

1. **Patrón verbal tipado**: si el texto entre dos entidades contiene, como
   palabra completa, uno de ~11 verbos/frases ES/EN (`desarrolla`, `financia`,
   `controla`, `amenaza`, `ataca`, `regula`, `utiliza`, `opera en`,
   `colabora con`, `pertenece a`, `recluta`), se emite esa tripleta tipada
   (p.ej. `(china, DESARROLLA, sistema-antisatélite)`).
2. **Co-ocurrencia genérica** (`RELACIONADO_CON`): red de seguridad para
   cualquier otro par sin patrón reconocido — el PDF (§7.1) ya trata las
   relaciones explícitas y la co-ocurrencia semántica como señales
   complementarias, no exige que cada arista tenga un predicado específico.

Los pares se limitan a una ventana de 240 caracteres entre entidades
(`MAX_DISTANCIA_CARACTERES`): más allá de eso ya no hay garantía razonable de
que sigan en la misma idea, aunque el PDF hable de "mismo fragmento o
párrafo" en términos amplios.

**Limitación conocida, descubierta en la corrida de humo (§7):** GLiNER
trunca internamente a `config.max_len = 384` tokens de su propio tokenizador
(mDeBERTa-v3), no de `BAAI/bge-m3`. Como el chunking (Sección 3) presupuesta
hasta 400 tokens del tokenizador de BGE-M3, algunos chunks más largos se
truncan antes del NER y pierden entidades en la cola — confirmado con el
warning `Sentence of length N has been truncated to 384` durante la corrida
real sobre `chunks_F3.jsonl`. No se corrigió subiendo `max_length` al cargar
el modelo porque GLiNER multi fue entrenado/afinado con ese límite y no hay
garantía de que extrapole bien más allá; queda documentado como mejora
pendiente (pre-recortar el chunk a 384 tokens de mDeBERTa antes de pasarlo al
NER, o aceptar la pérdida marginal de recall en chunks largos).

**Limitación conocida, deliberada:** no hay resolución de correferencias
("el país", "esta organización" no se ligan a su antecedente) ni entity
linking (GAO no se fusiona automáticamente con "Grupos Armados Organizados"
salvo que el texto literal coincida tras normalizar). Es NER + heurísticas,
no un sistema de extracción de información completo — consistente con lo que
pide el PDF para este componente bonus.

## 4. Esquema del grafo

`grafo/grafo.py::ConstructorGrafo` sobre `networkx.MultiDiGraph` (no
`DiGraph`: un mismo par de entidades puede tener más de un predicado entre
sí — cada tripleta `(sujeto, predicado, objeto)` distinta del PDF (§7.1,
ecuación 2) es su propia arista).

- **Nodo** = `f"{tipo}::{texto_normalizado}"` (normalización: minúsculas +
  sin tildes, `grafo/normalizacion.py` — mismo criterio que
  `docs/EVALUACION_cobertura_preguntas_50.md` usó para el chequeo léxico).
  Atributos: `tipo`, `texto` (primera superficie vista), `menciones`
  (superficies distintas observadas, tope 20), `fenomenos` (`"1,3"`),
  `docs` (doc_id que la mencionan, tope 100), `num_menciones`.
- **Arista** `(u, v, predicado)`: `peso` (nº de veces detectada),
  `chunk_ids`/`doc_ids` (evidencia trazable, tope 50), `fenomenos`.

GraphML no admite atributos `set` de Python: `exportar_graphml` aplana cada
`set` a una cadena `;`-separada (con sufijo `...(+N más)` si excede el tope)
justo antes de escribir, sobre una copia del grafo — el grafo en memoria
sigue con `set`s mientras se construye. Escritura atómica (write-then-rename),
igual que el resto del pipeline.

## 5. Salida

- `data/grafo/grafo.graphml` — un solo grafo combinado (§1.4 del PDF pide
  exactamente `grafo/grafo.graphml` en la entrega). Cargable directamente
  con `networkx.read_graphml()`, Neo4j o cualquier herramienta compatible
  con GraphML.
- `data/grafo_manifest.jsonl` — una línea por chunk procesado: `chunk_id`,
  `doc_id`, `fenomeno`, `num_entidades`, `num_relaciones`, `estado`
  (`ok`/`error`), `timestamp_procesamiento`. Auditoría, no checkpointing —
  igual que `chunks_manifest.jsonl`, cada corrida recalcula el grafo
  completo.

## 6. Dependencias nuevas

Extra opcional `grafo` en `pyproject.toml` (no se instala por defecto, igual
que `ocr-unlimited` — es una dependencia pesada que no todos los módulos
necesitan):

```
pip install -e ".[grafo]"
```

- `gliner==0.2.28`
- `torch==2.13.0` (requerido por GLiNER; no se comparte el pin con
  `ocr-unlimited` porque son extras independientes que no se espera instalar
  juntos) — es la build CPU de PyPI. Con GPU NVIDIA disponible, sobrescribirla
  con la build CUDA:
  ```
  pip install "torch==2.6.0" --index-url https://download.pytorch.org/whl/cu124
  ```
  y poner `grafo.device: "cuda"` en `config.yaml`. Probado en esta máquina
  contra una GTX 1650 (4GB VRAM, driver con CUDA 13.1 — la build cu124 es
  compatible hacia atrás con drivers más nuevos).
- `networkx==3.6.1`

## 7. CLI

```
python -m preprocessing.cli construir-grafo --config config.yaml [--fenomeno 1] [--limite-chunks 50]
```

Lee `chunks_F1/F2/F3.jsonl` (los tres por defecto, o uno con `--fenomeno`),
corre NER + RE por chunk, y escribe `grafo/grafo.graphml` +
`grafo_manifest.jsonl`. `--limite-chunks` es para corridas de humo — no se ha
corrido de punta a punta sobre el corpus completo (~350k chunks) todavía,
solo validado sobre muestras reales de hasta 500 chunks (§8). Correrlo sobre
el corpus completo es responsabilidad de quien vaya a generar la entrega
final.

**Procesamiento por lotes (`grafo.tamano_lote`):** `ReconocedorEntidades`
expone `reconocer_lote` (default: `GLiNERReconocedor.reconocer_lote` usa
`GLiNER.inference(textos, ..., batch_size=...)`, una sola pasada por el
modelo para varios chunks en vez de uno a la vez) y `GrafoPipeline.ejecutar`
lo usa automáticamente si el reconocedor expone `tamano_lote`. **Medido, no
asumido, en esta máquina (GTX 1650, 4GB VRAM), sobre los mismos 500 chunks
reales de `chunks_F3.jsonl`:**

| `tamano_lote` | Tiempo total |
|---|---|
| 1 (secuencial) | 2m46s |
| 8 | 5m14s — casi el doble, **más lento** |

El lote resultó más lento porque `inference()` rellena (padding) todos los
textos del lote a la longitud del más largo; con chunks de longitud
desigual (algunos truncados a 384 tokens, otros mucho más cortos) eso
desperdicia cómputo en los chunks cortos del lote, y en una GPU de 4GB ese
costo superó la ganancia de paralelismo. Por eso `config.yaml` trae
`tamano_lote: 1` por defecto en este repositorio. Ambos conteos de
entidades/relaciones fueron **idénticos** entre las dos corridas (3743
entidades, 14873 relaciones, 1103 nodos) — el batching no cambia el
resultado, solo (en este caso) lo empeora en velocidad. En una GPU con más
VRAM y/o chunks de longitud más pareja podría valer la pena subirlo, pero
hay que medirlo en esa máquina en vez de asumir que un lote más grande
siempre es más rápido.

## 8. Validación manual (corrida de humo real, no simulada)

Corrida real con `--limite-chunks`, no solo tests con fixtures:

- **F3** (30 chunks reales de `chunks_F3.jsonl`, `--fenomeno 3`): 256
  entidades, 1133 relaciones, 135 nodos. El taxonomía `GRUPO_ARMADO`
  reconoció correctamente organizaciones reales del dominio sin que
  estuvieran en ninguna lista fija: **FARC-EP** (9 menciones), **ELN** (7),
  **AGC** (6), **La Cordillera** (5), **La Oficina** (3), **EPL** (2),
  **Comando Coordinador de Occidente** (2) — confirma que el zero-shot de
  GLiNER generaliza bien al vocabulario específico del reto (siglas y
  nombres propios de grupos armados colombianos) sin fine-tuning.
- **F1** (20 chunks reales de `chunks_F1.jsonl`, `--fenomeno 1`): 71
  entidades, 69 relaciones, 24 nodos, con `ORGANIZACION`/`TECNOLOGIA`/`PAIS`
  como tipos dominantes — coherente con el contenido esperado (AI Index,
  Atlantic Council, DAIO).

- **F3 con GPU** (500 chunks reales de `chunks_F3.jsonl`, `device: "cuda"`,
  `tamano_lote: 1`): 3743 entidades, 14873 relaciones, 1103 nodos, 0 errores,
  en 2m46s — confirma que la GPU se usa de verdad (`torch.cuda.is_available()
  == True`, `GLiNER.from_pretrained(...).to("cuda")`) y no solo que el código
  corre.

**Proyección al corpus completo** (medido, no oficial): a ~0.33s/chunk
(166s / 500 chunks, GPU, secuencial) los ~350k chunks del corpus completo
tomarían **del orden de 32 horas** en esta GTX 1650. Eso es una corrida larga
pero no está corrida — quien vaya a generar la entrega final debe planear ese
tiempo (o dejarla corriendo de un día para otro) o acotar el grafo a un
subconjunto del corpus si el cronograma no lo permite.

## 9. Corridas largas: puntos de control, reanudación y migrar de máquina

Sobre el corpus completo esto corre horas sin supervisión, así que
`GrafoPipeline.ejecutar` (a diferencia de `ChunkingPipeline`, que es
CPU-only y toma minutos) necesita poder sobrevivir a una interrupción:

- El manifest (`grafo_manifest.jsonl`) se escribe línea por línea
  directamente sobre el archivo final, con `flush()` en cada línea — nunca
  vive solo en un `.tmp` a la espera de un renombrado final.
- Cada `--punto-control-cada` chunks (2000 por defecto) se exporta
  `grafo.graphml` completo — escritura atómica, así que el archivo en disco
  siempre es una foto válida y completa del grafo hasta ese punto, nunca uno
  a medio escribir.
- Al arrancar, si `--reanudar` (default `true`) encuentra un
  `grafo_manifest.jsonl` **y** un `grafo.graphml` de una corrida previa,
  recarga el grafo (`ConstructorGrafo.cargar_desde_graphml`) y omite los
  `chunk_id` ya presentes en el manifest — el NER, que es la parte cara, no
  se repite para lo ya hecho. Si solo uno de los dos archivos existe (la
  corrida murió antes del primer punto de control), se descarta el manifest
  huérfano y se empieza limpio.

**Esto es portable entre máquinas porque todo el estado son archivos
planos.** Para mover una corrida parcial de una máquina a otra (p.ej. de la
GTX 1650 de este repo a una RTX 4000 Ada):

1. Copiar `data/chunks_F1.jsonl`, `chunks_F2.jsonl`, `chunks_F3.jsonl`
   (la entrada) y, si ya hay progreso, `data/grafo/grafo.graphml` +
   `data/grafo_manifest.jsonl` a la misma ruta relativa en la máquina destino.
2. En la máquina destino: `pip install -e ".[grafo]"`, más torch con CUDA
   propio de esa GPU/driver (ver §6 — el índice `cu124` puede no ser el
   correcto ahí; confirmar con `nvidia-smi` y el índice de PyTorch
   correspondiente).
3. **Recalibrar `grafo.tamano_lote` en esa máquina, no asumir el valor de
   este `config.yaml`.** La medición de §7 (lote más lento que secuencial)
   es específica de una GPU de 4GB VRAM — con más VRAM el resultado puede
   ser el opuesto. Repetir el mini-benchmark de §7 (500 chunks reales,
   `tamano_lote: 1` vs. un valor más alto) antes de lanzar la corrida larga.
4. Correr el mismo comando (`construir-grafo`, sin `--fenomeno` ni
   `--limite-chunks` para el corpus completo) — reanuda automáticamente
   desde los archivos copiados en el paso 1.

No se ha ejecutado migración real entre dos máquinas todavía — el mecanismo
está probado con `test_reanudar_omite_chunks_ya_procesados_y_conserva_el_grafo`
(simula la interrupción con dos corridas separadas de `GrafoPipeline` sobre
los mismos archivos) y con una corrida real de humo en esta máquina (12
chunks de `chunks_F3.jsonl`, puntos de control cada 5, GPU) que exportó el
grafo dos veces a mitad de camino sin errores.
