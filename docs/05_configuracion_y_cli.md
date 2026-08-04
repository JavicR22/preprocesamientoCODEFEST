# 05 — Configuración, CLI y ejecución

## 1. `config.yaml` — esqueleto esperado

```yaml
corpus:
  ruta_inventario_xlsx: "./Indice_Datos_Codefest.xlsx"
  ruta_raiz_datos: "./datos_adl"        # carpeta con la estructura F1_.../F2_.../F3_...
  ruta_salida: "./data"

extraccion:
  pdf:
    umbral_densidad_texto: 50            # caracteres alfanuméricos por cm² de página
    dpi_render_para_ocr: 250
  json_field_map:                        # alias de campos por observatorio, ver 01 §2
    default: ["body_text", "body_paragraphs", "content", "text", "full_text", "description"]
    ATLCOUNCIL: ["content"]
    # ... resto de observatorios a medida que se calibren

ocr:
  motor_principal: "paddleocr_vl"        # paddleocr_vl | unlimited_ocr | tesseract
  motor_alterno: "unlimited_ocr"
  usar_gpu: true
  umbral_confianza_reintento: 0.55
  max_paginas_por_corrida: null          # null = sin límite

limpieza:
  boilerplate:
    umbral_repeticion: 0.6
  umbral_ratio_ruido: 0.5
  idiomas_esperados: ["es", "en", "ko", "zh", "pt"]  # para validación, no para restringir detección

ejecucion:
  num_workers: 4
  reanudar: true                          # si true, salta doc_id ya presentes en manifest con estado "ok"
  log_level: "INFO"
```

`Config` en `config.py` debe cargar y **validar** este archivo con algo como
`pydantic` (recomendado, ya que da validación de tipos y mensajes de error
claros si alguien edita mal el YAML) — no uses un `dict` crudo sin validar
en el resto del código.

## 2. CLI (`cli.py`)

Usa `typer` o `click` (cualquiera es aceptable, prioriza el que el equipo ya
conozca). Subcomandos mínimos:

```
python -m preprocessing.cli validar-inventario --config config.yaml
    # Solo carga el DocumentRegistry y reporta reconciliación inventario↔disco
    # (ver 04 §3), sin procesar ningún archivo. Debe ser lo primero que se
    # corra siempre, antes de gastar cómputo en OCR.

python -m preprocessing.cli procesar --config config.yaml [--fenomeno F1] [--doc-id F1-AIINDEX-001] [--limite 20]
    # Corre el pipeline completo (extracción + limpieza + identificación).
    # --fenomeno y --doc-id permiten correr subconjuntos para pruebas.
    # --limite acota el número de documentos, útil para una corrida de humo.

python -m preprocessing.cli estado --config config.yaml
    # Resume el manifest actual: cuántos documentos por estado/fenomeno/formato,
    # cuántos con advertencias de OCR, etc. Debe poder correrse en cualquier
    # momento, incluso a mitad de una corrida larga.

python -m preprocessing.cli reprocesar --doc-id F1-AIINDEX-001 --config config.yaml
    # Fuerza el reprocesamiento de un doc_id específico ignorando el checkpoint,
    # para cuando se ajusta un umbral y se quiere probar sobre un caso puntual.
```

## 3. Checkpointing y reanudación

- Al iniciar `procesar`, si `ejecucion.reanudar == true`, cargar
  `manifest.jsonl` existente y construir un `set[doc_id]` de los que ya
  tienen `estado: "ok"`. Saltarlos sin volver a abrir el archivo original.
- Cada documento se procesa y se escribe su línea en el manifest
  **inmediatamente después de terminar ese documento** (append, no al final
  de toda la corrida) — así una interrupción a mitad de la corrida (por
  ejemplo, sin GPU disponible momentáneamente) no pierde el progreso de los
  documentos ya completados.
- El archivo de salida por documento (`data/corpus_procesado/{doc_id}.json`)
  se escribe primero a un archivo temporal y se renombra al final
  (write-then-rename atómico) para evitar dejar JSONs a medio escribir si el
  proceso se corta a mitad de una escritura.

## 4. Paralelismo

- `ejecucion.num_workers` controla cuántos documentos se procesan en
  paralelo. Ten en cuenta que si `ocr.usar_gpu: true`, correr muchos workers
  en paralelo puede saturar VRAM — el `OCRRouter` debe serializar el acceso
  al motor OCR (p. ej. con un lock o una cola) aunque el resto del pipeline
  (parsing de JSON/CSV, limpieza) sí se beneficie de paralelismo real.
- Recomendación: paralelismo a nivel de proceso para extracción/limpieza
  (CPU-bound), y un único proceso/worker dedicado a OCR consumiendo de una
  cola, para no competir por la misma GPU.

## 5. Logging

- Un logger por módulo (`logging.getLogger(__name__)`), nunca `print()`.
- Nivel configurable desde `config.yaml → ejecucion.log_level`.
- Cada documento procesado debe loguear al menos: inicio, formato detectado,
  método de extracción usado, y resultado final (ok/error) con su `doc_id` —
  para poder seguir una corrida larga en vivo sin depender solo del manifest.

## 6. Pruebas (`tests/`)

- Un fixture pequeño por formato en `tests/fixtures/` (un PDF de 2 páginas
  con texto nativo, un PDF de 1 página escaneada, un JSON con esquema típico,
  un CSV pequeño, un XLSX de 2 hojas, un JPG con texto y uno sin texto, un
  `.pbf` de ejemplo) — no uses archivos reales del corpus completo en los
  tests unitarios, son fixtures mínimas creadas para el propósito de la
  prueba.
- Tests de extractores: verifican que cada `Extractor.extraer()` devuelve un
  `ExtractionResult` con el texto esperado, sin depender de red ni de GPU
  (mockea el motor OCR en los tests de `PDFExtractor`/`ImageExtractor` — el
  test de extracción no es responsable de validar la calidad del OCR en sí,
  eso se valida aparte).
- Tests de limpieza: cada `PasoLimpieza` probado de forma aislada con
  entradas sintéticas construidas a mano (texto con boilerplate conocido,
  texto con guionado conocido, etc.), sin pasar por ningún extractor real.
- Test de `DocumentRegistry`: usa un xlsx de prueba pequeño (3–5 filas) con
  casos deliberados de archivo faltante y archivo no listado, para validar
  la lógica de reconciliación de `04_identificacion_documentos.md §3`.
- Un test de integración de humo (`test_pipeline_smoke.py`) que corre el
  pipeline completo sobre las fixtures y verifica que se genera un manifest
  y archivos de salida coherentes — este sí puede ser más lento, márcalo
  para no correr en cada guardado de archivo durante desarrollo si el equipo
  usa test-watchers.
