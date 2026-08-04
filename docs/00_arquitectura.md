# 00 — Arquitectura general

## 1. Flujo de datos (2.1 → 2.2 → 2.3)

```
Indice_Datos_Codefest.xlsx (Inventario de Archivos)
            │
            ▼
    ┌───────────────────┐
    │ DocumentRegistry   │  ← 2.3: fuente de verdad de doc_id / fenómeno / carpeta / tipo
    └─────────┬──────────┘
              │  itera registros
              ▼
    ┌───────────────────┐
    │ ExtractorFactory   │  ← 2.1: elige el Extractor según el campo "Tipo"
    └─────────┬──────────┘
              │  produce
              ▼
    ┌───────────────────┐
    │ ExtractionResult   │  texto crudo + metadata de extracción (por doc, por página)
    └─────────┬──────────┘
              │
              ▼
    ┌───────────────────┐
    │ CleaningPipeline   │  ← 2.2: normalización, deshifenación, boilerplate, idioma
    └─────────┬──────────┘
              │
              ▼
    ┌───────────────────┐
    │ Document (final)   │  texto limpio + metadata completa, listo para chunking
    └─────────┬──────────┘
              │
              ▼
    corpus_procesado/{doc_id}.json  +  manifest.jsonl
```

Cada flecha es un **límite de módulo**: la salida de un paso es la entrada
tipada del siguiente. Ningún módulo debe leer archivos que no le corresponden
(el `CleaningPipeline`, por ejemplo, nunca abre un PDF — solo recibe texto).

## 2. Estructura de carpetas del proyecto

```
preprocessing/
├── pyproject.toml
├── config.yaml
├── preprocessing/
│   ├── __init__.py
│   ├── config.py                # Config, carga y validación de config.yaml
│   ├── models.py                # Dataclasses compartidas (ver §3)
│   ├── registry.py              # DocumentRegistry (lee el xlsx de inventario)
│   ├── extractors/
│   │   ├── __init__.py
│   │   ├── base.py              # BaseExtractor (ABC)
│   │   ├── factory.py           # ExtractorFactory (Tipo → Extractor)
│   │   ├── pdf_extractor.py     # PDF nativo + enrutamiento a OCR por página
│   │   ├── json_extractor.py
│   │   ├── tabular_extractor.py # CSV y XLSX comparten lógica (fila → texto)
│   │   ├── image_extractor.py   # jpg / avif — decide si aplica OCR
│   │   ├── text_extractor.py    # .txt ya plano
│   │   └── pbf_extractor.py     # teselas de mapa vectorial
│   ├── ocr/
│   │   ├── __init__.py
│   │   ├── base.py              # BaseOCREngine (ABC)
│   │   ├── paddleocr_engine.py  # motor principal
│   │   ├── unlimited_ocr_engine.py  # motor alterno (documentos muy largos)
│   │   ├── tesseract_engine.py  # fallback sin GPU
│   │   └── router.py            # decide página con/sin OCR y qué motor usar
│   ├── cleaning/
│   │   ├── __init__.py
│   │   ├── normalizer.py        # Unicode, caracteres de control, espacios
│   │   ├── dehyphenate.py       # reconstrucción de palabras cortadas por salto de línea
│   │   ├── boilerplate.py       # detección de encabezados/pies repetidos
│   │   ├── language_id.py       # detección de idioma (fastText lid176)
│   │   └── noise_filter.py      # filtra líneas basura post-OCR
│   ├── pipeline.py              # orquestador: registry → extract → clean → persist
│   └── cli.py                   # entrypoint de línea de comandos
├── tests/
│   ├── fixtures/                # 1 archivo pequeño de ejemplo por formato
│   ├── test_extractors.py
│   ├── test_cleaning.py
│   └── test_registry.py
└── data/
    ├── manifest.jsonl           # 1 línea por documento procesado (ver 04)
    └── corpus_procesado/        # 1 JSON por doc_id con texto limpio + metadata
```

## 3. Contratos de datos compartidos (`models.py`)

Estas son las estructuras que cruzan los límites de módulo. Defínelas como
`@dataclass(frozen=True)` cuando el objeto no debe mutar después de creado
(por ejemplo `RegistroInventario`), y `@dataclass` normal cuando se construye
incrementalmente (por ejemplo `ExtractionResult`).

```python
@dataclass(frozen=True)
class RegistroInventario:
    """Una fila de la hoja 'Inventario de Archivos' del xlsx. Es de solo
    lectura: nunca se modifica, es la fuente de verdad de identidad."""
    fenomeno: str            # "F1" | "F2" | "F3"
    observatorio: str
    codigo_observatorio: str
    doc_id: str               # p.ej. "F1-AIINDEX-001"
    nombre_estandarizado: str # nombre de archivo tal como está en disco
    carpeta: str               # ruta relativa dentro del corpus provisto por ADL
    tipo: str                  # "PDF" | "JSON" | "CSV" | "Excel" | "Imagen" | "Otro" | "Texto"

@dataclass
class PaginaExtraida:
    """Unidad intermedia para formatos paginados (PDF). No es un chunk."""
    numero_pagina: int          # empieza en 0
    texto: str
    metodo: str                  # "texto_nativo" | "ocr_paddleocr" | "ocr_unlimited" | "ocr_tesseract"
    confianza_ocr: float | None  # None si no hubo OCR

@dataclass
class ExtractionResult:
    """Salida de cualquier Extractor. Formatos no paginados (JSON/CSV/TXT)
    usan una sola PaginaExtraida ficticia (numero_pagina=0)."""
    doc_id: str
    fuente: str
    formato: str                 # valor normalizado: "pdf" | "html" | "md" (según Tabla 1)
    paginas: list[PaginaExtraida]
    advertencias: list[str]      # p.ej. "3 páginas sin texto ni imagen legible"
    metadata_extra: dict[str, str | int | float]  # campos propios del formato (p.ej. columnas CSV)

@dataclass
class DocumentoLimpio:
    """Salida final del pipeline para un documento, después de 2.2 y 2.3."""
    doc_id: str
    fuente: str
    fenomeno: int                 # 1, 2 o 3 (entero, como exige la Tabla 1)
    formato: str
    idioma_predominante: str      # código ISO 639-1: "es", "en", "ko", "zh", "pt"
    idiomas_detectados: dict[str, float]  # distribución de idiomas por proporción de texto
    paginas: list[PaginaExtraida] # texto ya limpio
    texto_completo: str            # concatenación limpia, para trazabilidad/depuración
    advertencias: list[str]
```

`DocumentoLimpio` es lo que se persiste en `data/corpus_procesado/{doc_id}.json`
y lo que consumirá el módulo de chunking (fuera de este alcance). **No incluyas
campos de chunking aquí** (`chunk_id`, `posicion`, `num_tokens`) — esos
pertenecen a la Sección 3 del reto, no a esta etapa.

## 4. Principios de diseño a seguir

1. **Strategy + Factory para extractores y motores OCR.** `ExtractorFactory`
   mapea `RegistroInventario.tipo` (y, para PDF, el resultado del router de
   OCR por página) a una instancia de `BaseExtractor`. Añadir un formato nuevo
   nunca debe requerir tocar el orquestador (`pipeline.py`).
2. **Separación estricta extracción / limpieza.** Los extractores devuelven
   texto **crudo** (tal como sale del parser u OCR). Toda normalización vive
   en `cleaning/`. Esto permite testear limpieza sin abrir un solo PDF.
3. **El registry manda sobre el disco.** Si un archivo existe en disco pero no
   está en el inventario, se registra como advertencia y se **excluye** del
   pipeline (no se inventa un doc_id). Si el inventario referencia un archivo
   que no existe en disco, se registra como error en el manifest y se sigue
   con el resto (no se aborta la corrida completa por un archivo faltante).
4. **Todo es reanudable por doc_id.** Antes de procesar un documento, el
   orquestador revisa si ya existe una entrada completa (`estado: "ok"`) en
   `manifest.jsonl` para ese `doc_id`; si existe, lo salta. Ver
   `docs/05_configuracion_y_cli.md §3`.
5. **Nunca lanzar una excepción no controlada que tumbe la corrida completa.**
   Cada documento se procesa en un bloque aislado; un fallo se captura, se
   registra en el manifest con `estado: "error"` y el detalle, y el pipeline
   continúa con el siguiente documento.
