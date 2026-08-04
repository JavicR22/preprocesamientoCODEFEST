# CODEFEST AD ASTRA 2026 — Pipeline de Preprocesamiento (Secciones 2.1–2.3)

Pipeline de extracción, limpieza/normalización e identificación de documentos
para el corpus del reto CODEFEST AD ASTRA 2026 (1826 archivos, 3 fenómenos,
21 observatorios, 5 idiomas). Cubre **exclusivamente** las secciones 2.1 a
2.3 de la especificación técnica del reto — el chunking, los embeddings y el
índice FAISS son de otra etapa, fuera de este alcance.

## Estructura del repositorio

```
.
├── CLAUDE.md                    # Punto de entrada / especificación para Claude Code
├── CODEFEST_2026-1.pdf          # Especificación técnica oficial del reto
├── Indice_Datos_Codefest.xlsx   # Inventario oficial de archivos (fuente de verdad de doc_id)
├── docs/                        # Documentos de diseño (arquitectura, extracción, OCR, limpieza, CLI)
│   ├── 00_arquitectura.md
│   ├── 01_extraccion_texto.md
│   ├── 02_ocr_multilingue.md
│   ├── 03_limpieza_normalizacion.md
│   ├── 04_identificacion_documentos.md
│   └── 05_configuracion_y_cli.md
├── datos_adl/                   # Corpus real provisto por ADL (NO versionado, ver abajo)
└── preprocessing/                # Implementación del pipeline (Python)
    ├── preprocessing/            # Paquete: extractors/, ocr/, cleaning/, registry, pipeline, cli
    ├── tests/                    # Tests unitarios + fixtures pequeñas por formato
    ├── config.yaml
    └── pyproject.toml
```

`datos_adl/` (~3 GB, el corpus real entregado por ADL) **no está en este
repositorio** — se excluye vía `.gitignore` porque no es código y excede
cómodamente los límites prácticos de GitHub. Debe colocarse manualmente en
la raíz del repo, con la misma estructura que referencia
`Indice_Datos_Codefest.xlsx` (columna `Carpeta`), antes de correr el pipeline.

## Qué hace el pipeline

1. **Extracción (2.1)** — un extractor por formato (PDF, JSON, CSV/XLSX,
   imagen, texto plano, teselas `.pbf`), con OCR automático para páginas de
   PDF sin capa de texto y para imágenes con texto relevante.
2. **Limpieza (2.2)** — normalización Unicode, deshifenación, remoción de
   boilerplate (encabezados/pies repetidos, numeración de página), filtro de
   ruido post-OCR y detección de idioma por página.
3. **Identificación (2.3)** — cada documento queda trazable hasta su `doc_id`
   y `fuente` originales del inventario oficial; nunca se inventan
   identificadores nuevos.

Salidas: `preprocessing/data/manifest.jsonl` (trazabilidad de los 1826
documentos, éxito o no) y `preprocessing/data/corpus_procesado/{doc_id}.json`
(texto limpio + metadata, uno por documento procesado con éxito).

## Instalación

Requiere Python 3.11+.

```powershell
cd preprocessing
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

### OCR (opcional pero recomendado)

El motor de fallback sin GPU usa [Tesseract](https://github.com/UB-Mannheim/tesseract/wiki).
En Windows:

```powershell
winget install --id UB-Mannheim.TesseractOCR -e
```

Luego descarga los paquetes de idioma que faltan (`spa`, `por`, `kor`,
`chi_sim`, `chi_tra` — `eng` ya viene incluido) a la carpeta `tessdata` de la
instalación, por ejemplo desde
[tessdata_fast](https://github.com/tesseract-ocr/tessdata_fast), y agrega
`C:\Program Files\Tesseract-OCR` al `PATH` del sistema (reinicia la terminal
después). Sin esto, el pipeline sigue funcionando para todo el corpus con
texto nativo — solo los documentos con páginas realmente escaneadas quedan
marcados `estado: "error"` en el manifest, sin detener la corrida.

Los motores con GPU (PaddleOCR-VL, Unlimited-OCR) son extras opcionales —
ver `docs/02_ocr_multilingue.md` y los grupos `ocr-paddle` / `ocr-unlimited`
en `pyproject.toml`.

## Uso

```powershell
# 1. Validar el inventario antes de gastar cómputo (siempre primero)
python -m preprocessing.cli validar-inventario --config config.yaml

# 2. Corrida de humo
python -m preprocessing.cli procesar --config config.yaml --limite 20

# 3. Ver progreso en cualquier momento
python -m preprocessing.cli estado --config config.yaml

# 4. Corrida completa (reanudable: Ctrl+C y reintentar sin perder avance)
python -m preprocessing.cli procesar --config config.yaml

# 5. Forzar reprocesar un doc_id puntual
python -m preprocessing.cli reprocesar --doc-id F1-AIINDEX-001 --config config.yaml
```

## Tests

```powershell
cd preprocessing
python -m pytest              # 42 tests, fixtures propias por formato — no requiere GPU ni el corpus completo
python -m pytest -m "not slow"  # excluye el smoke test de integración
```

## Notas de calibración

Varios umbrales de la especificación técnica son puntos de partida a
calibrar contra el corpus real, no valores fijos — así lo pide explícitamente
`docs/03_limpieza_normalizacion.md §6`. Documentado en el código donde
aplica; el hallazgo más relevante fue que el umbral de densidad de texto
sugerido (~50 caracteres/cm²) estaba sobrestimado casi dos órdenes de
magnitud frente a texto nativo real del corpus (medido: 0.08–6.4
caracteres/cm²) — el valor calibrado y usado por defecto es **0.5**
(ver `preprocessing/preprocessing/extractors/pdf_extractor.py`).
