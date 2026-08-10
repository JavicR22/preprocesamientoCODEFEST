"""Carga y validación de `config.yaml` (ver docs/05_configuracion_y_cli.md §1)."""
from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field, field_validator


class CorpusConfig(BaseModel):
    ruta_inventario_xlsx: Path
    ruta_raiz_datos: Path
    ruta_salida: Path


class PDFConfig(BaseModel):
    # Ver config.yaml y pdf_extractor.py para la calibración empírica de este
    # valor contra el corpus real (0.5, no el "~50" sugerido en la spec).
    umbral_densidad_texto: float = 0.5
    dpi_render_para_ocr: int = 250


class ExtraccionConfig(BaseModel):
    pdf: PDFConfig = Field(default_factory=PDFConfig)
    json_field_map: dict[str, list[str]] = Field(
        default_factory=lambda: {
            "default": [
                "body_text",
                "body_paragraphs",
                "content",
                "text",
                "full_text",
                "description",
            ]
        }
    )

    def alias_para(self, codigo_observatorio: str) -> list[str]:
        return self.json_field_map.get(
            codigo_observatorio, self.json_field_map["default"]
        )


class OCRConfig(BaseModel):
    motor_principal: str = "paddleocr_vl"
    motor_alterno: str | None = "unlimited_ocr"
    usar_gpu: bool = True
    umbral_confianza_reintento: float = 0.55
    max_paginas_por_corrida: int | None = None

    @field_validator("motor_principal", "motor_alterno")
    @classmethod
    def _motor_valido(cls, v: str | None) -> str | None:
        if v is None:
            return v
        validos = {"paddleocr_vl", "unlimited_ocr", "tesseract"}
        if v not in validos:
            raise ValueError(f"motor OCR desconocido: {v!r}, esperado uno de {validos}")
        return v


class BoilerplateConfig(BaseModel):
    umbral_repeticion: float = 0.6


class LimpiezaConfig(BaseModel):
    boilerplate: BoilerplateConfig = Field(default_factory=BoilerplateConfig)
    umbral_ratio_ruido: float = 0.5
    idiomas_esperados: list[str] = Field(
        default_factory=lambda: ["es", "en", "ko", "zh", "pt"]
    )


class EjecucionConfig(BaseModel):
    num_workers: int = 4
    reanudar: bool = True
    log_level: str = "INFO"


class ChunkingConfig(BaseModel):
    """Ver docs/06_chunking.md. `max_tokens_chunk` se mide con el tokenizador
    real de `modelo_tokenizer`, muy por debajo de su límite real (8192 para
    BAAI/bge-m3) — ver docs/06_chunking.md §1 para la justificación."""

    modelo_tokenizer: str = "BAAI/bge-m3"
    max_tokens_chunk: int = 400
    min_tokens_chunk: int = 100
    oraciones_solapamiento: int = 1


class GrafoConfig(BaseModel):
    """Ver docs/07_grafo_conocimiento.md. GLiNER es zero-shot: `umbral_confianza`
    es el único parámetro que en la práctica cambia qué tan ruidoso es el NER
    (más bajo = más recall, más falsos positivos)."""

    modelo_ner: str = "urchade/gliner_multi-v2.1"
    umbral_confianza: float = 0.4
    device: str = "cpu"
    tamano_lote: int = 8  # más alto aprovecha mejor una GPU; en CPU no ayuda mucho


class Config(BaseModel):
    corpus: CorpusConfig
    extraccion: ExtraccionConfig = Field(default_factory=ExtraccionConfig)
    ocr: OCRConfig = Field(default_factory=OCRConfig)
    limpieza: LimpiezaConfig = Field(default_factory=LimpiezaConfig)
    ejecucion: EjecucionConfig = Field(default_factory=EjecucionConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    grafo: GrafoConfig = Field(default_factory=GrafoConfig)

    _ruta_config: Path | None = None

    @classmethod
    def desde_yaml(cls, ruta_config: Path | str) -> "Config":
        ruta_config = Path(ruta_config)
        with open(ruta_config, encoding="utf-8") as f:
            datos = yaml.safe_load(f)
        config = cls.model_validate(datos)
        # Las rutas del yaml son relativas al propio archivo de config, no al cwd.
        base = ruta_config.resolve().parent
        config.corpus.ruta_inventario_xlsx = (
            base / config.corpus.ruta_inventario_xlsx
        ).resolve()
        config.corpus.ruta_raiz_datos = (base / config.corpus.ruta_raiz_datos).resolve()
        config.corpus.ruta_salida = (base / config.corpus.ruta_salida).resolve()
        return config

    @property
    def ruta_manifest(self) -> Path:
        return self.corpus.ruta_salida / "manifest.jsonl"

    @property
    def ruta_corpus_procesado(self) -> Path:
        return self.corpus.ruta_salida / "corpus_procesado"

    @property
    def rutas_chunks(self) -> dict[int, Path]:
        """Un `chunks_F{n}.jsonl` final por fenómeno (1/2/3), no un único
        `chunks.jsonl` para todo el corpus — ver docs/06_chunking.md §5."""
        return {
            fenomeno: self.corpus.ruta_salida / f"chunks_F{fenomeno}.jsonl"
            for fenomeno in (1, 2, 3)
        }

    @property
    def ruta_chunks_manifest(self) -> Path:
        return self.corpus.ruta_salida / "chunks_manifest.jsonl"

    @property
    def ruta_grafo(self) -> Path:
        """Un solo `grafo.graphml` combinado (docs/07_grafo_conocimiento.md
        §5) — no uno por fenómeno, ver `grafo/pipeline.py`."""
        return self.corpus.ruta_salida / "grafo" / "grafo.graphml"

    @property
    def ruta_grafo_manifest(self) -> Path:
        return self.corpus.ruta_salida / "grafo_manifest.jsonl"
