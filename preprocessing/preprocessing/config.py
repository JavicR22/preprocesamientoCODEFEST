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


class Config(BaseModel):
    corpus: CorpusConfig
    extraccion: ExtraccionConfig = Field(default_factory=ExtraccionConfig)
    ocr: OCRConfig = Field(default_factory=OCRConfig)
    limpieza: LimpiezaConfig = Field(default_factory=LimpiezaConfig)
    ejecucion: EjecucionConfig = Field(default_factory=EjecucionConfig)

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
