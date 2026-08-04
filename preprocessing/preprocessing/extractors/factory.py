"""`ExtractorFactory` — Tipo (+ extensión real) -> `Extractor` (docs/01, encabezado).

Recorre una lista ordenada de extractores y usa el primero cuyo
`puede_procesar` devuelva `True`. Añadir un formato nuevo nunca debe
requerir tocar `pipeline.py` (docs/00 §4, principio 1).
"""
from __future__ import annotations

from preprocessing.config import Config
from preprocessing.extractors.base import BaseExtractor
from preprocessing.extractors.image_extractor import ImageExtractor
from preprocessing.extractors.json_extractor import JSONExtractor
from preprocessing.extractors.pbf_extractor import PBFExtractor
from preprocessing.extractors.pdf_extractor import PDFExtractor
from preprocessing.extractors.tabular_extractor import TabularExtractor
from preprocessing.extractors.text_extractor import TextExtractor
from preprocessing.models import RegistroInventario
from preprocessing.ocr.router import OCRRouter
from preprocessing.registry import DocumentRegistry


class ExtractorFactory:
    def __init__(self, extractores: list[BaseExtractor]) -> None:
        self._extractores = extractores

    def obtener(self, registro: RegistroInventario) -> BaseExtractor | None:
        for extractor in self._extractores:
            if extractor.puede_procesar(registro):
                return extractor
        return None


def construir_factory_por_defecto(
    config: Config, registry: DocumentRegistry, router: OCRRouter
) -> ExtractorFactory:
    registros_pbf = [
        r for r in registry.listar_todos() if r.nombre_estandarizado.lower().endswith(".pbf")
    ]

    extractores: list[BaseExtractor] = [
        PDFExtractor(
            router=router,
            umbral_densidad_texto=config.extraccion.pdf.umbral_densidad_texto,
            dpi_render_para_ocr=config.extraccion.pdf.dpi_render_para_ocr,
            max_paginas_ocr_por_corrida=config.ocr.max_paginas_por_corrida,
        ),
        JSONExtractor(mapa_campos=config.extraccion.json_field_map),
        TabularExtractor(),
        TextExtractor(),
        PBFExtractor(registros_pbf=registros_pbf, resolver_ruta=registry.resolver_ruta_absoluta),
        ImageExtractor(router=router),
    ]
    return ExtractorFactory(extractores)
