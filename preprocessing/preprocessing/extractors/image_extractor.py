"""`ImageExtractor` — jpg / avif (docs/01_extraccion_texto.md §4).

Se optó por la variante "simple" que el propio documento sanciona como
válida: correr directamente el motor OCR principal y descartar el resultado
si la confianza es baja o el texto es mayormente ruido no lingüístico, en
vez de un detector de texto dedicado (EAST/PaddleOCR-detección-only) —
evita una dependencia adicional para 8-9 archivos del corpus.

El `.avif` está clasificado `Tipo == "Otro"` en el inventario, no `"Imagen"`
(igual que el caso documentado del `.pbf` en docs/01 §6) — por eso
`puede_procesar` mira la extensión real del archivo, no solo la columna Tipo.
"""
from __future__ import annotations

import logging
from pathlib import Path

from PIL import Image

from preprocessing.cleaning.noise_filter import calcular_ratio_ruido
from preprocessing.extractors.base import BaseExtractor
from preprocessing.models import ExtractionResult, PaginaExtraida, RegistroInventario
from preprocessing.ocr.router import OCRRouter, inferir_hint_desde_nombre_archivo

logger = logging.getLogger(__name__)

_EXTENSIONES_IMAGEN = {".jpg", ".jpeg", ".avif", ".png"}
_UMBRAL_CONFIANZA_MINIMA_DEFECTO = 0.3
_UMBRAL_RATIO_RUIDO_MAXIMO_DEFECTO = 0.6


class ImageExtractor(BaseExtractor):
    def __init__(
        self,
        router: OCRRouter,
        umbral_confianza_minima: float = _UMBRAL_CONFIANZA_MINIMA_DEFECTO,
        umbral_ratio_ruido_maximo: float = _UMBRAL_RATIO_RUIDO_MAXIMO_DEFECTO,
    ) -> None:
        self.router = router
        self.umbral_confianza_minima = umbral_confianza_minima
        self.umbral_ratio_ruido_maximo = umbral_ratio_ruido_maximo

    def puede_procesar(self, registro: RegistroInventario) -> bool:
        extension = Path(registro.nombre_estandarizado).suffix.lower()
        return registro.tipo == "Imagen" or extension in _EXTENSIONES_IMAGEN

    def extraer(self, registro: RegistroInventario, ruta_absoluta: Path) -> ExtractionResult:
        extension = ruta_absoluta.suffix.lower()
        if extension == ".avif":
            import pillow_avif  # noqa: F401  registra el decodificador AVIF en Pillow (paquete pillow-avif-plugin)

        imagen = Image.open(ruta_absoluta)
        imagen.load()  # fuerza la decodificación completa (detecta corrupción temprano)

        idioma_hint = inferir_hint_desde_nombre_archivo(registro.nombre_estandarizado)
        resultado_ocr = self.router.reconocer(imagen, idioma_hint)

        texto = resultado_ocr.texto or ""
        ratio_ruido = calcular_ratio_ruido(texto) if texto.strip() else 1.0
        hay_texto_relevante = (
            texto.strip()
            and resultado_ocr.confianza >= self.umbral_confianza_minima
            and ratio_ruido <= self.umbral_ratio_ruido_maximo
        )

        advertencias: list[str] = []
        if not hay_texto_relevante:
            advertencias.append(
                "sin texto relevante detectado tras OCR; el documento no entra al corpus procesado"
            )
            pagina = PaginaExtraida(
                numero_pagina=0,
                texto="",
                metodo="sin_texto_relevante",
                confianza_ocr=resultado_ocr.confianza,
            )
        else:
            pagina = PaginaExtraida(
                numero_pagina=0,
                texto=texto,
                metodo=self.router.ultimo_motor_usado,
                confianza_ocr=resultado_ocr.confianza,
            )

        return ExtractionResult(
            doc_id=registro.doc_id,
            fuente=registro.nombre_estandarizado,
            formato="imagen",
            paginas=[pagina],
            advertencias=advertencias,
        )
