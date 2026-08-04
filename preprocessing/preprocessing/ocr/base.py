"""`BaseOCREngine` — interfaz común de los 3 motores OCR.

Ver docs/02_ocr_multilingue.md §3. `idioma_hint` es opcional a propósito: no
siempre se sabe el idioma antes de correr OCR.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

from PIL import Image

from preprocessing.models import ResultadoOCR


class BaseOCREngine(ABC):
    idiomas_soportados: ClassVar[set[str]]
    # Identifica el motor en `PaginaExtraida.metodo` (docs/00 §3: "ocr_paddleocr"
    # | "ocr_unlimited" | "ocr_tesseract"). `OCRRouter` lo expone tras cada
    # llamada para que los extractores no tengan que adivinar qué motor respondió.
    nombre_metodo: ClassVar[str]

    @abstractmethod
    def reconocer(self, imagen: Image.Image, idioma_hint: str | None) -> ResultadoOCR: ...
