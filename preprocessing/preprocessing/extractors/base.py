"""`BaseExtractor` — interfaz común de un extractor por formato (Sección 2.1).

Ver docs/01_extraccion_texto.md (encabezado).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from preprocessing.models import ExtractionResult, RegistroInventario


class BaseExtractor(ABC):
    @abstractmethod
    def puede_procesar(self, registro: RegistroInventario) -> bool: ...

    @abstractmethod
    def extraer(self, registro: RegistroInventario, ruta_absoluta: Path) -> ExtractionResult: ...
