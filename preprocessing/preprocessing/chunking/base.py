"""`EstrategiaChunking` -- interfaz comun de una estrategia de fragmentacion
(Seccion 3 del reto). Ver docs/06_chunking.md.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

from preprocessing.models import DocumentoLimpio, Fragmento


class EstrategiaChunking(ABC):
    @abstractmethod
    def fragmentar(self, documento: DocumentoLimpio) -> list[Fragmento]: ...
