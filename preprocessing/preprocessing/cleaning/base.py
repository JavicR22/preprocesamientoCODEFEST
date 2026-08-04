"""`PasoLimpieza` — interfaz común de cada paso del CleaningPipeline.

Ver docs/03_limpieza_normalizacion.md (encabezado). Cada paso opera sobre
todas las páginas del documento a la vez (no solo página por página aislada)
porque algunos pasos (boilerplate, deshifenación entre páginas) necesitan
contexto del documento completo.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

from preprocessing.models import PaginaExtraida


class PasoLimpieza(ABC):
    @abstractmethod
    def aplicar(self, paginas: list[PaginaExtraida]) -> list[PaginaExtraida]: ...

    def aplica_a(self, formato: str) -> bool:
        """Si un paso solo tiene sentido para ciertos formatos (p.ej. el
        `RemovedorBoilerplate` solo para formatos paginados, docs/03 §3 punto
        3), sobreescribe este método. `CleaningPipeline` lo consulta antes de
        invocar `aplicar` y, si devuelve False, deja las páginas intactas —
        el paso queda como no-op transparente sin tocar `aplicar`.
        Por defecto un paso aplica a cualquier formato.
        """
        return True
