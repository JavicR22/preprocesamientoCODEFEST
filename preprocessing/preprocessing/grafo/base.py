"""Interfaces comunes del grafo de conocimiento (Sección 7.2 del reto): una
estrategia de NER y una estrategia de extracción de relaciones (RE),
intercambiables (Strategy), igual que `chunking/base.py`. Ver
docs/07_grafo_conocimiento.md.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

from preprocessing.models import EntidadDetectada, Fragmento, RelacionDetectada


class ReconocedorEntidades(ABC):
    """NER (paso 1). Una implementación real usa un modelo encoder de
    HuggingFace (ver grafo/ner.py); los tests usan una falsa (ver
    tests/test_grafo_*.py), igual que ChunkingPipeline se prueba con un
    ContadorTokens falso."""

    @abstractmethod
    def reconocer(self, fragmento: Fragmento) -> list[EntidadDetectada]: ...

    def reconocer_lote(self, fragmentos: list[Fragmento]) -> list[list[EntidadDetectada]]:
        """Implementación por defecto: un `reconocer` por fragmento. Una
        implementación con GPU la sobreescribe para procesar el lote en una
        sola pasada por el modelo (ver `GLiNERReconocedor.reconocer_lote`) —
        con un solo chunk a la vez la GPU queda subutilizada."""
        return [self.reconocer(f) for f in fragmentos]


class ExtractorRelaciones(ABC):
    """RE (paso 2). Recibe las entidades ya detectadas en un chunk y produce
    tripletas candidatas. Debe ser heurística/basada en patrones o
    dependencias sintácticas (PDF §7.2) — nunca un LLM generativo (CLAUDE.md §5)."""

    @abstractmethod
    def extraer(
        self, fragmento: Fragmento, entidades: list[EntidadDetectada]
    ) -> list[RelacionDetectada]: ...
