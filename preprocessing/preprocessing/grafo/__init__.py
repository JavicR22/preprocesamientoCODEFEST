"""Grafo de conocimiento -- Sección 7 del reto (componente bonus). Ver
docs/07_grafo_conocimiento.md."""
from __future__ import annotations

from preprocessing.grafo.base import ExtractorRelaciones, ReconocedorEntidades
from preprocessing.grafo.grafo import ConstructorGrafo
from preprocessing.grafo.ner import MODELO_POR_DEFECTO, UMBRAL_CONFIANZA_POR_DEFECTO, GLiNERReconocedor
from preprocessing.grafo.pipeline import GrafoPipeline
from preprocessing.grafo.relaciones import PREDICADO_GENERICO, RelacionesPorPatrones
from preprocessing.grafo.taxonomia import TAXONOMIA_POR_DEFECTO, TipoEntidad

__all__ = [
    "ReconocedorEntidades",
    "ExtractorRelaciones",
    "ConstructorGrafo",
    "GLiNERReconocedor",
    "MODELO_POR_DEFECTO",
    "UMBRAL_CONFIANZA_POR_DEFECTO",
    "GrafoPipeline",
    "RelacionesPorPatrones",
    "PREDICADO_GENERICO",
    "TAXONOMIA_POR_DEFECTO",
    "TipoEntidad",
]


def construir_pipeline_de_grafo(
    modelo_ner: str = MODELO_POR_DEFECTO,
    umbral_confianza: float = UMBRAL_CONFIANZA_POR_DEFECTO,
    device: str = "cpu",
    tamano_lote: int = 8,
) -> GrafoPipeline:
    reconocedor = GLiNERReconocedor(
        modelo=modelo_ner, umbral_confianza=umbral_confianza, device=device, tamano_lote=tamano_lote
    )
    extractor_relaciones = RelacionesPorPatrones()
    return GrafoPipeline(reconocedor, extractor_relaciones)
