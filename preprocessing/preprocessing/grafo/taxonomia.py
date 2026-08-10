"""Taxonomía de entidades para el grafo de conocimiento (Sección 7.2, paso 1
del reto: "se identifican y clasifican las entidades... personas,
organizaciones, países, tecnologías, eventos, etc."). Ver
docs/07_grafo_conocimiento.md §1.

Es el "paso previo de identificación de tipos" que define qué puede ser un
nodo del grafo antes de correr el NER. Una sola taxonomía se aplica a los tres
fenómenos: un modelo NER zero-shot (GLiNER) simplemente no encuentra menciones
de un tipo que no aparece en el texto, así que no hace falta una taxonomía
distinta por fenómeno — `fenomeno` queda como atributo del nodo/tripleta para
poder filtrar después (ver grafo/grafo.py).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TipoEntidad:
    codigo: str          # etiqueta interna del grafo, p.ej. "TECNOLOGIA"
    etiqueta_gliner: str  # descripción en lenguaje natural que se pasa a GLiNER como prompt de la clase


TAXONOMIA_POR_DEFECTO: tuple[TipoEntidad, ...] = (
    TipoEntidad("PERSONA", "persona, individuo nombrado"),
    TipoEntidad("ORGANIZACION", "organización, empresa, institución, agencia gubernamental u observatorio"),
    TipoEntidad("PAIS", "país o nación"),
    TipoEntidad("UBICACION", "lugar geográfico específico: región, departamento, ciudad, corredor o zona"),
    TipoEntidad("GRUPO_ARMADO", "grupo armado ilegal, organización criminal, guerrilla o disidencia"),
    TipoEntidad("TECNOLOGIA", "tecnología, sistema de armas, arma, plataforma militar, satélite o herramienta de inteligencia artificial"),
    TipoEntidad("EVENTO", "evento, incidente, conflicto armado u operación militar puntual"),
)


def etiquetas_gliner(taxonomia: tuple[TipoEntidad, ...] = TAXONOMIA_POR_DEFECTO) -> list[str]:
    """Lista de etiquetas en el formato que espera `GLiNER.predict_entities`."""
    return [t.etiqueta_gliner for t in taxonomia]


def codigo_desde_etiqueta_gliner(
    etiqueta: str, taxonomia: tuple[TipoEntidad, ...] = TAXONOMIA_POR_DEFECTO
) -> str:
    """GLiNER devuelve la etiqueta tal como se le pasó (`etiqueta_gliner`); esto
    la traduce de vuelta al código corto que se guarda en el grafo."""
    for t in taxonomia:
        if t.etiqueta_gliner == etiqueta:
            return t.codigo
    return etiqueta.upper().replace(" ", "_")
