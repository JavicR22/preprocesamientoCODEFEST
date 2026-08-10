"""`ConstructorGrafo` -- construcción e integración del grafo (Sección 7.2,
paso 3): acumula entidades y relaciones detectadas chunk a chunk en un
`networkx.MultiDiGraph` y lo exporta a GraphML (formato pedido por el PDF,
§1.4: "grafo.graphml, exportable directamente desde NetworkX"). Ver
docs/07_grafo_conocimiento.md §4.

Se usa `MultiDiGraph` (no `DiGraph`) porque dos entidades pueden estar unidas
por más de un tipo de relación a la vez (p.ej. un par puede tener tanto
DESARROLLA en un chunk como RELACIONADO_CON en otro) — cada tripleta
`(sujeto, predicado, objeto)` distinta del PDF (§7.1, ecuación 2) es una
arista propia, no se pisan entre sí.

Los nodos se deduplican por `(tipo, texto normalizado)` — dos menciones de
"Grupos Armados Organizados" y "grupos armados organizados" colapsan al mismo
nodo (ver `normalizacion.py`). No hay resolución de entidades más allá de
esto (sin alias/sinónimos, p.ej. "GAO" no se fusiona automáticamente con
"Grupos Armados Organizados") — deliberado: es NER + heurísticas, no un
sistema de entity linking, y el PDF no lo exige.
"""
from __future__ import annotations

import logging
from pathlib import Path

import networkx as nx

from preprocessing.grafo.normalizacion import normalizar_texto_entidad
from preprocessing.models import EntidadDetectada, RelacionDetectada

logger = logging.getLogger(__name__)

MAX_MENCIONES_POR_NODO = 20
MAX_DOCS_POR_NODO = 100
MAX_EVIDENCIA_POR_ARISTA = 50


def _id_nodo(tipo: str, texto_normalizado: str) -> str:
    return f"{tipo}::{texto_normalizado}"


def _serializar(valores: set[str], cap: int) -> str:
    ordenados = sorted(valores)
    visibles = ordenados[:cap]
    resto = len(ordenados) - len(visibles)
    cadena = ";".join(visibles)
    if resto > 0:
        cadena += f";...(+{resto} más)"
    return cadena


def _deserializar(cadena: str) -> set[str]:
    if not cadena:
        return set()
    return {p for p in cadena.split(";") if p and not p.startswith("...(+")}


def _deserializar_fenomenos(cadena: str) -> set[int]:
    if not cadena:
        return set()
    return {int(f) for f in cadena.split(",") if f}


class ConstructorGrafo:
    def __init__(
        self,
        max_menciones_por_nodo: int = MAX_MENCIONES_POR_NODO,
        max_docs_por_nodo: int = MAX_DOCS_POR_NODO,
        max_evidencia_por_arista: int = MAX_EVIDENCIA_POR_ARISTA,
    ) -> None:
        self.grafo = nx.MultiDiGraph()
        self._max_menciones = max_menciones_por_nodo
        self._max_docs = max_docs_por_nodo
        self._max_evidencia = max_evidencia_por_arista

    def agregar_entidad(self, entidad: EntidadDetectada) -> str:
        clave = normalizar_texto_entidad(entidad.texto)
        nodo_id = _id_nodo(entidad.tipo, clave)

        if nodo_id not in self.grafo:
            self.grafo.add_node(
                nodo_id,
                tipo=entidad.tipo,
                texto=entidad.texto,
                menciones={entidad.texto},
                fenomenos={entidad.fenomeno},
                docs={entidad.doc_id},
                num_menciones=1,
            )
        else:
            nodo = self.grafo.nodes[nodo_id]
            nodo["menciones"].add(entidad.texto)
            nodo["fenomenos"].add(entidad.fenomeno)
            nodo["docs"].add(entidad.doc_id)
            nodo["num_menciones"] += 1

        return nodo_id

    def agregar_relacion(self, relacion: RelacionDetectada) -> None:
        u = _id_nodo(relacion.tipo_sujeto, relacion.sujeto)
        v = _id_nodo(relacion.tipo_objeto, relacion.objeto)
        for nodo_id, tipo, texto in ((u, relacion.tipo_sujeto, relacion.sujeto), (v, relacion.tipo_objeto, relacion.objeto)):
            if nodo_id not in self.grafo:
                # Nodo sin mención previa vía agregar_entidad (uso aislado,
                # p.ej. en tests) -- se crea con el texto normalizado como
                # única superficie conocida.
                self.grafo.add_node(
                    nodo_id, tipo=tipo, texto=texto, menciones={texto},
                    fenomenos={relacion.fenomeno}, docs={relacion.doc_id}, num_menciones=1,
                )

        if self.grafo.has_edge(u, v, key=relacion.predicado):
            arista = self.grafo.edges[u, v, relacion.predicado]
            arista["peso"] += 1
            arista["chunk_ids"].add(relacion.chunk_id)
            arista["doc_ids"].add(relacion.doc_id)
            arista["fenomenos"].add(relacion.fenomeno)
        else:
            self.grafo.add_edge(
                u,
                v,
                key=relacion.predicado,
                predicado=relacion.predicado,
                peso=1,
                chunk_ids={relacion.chunk_id},
                doc_ids={relacion.doc_id},
                fenomenos={relacion.fenomeno},
            )

    @classmethod
    def cargar_desde_graphml(cls, ruta: Path, **kwargs) -> "ConstructorGrafo":
        """Reconstruye un `ConstructorGrafo` a partir de un `grafo.graphml`
        exportado antes (checkpoint de una corrida larga interrumpida, ver
        `GrafoPipeline.ejecutar` §punto de control). Los `set` aplanados a
        `str` por `exportar_graphml` se vuelven a inflar; las entradas
        recortadas por los topes (`...(+N más)`) se descartan -- se pierde
        el detalle exacto de esa cola, no el conteo (`peso`/`num_menciones`
        se guardan aparte y no dependen del tamaño del set)."""
        constructor = cls(**kwargs)
        # `force_multigraph`: sin aristas paralelas en el archivo, read_graphml
        # devuelve un DiGraph simple por defecto. `edge_key_type=str`: las
        # claves de arista son el predicado (p.ej. "DESARROLLA"), no un
        # entero -- el default de read_graphml intentaría castear a int y
        # fallaría.
        grafo_leido = nx.read_graphml(ruta, force_multigraph=True, edge_key_type=str)

        for nodo_id, datos in grafo_leido.nodes(data=True):
            constructor.grafo.add_node(
                nodo_id,
                tipo=datos["tipo"],
                texto=datos["texto"],
                menciones=_deserializar(datos.get("menciones", "")) or {datos["texto"]},
                fenomenos=_deserializar_fenomenos(datos.get("fenomenos", "")),
                docs=_deserializar(datos.get("docs", "")),
                num_menciones=int(datos.get("num_menciones", 1)),
            )
        for u, v, key, datos in grafo_leido.edges(keys=True, data=True):
            constructor.grafo.add_edge(
                u,
                v,
                key=key,
                predicado=datos["predicado"],
                peso=int(datos.get("peso", 1)),
                chunk_ids=_deserializar(datos.get("chunk_ids", "")),
                doc_ids=_deserializar(datos.get("doc_ids", "")),
                fenomenos=_deserializar_fenomenos(datos.get("fenomenos", "")),
            )

        logger.info(
            "Grafo recargado desde %s (%d nodos, %d aristas) para reanudar",
            ruta,
            constructor.grafo.number_of_nodes(),
            constructor.grafo.number_of_edges(),
        )
        return constructor

    def resumen(self) -> dict:
        tipos = {}
        for _, datos in self.grafo.nodes(data=True):
            tipos[datos["tipo"]] = tipos.get(datos["tipo"], 0) + 1
        return {
            "num_nodos": self.grafo.number_of_nodes(),
            "num_aristas": self.grafo.number_of_edges(),
            "nodos_por_tipo": tipos,
        }

    def exportar_graphml(self, ruta: Path) -> None:
        """GraphML no admite atributos `set`/`int` de Python arbitrarios sin
        conflictos de tipo entre nodos -- se serializa a una copia con
        atributos aplanados a `str` justo antes de escribir, para no cargar
        el grafo en memoria dos veces con estructuras mutables compartidas."""
        ruta = Path(ruta)
        ruta.parent.mkdir(parents=True, exist_ok=True)

        exportable = nx.MultiDiGraph()
        for nodo_id, datos in self.grafo.nodes(data=True):
            exportable.add_node(
                nodo_id,
                tipo=datos["tipo"],
                texto=datos["texto"],
                menciones=_serializar(datos["menciones"], self._max_menciones),
                fenomenos=",".join(str(f) for f in sorted(datos["fenomenos"])),
                docs=_serializar(datos["docs"], self._max_docs),
                num_menciones=datos["num_menciones"],
            )
        for u, v, key, datos in self.grafo.edges(keys=True, data=True):
            exportable.add_edge(
                u,
                v,
                key=key,
                predicado=datos["predicado"],
                peso=datos["peso"],
                chunk_ids=_serializar(datos["chunk_ids"], self._max_evidencia),
                doc_ids=_serializar(datos["doc_ids"], self._max_evidencia),
                fenomenos=",".join(str(f) for f in sorted(datos["fenomenos"])),
            )

        ruta_temporal = ruta.with_suffix(ruta.suffix + ".tmp")
        nx.write_graphml(exportable, ruta_temporal)
        ruta_temporal.replace(ruta)
        logger.info(
            "Grafo exportado a %s (%d nodos, %d aristas)",
            ruta,
            exportable.number_of_nodes(),
            exportable.number_of_edges(),
        )
