"""Tests de `ConstructorGrafo` (Sección 7.2, paso 3): dedup de nodos por
(tipo, texto normalizado), acumulación de evidencia en aristas, y
round-trip de exportación GraphML."""
from __future__ import annotations

import networkx as nx

from preprocessing.grafo.grafo import ConstructorGrafo
from preprocessing.models import EntidadDetectada, RelacionDetectada


def _entidad(texto: str, tipo: str, doc_id: str = "F1-TEST-001", chunk_id: str = "F1-TEST-001-chunk-000", fenomeno: int = 1) -> EntidadDetectada:
    return EntidadDetectada(
        texto=texto, tipo=tipo, inicio=0, fin=len(texto), confianza=0.9,
        chunk_id=chunk_id, doc_id=doc_id, fenomeno=fenomeno,
    )


def _relacion(sujeto: str, objeto: str, predicado: str = "RELACIONADO_CON", tipo_sujeto: str = "PAIS", tipo_objeto: str = "PAIS", doc_id: str = "F1-TEST-001", chunk_id: str = "F1-TEST-001-chunk-000", fenomeno: int = 1) -> RelacionDetectada:
    return RelacionDetectada(
        sujeto=sujeto, tipo_sujeto=tipo_sujeto, predicado=predicado, objeto=objeto,
        tipo_objeto=tipo_objeto, chunk_id=chunk_id, doc_id=doc_id, fenomeno=fenomeno,
    )


def test_dos_menciones_con_distinta_capitalizacion_colapsan_a_un_nodo():
    constructor = ConstructorGrafo()
    constructor.agregar_entidad(_entidad("Colombia", "PAIS", doc_id="D1"))
    constructor.agregar_entidad(_entidad("colombia", "PAIS", doc_id="D2"))

    assert constructor.grafo.number_of_nodes() == 1
    nodo = next(iter(constructor.grafo.nodes(data=True)))[1]
    assert nodo["num_menciones"] == 2
    assert nodo["docs"] == {"D1", "D2"}


def test_mismo_texto_distinto_tipo_no_colapsa():
    constructor = ConstructorGrafo()
    constructor.agregar_entidad(_entidad("Colombia", "PAIS"))
    constructor.agregar_entidad(_entidad("Colombia", "ORGANIZACION"))

    assert constructor.grafo.number_of_nodes() == 2


def test_relaciones_con_distinto_predicado_son_aristas_distintas():
    constructor = ConstructorGrafo()
    constructor.agregar_relacion(_relacion("china", "satelite", predicado="DESARROLLA", tipo_objeto="TECNOLOGIA"))
    constructor.agregar_relacion(_relacion("china", "satelite", predicado="RELACIONADO_CON", tipo_objeto="TECNOLOGIA"))

    assert constructor.grafo.number_of_edges() == 2


def test_relacion_repetida_acumula_peso_y_evidencia_en_vez_de_duplicar():
    constructor = ConstructorGrafo()
    constructor.agregar_relacion(_relacion("china", "satelite", predicado="DESARROLLA", tipo_objeto="TECNOLOGIA", chunk_id="c1"))
    constructor.agregar_relacion(_relacion("china", "satelite", predicado="DESARROLLA", tipo_objeto="TECNOLOGIA", chunk_id="c2"))

    assert constructor.grafo.number_of_edges() == 1
    u = "PAIS::china"
    v = "TECNOLOGIA::satelite"
    arista = constructor.grafo.edges[u, v, "DESARROLLA"]
    assert arista["peso"] == 2
    assert arista["chunk_ids"] == {"c1", "c2"}


def test_exportar_graphml_es_legible_por_networkx(tmp_path):
    constructor = ConstructorGrafo()
    constructor.agregar_entidad(_entidad("China", "PAIS"))
    constructor.agregar_entidad(_entidad("satélite antisatélite", "TECNOLOGIA"))
    constructor.agregar_relacion(
        _relacion("china", "satelite antisatelite", predicado="DESARROLLA", tipo_objeto="TECNOLOGIA")
    )

    ruta = tmp_path / "grafo.graphml"
    constructor.exportar_graphml(ruta)

    assert ruta.exists()
    grafo_leido = nx.read_graphml(ruta)
    assert grafo_leido.number_of_nodes() == 2
    assert grafo_leido.number_of_edges() == 1
    nodo_china = grafo_leido.nodes["PAIS::china"]
    assert nodo_china["texto"] == "China"
    assert nodo_china["tipo"] == "PAIS"


def test_exportar_graphml_trunca_evidencia_con_cap_bajo(tmp_path):
    constructor = ConstructorGrafo(max_docs_por_nodo=2)
    for i in range(5):
        constructor.agregar_entidad(_entidad("Colombia", "PAIS", doc_id=f"D{i}"))

    ruta = tmp_path / "grafo.graphml"
    constructor.exportar_graphml(ruta)

    grafo_leido = nx.read_graphml(ruta)
    docs_str = grafo_leido.nodes["PAIS::colombia"]["docs"]
    assert "más" in docs_str


def test_cargar_desde_graphml_reconstruye_nodos_y_aristas(tmp_path):
    original = ConstructorGrafo()
    original.agregar_entidad(_entidad("China", "PAIS", doc_id="D1"))
    original.agregar_entidad(_entidad("China", "PAIS", doc_id="D2"))
    original.agregar_relacion(
        _relacion("china", "satelite", predicado="DESARROLLA", tipo_objeto="TECNOLOGIA", chunk_id="c1")
    )
    original.agregar_relacion(
        _relacion("china", "satelite", predicado="RELACIONADO_CON", tipo_objeto="TECNOLOGIA", chunk_id="c2")
    )

    ruta = tmp_path / "grafo.graphml"
    original.exportar_graphml(ruta)

    recargado = ConstructorGrafo.cargar_desde_graphml(ruta)

    assert recargado.grafo.number_of_nodes() == 2
    assert recargado.grafo.number_of_edges() == 2  # DESARROLLA y RELACIONADO_CON son aristas distintas

    nodo_china = recargado.grafo.nodes["PAIS::china"]
    assert nodo_china["num_menciones"] == 2
    assert nodo_china["docs"] == {"D1", "D2"}
    assert nodo_china["fenomenos"] == {1}

    arista = recargado.grafo.edges["PAIS::china", "TECNOLOGIA::satelite", "DESARROLLA"]
    assert arista["peso"] == 1
    assert arista["chunk_ids"] == {"c1"}


def test_seguir_agregando_despues_de_recargar_acumula_correctamente(tmp_path):
    original = ConstructorGrafo()
    original.agregar_entidad(_entidad("China", "PAIS", doc_id="D1"))
    ruta = tmp_path / "grafo.graphml"
    original.exportar_graphml(ruta)

    recargado = ConstructorGrafo.cargar_desde_graphml(ruta)
    recargado.agregar_entidad(_entidad("China", "PAIS", doc_id="D2"))

    assert recargado.grafo.number_of_nodes() == 1
    nodo = recargado.grafo.nodes["PAIS::china"]
    assert nodo["num_menciones"] == 2
    assert nodo["docs"] == {"D1", "D2"}
