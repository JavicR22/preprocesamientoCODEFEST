"""Test de `GrafoPipeline.ejecutar` de punta a punta: lee `chunks_F{n}.jsonl`
(fixtures simuladas) y escribe `grafo.graphml` + `grafo_manifest.jsonl`. Usa
un `ReconocedorEntidades` falso para no depender de GLiNER/red (ese se prueba
aparte, marcado `slow`, en test_grafo_ner_gliner.py), igual que
test_chunking_pipeline.py con `_ContadorTokensFalso`.
"""
from __future__ import annotations

import json
from pathlib import Path

import networkx as nx

from preprocessing.grafo.base import ReconocedorEntidades
from preprocessing.grafo.grafo import ConstructorGrafo
from preprocessing.grafo.pipeline import GrafoPipeline
from preprocessing.grafo.relaciones import RelacionesPorPatrones
from preprocessing.models import EntidadDetectada, Fragmento


class _ReconocedorFalso(ReconocedorEntidades):
    """Reconoce cualquier palabra capitalizada como PAIS -- suficiente para
    probar el cableado del pipeline sin cargar un modelo real."""

    def reconocer(self, fragmento: Fragmento) -> list[EntidadDetectada]:
        entidades = []
        for palabra in fragmento.texto.replace(".", " ").replace(",", " ").split():
            if palabra[:1].isupper() and len(palabra) > 2:
                inicio = fragmento.texto.index(palabra)
                entidades.append(
                    EntidadDetectada(
                        texto=palabra, tipo="PAIS", inicio=inicio, fin=inicio + len(palabra),
                        confianza=0.99, chunk_id=fragmento.chunk_id, doc_id=fragmento.doc_id,
                        fenomeno=fragmento.fenomeno,
                    )
                )
        return entidades


def _escribir_chunks(ruta: Path, chunks: list[dict]) -> None:
    with open(ruta, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")


def _chunk(doc_id: str, chunk_id: str, texto: str, fenomeno: int = 1) -> dict:
    return {
        "doc_id": doc_id, "chunk_id": chunk_id, "fuente": f"{doc_id}.pdf", "formato": "pdf",
        "fenomeno": fenomeno, "posicion": 0, "num_tokens": len(texto.split()), "texto": texto, "idioma": "es",
    }


def test_pipeline_produce_grafo_y_manifest(tmp_path):
    ruta_chunks_f1 = tmp_path / "chunks_F1.jsonl"
    _escribir_chunks(
        ruta_chunks_f1,
        [
            _chunk("F1-TEST-001", "F1-TEST-001-chunk-000", "Colombia coopera con Brasil en defensa."),
            _chunk("F1-TEST-002", "F1-TEST-002-chunk-000", "Estados Unidos desarrolla nueva tecnología militar."),
        ],
    )

    pipeline = GrafoPipeline(_ReconocedorFalso(), RelacionesPorPatrones(), ConstructorGrafo())
    ruta_grafo = tmp_path / "grafo" / "grafo.graphml"
    ruta_manifest = tmp_path / "grafo_manifest.jsonl"

    resumen = pipeline.ejecutar([ruta_chunks_f1], ruta_grafo, ruta_manifest)

    assert resumen["chunks_procesados"] == 2
    assert resumen["errores"] == 0
    assert resumen["entidades_detectadas"] >= 2
    assert ruta_grafo.exists()

    lineas = ruta_manifest.read_text(encoding="utf-8").strip().splitlines()
    assert len(lineas) == 2
    assert all(json.loads(l)["estado"] == "ok" for l in lineas)

    grafo_leido = nx.read_graphml(ruta_grafo)
    assert grafo_leido.number_of_nodes() >= 2


def test_pipeline_combina_varios_fenomenos_en_un_solo_grafo(tmp_path):
    ruta_f1 = tmp_path / "chunks_F1.jsonl"
    ruta_f3 = tmp_path / "chunks_F3.jsonl"
    _escribir_chunks(ruta_f1, [_chunk("F1-TEST-001", "F1-TEST-001-chunk-000", "Colombia invierte en tecnología.", fenomeno=1)])
    _escribir_chunks(ruta_f3, [_chunk("F3-TEST-001", "F3-TEST-001-chunk-000", "Colombia enfrenta grupos armados.", fenomeno=3)])

    pipeline = GrafoPipeline(_ReconocedorFalso(), RelacionesPorPatrones(), ConstructorGrafo())
    ruta_grafo = tmp_path / "grafo" / "grafo.graphml"
    ruta_manifest = tmp_path / "grafo_manifest.jsonl"

    pipeline.ejecutar([ruta_f1, ruta_f3], ruta_grafo, ruta_manifest)

    grafo_leido = nx.read_graphml(ruta_grafo)
    fenomenos_colombia = grafo_leido.nodes["PAIS::colombia"]["fenomenos"]
    assert fenomenos_colombia == "1,3"


def test_pipeline_aisla_error_de_un_chunk_sin_tumbar_la_corrida(tmp_path):
    class _ReconocedorQueFalla(ReconocedorEntidades):
        def reconocer(self, fragmento: Fragmento) -> list[EntidadDetectada]:
            if fragmento.chunk_id == "F1-TEST-002-chunk-000":
                raise RuntimeError("fallo simulado")
            return []

    ruta_chunks = tmp_path / "chunks_F1.jsonl"
    _escribir_chunks(
        ruta_chunks,
        [
            _chunk("F1-TEST-001", "F1-TEST-001-chunk-000", "Texto normal."),
            _chunk("F1-TEST-002", "F1-TEST-002-chunk-000", "Texto que falla."),
        ],
    )

    pipeline = GrafoPipeline(_ReconocedorQueFalla(), RelacionesPorPatrones(), ConstructorGrafo())
    resumen = pipeline.ejecutar(
        [ruta_chunks], tmp_path / "grafo" / "grafo.graphml", tmp_path / "grafo_manifest.jsonl"
    )

    assert resumen["errores"] == 1
    assert resumen["chunks_procesados"] == 1


class _ReconocedorPorLotes(ReconocedorEntidades):
    """Solo implementa `reconocer_lote` (nunca `reconocer` de a uno) para
    verificar que GrafoPipeline efectivamente lo usa cuando el reconocedor
    expone `tamano_lote`, en vez de caer siempre al camino secuencial."""

    tamano_lote = 3

    def __init__(self):
        self.llamadas_a_lote: list[int] = []

    def reconocer(self, fragmento: Fragmento) -> list[EntidadDetectada]:
        raise AssertionError("no debería llamarse reconocer() de a uno cuando hay reconocer_lote")

    def reconocer_lote(self, fragmentos: list[Fragmento]) -> list[list[EntidadDetectada]]:
        self.llamadas_a_lote.append(len(fragmentos))
        return [[] for _ in fragmentos]


def test_usa_reconocer_lote_cuando_el_reconocedor_lo_expone(tmp_path):
    ruta_chunks = tmp_path / "chunks_F1.jsonl"
    _escribir_chunks(
        ruta_chunks,
        [_chunk(f"F1-TEST-{i:03d}", f"F1-TEST-{i:03d}-chunk-000", "texto sin entidades") for i in range(7)],
    )

    reconocedor = _ReconocedorPorLotes()
    pipeline = GrafoPipeline(reconocedor, RelacionesPorPatrones(), ConstructorGrafo())
    resumen = pipeline.ejecutar(
        [ruta_chunks], tmp_path / "grafo" / "grafo.graphml", tmp_path / "grafo_manifest.jsonl"
    )

    assert resumen["chunks_procesados"] == 7
    # tamano_lote=3 sobre 7 chunks -> lotes de 3, 3, 1
    assert reconocedor.llamadas_a_lote == [3, 3, 1]


def test_si_falla_el_lote_completo_reintenta_uno_por_uno(tmp_path):
    class _ReconocedorQueFallaEnLote(ReconocedorEntidades):
        tamano_lote = 4

        def reconocer(self, fragmento: Fragmento) -> list[EntidadDetectada]:
            if fragmento.chunk_id == "F1-TEST-002-chunk-000":
                raise RuntimeError("chunk problemático")
            return []

        def reconocer_lote(self, fragmentos: list[Fragmento]) -> list[list[EntidadDetectada]]:
            raise RuntimeError("fallo de lote simulado (p.ej. OOM de GPU)")

    ruta_chunks = tmp_path / "chunks_F1.jsonl"
    _escribir_chunks(
        ruta_chunks,
        [_chunk(f"F1-TEST-{i:03d}", f"F1-TEST-{i:03d}-chunk-000", "texto") for i in range(4)],
    )

    pipeline = GrafoPipeline(_ReconocedorQueFallaEnLote(), RelacionesPorPatrones(), ConstructorGrafo())
    resumen = pipeline.ejecutar(
        [ruta_chunks], tmp_path / "grafo" / "grafo.graphml", tmp_path / "grafo_manifest.jsonl"
    )

    # Un fallo de lote no tumba a los otros 3 chunks del mismo lote.
    assert resumen["errores"] == 1
    assert resumen["chunks_procesados"] == 3


def test_limite_chunks_acota_la_corrida(tmp_path):
    ruta_chunks = tmp_path / "chunks_F1.jsonl"
    _escribir_chunks(
        ruta_chunks,
        [_chunk(f"F1-TEST-{i:03d}", f"F1-TEST-{i:03d}-chunk-000", "Colombia y Brasil.") for i in range(5)],
    )

    pipeline = GrafoPipeline(_ReconocedorFalso(), RelacionesPorPatrones(), ConstructorGrafo())
    resumen = pipeline.ejecutar(
        [ruta_chunks], tmp_path / "grafo" / "grafo.graphml", tmp_path / "grafo_manifest.jsonl", limite_chunks=2,
    )

    assert resumen["chunks_procesados"] == 2


def test_punto_de_control_exporta_el_grafo_a_mitad_de_camino(tmp_path, monkeypatch):
    ruta_chunks = tmp_path / "chunks_F1.jsonl"
    _escribir_chunks(
        ruta_chunks,
        [_chunk(f"F1-TEST-{i:03d}", f"F1-TEST-{i:03d}-chunk-000", "Colombia y Brasil.") for i in range(5)],
    )

    llamadas = []
    original = ConstructorGrafo.exportar_graphml

    def _espia(self, ruta):
        llamadas.append(1)
        return original(self, ruta)

    monkeypatch.setattr(ConstructorGrafo, "exportar_graphml", _espia)

    pipeline = GrafoPipeline(_ReconocedorFalso(), RelacionesPorPatrones(), ConstructorGrafo())
    pipeline.ejecutar(
        [ruta_chunks], tmp_path / "grafo" / "grafo.graphml", tmp_path / "grafo_manifest.jsonl",
        punto_control_cada=2,
    )

    # 5 chunks, punto de control cada 2 -> exportaciones en el chunk 2 y 4,
    # más la exportación final -> 3 llamadas.
    assert len(llamadas) == 3


def test_reanudar_omite_chunks_ya_procesados_y_conserva_el_grafo(tmp_path):
    ruta_chunks = tmp_path / "chunks_F1.jsonl"
    _escribir_chunks(
        ruta_chunks,
        [_chunk(f"F1-TEST-{i:03d}", f"F1-TEST-{i:03d}-chunk-000", f"Colombia visita Brasil {i}.") for i in range(4)],
    )
    ruta_grafo = tmp_path / "grafo" / "grafo.graphml"
    ruta_manifest = tmp_path / "grafo_manifest.jsonl"

    # Corrida "interrumpida": solo los primeros 2 chunks.
    pipeline1 = GrafoPipeline(_ReconocedorFalso(), RelacionesPorPatrones(), ConstructorGrafo())
    resumen1 = pipeline1.ejecutar([ruta_chunks], ruta_grafo, ruta_manifest, limite_chunks=2)
    assert resumen1["chunks_procesados"] == 2
    assert resumen1["chunks_omitidos_por_reanudacion"] == 0

    # "Reanudación": nueva instancia del pipeline (como sería un proceso
    # nuevo), mismo manifest/grafo, sin límite -- debe procesar solo los 2
    # que faltan.
    pipeline2 = GrafoPipeline(_ReconocedorFalso(), RelacionesPorPatrones(), ConstructorGrafo())
    resumen2 = pipeline2.ejecutar([ruta_chunks], ruta_grafo, ruta_manifest)

    assert resumen2["chunks_omitidos_por_reanudacion"] == 2
    assert resumen2["chunks_procesados"] == 2

    lineas = ruta_manifest.read_text(encoding="utf-8").strip().splitlines()
    assert len(lineas) == 4
    chunk_ids = {json.loads(l)["chunk_id"] for l in lineas}
    assert chunk_ids == {f"F1-TEST-{i:03d}-chunk-000" for i in range(4)}

    # El grafo final refleja los 4 chunks, no solo los últimos 2 procesados
    # en esta corrida -- se recargó el grafo de la corrida anterior.
    grafo_leido = nx.read_graphml(ruta_grafo)
    docs_colombia = grafo_leido.nodes["PAIS::colombia"]["docs"]
    assert docs_colombia.count(";") + 1 == 4  # los 4 doc_id, no solo 2


def test_reanudar_false_ignora_corrida_previa_y_empieza_de_cero(tmp_path):
    ruta_chunks = tmp_path / "chunks_F1.jsonl"
    _escribir_chunks(
        ruta_chunks,
        [_chunk(f"F1-TEST-{i:03d}", f"F1-TEST-{i:03d}-chunk-000", "Colombia.") for i in range(3)],
    )
    ruta_grafo = tmp_path / "grafo" / "grafo.graphml"
    ruta_manifest = tmp_path / "grafo_manifest.jsonl"

    pipeline1 = GrafoPipeline(_ReconocedorFalso(), RelacionesPorPatrones(), ConstructorGrafo())
    pipeline1.ejecutar([ruta_chunks], ruta_grafo, ruta_manifest)

    pipeline2 = GrafoPipeline(_ReconocedorFalso(), RelacionesPorPatrones(), ConstructorGrafo())
    resumen2 = pipeline2.ejecutar([ruta_chunks], ruta_grafo, ruta_manifest, reanudar=False)

    assert resumen2["chunks_omitidos_por_reanudacion"] == 0
    assert resumen2["chunks_procesados"] == 3
    # Con reanudar=False se sobreescribe el manifest, no se acumula.
    lineas = ruta_manifest.read_text(encoding="utf-8").strip().splitlines()
    assert len(lineas) == 3


def test_manifest_sin_grafo_correspondiente_se_descarta(tmp_path):
    ruta_chunks = tmp_path / "chunks_F1.jsonl"
    _escribir_chunks(ruta_chunks, [_chunk("F1-TEST-000", "F1-TEST-000-chunk-000", "Colombia.")])
    ruta_grafo = tmp_path / "grafo" / "grafo.graphml"
    ruta_manifest = tmp_path / "grafo_manifest.jsonl"

    # Manifest huérfano (p.ej. la corrida murió antes del primer punto de
    # control, así que nunca se llegó a escribir grafo.graphml).
    ruta_manifest.parent.mkdir(parents=True, exist_ok=True)
    ruta_manifest.write_text(
        json.dumps({"chunk_id": "F1-TEST-000-chunk-000", "estado": "ok"}) + "\n", encoding="utf-8"
    )
    assert not ruta_grafo.exists()

    pipeline = GrafoPipeline(_ReconocedorFalso(), RelacionesPorPatrones(), ConstructorGrafo())
    resumen = pipeline.ejecutar([ruta_chunks], ruta_grafo, ruta_manifest)

    # Se descarta el manifest huérfano y se reprocesa desde cero.
    assert resumen["chunks_omitidos_por_reanudacion"] == 0
    assert resumen["chunks_procesados"] == 1
