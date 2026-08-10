"""Tests de `ChunkingPipeline.ejecutar` (docs/06_chunking.md #5): lee
`corpus_procesado/*.json` (fixtures simuladas) y escribe un `chunks_F{n}.jsonl`
final por fenómeno + `chunks_manifest.jsonl`. Usa un contador de tokens falso
(cuenta palabras) para no depender de red ni del modelo real (ese se prueba
aparte, marcado `slow`, en test_tokenizer_bge_m3.py).
"""
from __future__ import annotations

import json
from pathlib import Path

from preprocessing.chunking.hybrid import EstrategiaHibrida
from preprocessing.chunking.pipeline import ChunkingPipeline


class _ContadorTokensFalso:
    def contar(self, texto: str) -> int:
        return len(texto.split())


def _escribir_documento(ruta: Path, **overrides) -> None:
    datos = {
        "doc_id": "F1-TEST-001",
        "fuente": "archivo.pdf",
        "fenomeno": 1,
        "formato": "pdf",
        "idioma_predominante": "es",
        "idiomas_detectados": {"es": 1.0},
        "paginas": [],
        "texto_completo": "Hola mundo. Esto es una prueba con suficiente texto.",
        "advertencias": [],
        "ruta_relativa": "obs/pdfs/archivo.pdf",
    }
    datos.update(overrides)
    ruta.write_text(json.dumps(datos, ensure_ascii=False), encoding="utf-8")


def _pipeline(max_tokens_chunk: int = 50, min_tokens_chunk: int = 3) -> ChunkingPipeline:
    estrategia = EstrategiaHibrida(
        _ContadorTokensFalso(), max_tokens_chunk=max_tokens_chunk, min_tokens_chunk=min_tokens_chunk
    )
    return ChunkingPipeline(estrategia)


def _rutas_chunks(tmp_path: Path) -> dict[int, Path]:
    return {n: tmp_path / "data" / f"chunks_F{n}.jsonl" for n in (1, 2, 3)}


def test_ejecutar_produce_chunks_jsonl_por_fenomeno_y_manifest(tmp_path):
    ruta_doc = tmp_path / "corpus_procesado" / "F1-TEST-001.json"
    ruta_doc.parent.mkdir(parents=True)
    _escribir_documento(ruta_doc)

    rutas_chunks = _rutas_chunks(tmp_path)
    ruta_manifest = tmp_path / "data" / "chunks_manifest.jsonl"
    resumen = _pipeline().ejecutar([ruta_doc], rutas_chunks, ruta_manifest)

    assert resumen["documentos"] == 1
    assert resumen["chunks"] == 1
    assert resumen["excluidos"] == 0
    assert resumen["errores"] == 0
    assert resumen["chunks_por_fenomeno"] == {1: 1, 2: 0, 3: 0}

    # Los 3 archivos finales se crean siempre, aunque queden vacíos.
    for n in (1, 2, 3):
        assert rutas_chunks[n].exists()
    assert ruta_manifest.exists()

    lineas_chunks_f1 = rutas_chunks[1].read_text(encoding="utf-8").strip().splitlines()
    assert len(lineas_chunks_f1) == 1
    chunk = json.loads(lineas_chunks_f1[0])
    assert chunk["doc_id"] == "F1-TEST-001"
    assert chunk["chunk_id"] == "F1-TEST-001-chunk-000"
    assert chunk["fuente"] == "archivo.pdf"
    assert chunk["formato"] == "pdf"
    assert chunk["fenomeno"] == 1
    assert chunk["posicion"] == 0
    assert chunk["num_tokens"] > 0
    assert chunk["texto"]

    assert rutas_chunks[2].read_text(encoding="utf-8") == ""
    assert rutas_chunks[3].read_text(encoding="utf-8") == ""

    lineas_manifest = ruta_manifest.read_text(encoding="utf-8").strip().splitlines()
    assert len(lineas_manifest) == 1
    entrada = json.loads(lineas_manifest[0])
    assert entrada["doc_id"] == "F1-TEST-001"
    assert entrada["estado"] == "ok"
    assert entrada["num_chunks"] == 1


def test_documento_sin_texto_completo_queda_excluido(tmp_path):
    ruta_doc = tmp_path / "corpus_procesado" / "F1-TEST-002.json"
    ruta_doc.parent.mkdir(parents=True)
    _escribir_documento(ruta_doc, doc_id="F1-TEST-002", texto_completo="")

    rutas_chunks = _rutas_chunks(tmp_path)
    ruta_manifest = tmp_path / "data" / "chunks_manifest.jsonl"
    resumen = _pipeline().ejecutar([ruta_doc], rutas_chunks, ruta_manifest)

    assert resumen == {
        "documentos": 1,
        "chunks": 0,
        "excluidos": 1,
        "errores": 0,
        "chunks_por_fenomeno": {1: 0, 2: 0, 3: 0},
    }
    entrada = json.loads(ruta_manifest.read_text(encoding="utf-8").strip())
    assert entrada["estado"] == "excluido"


def test_documento_con_json_corrupto_no_tumba_la_corrida(tmp_path):
    ruta_doc_mala = tmp_path / "corpus_procesado" / "F1-TEST-003.json"
    ruta_doc_mala.parent.mkdir(parents=True)
    ruta_doc_mala.write_text("{no es json valido", encoding="utf-8")

    ruta_doc_buena = tmp_path / "corpus_procesado" / "F1-TEST-004.json"
    _escribir_documento(ruta_doc_buena, doc_id="F1-TEST-004")

    rutas_chunks = _rutas_chunks(tmp_path)
    ruta_manifest = tmp_path / "data" / "chunks_manifest.jsonl"
    resumen = _pipeline().ejecutar([ruta_doc_mala, ruta_doc_buena], rutas_chunks, ruta_manifest)

    assert resumen["documentos"] == 2
    assert resumen["errores"] == 1
    assert resumen["chunks"] == 1

    entradas = [json.loads(linea) for linea in ruta_manifest.read_text(encoding="utf-8").strip().splitlines()]
    estados = {e["doc_id"]: e["estado"] for e in entradas}
    assert estados["F1-TEST-004"] == "ok"
    assert "error" in estados.values()


def test_documentos_de_distintos_fenomenos_se_separan_en_archivos_distintos(tmp_path):
    ruta_doc_1 = tmp_path / "corpus_procesado" / "F1-TEST-001.json"
    ruta_doc_1.parent.mkdir(parents=True)
    _escribir_documento(ruta_doc_1, doc_id="F1-TEST-001")

    ruta_doc_2 = tmp_path / "corpus_procesado" / "F2-TEST-002.json"
    _escribir_documento(ruta_doc_2, doc_id="F2-TEST-002", fenomeno=2, fuente="otro.json", formato="json")

    ruta_doc_3 = tmp_path / "corpus_procesado" / "F3-TEST-003.json"
    _escribir_documento(ruta_doc_3, doc_id="F3-TEST-003", fenomeno=3, fuente="otro2.json", formato="json")

    rutas_chunks = _rutas_chunks(tmp_path)
    ruta_manifest = tmp_path / "data" / "chunks_manifest.jsonl"
    resumen = _pipeline().ejecutar([ruta_doc_1, ruta_doc_2, ruta_doc_3], rutas_chunks, ruta_manifest)

    assert resumen["documentos"] == 3
    assert resumen["chunks_por_fenomeno"] == {1: 1, 2: 1, 3: 1}

    doc_id_f1 = json.loads(rutas_chunks[1].read_text(encoding="utf-8").strip())["doc_id"]
    doc_id_f2 = json.loads(rutas_chunks[2].read_text(encoding="utf-8").strip())["doc_id"]
    doc_id_f3 = json.loads(rutas_chunks[3].read_text(encoding="utf-8").strip())["doc_id"]
    assert doc_id_f1 == "F1-TEST-001"
    assert doc_id_f2 == "F2-TEST-002"
    assert doc_id_f3 == "F3-TEST-003"
