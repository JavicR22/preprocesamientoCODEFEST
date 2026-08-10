"""Prueba el modelo GLiNER REAL (docs/07_grafo_conocimiento.md #2).

Marcada `slow`: descarga (y luego cachea localmente) los pesos del modelo
desde HuggingFace en la primera corrida, y requiere el extra `grafo`
(`pip install -e .[grafo]`). La lógica de construcción del grafo y de
extracción de relaciones se prueba aparte, sin red ni GPU, con un
reconocedor falso (test_grafo_pipeline.py, test_grafo_construccion.py).
"""
from __future__ import annotations

import pytest

from preprocessing.grafo.ner import GLiNERReconocedor
from preprocessing.models import Fragmento

pytestmark = pytest.mark.slow


def _fragmento(texto: str) -> Fragmento:
    return Fragmento(
        doc_id="F1-TEST-001", chunk_id="F1-TEST-001-chunk-000", fuente="archivo.pdf",
        formato="pdf", fenomeno=1, posicion=0, num_tokens=len(texto.split()), texto=texto,
    )


def test_reconoce_pais_en_espanol():
    fragmento = _fragmento(
        "Estados Unidos y China compiten por el desarrollo de inteligencia artificial militar."
    )
    entidades = GLiNERReconocedor().reconocer(fragmento)

    tipos_texto = {(e.tipo, e.texto.lower()) for e in entidades}
    assert any(tipo == "PAIS" for tipo, _ in tipos_texto)
    for e in entidades:
        assert 0.0 <= e.confianza <= 1.0
        assert e.chunk_id == fragmento.chunk_id
        assert e.doc_id == fragmento.doc_id
        assert e.fenomeno == fragmento.fenomeno


def test_texto_vacio_no_produce_entidades():
    assert GLiNERReconocedor().reconocer(_fragmento("")) == []
    assert GLiNERReconocedor().reconocer(_fragmento("   ")) == []
