"""Verificación de la corrección de segmentación en árabe (docs/06_chunking.md
#3) contra documentos árabes REALES del corpus procesado.

Antes del fix de `chunking/sentence_splitter.py`, `_RE_LIMITE_LATINO` exigía
una letra latina mayúscula tras el signo de puntuación para reconocer un
límite de oración -- el árabe no tiene mayúsculas, así que un documento árabe
completo quedaba como una única "oración" gigante, muy por encima de
`max_tokens_chunk`, y el chunker lo emitía entero como huérfano (docs/06 #3)
en vez de fragmentarlo en oraciones reales.

Marcado `slow`: usa el tokenizador real de BAAI/bge-m3 (red la primera vez,
luego cacheado) y lee `data/corpus_procesado/*.json` -- se salta si ese
directorio no existe (p.ej. checkout limpio sin correr el pipeline 2.1-2.3
todavía).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from preprocessing.chunking import ContadorTokens, EstrategiaHibrida
from preprocessing.models import DocumentoLimpio

pytestmark = pytest.mark.slow

_RUTA_CORPUS = Path(__file__).resolve().parents[1] / "data" / "corpus_procesado"
_MAX_TOKENS_CHUNK = 400
_MIN_TOKENS_CHUNK = 100


def _documentos_arabes() -> list[DocumentoLimpio]:
    documentos = []
    for ruta in sorted(_RUTA_CORPUS.glob("*.json")):
        with open(ruta, encoding="utf-8") as f:
            datos = json.load(f)
        if datos.get("idioma_predominante") != "ar":
            continue
        documentos.append(
            DocumentoLimpio(
                doc_id=datos["doc_id"],
                fuente=datos["fuente"],
                fenomeno=datos["fenomeno"],
                formato=datos["formato"],
                idioma_predominante="ar",
                texto_completo=datos.get("texto_completo", ""),
            )
        )
    return documentos


@pytest.mark.skipif(not _RUTA_CORPUS.exists(), reason="corpus_procesado no disponible en este checkout")
def test_distribucion_num_tokens_chunks_arabes_reales():
    documentos = _documentos_arabes()
    assert documentos, "se esperaba al menos un documento con idioma_predominante == 'ar' en el corpus"

    estrategia = EstrategiaHibrida(
        contador_tokens=ContadorTokens(),
        max_tokens_chunk=_MAX_TOKENS_CHUNK,
        min_tokens_chunk=_MIN_TOKENS_CHUNK,
    )

    todos_los_chunks: list[tuple[str, int]] = []  # (doc_id, num_tokens)
    huerfanos_totales = 0

    for documento in documentos:
        fragmentos = estrategia.fragmentar(documento)
        huerfanos_totales += estrategia.oraciones_huerfanas_ultima_corrida
        assert len(fragmentos) > 1, (
            f"{documento.doc_id}: se esperaba más de un chunk para un documento de "
            f"{len(documento.texto_completo)} caracteres -- si sale 1, la segmentación "
            f"de oraciones en árabe probablemente volvió a colapsar en una sola unidad"
        )
        for fragmento in fragmentos:
            todos_los_chunks.append((documento.doc_id, fragmento.num_tokens))

    valores = sorted(n for _, n in todos_los_chunks)
    fuera_de_rango = [(doc_id, n) for doc_id, n in todos_los_chunks if n > _MAX_TOKENS_CHUNK]

    print(f"\nDocumentos árabes analizados: {len(documentos)}")
    print(f"Chunks totales: {len(valores)}")
    print(f"num_tokens -- min: {valores[0]}, max: {valores[-1]}, "
          f"promedio: {sum(valores) / len(valores):.1f}")
    print(f"Chunks por encima de max_tokens_chunk={_MAX_TOKENS_CHUNK}: {len(fuera_de_rango)} "
          f"(oraciones huérfanas registradas: {huerfanos_totales})")
    for doc_id, n in fuera_de_rango:
        print(f"  - {doc_id}: {n} tokens (excepción justificada: oración única más larga que el límite)")

    # Todo chunk que exceda el límite debe corresponder a una oración huérfana
    # documentada (S3.3: nunca se corta una oración a la mitad) -- no a que la
    # segmentación haya vuelto a fallar en detectar límites de oración árabes.
    assert len(fuera_de_rango) <= huerfanos_totales
