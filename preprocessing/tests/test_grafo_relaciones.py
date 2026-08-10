"""Tests de `RelacionesPorPatrones` (Sección 7.2, paso 2): patrón verbal
tipado vs. co-ocurrencia genérica, sobre entidades sintéticas -- no requiere
GLiNER ni red (el NER real se prueba aparte, ver test_grafo_ner_gliner.py,
marcado `slow`)."""
from __future__ import annotations

from preprocessing.grafo.relaciones import PREDICADO_GENERICO, RelacionesPorPatrones
from preprocessing.models import EntidadDetectada, Fragmento


def _fragmento(texto: str) -> Fragmento:
    return Fragmento(
        doc_id="F1-TEST-001",
        chunk_id="F1-TEST-001-chunk-000",
        fuente="archivo.pdf",
        formato="pdf",
        fenomeno=1,
        posicion=0,
        num_tokens=len(texto.split()),
        texto=texto,
    )


def _entidad(texto: str, tipo: str, inicio: int, fragmento: Fragmento) -> EntidadDetectada:
    return EntidadDetectada(
        texto=texto,
        tipo=tipo,
        inicio=inicio,
        fin=inicio + len(texto),
        confianza=0.9,
        chunk_id=fragmento.chunk_id,
        doc_id=fragmento.doc_id,
        fenomeno=fragmento.fenomeno,
    )


def test_detecta_patron_verbal_entre_dos_entidades():
    texto = "China desarrolla un nuevo sistema antisatélite en la órbita baja."
    fragmento = _fragmento(texto)
    china = _entidad("China", "PAIS", texto.index("China"), fragmento)
    sistema = _entidad("sistema antisatélite", "TECNOLOGIA", texto.index("sistema antisatélite"), fragmento)

    relaciones = RelacionesPorPatrones().extraer(fragmento, [china, sistema])

    assert len(relaciones) == 1
    r = relaciones[0]
    assert r.sujeto == "china"
    assert r.objeto == "sistema antisatelite"
    assert r.predicado == "DESARROLLA"
    assert r.chunk_id == fragmento.chunk_id
    assert r.doc_id == fragmento.doc_id
    assert r.fenomeno == fragmento.fenomeno


def test_sin_patron_verbal_cae_a_coocurrencia_generica():
    texto = "Colombia, Brasil y Perú firmaron un acuerdo regional de seguridad."
    fragmento = _fragmento(texto)
    colombia = _entidad("Colombia", "PAIS", texto.index("Colombia"), fragmento)
    brasil = _entidad("Brasil", "PAIS", texto.index("Brasil"), fragmento)

    relaciones = RelacionesPorPatrones().extraer(fragmento, [colombia, brasil])

    assert len(relaciones) == 1
    assert relaciones[0].predicado == PREDICADO_GENERICO


def test_pares_mas_alla_de_la_distancia_maxima_se_descartan():
    relleno = "palabra " * 60  # bastante más que MAX_DISTANCIA_CARACTERES
    texto = f"Colombia {relleno} Brasil"
    fragmento = _fragmento(texto)
    colombia = _entidad("Colombia", "PAIS", texto.index("Colombia"), fragmento)
    brasil = _entidad("Brasil", "PAIS", texto.index("Brasil"), fragmento)

    relaciones = RelacionesPorPatrones().extraer(fragmento, [colombia, brasil])

    assert relaciones == []


def test_menos_de_dos_entidades_no_produce_relaciones():
    texto = "Colombia firmó el acuerdo."
    fragmento = _fragmento(texto)
    colombia = _entidad("Colombia", "PAIS", texto.index("Colombia"), fragmento)

    assert RelacionesPorPatrones().extraer(fragmento, [colombia]) == []
    assert RelacionesPorPatrones().extraer(fragmento, []) == []


def test_par_repetido_no_duplica_relacion():
    texto = "Colombia y Brasil cooperan. Colombia y Brasil también comercian."
    fragmento = _fragmento(texto)
    entidades = [
        _entidad("Colombia", "PAIS", texto.index("Colombia"), fragmento),
        _entidad("Brasil", "PAIS", texto.index("Brasil"), fragmento),
        _entidad("Colombia", "PAIS", texto.rindex("Colombia"), fragmento),
        _entidad("Brasil", "PAIS", texto.rindex("Brasil"), fragmento),
    ]

    relaciones = RelacionesPorPatrones().extraer(fragmento, entidades)

    # El mismo par ordenado (sujeto, objeto, tipos) no se repite aunque las
    # dos entidades se mencionen varias veces en el chunk -- pero un mismo
    # par de entidades puede aparecer en ambos sentidos si el orden de
    # aparición se alterna en el texto (aquí: Colombia...Brasil...Colombia...
    # Brasil produce tanto "Brasil, Colombia" como "Colombia, Brasil" entre
    # menciones distintas), así que se verifica que no haya duplicados
    # exactos en vez de forzar una única dirección.
    pares = [(r.sujeto, r.objeto) for r in relaciones]
    assert len(pares) == len(set(pares))
    assert ("colombia", "brasil") in pares
