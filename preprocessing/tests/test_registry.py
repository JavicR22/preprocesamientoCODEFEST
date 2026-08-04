from __future__ import annotations

from pathlib import Path

import openpyxl
import pytest

from preprocessing.registry import DocumentRegistry, InventarioInvalidoError

_ENCABEZADO = [
    "Fenómeno",
    "Observatorio",
    "Código Observatorio",
    "DOC_ID",
    "Nombre estandarizado",
    "Carpeta",
    "Tipo",
]


def _escribir_inventario(ruta_xlsx: Path, filas: list[tuple]) -> None:
    libro = openpyxl.Workbook()
    hoja = libro.active
    hoja.title = "Inventario de Archivos"
    hoja.append(_ENCABEZADO)
    for fila in filas:
        hoja.append(list(fila))
    libro.save(ruta_xlsx)


@pytest.fixture()
def corpus_de_prueba(tmp_path: Path) -> tuple[Path, Path]:
    raiz_corpus = tmp_path / "datos_adl"
    (raiz_corpus / "obs").mkdir(parents=True)
    (raiz_corpus / "obs" / "ok1.txt").write_text("contenido", encoding="utf-8")
    (raiz_corpus / "obs" / "vacio.txt").write_bytes(b"")
    (raiz_corpus / "obs" / "no_listado.txt").write_text("no está en el inventario", encoding="utf-8")

    ruta_xlsx = tmp_path / "inventario.xlsx"
    _escribir_inventario(
        ruta_xlsx,
        [
            ("F1", "ObsPrueba", "TEST", "F1-TEST-001", "ok1.txt", "obs", "Texto"),
            ("F1", "ObsPrueba", "TEST", "F1-TEST-002", "faltante.txt", "obs", "Texto"),
            ("F2", "ObsPrueba", "TEST", "F2-TEST-003", "vacio.txt", "obs", "Texto"),
        ],
    )
    return ruta_xlsx, raiz_corpus


class TestDocumentRegistry:
    def test_carga_y_lista_todos(self, corpus_de_prueba):
        ruta_xlsx, raiz_corpus = corpus_de_prueba
        registry = DocumentRegistry(ruta_xlsx, raiz_corpus)
        registry.cargar()
        assert len(list(registry.listar_todos())) == 3

    def test_resolver_por_doc_id(self, corpus_de_prueba):
        ruta_xlsx, raiz_corpus = corpus_de_prueba
        registry = DocumentRegistry(ruta_xlsx, raiz_corpus)
        registry.cargar()
        registro = registry.resolver_por_doc_id("F1-TEST-001")
        assert registro is not None
        assert registro.nombre_estandarizado == "ok1.txt"
        assert registro.fenomeno_numero == 1
        assert registry.resolver_por_doc_id("NO-EXISTE") is None

    def test_resolver_ruta_absoluta(self, corpus_de_prueba):
        ruta_xlsx, raiz_corpus = corpus_de_prueba
        registry = DocumentRegistry(ruta_xlsx, raiz_corpus)
        registry.cargar()
        registro = registry.resolver_por_doc_id("F1-TEST-001")
        assert registry.resolver_ruta_absoluta(registro) == raiz_corpus / "obs" / "ok1.txt"

    def test_listar_por_fenomeno(self, corpus_de_prueba):
        ruta_xlsx, raiz_corpus = corpus_de_prueba
        registry = DocumentRegistry(ruta_xlsx, raiz_corpus)
        registry.cargar()
        f2 = list(registry.listar_por_fenomeno("F2"))
        assert len(f2) == 1
        assert f2[0].doc_id == "F2-TEST-003"

    def test_reconciliacion_completa(self, corpus_de_prueba):
        ruta_xlsx, raiz_corpus = corpus_de_prueba
        registry = DocumentRegistry(ruta_xlsx, raiz_corpus)
        registry.cargar()
        estados, no_inventariados = registry.reconciliar()

        por_doc_id = {e.doc_id: e for e in estados}
        assert por_doc_id["F1-TEST-001"].estado == "ok"
        assert por_doc_id["F1-TEST-002"].estado == "archivo_faltante"
        assert por_doc_id["F2-TEST-003"].estado == "archivo_corrupto"

        rutas_no_inventariadas = {p.name for p in no_inventariados}
        assert "no_listado.txt" in rutas_no_inventariadas
        assert "ok1.txt" not in rutas_no_inventariadas

    def test_doc_id_duplicado_falla_al_cargar(self, tmp_path):
        ruta_xlsx = tmp_path / "inventario_dup.xlsx"
        _escribir_inventario(
            ruta_xlsx,
            [
                ("F1", "Obs", "TEST", "F1-TEST-001", "a.txt", "obs", "Texto"),
                ("F1", "Obs", "TEST", "F1-TEST-001", "b.txt", "obs", "Texto"),
            ],
        )
        registry = DocumentRegistry(ruta_xlsx, tmp_path)
        with pytest.raises(InventarioInvalidoError):
            registry.cargar()
