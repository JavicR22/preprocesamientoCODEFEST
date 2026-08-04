"""Smoke test de integración (docs/05_configuracion_y_cli.md §6): corre el
pipeline completo sobre fixtures y verifica manifest + salidas coherentes."""
from __future__ import annotations

import shutil
from pathlib import Path

import openpyxl
import pytest
import yaml

from preprocessing.config import Config
from preprocessing.extractors.factory import construir_factory_por_defecto
from preprocessing.ocr.router import construir_router_desde_config
from preprocessing.pipeline import EscritorManifest, Pipeline, cargar_doc_ids_completados, resumir_manifest
from preprocessing.registry import DocumentRegistry

pytestmark = pytest.mark.slow

FIXTURES = Path(__file__).parent / "fixtures"


def _construir_config(tmp_path: Path) -> Config:
    raiz_datos = tmp_path / "datos_adl"
    raiz_datos.mkdir()
    shutil.copy(FIXTURES / "nativo.pdf", raiz_datos / "nativo.pdf")
    shutil.copy(FIXTURES / "articulo.json", raiz_datos / "articulo.json")
    shutil.copy(FIXTURES / "texto.txt", raiz_datos / "texto.txt")

    libro = openpyxl.Workbook()
    hoja = libro.active
    hoja.title = "Inventario de Archivos"
    hoja.append(
        ["Fenómeno", "Observatorio", "Código Observatorio", "DOC_ID", "Nombre estandarizado", "Carpeta", "Tipo"]
    )
    hoja.append(["F1", "ObsPrueba", "TEST", "F1-TEST-001", "nativo.pdf", "", "PDF"])
    hoja.append(["F1", "ObsPrueba", "TEST", "F1-TEST-002", "articulo.json", "", "JSON"])
    hoja.append(["F2", "ObsPrueba", "TEST", "F2-TEST-003", "texto.txt", "", "Texto"])
    ruta_xlsx = tmp_path / "inventario.xlsx"
    libro.save(ruta_xlsx)

    config_dict = {
        "corpus": {
            "ruta_inventario_xlsx": str(ruta_xlsx),
            "ruta_raiz_datos": str(raiz_datos),
            "ruta_salida": str(tmp_path / "data"),
        },
        "ejecucion": {"num_workers": 1, "reanudar": True, "log_level": "WARNING"},
    }
    ruta_config = tmp_path / "config.yaml"
    ruta_config.write_text(yaml.safe_dump(config_dict), encoding="utf-8")
    return Config.desde_yaml(ruta_config)


def _construir_pipeline(config: Config) -> tuple[Pipeline, DocumentRegistry]:
    registry = DocumentRegistry(config.corpus.ruta_inventario_xlsx, config.corpus.ruta_raiz_datos)
    registry.cargar()
    router = construir_router_desde_config(config.ocr)
    factory = construir_factory_por_defecto(config, registry, router)
    escritor = EscritorManifest(config.ruta_manifest)
    return Pipeline(config, registry, factory, escritor), registry


def test_pipeline_smoke(tmp_path):
    config = _construir_config(tmp_path)
    pipeline, registry = _construir_pipeline(config)

    pipeline.procesar(list(registry.listar_todos()))

    assert config.ruta_manifest.exists()
    resumen = resumir_manifest(config.ruta_manifest)
    assert resumen["total"] == 3
    assert resumen["por_estado"]["ok"] == 3

    for doc_id in ("F1-TEST-001", "F1-TEST-002", "F2-TEST-003"):
        ruta_salida = config.ruta_corpus_procesado / f"{doc_id}.json"
        assert ruta_salida.exists()
        assert ruta_salida.read_text(encoding="utf-8").strip()


def test_pipeline_es_reanudable(tmp_path):
    config = _construir_config(tmp_path)
    pipeline, registry = _construir_pipeline(config)
    registros = list(registry.listar_todos())

    pipeline.procesar(registros)
    completados_primera_corrida = cargar_doc_ids_completados(config.ruta_manifest)
    assert len(completados_primera_corrida) == 3

    # Segunda corrida sobre el mismo manifest: no debe reprocesar ni duplicar líneas.
    pipeline.procesar(registros)
    with open(config.ruta_manifest, encoding="utf-8") as f:
        lineas = f.readlines()
    assert len(lineas) == 3
