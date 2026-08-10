"""CLI (docs/05_configuracion_y_cli.md §2)."""
from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path

import typer

from preprocessing.chunking import construir_pipeline_de_chunking
from preprocessing.config import Config
from preprocessing.extractors.factory import construir_factory_por_defecto
from preprocessing.grafo import construir_pipeline_de_grafo
from preprocessing.ocr.router import construir_router_desde_config
from preprocessing.pipeline import EscritorManifest, Pipeline, resumir_manifest
from preprocessing.registry import DocumentRegistry, InventarioInvalidoError

app = typer.Typer(add_completion=False)


def _configurar_logging(nivel: str) -> None:
    logging.basicConfig(
        level=getattr(logging, nivel.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def _cargar_config(ruta_config: Path) -> Config:
    config = Config.desde_yaml(ruta_config)
    _configurar_logging(config.ejecucion.log_level)
    return config


def _cargar_registry(config: Config) -> DocumentRegistry:
    registry = DocumentRegistry(config.corpus.ruta_inventario_xlsx, config.corpus.ruta_raiz_datos)
    registry.cargar()
    return registry


@app.command("validar-inventario")
def validar_inventario(
    config: Path = typer.Option(Path("config.yaml"), "--config", help="Ruta a config.yaml"),
) -> None:
    """Carga el DocumentRegistry y reporta reconciliación inventario<->disco
    (docs/04 §3), sin procesar ningún archivo."""
    cfg = _cargar_config(config)
    try:
        registry = _cargar_registry(cfg)
    except InventarioInvalidoError as exc:
        typer.secho(f"Inventario inválido: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)

    estados, no_inventariados = registry.reconciliar()
    conteo = Counter(e.estado for e in estados)

    typer.echo(f"Total en inventario: {len(estados)}")
    for estado in ("ok", "archivo_faltante", "archivo_corrupto"):
        typer.echo(f"  {estado}: {conteo.get(estado, 0)}")
    typer.echo(f"Archivos en disco pero no en inventario: {len(no_inventariados)}")

    for estado in ("archivo_faltante", "archivo_corrupto"):
        problemas = [e for e in estados if e.estado == estado][:10]
        for p in problemas:
            typer.echo(f"    [{estado}] {p.doc_id} -> {p.ruta_absoluta} ({p.detalle})")

    if no_inventariados:
        ruta_log = cfg.corpus.ruta_salida / "archivos_no_inventariados.log"
        ruta_log.parent.mkdir(parents=True, exist_ok=True)
        with open(ruta_log, "w", encoding="utf-8") as f:
            for ruta in no_inventariados:
                f.write(str(ruta) + "\n")
        typer.echo(f"  (detalle completo en {ruta_log})")


@app.command("procesar")
def procesar(
    config: Path = typer.Option(Path("config.yaml"), "--config", help="Ruta a config.yaml"),
    fenomeno: str = typer.Option(None, "--fenomeno", help="Filtra por fenómeno, p.ej. F1"),
    doc_id: str = typer.Option(None, "--doc-id", help="Procesa solo este doc_id"),
    limite: int = typer.Option(None, "--limite", help="Acota el número de documentos (corrida de humo)"),
) -> None:
    """Corre el pipeline completo (extracción + limpieza + identificación)."""
    cfg = _cargar_config(config)
    registry = _cargar_registry(cfg)

    router = construir_router_desde_config(cfg.ocr)
    factory = construir_factory_por_defecto(cfg, registry, router)
    escritor = EscritorManifest(cfg.ruta_manifest)
    pipeline = Pipeline(cfg, registry, factory, escritor)

    registros = list(registry.listar_todos())
    if fenomeno:
        registros = [r for r in registros if r.fenomeno == fenomeno]
    if doc_id:
        registros = [r for r in registros if r.doc_id == doc_id]
        if not registros:
            typer.secho(f"doc_id no encontrado en el inventario: {doc_id}", fg=typer.colors.RED, err=True)
            raise typer.Exit(code=1)
    if limite:
        registros = registros[:limite]

    pipeline.procesar(registros)
    typer.echo(f"Corrida terminada. Manifest: {cfg.ruta_manifest}")


@app.command("estado")
def estado(
    config: Path = typer.Option(Path("config.yaml"), "--config", help="Ruta a config.yaml"),
) -> None:
    """Resume el manifest actual (docs/05 §2)."""
    cfg = Config.desde_yaml(config)
    resumen = resumir_manifest(cfg.ruta_manifest)

    typer.echo(f"Total en manifest: {resumen['total']}")
    typer.echo("Por estado:")
    for estado_, n in resumen["por_estado"].most_common():
        typer.echo(f"  {estado_}: {n}")
    typer.echo("Por fenómeno:")
    for fen, n in sorted(resumen["por_fenomeno"].items(), key=lambda kv: str(kv[0])):
        typer.echo(f"  {fen}: {n}")
    typer.echo("Por formato:")
    for fmt, n in resumen["por_formato"].most_common():
        typer.echo(f"  {fmt}: {n}")
    typer.echo(f"Con advertencias de OCR: {resumen['con_advertencias_ocr']}")


@app.command("reprocesar")
def reprocesar(
    doc_id: str = typer.Option(..., "--doc-id", help="doc_id a forzar reprocesamiento"),
    config: Path = typer.Option(Path("config.yaml"), "--config", help="Ruta a config.yaml"),
) -> None:
    """Fuerza el reprocesamiento de un doc_id ignorando el checkpoint."""
    cfg = _cargar_config(config)
    registry = _cargar_registry(cfg)

    registro = registry.resolver_por_doc_id(doc_id)
    if registro is None:
        typer.secho(f"doc_id no encontrado en el inventario: {doc_id}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)

    router = construir_router_desde_config(cfg.ocr)
    factory = construir_factory_por_defecto(cfg, registry, router)
    escritor = EscritorManifest(cfg.ruta_manifest)
    pipeline = Pipeline(cfg, registry, factory, escritor)
    pipeline.procesar_documento(registro, forzar=True)
    typer.echo(f"{doc_id}: reprocesado")


@app.command("fragmentar")
def fragmentar(
    config: Path = typer.Option(Path("config.yaml"), "--config", help="Ruta a config.yaml"),
) -> None:
    """Chunking (Sección 3): lee `corpus_procesado/*.json` y escribe
    `chunks_F1.jsonl` / `chunks_F2.jsonl` / `chunks_F3.jsonl` (un archivo
    final por fenómeno) + `chunks_manifest.jsonl` (docs/06_chunking.md)."""
    cfg = _cargar_config(config)

    rutas_json = sorted(cfg.ruta_corpus_procesado.glob("*.json"))
    if not rutas_json:
        typer.secho(
            f"No hay documentos en {cfg.ruta_corpus_procesado} — corre 'procesar' primero.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)

    pipeline = construir_pipeline_de_chunking(
        modelo_tokenizer=cfg.chunking.modelo_tokenizer,
        max_tokens_chunk=cfg.chunking.max_tokens_chunk,
        min_tokens_chunk=cfg.chunking.min_tokens_chunk,
        oraciones_solapamiento=cfg.chunking.oraciones_solapamiento,
    )
    rutas_chunks = cfg.rutas_chunks
    resumen = pipeline.ejecutar(rutas_json, rutas_chunks, cfg.ruta_chunks_manifest)

    typer.echo(f"Documentos fragmentados: {resumen['documentos']}")
    typer.echo(f"Chunks generados: {resumen['chunks']}")
    typer.echo(f"Excluidos (sin texto): {resumen['excluidos']}")
    typer.echo(f"Errores: {resumen['errores']}")
    for fenomeno, ruta in sorted(rutas_chunks.items()):
        n = resumen["chunks_por_fenomeno"][fenomeno]
        typer.echo(f"Salida F{fenomeno}: {ruta} ({n} chunks)")


@app.command("construir-grafo")
def construir_grafo(
    config: Path = typer.Option(Path("config.yaml"), "--config", help="Ruta a config.yaml"),
    fenomeno: int = typer.Option(None, "--fenomeno", help="Solo F1/F2/F3 (por defecto: los tres)"),
    limite_chunks: int = typer.Option(None, "--limite-chunks", help="Acota el número de chunks (corrida de humo)"),
    reanudar: bool = typer.Option(True, help="Reanudar desde un manifest/grafo previo si existen (por defecto sí)"),
    punto_control_cada: int = typer.Option(2000, help="Chunks entre cada exportación intermedia de grafo.graphml"),
) -> None:
    """Grafo de conocimiento (Sección 7, bonus): NER + extracción de
    relaciones sobre chunks_F{n}.jsonl -> grafo/grafo.graphml
    (docs/07_grafo_conocimiento.md). Requiere el extra "grafo" de
    pyproject.toml (ver ese archivo, sección optional-dependencies, para
    el comando de instalación exacto). Sobre el corpus completo esto puede
    correr muchas horas: guarda puntos de control y es reanudable (ver
    docs/07_grafo_conocimiento.md sección 9) -- si se interrumpe, correr
    el mismo comando de nuevo continúa donde quedó en vez de reprocesar
    todo."""
    cfg = _cargar_config(config)

    rutas_chunks = cfg.rutas_chunks
    if fenomeno:
        if fenomeno not in rutas_chunks:
            typer.secho(f"Fenómeno inválido: {fenomeno}", fg=typer.colors.RED, err=True)
            raise typer.Exit(code=1)
        rutas_chunks = {fenomeno: rutas_chunks[fenomeno]}

    faltantes = [r for r in rutas_chunks.values() if not r.exists()]
    if faltantes:
        typer.secho(
            f"Falta(n) {faltantes} — corre 'fragmentar' primero.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)

    pipeline = construir_pipeline_de_grafo(
        modelo_ner=cfg.grafo.modelo_ner,
        umbral_confianza=cfg.grafo.umbral_confianza,
        device=cfg.grafo.device,
        tamano_lote=cfg.grafo.tamano_lote,
    )
    resumen = pipeline.ejecutar(
        rutas_chunks.values(),
        cfg.ruta_grafo,
        cfg.ruta_grafo_manifest,
        limite_chunks=limite_chunks,
        reanudar=reanudar,
        punto_control_cada=punto_control_cada,
    )

    typer.echo(f"Chunks omitidos por reanudación: {resumen['chunks_omitidos_por_reanudacion']}")
    typer.echo(f"Chunks procesados en esta corrida: {resumen['chunks_procesados']}")
    typer.echo(f"Entidades detectadas: {resumen['entidades_detectadas']}")
    typer.echo(f"Relaciones detectadas: {resumen['relaciones_detectadas']}")
    typer.echo(f"Errores: {resumen['errores']}")
    typer.echo(f"Nodos en el grafo: {resumen['num_nodos']} ({resumen['nodos_por_tipo']})")
    typer.echo(f"Aristas en el grafo: {resumen['num_aristas']}")
    typer.echo(f"Salida: {cfg.ruta_grafo}")


if __name__ == "__main__":
    app()
