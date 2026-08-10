"""`ChunkingPipeline` -- orquesta: lee `corpus_procesado/*.json` -> fragmenta
-> persiste `chunks.jsonl` + `chunks_manifest.jsonl`. Ver docs/06_chunking.md #5.

A diferencia de `preprocessing.pipeline.Pipeline` (2.1-2.3), esta etapa no
necesita checkpointing por documento: es CPU-only y determinista sobre el
corpus ya limpio (sin OCR, sin red salvo la primera carga del tokenizador),
asi que cada corrida recalcula `chunks.jsonl` completo de forma reproducible
en vez de reanudar de forma incremental.
"""
from __future__ import annotations

import dataclasses
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from preprocessing.chunking.base import EstrategiaChunking
from preprocessing.models import DocumentoLimpio, Fragmento

logger = logging.getLogger(__name__)


def _timestamp_actual() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _documento_desde_json(ruta: Path) -> DocumentoLimpio:
    """Reconstruye lo minimo de `DocumentoLimpio` que necesita el chunker.

    No reconstruye `paginas` (el chunker opera sobre `texto_completo`, no
    pagina por pagina) ni `idiomas_detectados` -- no son insumo de ninguna
    estrategia de chunking, cargarlas seria trabajo desperdiciado sobre 1826
    documentos.
    """
    with open(ruta, encoding="utf-8") as f:
        datos = json.load(f)
    return DocumentoLimpio(
        doc_id=datos["doc_id"],
        fuente=datos["fuente"],
        fenomeno=datos["fenomeno"],
        formato=datos["formato"],
        idioma_predominante=datos.get("idioma_predominante", ""),
        texto_completo=datos.get("texto_completo", ""),
    )


class ChunkingPipeline:
    def __init__(self, estrategia: EstrategiaChunking) -> None:
        self.estrategia = estrategia

    def fragmentar_documento(self, ruta_json: Path) -> tuple[list[Fragmento], dict]:
        """Nunca lanza una excepcion no controlada por fallo de datos de un
        solo documento -- mismo principio que `preprocessing.pipeline.Pipeline`
        (docs/00 §4, principio 5), el llamador decide como aislar errores por
        documento (ver `ejecutar`)."""
        documento = _documento_desde_json(ruta_json)
        if not documento.texto_completo.strip():
            return [], {
                "doc_id": documento.doc_id,
                "estado": "excluido",
                "detalle": "documento sin texto_completo",
                "timestamp_procesamiento": _timestamp_actual(),
            }

        fragmentos = self.estrategia.fragmentar(documento)
        entrada_manifest = {
            "doc_id": documento.doc_id,
            "estado": "ok",
            "num_chunks": len(fragmentos),
            "num_tokens_total": sum(f.num_tokens for f in fragmentos),
            "oraciones_huerfanas": getattr(self.estrategia, "oraciones_huerfanas_ultima_corrida", 0),
            "huerfanas_partidas_por_limite_duro": getattr(
                self.estrategia, "huerfanas_partidas_por_limite_duro_ultima_corrida", 0
            ),
            "timestamp_procesamiento": _timestamp_actual(),
        }
        return fragmentos, entrada_manifest

    def ejecutar(
        self, rutas_json: Iterable[Path], rutas_chunks: dict[int, Path], ruta_manifest: Path
    ) -> dict:
        """Escritura atomica (write-then-rename) de todas las salidas, mismo
        patron que `_guardar_documento_atomico` en `preprocessing.pipeline`.

        `rutas_chunks` mapea `fenomeno` (1/2/3) -> ruta del `chunks_F{n}.jsonl`
        correspondiente (docs/06_chunking.md §5): un archivo final por
        fenómeno, cada uno autocontenido con toda la metadata que el encoder
        necesita, en vez de un unico `chunks.jsonl` para todo el corpus.
        """
        ruta_manifest.parent.mkdir(parents=True, exist_ok=True)
        ruta_manifest_tmp = ruta_manifest.with_suffix(ruta_manifest.suffix + ".tmp")

        rutas_tmp = {}
        archivos_chunks = {}
        for fenomeno, ruta_chunks in rutas_chunks.items():
            ruta_chunks.parent.mkdir(parents=True, exist_ok=True)
            ruta_tmp = ruta_chunks.with_suffix(ruta_chunks.suffix + ".tmp")
            rutas_tmp[fenomeno] = ruta_tmp
            archivos_chunks[fenomeno] = open(ruta_tmp, "w", encoding="utf-8")

        resumen = {
            "documentos": 0,
            "chunks": 0,
            "excluidos": 0,
            "errores": 0,
            "chunks_por_fenomeno": {fenomeno: 0 for fenomeno in rutas_chunks},
        }

        try:
            with open(ruta_manifest_tmp, "w", encoding="utf-8") as f_manifest:
                for ruta_json in rutas_json:
                    fragmentos: list[Fragmento] = []
                    try:
                        fragmentos, entrada_manifest = self.fragmentar_documento(ruta_json)
                    except Exception as exc:  # noqa: BLE001 - aislar el fallo de un doc, no tumbar la corrida
                        logger.exception("%s: error al fragmentar", ruta_json)
                        entrada_manifest = {
                            "doc_id": ruta_json.stem,
                            "estado": "error",
                            "detalle": f"{type(exc).__name__}: {exc}",
                            "timestamp_procesamiento": _timestamp_actual(),
                        }
                        resumen["errores"] += 1

                    if entrada_manifest["estado"] == "excluido":
                        resumen["excluidos"] += 1

                    f_manifest.write(json.dumps(entrada_manifest, ensure_ascii=False) + "\n")
                    for fragmento in fragmentos:
                        archivos_chunks[fragmento.fenomeno].write(
                            json.dumps(dataclasses.asdict(fragmento), ensure_ascii=False) + "\n"
                        )
                        resumen["chunks_por_fenomeno"][fragmento.fenomeno] += 1

                    resumen["documentos"] += 1
                    resumen["chunks"] += len(fragmentos)
        finally:
            for f_chunks in archivos_chunks.values():
                f_chunks.close()

        for fenomeno, ruta_tmp in rutas_tmp.items():
            ruta_tmp.replace(rutas_chunks[fenomeno])
        ruta_manifest_tmp.replace(ruta_manifest)
        logger.info("Chunking terminado: %s", resumen)
        return resumen
