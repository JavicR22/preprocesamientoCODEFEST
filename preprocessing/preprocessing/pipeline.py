"""Orquestador: registry -> extract -> clean -> persist (docs/00_arquitectura.md §1).

Principios seguidos aquí (docs/00 §4):
- Reanudable por doc_id vía `manifest.jsonl` (principio 4).
- Ningún fallo de un documento tumba la corrida completa (principio 5).
- Escritura atómica de cada `{doc_id}.json` (write-then-rename, docs/05 §3).

**Nota sobre paralelismo** (docs/05_configuracion_y_cli.md §4): la
recomendación del documento de diseño es multiproceso (CPU-bound) con un
único proceso/worker dedicado a OCR. Aquí se implementa con
`ThreadPoolExecutor`: dentro de un mismo proceso Python, `OCRRouter` ya
serializa el acceso a los motores con un lock (ver `ocr/router.py`), lo que
cumple el objetivo real ("no saturar VRAM con varios workers a la vez") sin
la complejidad de coordinar una cola entre procesos separados — un
compromiso deliberado dado que este entorno no tiene GPU real para validar
una arquitectura multiproceso más elaborada.
"""
from __future__ import annotations

import dataclasses
import json
import logging
import threading
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import pandas as pd
from PIL import UnidentifiedImageError

from preprocessing.cleaning import construir_pipeline_por_defecto
from preprocessing.config import Config
from preprocessing.extractors.factory import ExtractorFactory
from preprocessing.models import DocumentoLimpio, RegistroInventario
from preprocessing.registry import DocumentRegistry

logger = logging.getLogger(__name__)

ESTADOS_VALIDOS = {"ok", "error", "archivo_faltante", "archivo_corrupto", "excluido"}

_EXCEPCIONES_ARCHIVO_CORRUPTO: tuple[type[Exception], ...] = (
    json.JSONDecodeError,
    UnidentifiedImageError,
    pd.errors.ParserError,
    zipfile.BadZipFile,
)
try:
    import fitz as _fitz

    _EXCEPCIONES_ARCHIVO_CORRUPTO = _EXCEPCIONES_ARCHIVO_CORRUPTO + (_fitz.FileDataError,)
except ImportError:  # pragma: no cover - solo si PyMuPDF no está instalado
    pass


def _timestamp_actual() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class EscritorManifest:
    """Apéndice thread-safe a `manifest.jsonl` (docs/05 §3: append inmediato,
    no al final de la corrida)."""

    def __init__(self, ruta_manifest: Path) -> None:
        self.ruta_manifest = ruta_manifest
        self.ruta_manifest.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def escribir(self, entrada: dict) -> None:
        linea = json.dumps(entrada, ensure_ascii=False)
        with self._lock:
            with open(self.ruta_manifest, "a", encoding="utf-8") as f:
                f.write(linea + "\n")


def cargar_doc_ids_completados(ruta_manifest: Path) -> set[str]:
    """doc_id con `estado: "ok"` en el manifest existente (docs/05 §3)."""
    if not ruta_manifest.exists():
        return set()
    completados: set[str] = set()
    with open(ruta_manifest, encoding="utf-8") as f:
        for linea in f:
            linea = linea.strip()
            if not linea:
                continue
            try:
                entrada = json.loads(linea)
            except json.JSONDecodeError:
                continue
            if entrada.get("estado") == "ok":
                completados.add(entrada["doc_id"])
    return completados


def _guardar_documento_atomico(documento: DocumentoLimpio, ruta_destino: Path) -> None:
    ruta_destino.parent.mkdir(parents=True, exist_ok=True)
    ruta_temporal = ruta_destino.with_suffix(ruta_destino.suffix + ".tmp")
    with open(ruta_temporal, "w", encoding="utf-8") as f:
        json.dump(dataclasses.asdict(documento), f, ensure_ascii=False, indent=2)
    ruta_temporal.replace(ruta_destino)


def _resumen_metodo_extraccion(documento: DocumentoLimpio) -> dict[str, int]:
    return dict(Counter(p.metodo for p in documento.paginas))


class Pipeline:
    def __init__(
        self,
        config: Config,
        registry: DocumentRegistry,
        factory: ExtractorFactory,
        escritor_manifest: EscritorManifest,
    ) -> None:
        self.config = config
        self.registry = registry
        self.factory = factory
        self.escritor_manifest = escritor_manifest

    def procesar_documento(self, registro: RegistroInventario, forzar: bool = False) -> None:
        """Procesa un único documento y escribe su línea de manifest.

        Nunca lanza una excepción no controlada (docs/00 §4, principio 5):
        cualquier fallo se captura y se registra como `estado: "error"` (o
        `"archivo_corrupto"` si es un fallo de parseo reconocible).
        """
        logger.info("Procesando %s (%s, tipo=%s)", registro.doc_id, registro.nombre_estandarizado, registro.tipo)
        base = {
            "doc_id": registro.doc_id,
            "fuente": registro.nombre_estandarizado,
            "ruta_relativa": registro.ruta_relativa,
            "fenomeno": registro.fenomeno_numero,
            "formato": registro.tipo.lower(),
            "advertencias": [],
            "timestamp_procesamiento": _timestamp_actual(),
        }

        ruta_absoluta = self.registry.resolver_ruta_absoluta(registro)
        if not ruta_absoluta.exists():
            self.escritor_manifest.escribir({**base, "estado": "archivo_faltante"})
            logger.warning("%s: archivo_faltante (%s)", registro.doc_id, ruta_absoluta)
            return
        try:
            if ruta_absoluta.stat().st_size == 0:
                self.escritor_manifest.escribir({**base, "estado": "archivo_corrupto", "advertencias": ["archivo de 0 bytes"]})
                logger.warning("%s: archivo_corrupto (0 bytes)", registro.doc_id)
                return
        except OSError as exc:
            self.escritor_manifest.escribir({**base, "estado": "archivo_corrupto", "advertencias": [str(exc)]})
            return

        try:
            extractor = self.factory.obtener(registro)
            if extractor is None:
                raise RuntimeError(f"no hay Extractor registrado para tipo={registro.tipo!r}")

            resultado_extraccion = extractor.extraer(registro, ruta_absoluta)

            cleaning_pipeline = construir_pipeline_por_defecto(
                umbral_repeticion_boilerplate=self.config.limpieza.boilerplate.umbral_repeticion,
                umbral_ratio_ruido=self.config.limpieza.umbral_ratio_ruido,
            )
            documento_limpio = cleaning_pipeline.ejecutar(resultado_extraccion, registro)
        except _EXCEPCIONES_ARCHIVO_CORRUPTO as exc:
            logger.exception("%s: archivo_corrupto durante extracción/limpieza", registro.doc_id)
            self.escritor_manifest.escribir(
                {**base, "estado": "archivo_corrupto", "advertencias": [f"{type(exc).__name__}: {exc}"]}
            )
            return
        except Exception as exc:  # noqa: BLE001 - aislar el fallo de un doc, no tumbar la corrida
            logger.exception("%s: error durante extracción/limpieza", registro.doc_id)
            self.escritor_manifest.escribir(
                {**base, "estado": "error", "advertencias": [f"{type(exc).__name__}: {exc}"]}
            )
            return

        advertencias = documento_limpio.advertencias
        num_caracteres = len(documento_limpio.texto_completo)

        if not documento_limpio.texto_completo.strip():
            advertencias = [*advertencias, "documento sin texto útil tras extracción/limpieza; excluido del corpus procesado"]
            self.escritor_manifest.escribir(
                {
                    **base,
                    "estado": "excluido",
                    "metodo_extraccion_resumen": _resumen_metodo_extraccion(documento_limpio),
                    "idioma_predominante": documento_limpio.idioma_predominante,
                    "num_paginas": len(documento_limpio.paginas),
                    "num_caracteres_texto_limpio": num_caracteres,
                    "advertencias": advertencias,
                }
            )
            logger.info("%s: excluido (sin texto útil)", registro.doc_id)
            return

        ruta_salida = self.config.ruta_corpus_procesado / f"{registro.doc_id}.json"
        _guardar_documento_atomico(documento_limpio, ruta_salida)

        self.escritor_manifest.escribir(
            {
                **base,
                "estado": "ok",
                "metodo_extraccion_resumen": _resumen_metodo_extraccion(documento_limpio),
                "idioma_predominante": documento_limpio.idioma_predominante,
                "num_paginas": len(documento_limpio.paginas),
                "num_caracteres_texto_limpio": num_caracteres,
                "advertencias": advertencias,
                "ruta_salida": str(ruta_salida),
            }
        )
        logger.info(
            "%s: ok (%d páginas, %d caracteres, idioma=%s)",
            registro.doc_id,
            len(documento_limpio.paginas),
            num_caracteres,
            documento_limpio.idioma_predominante,
        )

    def procesar(self, registros: Iterable[RegistroInventario], forzar: bool = False) -> None:
        registros = list(registros)
        ya_completados: set[str] = set()
        if self.config.ejecucion.reanudar and not forzar:
            ya_completados = cargar_doc_ids_completados(self.config.ruta_manifest)
            if ya_completados:
                logger.info("%d documentos ya completados (estado=ok), se omiten", len(ya_completados))

        pendientes = [r for r in registros if forzar or r.doc_id not in ya_completados]
        logger.info("Procesando %d documentos (de %d solicitados)", len(pendientes), len(registros))

        num_workers = max(1, self.config.ejecucion.num_workers)
        if num_workers == 1:
            for registro in pendientes:
                self.procesar_documento(registro, forzar=forzar)
            return

        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            list(pool.map(lambda r: self.procesar_documento(r, forzar=forzar), pendientes))


def resumir_manifest(ruta_manifest: Path) -> dict:
    """Usado por `cli.py estado` (docs/05 §2)."""
    resumen = {
        "total": 0,
        "por_estado": Counter(),
        "por_fenomeno": Counter(),
        "por_formato": Counter(),
        "con_advertencias_ocr": 0,
    }
    if not ruta_manifest.exists():
        return resumen

    with open(ruta_manifest, encoding="utf-8") as f:
        for linea in f:
            linea = linea.strip()
            if not linea:
                continue
            try:
                entrada = json.loads(linea)
            except json.JSONDecodeError:
                continue
            resumen["total"] += 1
            resumen["por_estado"][entrada.get("estado", "desconocido")] += 1
            resumen["por_fenomeno"][entrada.get("fenomeno", "desconocido")] += 1
            resumen["por_formato"][entrada.get("formato", "desconocido")] += 1
            if any("ocr" in a.lower() for a in entrada.get("advertencias", [])):
                resumen["con_advertencias_ocr"] += 1
    return resumen
