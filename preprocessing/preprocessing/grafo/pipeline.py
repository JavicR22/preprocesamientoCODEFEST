"""`GrafoPipeline` -- orquesta: lee `chunks_F{n}.jsonl` (salida de la Sección
3, ya construida por `ChunkingPipeline`) -> NER -> RE -> acumula en
`ConstructorGrafo` -> exporta `grafo.graphml` + `grafo_manifest.jsonl`. Ver
docs/07_grafo_conocimiento.md §4-5.

Un solo grafo combina los tres fenómenos (no uno por fenómeno): el PDF (§1.4)
espera un único `grafo.graphml` en la entrega, y separar por fenómeno
perdería las relaciones entre entidades que aparecen en más de uno (p.ej. un
país mencionado tanto en el fenómeno de IA militar como en el de seguridad
espacial). `fenomeno` queda como atributo de cada nodo/arista para poder
filtrar el grafo combinado si hace falta (ver `grafo.py`).
"""
from __future__ import annotations

import itertools
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Iterator

from preprocessing.grafo.base import ExtractorRelaciones, ReconocedorEntidades
from preprocessing.grafo.grafo import ConstructorGrafo
from preprocessing.models import Fragmento

logger = logging.getLogger(__name__)


def _timestamp_actual() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _fragmento_desde_linea(linea: str) -> Fragmento:
    datos = json.loads(linea)
    return Fragmento(
        doc_id=datos["doc_id"],
        chunk_id=datos["chunk_id"],
        fuente=datos["fuente"],
        formato=datos["formato"],
        fenomeno=datos["fenomeno"],
        posicion=datos["posicion"],
        num_tokens=datos["num_tokens"],
        texto=datos["texto"],
        idioma=datos.get("idioma", ""),
    )


def _iterar_fragmentos(rutas_chunks: Iterable[Path]) -> Iterator[Fragmento]:
    for ruta in rutas_chunks:
        with open(ruta, encoding="utf-8") as f:
            for linea in f:
                linea = linea.strip()
                if not linea:
                    continue
                yield _fragmento_desde_linea(linea)


def _chunk_ids_ya_procesados(ruta_manifest: Path) -> set[str]:
    """Lee un `grafo_manifest.jsonl` de una corrida previa (interrumpida o
    no) y devuelve los `chunk_id` ya presentes, para no repetir NER sobre
    ellos al reanudar. Tolera una última línea incompleta (corte a mitad de
    escritura si el proceso murió justo ahí)."""
    procesados: set[str] = set()
    with open(ruta_manifest, encoding="utf-8") as f:
        for linea in f:
            linea = linea.strip()
            if not linea:
                continue
            try:
                procesados.add(json.loads(linea)["chunk_id"])
            except (json.JSONDecodeError, KeyError):
                continue
    return procesados


def _en_lotes(iterable: Iterator[Fragmento], tamano: int) -> Iterator[list[Fragmento]]:
    lote: list[Fragmento] = []
    for item in iterable:
        lote.append(item)
        if len(lote) >= tamano:
            yield lote
            lote = []
    if lote:
        yield lote


class GrafoPipeline:
    def __init__(
        self,
        reconocedor: ReconocedorEntidades,
        extractor_relaciones: ExtractorRelaciones,
        constructor: ConstructorGrafo | None = None,
    ) -> None:
        self.reconocedor = reconocedor
        self.extractor_relaciones = extractor_relaciones
        self.constructor = constructor or ConstructorGrafo()
        # Reutiliza el tamaño de lote del reconocedor si lo tiene (p.ej.
        # GLiNERReconocedor.tamano_lote) para que una GPU no quede
        # subutilizada procesando de a un chunk (docs/07 §7); 1 = secuencial,
        # el comportamiento por defecto de cualquier ReconocedorEntidades sin
        # `reconocer_lote` propio.
        self._tamano_lote = getattr(reconocedor, "tamano_lote", 1)

    def _entrada_manifest(self, fragmento: Fragmento, entidades: list, relaciones: list) -> dict:
        for entidad in entidades:
            self.constructor.agregar_entidad(entidad)
        for relacion in relaciones:
            self.constructor.agregar_relacion(relacion)
        return {
            "chunk_id": fragmento.chunk_id,
            "doc_id": fragmento.doc_id,
            "fenomeno": fragmento.fenomeno,
            "num_entidades": len(entidades),
            "num_relaciones": len(relaciones),
        }

    def procesar_fragmento(self, fragmento: Fragmento) -> dict:
        entidades = self.reconocedor.reconocer(fragmento)
        relaciones = self.extractor_relaciones.extraer(fragmento, entidades)
        return self._entrada_manifest(fragmento, entidades, relaciones)

    def _procesar_lote(self, lote: list[Fragmento]) -> list[tuple[Fragmento, dict | None, Exception | None]]:
        """Intenta el NER del lote completo en una sola pasada. Si falla (un
        solo texto problemático puede tumbar el lote entero en algunos
        backends), reintenta fragmento por fragmento para no perder el resto
        del lote por un único chunk raro."""
        try:
            entidades_por_fragmento = self.reconocedor.reconocer_lote(lote)
        except Exception:
            logger.exception("Lote de %d chunks falló junto, reintentando uno por uno", len(lote))
            resultados = []
            for fragmento in lote:
                try:
                    entrada = self.procesar_fragmento(fragmento)
                    resultados.append((fragmento, entrada, None))
                except Exception as exc:  # noqa: BLE001 - aislar el fallo de un chunk
                    resultados.append((fragmento, None, exc))
            return resultados

        resultados = []
        for fragmento, entidades in zip(lote, entidades_por_fragmento):
            try:
                relaciones = self.extractor_relaciones.extraer(fragmento, entidades)
                entrada = self._entrada_manifest(fragmento, entidades, relaciones)
                resultados.append((fragmento, entrada, None))
            except Exception as exc:  # noqa: BLE001 - aislar el fallo de un chunk
                resultados.append((fragmento, None, exc))
        return resultados

    def ejecutar(
        self,
        rutas_chunks: Iterable[Path],
        ruta_grafo: Path,
        ruta_manifest: Path,
        limite_chunks: int | None = None,
        reanudar: bool = True,
        punto_control_cada: int = 2000,
    ) -> dict:
        """Sobre corpus grande (varias horas de NER) esto puede correr
        durante mucho tiempo sin supervisión, así que a diferencia de
        `ChunkingPipeline` (CPU-only, minutos) sí necesita poder recuperarse
        de una interrupción a medio camino:

        - El manifest se escribe línea por línea directamente sobre
          `ruta_manifest` (con `flush()` en cada línea), no vía un `.tmp`
          que solo se renombra al final -- así siempre queda un registro
          legible y reanudable de qué chunks ya se procesaron.
        - Cada `punto_control_cada` chunks (y siempre al final) se exporta
          `grafo.graphml` completo (escritura atómica, ver
          `ConstructorGrafo.exportar_graphml`) -- el grafo en memoria nunca
          vive más de `punto_control_cada` chunks sin quedar en disco.
        - Si `reanudar=True` y ya existen tanto el manifest como el grafo de
          una corrida previa, se recarga el grafo (`ConstructorGrafo.
          cargar_desde_graphml`) y se omiten los `chunk_id` ya presentes en
          el manifest -- el NER (la parte cara) no se repite para lo ya
          hecho. Si solo uno de los dos existe, la corrida previa quedó en
          un estado inconsistente (p.ej. interrumpida antes del primer punto
          de control) y se descarta para empezar limpio.
        """
        ruta_grafo = Path(ruta_grafo)
        ruta_manifest = Path(ruta_manifest)
        ruta_manifest.parent.mkdir(parents=True, exist_ok=True)

        ya_procesados: set[str] = set()
        if reanudar and ruta_manifest.exists() and ruta_grafo.exists():
            ya_procesados = _chunk_ids_ya_procesados(ruta_manifest)
            if ya_procesados:
                self.constructor = ConstructorGrafo.cargar_desde_graphml(
                    ruta_grafo,
                    max_menciones_por_nodo=self.constructor._max_menciones,
                    max_docs_por_nodo=self.constructor._max_docs,
                    max_evidencia_por_arista=self.constructor._max_evidencia,
                )
                logger.info("Reanudando corrida previa: %d chunks ya procesados, se omiten", len(ya_procesados))
        elif reanudar and (ruta_manifest.exists() != ruta_grafo.exists()):
            logger.warning(
                "Solo uno de %s / %s existe -- corrida previa incompleta, se descarta y se empieza de cero",
                ruta_manifest, ruta_grafo,
            )
            ruta_manifest.unlink(missing_ok=True)

        modo_apertura = "a" if ya_procesados else "w"
        resumen = {"chunks_procesados": 0, "entidades_detectadas": 0, "relaciones_detectadas": 0, "errores": 0}

        fragmentos = (f for f in _iterar_fragmentos(rutas_chunks) if f.chunk_id not in ya_procesados)
        if limite_chunks is not None:
            fragmentos = itertools.islice(fragmentos, limite_chunks)

        chunks_desde_ultimo_punto_control = 0
        with open(ruta_manifest, modo_apertura, encoding="utf-8") as f_manifest:
            for lote in _en_lotes(fragmentos, self._tamano_lote):
                for fragmento, entrada, exc in self._procesar_lote(lote):
                    if exc is not None:
                        logger.exception("%s: error al procesar chunk", fragmento.chunk_id, exc_info=exc)
                        entrada = {
                            "chunk_id": fragmento.chunk_id,
                            "doc_id": fragmento.doc_id,
                            "fenomeno": fragmento.fenomeno,
                            "estado": "error",
                            "detalle": f"{type(exc).__name__}: {exc}",
                        }
                        resumen["errores"] += 1
                    else:
                        entrada["estado"] = "ok"
                        resumen["chunks_procesados"] += 1
                        resumen["entidades_detectadas"] += entrada["num_entidades"]
                        resumen["relaciones_detectadas"] += entrada["num_relaciones"]

                    entrada["timestamp_procesamiento"] = _timestamp_actual()
                    f_manifest.write(json.dumps(entrada, ensure_ascii=False) + "\n")
                    f_manifest.flush()

                    chunks_desde_ultimo_punto_control += 1
                    if chunks_desde_ultimo_punto_control >= punto_control_cada:
                        self.constructor.exportar_graphml(ruta_grafo)
                        chunks_desde_ultimo_punto_control = 0
                        logger.info(
                            "Punto de control: %d chunks procesados en esta corrida (%d omitidos por reanudación)",
                            resumen["chunks_procesados"] + resumen["errores"],
                            len(ya_procesados),
                        )

        self.constructor.exportar_graphml(ruta_grafo)
        resumen.update(self.constructor.resumen())
        resumen["chunks_omitidos_por_reanudacion"] = len(ya_procesados)
        logger.info("Grafo de conocimiento terminado: %s", resumen)
        return resumen
