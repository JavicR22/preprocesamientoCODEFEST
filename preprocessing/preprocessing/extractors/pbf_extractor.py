"""`PBFExtractor` — teselas de mapa vectorial (Mapbox Vector Tile), docs/01 §6.

Los `.pbf` caen bajo `Tipo == "Otro"` en el inventario (igual que el `.avif`
para `ImageExtractor`) — `puede_procesar` detecta por extensión real, no por
la columna `Tipo` (docs/01, encabezado).

**Deduplicación entre niveles de zoom** (docs/01 §6 punto 4): calibrado
contra el corpus real de `Amazon_Underworld` — las 73 teselas tienen una
única capa (`au_compilado_R02`) y el 100% de sus 1409 features únicas
(identificadas por `b_ID_concatenated`/`au_ID_concatenated`, un código de
municipio estable) aparecen repetidas en 2 a 8 teselas distintas, en niveles
de zoom 3 a 6 y también repartidas entre teselas vecinas del mismo zoom (un
municipio puede cruzar el límite de una tesela). Se confirma exactamente el
escenario que describe el documento de diseño: no es opcional, es dato real.

Esto exige indexar **todas** las teselas del corpus antes de decidir qué
`doc_id` se queda con cada feature — por eso el extractor recibe la lista
completa de `RegistroInventario` de tipo pbf en el constructor (inyectado
por quien construye la `ExtractorFactory`, que sí tiene esa visión completa;
el propio extractor no conoce el `DocumentRegistry`).
"""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Callable, Iterable

from preprocessing.extractors.base import BaseExtractor
from preprocessing.models import ExtractionResult, PaginaExtraida, RegistroInventario

logger = logging.getLogger(__name__)

_RE_ZOOM_EN_RUTA = re.compile(r"tiles[\\/](\d+)[\\/]")

# Prioridad de claves de propiedad candidatas a identificador estable de
# feature. Las dos primeras son las confirmadas en el corpus real; el resto
# son alias razonables para datasets MVT futuros con el mismo patrón.
_CLAVES_ID_FEATURE = (
    "b_ID_concatenated",
    "au_ID_concatenated",
    "ID_concatenated",
    "id_concatenated",
    "fid",
    "ID",
    "id",
)


def _zoom_desde_carpeta(carpeta: str) -> int:
    m = _RE_ZOOM_EN_RUTA.search(carpeta.replace("/", "\\") + "\\")
    return int(m.group(1)) if m else -1


def _clave_feature(nombre_capa: str, feature: dict) -> str:
    propiedades = feature.get("properties", {}) or {}
    for clave in _CLAVES_ID_FEATURE:
        if propiedades.get(clave) not in (None, ""):
            return f"{nombre_capa}:{propiedades[clave]}"
    # Fallback documentado en docs/01 §6 punto 4 cuando no hay identificador:
    # (capa, geometría simplificada) — se usa el tipo + primer punto de la
    # geometría como aproximación barata de "misma geometría".
    geometria = feature.get("geometry") or {}
    tipo_geom = geometria.get("type", "") if isinstance(geometria, dict) else ""
    coords = geometria.get("coordinates") if isinstance(geometria, dict) else None
    primer_punto = _primer_punto(coords)
    return f"{nombre_capa}:{tipo_geom}:{primer_punto}"


def _primer_punto(coords: object) -> object:
    if isinstance(coords, (list, tuple)) and coords:
        return _primer_punto(coords[0])
    return coords


def _decodificar(ruta_absoluta: Path) -> dict:
    import mapbox_vector_tile

    return mapbox_vector_tile.decode(ruta_absoluta.read_bytes())


class PBFExtractor(BaseExtractor):
    def __init__(
        self,
        registros_pbf: Iterable[RegistroInventario],
        resolver_ruta: Callable[[RegistroInventario], Path],
    ) -> None:
        self._registros_pbf = list(registros_pbf)
        self._resolver_ruta = resolver_ruta
        # clave_feature -> (zoom_maximo_visto, doc_id_ganador); se construye
        # una sola vez, de forma perezosa, en el primer `extraer()`.
        self._indice: dict[str, str] | None = None

    def puede_procesar(self, registro: RegistroInventario) -> bool:
        return Path(registro.nombre_estandarizado).suffix.lower() == ".pbf"

    def _asegurar_indice(self) -> None:
        if self._indice is not None:
            return
        mejor_por_feature: dict[str, tuple[int, str]] = {}
        for registro in self._registros_pbf:
            ruta = self._resolver_ruta(registro)
            if not ruta.exists():
                continue
            zoom = _zoom_desde_carpeta(registro.carpeta)
            try:
                capas = _decodificar(ruta)
            except Exception as exc:
                logger.warning("No se pudo indexar %s para deduplicación pbf: %s", ruta, exc)
                continue
            for nombre_capa, contenido_capa in capas.items():
                for feature in contenido_capa.get("features", []):
                    clave = _clave_feature(nombre_capa, feature)
                    actual = mejor_por_feature.get(clave)
                    if actual is None or zoom > actual[0] or (
                        zoom == actual[0] and registro.doc_id < actual[1]
                    ):
                        mejor_por_feature[clave] = (zoom, registro.doc_id)
        self._indice = {clave: doc_id for clave, (_, doc_id) in mejor_por_feature.items()}
        logger.info(
            "Índice de deduplicación pbf construido: %d features únicas en %d teselas",
            len(self._indice),
            len(self._registros_pbf),
        )

    def extraer(self, registro: RegistroInventario, ruta_absoluta: Path) -> ExtractionResult:
        self._asegurar_indice()
        assert self._indice is not None

        capas = _decodificar(ruta_absoluta)
        advertencias: list[str] = []
        lineas_texto: list[str] = []
        total_features = 0
        total_omitidas = 0

        for nombre_capa, contenido_capa in capas.items():
            for feature in contenido_capa.get("features", []):
                total_features += 1
                clave = _clave_feature(nombre_capa, feature)
                if self._indice.get(clave) != registro.doc_id:
                    total_omitidas += 1
                    continue
                propiedades = feature.get("properties", {}) or {}
                partes = [f"capa: {nombre_capa}"] + [
                    f"{k}: {v}" for k, v in propiedades.items() if v not in (None, "")
                ]
                lineas_texto.append(" | ".join(partes))

        if total_omitidas:
            advertencias.append(
                f"{total_omitidas} features omitidas (duplicado_omitido: ya cubiertas por un doc_id de mayor zoom)"
            )

        if not lineas_texto:
            pagina = PaginaExtraida(numero_pagina=0, texto="", metodo="duplicado_omitido")
            advertencias.append(
                "tesela completa redundante: todas sus features ya están cubiertas por otro doc_id"
            )
        else:
            # "\n\n" (frontera de parrafo), no "\n": cada feature es una unidad
            # atomica independiente de las demas -- si se unen con un solo salto,
            # el chunker (docs/06_chunking.md #2) las ve como un unico parrafo sin
            # puntuacion de fin de oracion reconocible y emite la tesela ENTERA
            # como una sola "oracion huerfana" (comprobado: una tesela de 532
            # features producia un chunk de ~130k tokens, muy por encima del
            # limite duro del propio modelo, 8192). Con "\n\n" cada feature se
            # empaqueta como su propia unidad y el chunker las agrupa en chunks
            # de tamano normal sin partir ningun par atributo:valor.
            pagina = PaginaExtraida(numero_pagina=0, texto="\n\n".join(lineas_texto), metodo="texto_nativo")

        return ExtractionResult(
            doc_id=registro.doc_id,
            fuente=registro.nombre_estandarizado,
            formato="pbf",
            paginas=[pagina],
            advertencias=advertencias,
            metadata_extra={
                "num_capas": len(capas),
                "num_features_en_tesela": total_features,
                "num_features_conservadas": total_features - total_omitidas,
            },
        )
