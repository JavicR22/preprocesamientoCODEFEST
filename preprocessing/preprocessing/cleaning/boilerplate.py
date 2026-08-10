"""`RemovedorBoilerplate` — encabezados/pies repetidos y numeración de página.

Ver docs/03_limpieza_normalizacion.md §3. Opera sobre todas las páginas del
documento a la vez porque el boilerplate se detecta por repetición entre
páginas. Solo aplica a formatos paginados (`aplica_a` -> False para el resto,
evitando falsos positivos en datos tabulares legítimos, punto 3 del documento).
"""
from __future__ import annotations

import logging
import re

from preprocessing.cleaning.base import PasoLimpieza
from preprocessing.models import PaginaExtraida

logger = logging.getLogger(__name__)

_FORMATOS_PAGINADOS = {"pdf"}

# Cuántas líneas no vacías al inicio y al final de cada página se consideran
# zona de encabezado/pie. `_PATRONES_NUMERACION` solo se aplica ahí — fuera
# de esa zona, una línea que es solo un número casi siempre es dato legítimo
# (p.ej. una celda de tabla extraída en su propia línea), no un folio. Sin
# esta restricción se borraba el 16.5% de las líneas del AI Index
# (docs/REVISION_limpieza_P1.md #4).
_NUM_LINEAS_ZONA_ENCABEZADO_PIE = 2

# Numeración de página aislada en su propia línea, variantes es/en/pt/zh/ko.
_PATRONES_NUMERACION = [
    re.compile(r"^\s*\d+\s*$"),
    re.compile(r"^\s*p[áa]gina\s+\d+(\s+de\s+\d+)?\s*$", re.IGNORECASE),
    re.compile(r"^\s*page\s+\d+(\s+of\s+\d+)?\s*$", re.IGNORECASE),
    re.compile(r"^\s*第\s*\d+\s*页\s*$"),
    re.compile(r"^\s*페이지\s*\d+\s*$"),
    re.compile(r"^\s*\d+\s*/\s*\d+\s*$"),
]

_RE_DIGITOS = re.compile(r"\d+")


def _clave_normalizada(linea: str) -> str:
    """Normaliza una línea para comparar candidatas a encabezado/pie,
    ignorando los números de página que puedan variar entre páginas."""
    return _RE_DIGITOS.sub("#", linea.strip().lower())


def _es_numeracion_pagina(linea: str) -> bool:
    return any(p.match(linea) for p in _PATRONES_NUMERACION)


class RemovedorBoilerplate(PasoLimpieza):
    def __init__(self, umbral_repeticion: float = 0.6) -> None:
        self.umbral_repeticion = umbral_repeticion
        # `CleaningPipeline` lee este atributo justo después de llamar a
        # `aplicar` y lo vuelca en `DocumentoLimpio.advertencias` (docs/03 §3
        # punto 4: "cuántas líneas de boilerplate se removieron por documento").
        self.ultimas_advertencias: list[str] = []

    def aplica_a(self, formato: str) -> bool:
        return formato in _FORMATOS_PAGINADOS

    def aplicar(self, paginas: list[PaginaExtraida]) -> list[PaginaExtraida]:
        self.ultimas_advertencias = []
        if len(paginas) < 3:
            return paginas

        conteo_por_clave: dict[str, int] = {}
        for pagina in paginas:
            claves_en_pagina = {
                _clave_normalizada(linea)
                for linea in pagina.texto.split("\n")
                if linea.strip()
            }
            for clave in claves_en_pagina:
                conteo_por_clave[clave] = conteo_por_clave.get(clave, 0) + 1

        num_paginas = len(paginas)
        minimo_apariciones = self.umbral_repeticion * num_paginas
        claves_boilerplate = {
            clave for clave, n in conteo_por_clave.items() if n >= minimo_apariciones
        }

        total_removidas = 0
        resultado: list[PaginaExtraida] = []
        for pagina in paginas:
            lineas = pagina.texto.split("\n")
            indices_no_vacios = [i for i, linea in enumerate(lineas) if linea.strip()]
            zona = _NUM_LINEAS_ZONA_ENCABEZADO_PIE
            indices_zona_encabezado_pie = set(indices_no_vacios[:zona] + indices_no_vacios[-zona:])

            lineas_nuevas = []
            for i, linea in enumerate(lineas):
                despojada = linea.strip()
                if not despojada:
                    lineas_nuevas.append(linea)
                    continue
                es_numeracion = i in indices_zona_encabezado_pie and _es_numeracion_pagina(despojada)
                if es_numeracion or _clave_normalizada(despojada) in claves_boilerplate:
                    total_removidas += 1
                    continue
                lineas_nuevas.append(linea)
            resultado.append(
                PaginaExtraida(
                    numero_pagina=pagina.numero_pagina,
                    texto="\n".join(lineas_nuevas),
                    metodo=pagina.metodo,
                    confianza_ocr=pagina.confianza_ocr,
                )
            )

        if total_removidas:
            mensaje = f"{total_removidas} líneas de boilerplate removidas"
            logger.debug(mensaje)
            self.ultimas_advertencias.append(mensaje)
        return resultado
