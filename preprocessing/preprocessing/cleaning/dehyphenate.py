"""`Deshifenador` — reconstruye palabras cortadas por salto de línea.

Ver docs/03_limpieza_normalizacion.md §2. Decisiones documentadas aquí (el
propio documento de diseño pide dejar constancia de la heurística elegida):

- Sin diccionario de frecuencia por idioma: se usa una heurística de
  longitud/composición ("ambos fragmentos son secuencias alfabéticas de al
  menos 2 caracteres y la palabra unida no excede 25 caracteres"). Es
  deliberadamente conservadora: prioriza no fusionar mal dos palabras
  distintas sobre "arreglar" todos los guiones (docs/03 §2, última viñeta).
- Detección de página CJK: heurística rápida por rango de código Unicode
  (Han + Hangul), no el `IdentificadorIdioma` completo (evita una dependencia
  circular con el paso 5 del pipeline y es más barata).
"""
from __future__ import annotations

import re

from preprocessing.cleaning.base import PasoLimpieza
from preprocessing.models import PaginaExtraida

_LONGITUD_MAXIMA_PALABRA_UNIDA = 25
_LONGITUD_MINIMA_FRAGMENTO = 2
_UMBRAL_PROPORCION_CJK = 0.15

_RE_CJK = re.compile(
    r"[一-鿿㐀-䶿가-힣]"  # Han (simplificado+extendido) + Hangul
)
_RE_ALFABETICO = re.compile(r"[^\W\d_]", re.UNICODE)

# Prefijo: letras al final de línea, inmediatamente antes de un guion, seguido
# de un único salto de línea que NO sea un salto de párrafo (\n\n).
_RE_HIFEN_INTRALINEA = re.compile(
    r"([^\W\d_]{2,})-\n(?!\n)([a-zà-öø-ÿ][^\W\d_]*)"
)
_RE_HIFEN_FIN_TEXTO = re.compile(r"([^\W\d_]{2,})-$")
_RE_PALABRA_INICIAL_MINUSCULA = re.compile(r"^([a-zà-öø-ÿ][^\W\d_]*)")


def _es_predominantemente_cjk(texto: str) -> bool:
    letras = _RE_ALFABETICO.findall(texto)
    if not letras:
        return False
    cjk = len(_RE_CJK.findall(texto))
    return cjk / len(letras) >= _UMBRAL_PROPORCION_CJK


def _es_union_plausible(prefijo: str, sufijo: str) -> bool:
    if len(prefijo) < _LONGITUD_MINIMA_FRAGMENTO or len(sufijo) < _LONGITUD_MINIMA_FRAGMENTO:
        return False
    return len(prefijo) + len(sufijo) <= _LONGITUD_MAXIMA_PALABRA_UNIDA


def _deshifenar_intralinea(texto: str) -> str:
    def reemplazar(m: re.Match[str]) -> str:
        prefijo, sufijo = m.group(1), m.group(2)
        if _es_union_plausible(prefijo, sufijo):
            return prefijo + sufijo
        return m.group(0)

    return _RE_HIFEN_INTRALINEA.sub(reemplazar, texto)


class Deshifenador(PasoLimpieza):
    def aplicar(self, paginas: list[PaginaExtraida]) -> list[PaginaExtraida]:
        resultado = [
            PaginaExtraida(
                numero_pagina=p.numero_pagina,
                texto=p.texto if _es_predominantemente_cjk(p.texto) else _deshifenar_intralinea(p.texto),
                metodo=p.metodo,
                confianza_ocr=p.confianza_ocr,
            )
            for p in paginas
        ]
        self._empalmar_entre_paginas(resultado)
        return resultado

    @staticmethod
    def _empalmar_entre_paginas(paginas: list[PaginaExtraida]) -> None:
        """Une palabras cortadas justo en el límite entre dos páginas consecutivas.

        Muta las páginas en `paginas` in-place (ya son copias nuevas creadas
        en `aplicar`, no las originales del `ExtractionResult`).
        """
        for i in range(len(paginas) - 1):
            actual, siguiente = paginas[i], paginas[i + 1]
            if _es_predominantemente_cjk(actual.texto) or _es_predominantemente_cjk(siguiente.texto):
                continue
            m_prefijo = _RE_HIFEN_FIN_TEXTO.search(actual.texto)
            m_sufijo = _RE_PALABRA_INICIAL_MINUSCULA.match(siguiente.texto)
            if not (m_prefijo and m_sufijo):
                continue
            prefijo, sufijo = m_prefijo.group(1), m_sufijo.group(1)
            if not _es_union_plausible(prefijo, sufijo):
                continue
            actual.texto = actual.texto[: m_prefijo.start()] + prefijo + sufijo
            siguiente.texto = siguiente.texto[len(sufijo) :].lstrip()
