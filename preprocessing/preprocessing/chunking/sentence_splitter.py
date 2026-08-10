"""Segmentador de oraciones multilingue, basado en reglas (sin NER/LLM).

Ver docs/06_chunking.md #3. Es la pieza que garantiza el requisito de
completitud linguistica (S3.3 del PDF del reto): el chunker solo empaqueta
las unidades que produce esta funcion, nunca corta dentro de una.
"""
from __future__ import annotations

import re

# Mismo umbral y patron de deteccion CJK que `cleaning/dehyphenate.py` (Han +
# Hangul) -- no se importa de ahi para no acoplar `chunking` a `cleaning` por
# un detalle interno; es una heuristica de una linea, duplicarla es mas
# barato que la dependencia cruzada entre paquetes.
_RE_CJK = re.compile(r"[一-鿿㐀-䶿가-힣]")
# Árabe (incluye Persa/Urdu, que comparten el bloque principal): bloque
# principal + suplemento + extendido-A + formas de presentación. El árabe no
# tiene mayúsculas/minúsculas, por lo que el criterio de límite de oración
# latino (que exige una letra mayúscula tras el signo de puntuación, ver
# `_RE_LIMITE_LATINO`) nunca dispara en este alfabeto y el texto queda como
# una sola oración gigante -- de ahí un segmentador propio, igual que CJK.
# Rangos por punto de código (evita depender de glifos árabes legibles en el
# fuente): U+0600-06FF, U+0750-077F, U+08A0-08FF, U+FB50-FDFF, U+FE70-FEFF.
_RANGOS_ARABE = [
    (0x0600, 0x06FF),
    (0x0750, 0x077F),
    (0x08A0, 0x08FF),
    (0xFB50, 0xFDFF),
    (0xFE70, 0xFEFF),
]
_RE_ARABE = re.compile(
    "[" + "".join(f"{chr(lo)}-{chr(hi)}" for lo, hi in _RANGOS_ARABE) + "]"
)
_RE_ALFABETICO = re.compile(r"[^\W\d_]", re.UNICODE)
_UMBRAL_PROPORCION_CJK = 0.15
_UMBRAL_PROPORCION_ARABE = 0.15

_ABREVIATURAS_LATINAS = (
    "sr", "sra", "srta", "dr", "dra", "prof", "ing", "lic", "gral", "av", "apto",
    "etc", "vs", "no", "num", "pag", "art", "cf", "ej", "fig",
    "vol", "cap", "pp", "mr", "mrs", "ms", "jr", "co", "inc", "ltd", "dept", "univ",
)
_RE_ABREVIATURA_LATINA = re.compile(
    r"\b(" + "|".join(re.escape(a) for a in _ABREVIATURAS_LATINAS) + r")\.",
    re.IGNORECASE,
)
# NUL: marcador temporal para un punto de abreviatura protegido. No aparece
# en texto real (NormalizadorUnicode ya elimina caracteres de control antes
# de que el texto llegue aqui).
_MARCADOR_PUNTO_PROTEGIDO = "\x00"

_RE_LIMITE_LATINO = re.compile(
    "(?<=[.!?])\\s+(?=[A-ZÁÉÍÓÚÑÜ0-9\"«“‘¿¡(])"
)
_RE_LIMITE_CJK = re.compile(r"(?<=[。！？.!?])\s*(?=\S)")
# Signo de interrogación árabe (؟, U+061F) y signo de fin de oración
# árabe/urdu/persa (۔, U+06D4), además de `.!?` ASCII (frecuentes en árabe
# moderno mezclado con cifras/URLs). Sin lookahead de mayúscula -- el árabe
# no tiene case, así que basta con el espacio que sigue al signo.
_RE_LIMITE_ARABE = re.compile(f"(?<=[.!?{chr(0x061F)}{chr(0x06D4)}])\\s+(?=\\S)")


def _es_predominantemente_cjk(texto: str) -> bool:
    letras = _RE_ALFABETICO.findall(texto)
    if not letras:
        return False
    cjk = len(_RE_CJK.findall(texto))
    return cjk / len(letras) >= _UMBRAL_PROPORCION_CJK


def _es_predominantemente_arabe(texto: str) -> bool:
    letras = _RE_ALFABETICO.findall(texto)
    if not letras:
        return False
    arabe = len(_RE_ARABE.findall(texto))
    return arabe / len(letras) >= _UMBRAL_PROPORCION_ARABE


def _proteger_abreviaturas(texto: str) -> str:
    return _RE_ABREVIATURA_LATINA.sub(lambda m: m.group(1) + _MARCADOR_PUNTO_PROTEGIDO, texto)


def _restaurar_puntos(texto: str) -> str:
    return texto.replace(_MARCADOR_PUNTO_PROTEGIDO, ".")


def _segmentar_latino(texto: str) -> list[str]:
    protegido = _proteger_abreviaturas(texto)
    crudo = _RE_LIMITE_LATINO.split(protegido)
    return [_restaurar_puntos(s).strip() for s in crudo if s.strip()]


def _segmentar_cjk(texto: str) -> list[str]:
    crudo = _RE_LIMITE_CJK.split(texto)
    return [s.strip() for s in crudo if s.strip()]


def _segmentar_arabe(texto: str) -> list[str]:
    crudo = _RE_LIMITE_ARABE.split(texto)
    return [s.strip() for s in crudo if s.strip()]


def segmentar_oraciones(texto: str) -> list[str]:
    """Divide `texto` (tipicamente un parrafo, sin `\\n\\n` internos) en
    oraciones. Nunca devuelve una oracion vacia. Si no encuentra ningun
    limite reconocible, devuelve `[texto]` completo -- preferible a partirlo
    arbitrariamente (docs/06_chunking.md #3)."""
    texto = texto.strip()
    if not texto:
        return []
    if _es_predominantemente_cjk(texto):
        oraciones = _segmentar_cjk(texto)
    elif _es_predominantemente_arabe(texto):
        oraciones = _segmentar_arabe(texto)
    else:
        oraciones = _segmentar_latino(texto)
    return oraciones or [texto]
