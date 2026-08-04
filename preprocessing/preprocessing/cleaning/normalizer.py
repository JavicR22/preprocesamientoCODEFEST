"""`NormalizadorUnicode` — primer paso del CleaningPipeline.

Ver docs/03_limpieza_normalizacion.md §1. La lógica de normalización es una
función pura (`normalizar_texto`) para poder testearla sin construir
`PaginaExtraida`; la clase solo la aplica página por página.
"""
from __future__ import annotations

import re
import unicodedata

import ftfy

from preprocessing.cleaning.base import PasoLimpieza
from preprocessing.models import PaginaExtraida

# Categoría Unicode "Cc" (caracteres de control) excepto \n y \t, que se
# tratan aparte (docs/03 §1).
_RE_CONTROL = re.compile(
    "[" + "".join(chr(c) for c in range(0x00, 0x20) if chr(c) not in "\n\t") + "\x7f]"
)
_RE_ESPACIOS_HORIZONTALES = re.compile(r"[^\S\n]+")
_RE_SALTOS_MULTIPLES = re.compile(r"\n{3,}")


def normalizar_texto(texto: str) -> str:
    """Normaliza un texto crudo: mojibake -> NFC -> control chars -> espacios."""
    if not texto:
        return texto

    texto = ftfy.fix_text(texto)
    texto = unicodedata.normalize("NFC", texto)

    # Uniforma finales de línea antes de tocar el resto de caracteres de control.
    texto = texto.replace("\r\n", "\n").replace("\r", "\n")
    texto = texto.replace("\t", " ")
    texto = _RE_CONTROL.sub("", texto)

    # Colapsa espacios/tabs horizontales repetidos, pero preserva saltos de
    # párrafo (\n\n) tal como exige docs/03 §1 (el chunking depende de esa señal).
    texto = _RE_ESPACIOS_HORIZONTALES.sub(" ", texto)
    texto = _RE_SALTOS_MULTIPLES.sub("\n\n", texto)
    texto = "\n".join(linea.strip() for linea in texto.split("\n"))

    return texto.strip()


class NormalizadorUnicode(PasoLimpieza):
    def aplicar(self, paginas: list[PaginaExtraida]) -> list[PaginaExtraida]:
        return [
            PaginaExtraida(
                numero_pagina=p.numero_pagina,
                texto=normalizar_texto(p.texto),
                metodo=p.metodo,
                confianza_ocr=p.confianza_ocr,
            )
            for p in paginas
        ]
