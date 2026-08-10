"""Normalización de superficie de una mención de entidad, usada tanto para
deduplicar pares en `relaciones.py` como para la clave de nodo en `grafo.py`
(dos menciones "Grupos Armados Organizados" / "grupos armados organizados"
deben colapsar al mismo nodo).
"""
from __future__ import annotations

import unicodedata


def normalizar_texto_entidad(texto: str) -> str:
    texto = texto.strip().lower()
    texto = unicodedata.normalize("NFD", texto)
    texto = "".join(c for c in texto if unicodedata.category(c) != "Mn")
    return " ".join(texto.split())
