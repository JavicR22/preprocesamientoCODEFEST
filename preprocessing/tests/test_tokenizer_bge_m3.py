"""Prueba el tokenizador REAL de BAAI/bge-m3 (docs/06_chunking.md #1).

Marcada `slow`: descarga (y luego cachea localmente vía `transformers`) los
archivos del tokenizador desde HuggingFace en la primera corrida. La lógica
de empaquetado del chunker se prueba aparte, sin red, en
test_chunking_hybrid.py con un contador falso.
"""
from __future__ import annotations

import pytest

from preprocessing.chunking.tokenizer import ContadorTokens

pytestmark = pytest.mark.slow


def test_cuenta_tokens_de_texto_simple():
    contador = ContadorTokens()
    n = contador.contar("Hola mundo, esto es una prueba.")
    assert n > 0
    assert n < 20  # frase corta, no debería explotar en tokens


def test_texto_vacio_es_cero_tokens():
    contador = ContadorTokens()
    assert contador.contar("") == 0
    assert contador.contar("   ") == 0


def test_respeta_limite_real_del_modelo():
    contador = ContadorTokens()
    tokenizer = contador._obtener_tokenizer()
    assert tokenizer.model_max_length == 8192
