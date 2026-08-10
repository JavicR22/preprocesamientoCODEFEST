"""Chunking -- Seccion 3 del reto. Ver docs/06_chunking.md."""
from __future__ import annotations

from preprocessing.chunking.base import EstrategiaChunking
from preprocessing.chunking.hybrid import (
    MAX_TOKENS_CHUNK_POR_DEFECTO,
    MIN_TOKENS_CHUNK_POR_DEFECTO,
    ORACIONES_SOLAPAMIENTO_POR_DEFECTO,
    EstrategiaHibrida,
)
from preprocessing.chunking.pipeline import ChunkingPipeline
from preprocessing.chunking.sentence_splitter import segmentar_oraciones
from preprocessing.chunking.tokenizer import MODELO_POR_DEFECTO, ContadorTokens

__all__ = [
    "EstrategiaChunking",
    "EstrategiaHibrida",
    "ChunkingPipeline",
    "ContadorTokens",
    "segmentar_oraciones",
    "construir_pipeline_de_chunking",
    "MODELO_POR_DEFECTO",
    "MAX_TOKENS_CHUNK_POR_DEFECTO",
    "MIN_TOKENS_CHUNK_POR_DEFECTO",
    "ORACIONES_SOLAPAMIENTO_POR_DEFECTO",
]


def construir_pipeline_de_chunking(
    modelo_tokenizer: str = MODELO_POR_DEFECTO,
    max_tokens_chunk: int = MAX_TOKENS_CHUNK_POR_DEFECTO,
    min_tokens_chunk: int = MIN_TOKENS_CHUNK_POR_DEFECTO,
    oraciones_solapamiento: int = ORACIONES_SOLAPAMIENTO_POR_DEFECTO,
) -> ChunkingPipeline:
    contador = ContadorTokens(modelo=modelo_tokenizer)
    estrategia = EstrategiaHibrida(
        contador_tokens=contador,
        max_tokens_chunk=max_tokens_chunk,
        min_tokens_chunk=min_tokens_chunk,
        oraciones_solapamiento=oraciones_solapamiento,
    )
    return ChunkingPipeline(estrategia)
