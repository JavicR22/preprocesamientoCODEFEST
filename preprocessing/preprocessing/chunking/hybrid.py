"""`EstrategiaHibrida` -- parrafo (frontera preferida) + oracion (unidad
atomica) + tamano fijo de tokens con solapamiento. Ver docs/06_chunking.md #2
para la justificacion completa de por que se combinan estas tres.
"""
from __future__ import annotations

import logging

from preprocessing.chunking.base import EstrategiaChunking
from preprocessing.chunking.sentence_splitter import segmentar_oraciones
from preprocessing.chunking.tokenizer import ContadorTokens
from preprocessing.models import DocumentoLimpio, Fragmento

logger = logging.getLogger(__name__)

MAX_TOKENS_CHUNK_POR_DEFECTO = 400
MIN_TOKENS_CHUNK_POR_DEFECTO = 100
ORACIONES_SOLAPAMIENTO_POR_DEFECTO = 1

# El solapamiento se descarta si por si solo ya ocupa mas de esta fraccion
# del presupuesto de tokens -- evita que un solapamiento grande empuje
# sistematicamente el chunk siguiente por encima de max_tokens_chunk
# (docs/06_chunking.md #2, punto 4).
_FRACCION_MAXIMA_SOLAPAMIENTO = 0.3


class EstrategiaHibrida(EstrategiaChunking):
    def __init__(
        self,
        contador_tokens: ContadorTokens,
        max_tokens_chunk: int = MAX_TOKENS_CHUNK_POR_DEFECTO,
        min_tokens_chunk: int = MIN_TOKENS_CHUNK_POR_DEFECTO,
        oraciones_solapamiento: int = ORACIONES_SOLAPAMIENTO_POR_DEFECTO,
    ) -> None:
        if min_tokens_chunk > max_tokens_chunk:
            raise ValueError("min_tokens_chunk no puede ser mayor que max_tokens_chunk")
        self.contador = contador_tokens
        self.max_tokens_chunk = max_tokens_chunk
        self.min_tokens_chunk = min_tokens_chunk
        self.oraciones_solapamiento = oraciones_solapamiento
        # `ChunkingPipeline` lee este contador justo despues de `fragmentar`
        # para el manifest de auditoria (docs/06_chunking.md #5) -- mismo
        # patron que `ultimas_advertencias` en los pasos de `cleaning/`.
        self.oraciones_huerfanas_ultima_corrida = 0
        # Sub-caso mas grave dentro de las huerfanas: unidades que ademas
        # superan el limite duro real del encoder y se tuvieron que partir
        # por ventana de tokens (ver `fragmentar`, texto ilegible tipico de
        # una fuente de PDF mal codificada -- docs/06_chunking.md #3).
        self.huerfanas_partidas_por_limite_duro_ultima_corrida = 0

    def _unidades(self, texto_completo: str) -> list[tuple[str, bool]]:
        """Aplana el documento en (oracion, es_fin_de_parrafo)."""
        unidades: list[tuple[str, bool]] = []
        for parrafo in texto_completo.split("\n\n"):
            if not parrafo.strip():
                continue
            oraciones = segmentar_oraciones(parrafo)
            ultimo_indice = len(oraciones) - 1
            for i, oracion in enumerate(oraciones):
                unidades.append((oracion, i == ultimo_indice))
        return unidades

    def fragmentar(self, documento: DocumentoLimpio) -> list[Fragmento]:
        self.oraciones_huerfanas_ultima_corrida = 0
        self.huerfanas_partidas_por_limite_duro_ultima_corrida = 0
        unidades = self._unidades(documento.texto_completo)

        fragmentos: list[Fragmento] = []
        buffer: list[str] = []
        tokens_buffer = 0
        posicion = 0
        # True mientras `buffer` contenga contenido nuevo (no solo el
        # solapamiento residual de un cierre previo) todavia no emitido como
        # su propio chunk. Evita que el cierre final tras el bucle re-emita
        # un chunk final casi-duplicado hecho solo del solapamiento cuando
        # el ultimo cierre del bucle coincide con el final del documento.
        hay_contenido_pendiente = False

        def texto_buffer() -> str:
            return " ".join(buffer)

        def emitir(texto: str, num_tokens: int) -> None:
            nonlocal posicion
            fragmentos.append(
                Fragmento(
                    doc_id=documento.doc_id,
                    chunk_id=f"{documento.doc_id}-chunk-{posicion:03d}",
                    fuente=documento.fuente,
                    formato=documento.formato,
                    fenomeno=documento.fenomeno,
                    posicion=posicion,
                    num_tokens=num_tokens,
                    texto=texto,
                    idioma=documento.idioma_predominante,
                )
            )
            posicion += 1

        def cerrar_chunk() -> None:
            nonlocal buffer, tokens_buffer, hay_contenido_pendiente
            if not buffer:
                hay_contenido_pendiente = False
                return
            emitir(texto_buffer(), tokens_buffer)

            solape = buffer[-self.oraciones_solapamiento :] if self.oraciones_solapamiento else []
            tokens_solape = self.contador.contar(" ".join(solape)) if solape else 0
            if tokens_solape > self.max_tokens_chunk * _FRACCION_MAXIMA_SOLAPAMIENTO:
                solape, tokens_solape = [], 0
            buffer, tokens_buffer = list(solape), tokens_solape
            hay_contenido_pendiente = False

        for oracion, es_fin_parrafo in unidades:
            tokens_oracion = self.contador.contar(oracion)

            if tokens_oracion > self.max_tokens_chunk:
                # Oracion huerfana: por si sola supera el presupuesto. Se
                # prioriza el requisito duro S3.3 (nunca partir una oracion)
                # sobre el limite de tamano -- se cierra lo acumulado y se
                # emite esta oracion como su propio chunk.
                self.oraciones_huerfanas_ultima_corrida += 1
                cerrar_chunk()

                limite_duro = getattr(self.contador, "limite_modelo", None)
                if limite_duro is not None and tokens_oracion > limite_duro():
                    # Ni siquiera respetar S3.3 sirve aqui: el propio encoder
                    # truncaria esta "oracion" y descartaria silenciosamente
                    # casi todo su contenido. Esto no es una oracion real
                    # larga (esas caben comodamente bajo el limite duro,
                    # p.ej. 8192 en BAAI/bge-m3) -- es la senal de que
                    # `segmentar_oraciones` no encontro limites reconocibles
                    # porque el texto es ilegible (tipico de una fuente de
                    # PDF mal codificada). Ultimo recurso: partir por
                    # ventana de tokens para no perder el contenido.
                    logger.warning(
                        "%s: unidad de %d tokens supera ADEMAS el limite duro del encoder (%d) -- "
                        "sin limite de oracion confiable (texto probablemente ilegible), se parte "
                        "por ventana de tokens en vez de emitirse entera (docs/06_chunking.md #3)",
                        documento.doc_id, tokens_oracion, limite_duro(),
                    )
                    self.huerfanas_partidas_por_limite_duro_ultima_corrida += 1
                    for ventana in self.contador.dividir_por_tokens(oracion, self.max_tokens_chunk):
                        if ventana.strip():
                            emitir(ventana, self.contador.contar(ventana))
                else:
                    emitir(oracion, tokens_oracion)
                # Sin solapamiento a traves de un chunk huerfano: el
                # solapamiento que `cerrar_chunk()` acaba de dejar en
                # `buffer` pertenece al contenido *antes* de esta oracion
                # gigante, no tiene continuidad real con lo que viene
                # despues de ella.
                buffer, tokens_buffer, hay_contenido_pendiente = [], 0, False
                continue

            if buffer and tokens_buffer + tokens_oracion > self.max_tokens_chunk:
                cerrar_chunk()

            buffer.append(oracion)
            tokens_buffer += tokens_oracion
            hay_contenido_pendiente = True

            if es_fin_parrafo and tokens_buffer >= self.min_tokens_chunk:
                cerrar_chunk()

        if hay_contenido_pendiente:
            cerrar_chunk()
        return fragmentos
