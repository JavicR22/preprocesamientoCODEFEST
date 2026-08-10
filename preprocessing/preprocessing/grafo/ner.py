"""`GLiNERReconocedor` -- NER multilingüe zero-shot (Sección 7.2, paso 1). Ver
docs/07_grafo_conocimiento.md §2 para la justificación de por qué GLiNER
frente a un NER clásico de etiquetas fijas (PER/ORG/LOC).

No importa `gliner`/`torch` a nivel de módulo: igual que `ContadorTokens`
(chunking/tokenizer.py), la carga del modelo es perezosa para que el resto
del paquete `grafo` sea testeable sin GPU ni la dependencia pesada (ver
CLAUDE.md §4, "cada módulo debe ser testeable de forma aislada").
"""
from __future__ import annotations

import logging
import threading

from preprocessing.grafo.base import ReconocedorEntidades
from preprocessing.grafo.taxonomia import (
    TAXONOMIA_POR_DEFECTO,
    TipoEntidad,
    codigo_desde_etiqueta_gliner,
    etiquetas_gliner,
)
from preprocessing.models import EntidadDetectada, Fragmento

logger = logging.getLogger(__name__)

MODELO_POR_DEFECTO = "urchade/gliner_multi-v2.1"
UMBRAL_CONFIANZA_POR_DEFECTO = 0.4
TAMANO_LOTE_POR_DEFECTO = 8


class GLiNERReconocedor(ReconocedorEntidades):
    """Envuelve un modelo GLiNER (encoder bidireccional tipo BERT, no
    generativo -- clasifica spans de texto contra los embeddings de las
    etiquetas de la taxonomía; no genera texto, cumple la Sección 8.3 del
    reto). Las etiquetas se definen en tiempo de inferencia
    (`taxonomia.py`), sin reentrenar el modelo."""

    def __init__(
        self,
        modelo: str = MODELO_POR_DEFECTO,
        taxonomia: tuple[TipoEntidad, ...] = TAXONOMIA_POR_DEFECTO,
        umbral_confianza: float = UMBRAL_CONFIANZA_POR_DEFECTO,
        device: str = "cpu",
        tamano_lote: int = TAMANO_LOTE_POR_DEFECTO,
    ) -> None:
        self.modelo = modelo
        self.taxonomia = taxonomia
        self.umbral_confianza = umbral_confianza
        self.device = device
        self.tamano_lote = tamano_lote
        self._etiquetas = etiquetas_gliner(taxonomia)
        self._modelo_cargado = None
        self._lock = threading.Lock()

    def _obtener_modelo(self):
        if self._modelo_cargado is None:
            with self._lock:
                if self._modelo_cargado is None:
                    from gliner import GLiNER

                    logger.info("Cargando modelo GLiNER %s (primera llamada)", self.modelo)
                    self._modelo_cargado = GLiNER.from_pretrained(self.modelo).to(self.device)
        return self._modelo_cargado

    def reconocer(self, fragmento: Fragmento) -> list[EntidadDetectada]:
        texto = fragmento.texto
        if not texto.strip():
            return []

        modelo = self._obtener_modelo()
        predicciones = modelo.predict_entities(
            texto, self._etiquetas, threshold=self.umbral_confianza
        )

        return self._a_entidades(predicciones, fragmento)

    def reconocer_lote(self, fragmentos: list[Fragmento]) -> list[list[EntidadDetectada]]:
        """Una sola pasada por el modelo para todo el lote (`GLiNER.inference`,
        con su propio `DataLoader`/`batch_size` interno) en vez de un
        `predict_entities` por chunk -- con GPU, procesar de a un chunk deja
        la tarjeta subutilizada; ver docs/07_grafo_conocimiento.md §7."""
        if not fragmentos:
            return []

        modelo = self._obtener_modelo()
        # Los fragmentos vacíos no se le pasan al modelo (algunos backends de
        # GLiNER no aceptan cadenas vacías en el lote); se reinsertan como
        # lista vacía en su posición original al final.
        indices_con_texto = [i for i, f in enumerate(fragmentos) if f.texto.strip()]
        resultados: list[list[EntidadDetectada]] = [[] for _ in fragmentos]
        if not indices_con_texto:
            return resultados

        textos = [fragmentos[i].texto for i in indices_con_texto]
        predicciones_por_texto = modelo.inference(
            textos, self._etiquetas, threshold=self.umbral_confianza, batch_size=self.tamano_lote
        )

        for idx, predicciones in zip(indices_con_texto, predicciones_por_texto):
            resultados[idx] = self._a_entidades(predicciones, fragmentos[idx])

        return resultados

    def _a_entidades(self, predicciones: list[dict], fragmento: Fragmento) -> list[EntidadDetectada]:
        entidades = []
        for p in predicciones:
            codigo = codigo_desde_etiqueta_gliner(p["label"], self.taxonomia)
            entidades.append(
                EntidadDetectada(
                    texto=p["text"],
                    tipo=codigo,
                    inicio=p["start"],
                    fin=p["end"],
                    confianza=float(p["score"]),
                    chunk_id=fragmento.chunk_id,
                    doc_id=fragmento.doc_id,
                    fenomeno=fragmento.fenomeno,
                )
            )
        return entidades
