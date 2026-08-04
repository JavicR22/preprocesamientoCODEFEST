"""`OCRRouter` — decide motor y maneja reintento/confianza (docs/02 §2, §4, §5).

También expone `inferir_hint_desde_nombre_archivo` (la pista barata de
nombre de archivo/observatorio de docs/02 §4 punto 1) para que los
extractores no dupliquen esta heurística.
"""
from __future__ import annotations

import logging
import re
import threading

from PIL import Image

from preprocessing.config import OCRConfig
from preprocessing.models import ResultadoOCR
from preprocessing.ocr.base import BaseOCREngine
from preprocessing.ocr.paddleocr_engine import PaddleOCRVLEngine
from preprocessing.ocr.tesseract_engine import TesseractEngine
from preprocessing.ocr.unlimited_ocr_engine import UnlimitedOCREngine

logger = logging.getLogger(__name__)

_FABRICA_MOTORES = {
    "paddleocr_vl": PaddleOCRVLEngine,
    "unlimited_ocr": UnlimitedOCREngine,
    "tesseract": lambda usar_gpu=False: TesseractEngine(),
}

# docs/02 §4 punto 1: pista barata por nombre de archivo, usada como hint, nunca
# como verdad absoluta. Calibrado contra el corpus real (p.ej.
# AIINDEX_ai-index-2025-chinese-version.pdf).
_PATRONES_HINT_NOMBRE = [
    (re.compile(r"chinese[-_]version|zh[-_](cn|tw)", re.IGNORECASE), "zh"),
    (re.compile(r"korean[-_]version|[-_]ko(\.|[-_])", re.IGNORECASE), "ko"),
    (re.compile(r"spanish[-_]version|[-_]es(\.|[-_])", re.IGNORECASE), "es"),
    (re.compile(r"portuguese[-_]version|[-_]pt(\.|[-_])", re.IGNORECASE), "pt"),
    (re.compile(r"english[-_]version|[-_]en(\.|[-_])", re.IGNORECASE), "en"),
]


def inferir_hint_desde_nombre_archivo(nombre_archivo: str) -> str | None:
    for patron, idioma in _PATRONES_HINT_NOMBRE:
        if patron.search(nombre_archivo):
            return idioma
    return None


def hay_gpu_disponible() -> bool:
    try:
        import torch
    except ImportError:
        return False
    if torch.cuda.is_available():
        return True
    mps = getattr(torch.backends, "mps", None)
    return bool(mps and mps.is_available())


class OCRRouter:
    def __init__(
        self,
        motor_principal: BaseOCREngine,
        motor_alterno: BaseOCREngine | None,
        umbral_confianza_reintento: float,
    ) -> None:
        self.motor_principal = motor_principal
        self.motor_alterno = motor_alterno
        self.umbral_confianza_reintento = umbral_confianza_reintento
        # Serializa el acceso a los motores: si corren en GPU, varios workers
        # en paralelo saturarían VRAM (docs/05_configuracion_y_cli.md §4).
        self._lock = threading.Lock()
        # Motor que produjo el último `ResultadoOCR` devuelto por `reconocer`;
        # los extractores lo leen justo después para fijar `PaginaExtraida.metodo`.
        self.ultimo_motor_usado: str = self.motor_principal.nombre_metodo

    def reconocer(self, imagen: Image.Image, idioma_hint: str | None = None) -> ResultadoOCR:
        with self._lock:
            resultado = self.motor_principal.reconocer(imagen, idioma_hint)
        self.ultimo_motor_usado = self.motor_principal.nombre_metodo

        if resultado.confianza < self.umbral_confianza_reintento and self.motor_alterno is not None:
            logger.debug(
                "Confianza OCR baja (%.2f) con motor principal, reintentando con motor alterno",
                resultado.confianza,
            )
            with self._lock:
                resultado_alterno = self.motor_alterno.reconocer(imagen, idioma_hint)
            if resultado_alterno.confianza > resultado.confianza:
                resultado = resultado_alterno
                self.ultimo_motor_usado = self.motor_alterno.nombre_metodo
            # Nunca reintentar en bucle ni escalar a un tercer motor (docs/02 §5).

        return resultado


def construir_router_desde_config(ocr_config: OCRConfig) -> OCRRouter:
    usar_gpu = ocr_config.usar_gpu and hay_gpu_disponible()
    if ocr_config.usar_gpu and not usar_gpu:
        logger.warning(
            "GPU solicitada en config pero no disponible: usando TesseractEngine "
            "como fallback sin GPU (docs/02_ocr_multilingue.md §2)"
        )

    if not usar_gpu:
        return OCRRouter(
            motor_principal=TesseractEngine(),
            motor_alterno=None,
            umbral_confianza_reintento=ocr_config.umbral_confianza_reintento,
        )

    motor_principal = _FABRICA_MOTORES[ocr_config.motor_principal](usar_gpu=usar_gpu)
    motor_alterno = (
        _FABRICA_MOTORES[ocr_config.motor_alterno](usar_gpu=usar_gpu)
        if ocr_config.motor_alterno
        else None
    )
    return OCRRouter(motor_principal, motor_alterno, ocr_config.umbral_confianza_reintento)
