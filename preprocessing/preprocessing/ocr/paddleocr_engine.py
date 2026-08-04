"""`PaddleOCRVLEngine` — motor OCR principal (PaddleOCR-VL-1.6).

Ver docs/02_ocr_multilingue.md §2 y §6. Import perezoso de `paddleocr`: el
paquete es pesado (requiere `paddlepaddle`) y no debe ser una dependencia dura
para importar este módulo ni para correr los tests unitarios sin GPU (docs/00
§4, "cada módulo debe ser testeable de forma aislada" — los tests mockean
`reconocer` o `_motor`, nunca cargan el modelo real).

Nota de integración: la API exacta de `paddleocr.PaddleOCR` puede variar
entre versiones del checkpoint PaddleOCR-VL (docs/02 §6 pide verificar el
nombre exacto del checkpoint al momento de desplegar). `_cargar_motor` es el
único punto que habría que ajustar si la versión instalada expone una firma
distinta.
"""
from __future__ import annotations

from typing import ClassVar

from PIL import Image

from preprocessing.models import ResultadoOCR
from preprocessing.ocr.base import BaseOCREngine


class PaddleOCRVLEngine(BaseOCREngine):
    idiomas_soportados: ClassVar[set[str]] = {"es", "en", "ko", "zh", "pt"}
    nombre_metodo: ClassVar[str] = "ocr_paddleocr"

    def __init__(self, usar_gpu: bool = True) -> None:
        self.usar_gpu = usar_gpu
        self._motor = None

    def _cargar_motor(self):
        if self._motor is None:
            from paddleocr import PaddleOCR  # import pesado, solo al primer uso real

            self._motor = PaddleOCR(use_angle_cls=True, lang="ch", use_gpu=self.usar_gpu)
        return self._motor

    def reconocer(self, imagen: Image.Image, idioma_hint: str | None) -> ResultadoOCR:
        import numpy as np

        motor = self._cargar_motor()
        arreglo = np.array(imagen.convert("RGB"))
        resultado_crudo = motor.ocr(arreglo, cls=True) or []

        lineas: list[str] = []
        confianzas: list[float] = []
        for pagina_resultado in resultado_crudo:
            for _caja, (texto, confianza) in pagina_resultado or []:
                lineas.append(texto)
                confianzas.append(confianza)

        confianza_promedio = sum(confianzas) / len(confianzas) if confianzas else 0.0
        return ResultadoOCR(
            texto="\n".join(lineas),
            confianza=confianza_promedio,
            idioma_detectado=None,
        )
