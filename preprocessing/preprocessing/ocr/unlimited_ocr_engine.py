"""`UnlimitedOCREngine` — motor alterno (baidu/Unlimited-OCR), no activo por
defecto (docs/02_ocr_multilingue.md §2). Útil para PDFs escaneados muy
extensos donde procesar página por página con PaddleOCR sea lento.

Import perezoso de `transformers`/`torch` por la misma razón que
`paddleocr_engine.py`: no debe bloquear el import del módulo ni los tests
unitarios en máquinas sin GPU. Nota de integración: la firma exacta de
`AutoModel`/`.chat()` debe verificarse contra el `README` de
`huggingface.co/baidu/Unlimited-OCR` en el momento de desplegar (docs/02 §6);
este wrapper sigue el patrón estándar de los modelos VLM-OCR de esa familia
(DeepSeek-OCR / GOT-OCR2.0), que exponen un método de inferencia único que
recibe una imagen y devuelve texto (a veces en Markdown).
"""
from __future__ import annotations

from typing import ClassVar

from PIL import Image

from preprocessing.models import ResultadoOCR
from preprocessing.ocr.base import BaseOCREngine

_NOMBRE_MODELO = "baidu/Unlimited-OCR"


class UnlimitedOCREngine(BaseOCREngine):
    idiomas_soportados: ClassVar[set[str]] = {"es", "en", "ko", "zh", "pt"}
    nombre_metodo: ClassVar[str] = "ocr_unlimited"

    def __init__(self, usar_gpu: bool = True) -> None:
        self.usar_gpu = usar_gpu
        self._modelo = None
        self._tokenizer = None

    def _cargar_modelo(self):
        if self._modelo is None:
            from transformers import AutoModel, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(
                _NOMBRE_MODELO, trust_remote_code=True
            )
            modelo = AutoModel.from_pretrained(_NOMBRE_MODELO, trust_remote_code=True)
            self._modelo = modelo.cuda().eval() if self.usar_gpu else modelo.eval()
        return self._modelo, self._tokenizer

    def reconocer(self, imagen: Image.Image, idioma_hint: str | None) -> ResultadoOCR:
        modelo, tokenizer = self._cargar_modelo()
        texto = modelo.chat(tokenizer, imagen, ocr_type="ocr")
        # El modelo no reporta una confianza numérica nativa en su API de chat;
        # se asume confianza alta fija cuando produce texto no vacío, y baja
        # cuando no reconoce nada (el OCRRouter decide si reintentar según
        # `ocr.umbral_confianza_reintento`, docs/02 §5).
        confianza = 0.9 if texto and texto.strip() else 0.0
        return ResultadoOCR(texto=texto or "", confianza=confianza, idioma_detectado=None)
