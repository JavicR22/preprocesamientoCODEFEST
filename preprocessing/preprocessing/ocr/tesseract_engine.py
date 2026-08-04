"""`TesseractEngine` — fallback sin GPU (docs/02_ocr_multilingue.md §2, §3, §6).

Se activa automáticamente si no hay GPU disponible. Requiere el binario de
sistema `tesseract-ocr` con los paquetes de idioma `spa`, `eng`, `por`,
`kor`, `chi_sim`, `chi_tra` instalados — el import de `pytesseract` es
perezoso para no romper el import del módulo en máquinas sin el binario.
"""
from __future__ import annotations

from typing import ClassVar

from PIL import Image

from preprocessing.models import ResultadoOCR
from preprocessing.ocr.base import BaseOCREngine

_MAPA_IDIOMA_A_PAQUETE = {
    "es": "spa",
    "en": "eng",
    "pt": "por",
    "ko": "kor",
    "zh": "chi_sim",
}
# docs/02 §3: sin idioma_hint, correr primero una pasada rápida con el
# paquete combinado script/Latin + chi_sim + kor y usar el resultado de mayor
# confianza.
_PAQUETES_SIN_HINT = ["spa+eng+por", "chi_sim", "kor"]


def _confianza_promedio(datos: dict) -> float:
    valores = [int(c) for c in datos.get("conf", []) if str(c).lstrip("-").isdigit()]
    validos = [c for c in valores if c >= 0]
    if not validos:
        return 0.0
    return (sum(validos) / len(validos)) / 100.0


class TesseractEngine(BaseOCREngine):
    idiomas_soportados: ClassVar[set[str]] = set(_MAPA_IDIOMA_A_PAQUETE.keys())
    nombre_metodo: ClassVar[str] = "ocr_tesseract"

    def reconocer(self, imagen: Image.Image, idioma_hint: str | None) -> ResultadoOCR:
        import pytesseract
        from pytesseract import Output

        if idioma_hint and idioma_hint in _MAPA_IDIOMA_A_PAQUETE:
            paquete = _MAPA_IDIOMA_A_PAQUETE[idioma_hint]
            texto = pytesseract.image_to_string(imagen, lang=paquete)
            datos = pytesseract.image_to_data(imagen, lang=paquete, output_type=Output.DICT)
            return ResultadoOCR(
                texto=texto, confianza=_confianza_promedio(datos), idioma_detectado=idioma_hint
            )

        candidatos: list[ResultadoOCR] = []
        for paquete in _PAQUETES_SIN_HINT:
            try:
                texto = pytesseract.image_to_string(imagen, lang=paquete)
                datos = pytesseract.image_to_data(imagen, lang=paquete, output_type=Output.DICT)
            except Exception:  # paquete de idioma no instalado en este sistema
                continue
            candidatos.append(
                ResultadoOCR(texto=texto, confianza=_confianza_promedio(datos), idioma_detectado=None)
            )

        if not candidatos:
            return ResultadoOCR(texto="", confianza=0.0, idioma_detectado=None)
        return max(candidatos, key=lambda r: r.confianza)
