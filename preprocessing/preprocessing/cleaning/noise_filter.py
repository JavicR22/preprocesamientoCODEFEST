"""`FiltroRuido` — descarta líneas basura post-OCR.

Ver docs/03_limpieza_normalizacion.md §4. No corrige errores de OCR carácter
por carácter (fuera de alcance) — solo descarta líneas claramente ilegibles.
Corre sobre cualquier página (también nativas, sin efecto notable ahí), y
aplica mayor severidad en páginas con `confianza_ocr` baja.
"""
from __future__ import annotations

from preprocessing.cleaning.base import PasoLimpieza
from preprocessing.models import PaginaExtraida

# Caracteres considerados "válidos" además de alfanuméricos/espacio: puntuación
# y símbolos comunes en los 5 idiomas del corpus (es/en/ko/zh/pt), incluyendo
# signos de apertura en español y símbolos monetarios frecuentes en datasets.
_CARACTERES_VALIDOS_EXTRA = set(".,;:!?¿¡'\"()[]{}%$€£¥ºª/\\-–—…°")

# Umbral por defecto de confianza OCR bajo el cual se aplica más severidad;
# coincide con `ocr.umbral_confianza_reintento` (docs/02_ocr_multilingue.md §5)
# porque es el mismo punto de corte que ya usa el pipeline para considerar
# "OCR poco confiable".
_UMBRAL_CONFIANZA_BAJA_DEFECTO = 0.55
_FACTOR_SEVERIDAD_BAJA_CONFIANZA = 0.7


def calcular_ratio_ruido(linea: str) -> float:
    caracteres = [c for c in linea if not c.isspace()]
    if not caracteres:
        return 0.0
    validos = sum(1 for c in caracteres if c.isalnum() or c in _CARACTERES_VALIDOS_EXTRA)
    return 1 - (validos / len(caracteres))


class FiltroRuido(PasoLimpieza):
    def __init__(
        self,
        umbral_ratio_ruido: float = 0.5,
        umbral_confianza_baja: float = _UMBRAL_CONFIANZA_BAJA_DEFECTO,
        factor_severidad_baja_confianza: float = _FACTOR_SEVERIDAD_BAJA_CONFIANZA,
    ) -> None:
        self.umbral_ratio_ruido = umbral_ratio_ruido
        self.umbral_confianza_baja = umbral_confianza_baja
        self.factor_severidad_baja_confianza = factor_severidad_baja_confianza
        self.ultimas_advertencias: list[str] = []

    def aplicar(self, paginas: list[PaginaExtraida]) -> list[PaginaExtraida]:
        self.ultimas_advertencias = []
        total_descartadas = 0
        resultado: list[PaginaExtraida] = []
        for pagina in paginas:
            umbral = self.umbral_ratio_ruido
            if pagina.confianza_ocr is not None and pagina.confianza_ocr < self.umbral_confianza_baja:
                umbral *= self.factor_severidad_baja_confianza

            lineas_nuevas = []
            for linea in pagina.texto.split("\n"):
                if not linea.strip() or calcular_ratio_ruido(linea) <= umbral:
                    lineas_nuevas.append(linea)
                else:
                    total_descartadas += 1
            resultado.append(
                PaginaExtraida(
                    numero_pagina=pagina.numero_pagina,
                    texto="\n".join(lineas_nuevas),
                    metodo=pagina.metodo,
                    confianza_ocr=pagina.confianza_ocr,
                )
            )

        if total_descartadas:
            mensaje = f"{total_descartadas} líneas descartadas por FiltroRuido"
            self.ultimas_advertencias.append(mensaje)
        return resultado
