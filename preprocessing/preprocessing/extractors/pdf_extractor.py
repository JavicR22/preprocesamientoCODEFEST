"""`PDFExtractor` — el caso más delicado (759 archivos), docs/01_extraccion_texto.md §1.

Decide página por página si usa texto nativo u OCR, preservando orden de
lectura. Usa PyMuPDF (`fitz`) por las razones dadas en docs/01 §1.

**Calibración de `umbral_densidad_texto`**: la especificación del reto
sugiere "~50 caracteres alfanuméricos por cm²" solo como punto de partida a
calibrar (docs/01 §1 punto 2). Se midió sobre una muestra real de 60 PDFs /
3094 páginas del corpus: el texto nativo genuino mide 0.08-6.4 caracteres/cm²
(mediana 2.7; percentil 10 en 0.59), mientras que páginas realmente
escaneadas (sin capa de texto) miden 0.0. Un umbral de 50 habría enviado a
OCR el 100% de las páginas nativas del corpus — el default calibrado y usado
aquí es **0.5** (bajo el percentil 10 de contenido real, por encima del ruido
típico de una sola línea/número de página aislado, que mide <0.1).

**Heurística de columnas** (documentada aquí porque, tal como advierte
docs/01 §1, es el punto más frágil del extractor): se usa `get_text("blocks")`
y se decide si el layout es de 1 o 2 columnas mirando qué proporción de
bloques cruza el punto medio horizontal de la página. Si más del 30% de los
bloques cruza el medio (títulos, tablas anchas, figuras a ancho completo), se
asume una sola columna y se ordena por `y0` y luego `x0`. Si no, se asume 2
columnas: se separan los bloques por lado del punto medio, cada lado se
ordena por `y0`, y se concatena izquierda seguida de derecha. No se maneja
el caso general de 3+ columnas — no apareció evidencia de eso en el corpus
calibrado (papers de CSET/SIPRI/SWF son predominantemente 1 o 2 columnas).
"""
from __future__ import annotations

import logging
from pathlib import Path

from PIL import Image

from preprocessing.cleaning.language_id import detectar_idioma
from preprocessing.extractors.base import BaseExtractor
from preprocessing.models import ExtractionResult, PaginaExtraida, RegistroInventario
from preprocessing.ocr.router import OCRRouter, inferir_hint_desde_nombre_archivo

logger = logging.getLogger(__name__)

_PROPORCION_MAXIMA_BLOQUES_CRUZANDO_MEDIO = 0.3
_MIN_CARACTERES_PARA_HINT_DINAMICO = 200
_TIPO_BLOQUE_TEXTO = 0


def _ordenar_bloques_por_columna(bloques: list[tuple], ancho_pagina: float) -> list[tuple]:
    if not bloques:
        return []
    punto_medio = ancho_pagina / 2
    cruzan_medio = [b for b in bloques if b[0] < punto_medio < b[2]]
    if len(cruzan_medio) / len(bloques) > _PROPORCION_MAXIMA_BLOQUES_CRUZANDO_MEDIO:
        return sorted(bloques, key=lambda b: (round(b[1], 1), b[0]))
    izquierda = sorted((b for b in bloques if b[0] < punto_medio), key=lambda b: b[1])
    derecha = sorted((b for b in bloques if b[0] >= punto_medio), key=lambda b: b[1])
    return izquierda + derecha


def _extraer_texto_en_orden(pagina) -> str:
    bloques = pagina.get_text("blocks")
    bloques_texto = [b for b in bloques if b[6] == _TIPO_BLOQUE_TEXTO and b[4].strip()]
    if not bloques_texto:
        return ""
    ordenados = _ordenar_bloques_por_columna(bloques_texto, pagina.rect.width)
    return "\n\n".join(b[4].strip() for b in ordenados)


def _calcular_densidad_texto(texto: str, pagina) -> float:
    """Caracteres alfanuméricos por cm² de página (docs/01 §1 punto 2)."""
    alfanumericos = sum(1 for c in texto if c.isalnum())
    ancho_cm = pagina.rect.width / 72 * 2.54
    alto_cm = pagina.rect.height / 72 * 2.54
    area_cm2 = ancho_cm * alto_cm
    return alfanumericos / area_cm2 if area_cm2 > 0 else 0.0


class PDFExtractor(BaseExtractor):
    def __init__(
        self,
        router: OCRRouter,
        umbral_densidad_texto: float = 0.5,
        dpi_render_para_ocr: int = 250,
        max_paginas_ocr_por_corrida: int | None = None,
    ) -> None:
        self.router = router
        self.umbral_densidad_texto = umbral_densidad_texto
        self.dpi_render_para_ocr = dpi_render_para_ocr
        self.max_paginas_ocr_por_corrida = max_paginas_ocr_por_corrida
        # Compartido entre documentos de la misma corrida del pipeline, para
        # poder acotar el volumen total de páginas OCR (docs/02 §7).
        self._paginas_ocr_procesadas_en_corrida = 0

    def puede_procesar(self, registro: RegistroInventario) -> bool:
        return registro.tipo == "PDF"

    def _hint_para_pagina(self, hint_documento: str | None, texto_nativo_acumulado: str) -> str | None:
        if hint_documento:
            return hint_documento
        if len(texto_nativo_acumulado) >= _MIN_CARACTERES_PARA_HINT_DINAMICO:
            # docs/02 §4 punto 2: coherencia intra-documento, con una
            # heurística barata (no el IdentificadorIdioma completo de 2.2,
            # que pertenece a la etapa de limpieza).
            idioma = detectar_idioma(texto_nativo_acumulado[-2000:])
            return idioma if idioma != "und" else None
        return None

    def extraer(self, registro: RegistroInventario, ruta_absoluta: Path) -> ExtractionResult:
        import fitz

        documento = fitz.open(ruta_absoluta)
        advertencias: list[str] = []
        paginas: list[PaginaExtraida] = []
        hint_documento = inferir_hint_desde_nombre_archivo(registro.nombre_estandarizado)
        texto_nativo_acumulado = ""

        try:
            for numero_pagina in range(documento.page_count):
                pagina = documento[numero_pagina]
                texto_nativo = _extraer_texto_en_orden(pagina)
                densidad = _calcular_densidad_texto(texto_nativo, pagina)

                if texto_nativo.strip() and densidad >= self.umbral_densidad_texto:
                    paginas.append(
                        PaginaExtraida(numero_pagina=numero_pagina, texto=texto_nativo, metodo="texto_nativo")
                    )
                    texto_nativo_acumulado += "\n" + texto_nativo
                    continue

                if not pagina.get_images():
                    paginas.append(
                        PaginaExtraida(numero_pagina=numero_pagina, texto="", metodo="sin_texto_relevante")
                    )
                    advertencias.append(f"página {numero_pagina}: sin texto nativo ni imágenes")
                    continue

                if (
                    self.max_paginas_ocr_por_corrida is not None
                    and self._paginas_ocr_procesadas_en_corrida >= self.max_paginas_ocr_por_corrida
                ):
                    paginas.append(
                        PaginaExtraida(numero_pagina=numero_pagina, texto="", metodo="sin_texto_relevante")
                    )
                    advertencias.append(
                        f"página {numero_pagina}: OCR omitido por límite ocr.max_paginas_por_corrida"
                    )
                    continue

                hint = self._hint_para_pagina(hint_documento, texto_nativo_acumulado)
                pixmap = pagina.get_pixmap(dpi=self.dpi_render_para_ocr, colorspace=fitz.csRGB)
                imagen = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
                resultado_ocr = self.router.reconocer(imagen, hint)
                self._paginas_ocr_procesadas_en_corrida += 1

                if resultado_ocr.confianza < self.router.umbral_confianza_reintento:
                    advertencias.append(f"ocr_baja_confianza: pág. {numero_pagina}")

                paginas.append(
                    PaginaExtraida(
                        numero_pagina=numero_pagina,
                        texto=resultado_ocr.texto,
                        metodo=self.router.ultimo_motor_usado,
                        confianza_ocr=resultado_ocr.confianza,
                    )
                )
        finally:
            documento.close()

        return ExtractionResult(
            doc_id=registro.doc_id,
            fuente=registro.nombre_estandarizado,
            formato="pdf",
            paginas=paginas,
            advertencias=advertencias,
        )
