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
import re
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

# Hueco vertical entre dos bloques consecutivos, relativo a la altura de
# línea estimada del bloque, por encima del cual se considera un salto de
# párrafo real (ver `_separador_entre_bloques`). Solo se consulta cuando el
# bloque anterior ya termina en una oración completa -- ver esa función.
_UMBRAL_HUECO_PARRAFO = 1.35

# Puntuación de cierre de oración, Latina y CJK (mismos caracteres que
# `chunking/sentence_splitter.py`; se duplica aquí en vez de importar para no
# acoplar `extractors` a `chunking`, mismo criterio que esa duplicación).
_RE_PUNTUACION_FINAL = re.compile(r"[.!?。！？][\"'”’)\]】〉》]*$")

# Mismo patrón de detección CJK que `cleaning/dehyphenate.py` y
# `chunking/sentence_splitter.py` (Han + Hangul) -- se duplica aquí por la
# misma razón que esos dos: es una heurística de una línea, más barata que
# la dependencia cruzada entre paquetes. Aquí se consulta carácter por
# carácter (no proporción de todo el bloque) para no pegar dos palabras
# latinas incrustadas en un documento predominantemente CJK -- p.ej. un
# corte justo entre "Stable Video" y "Diffusion" dentro de un párrafo chino.
_RE_CJK = re.compile(r"[一-鿿㐀-䶿가-힣]")


def _separador_de_continuacion(texto_actual: str, texto_siguiente: str) -> str:
    """Separador para dos fragmentos que son la misma oración/párrafo (no un
    salto real): el chino/coreano no usa espacio entre caracteres, así que
    unir con `" "` (correcto para es/en/pt) insertaría un espacio espurio
    dentro de una palabra CJK -- p.ej. "标" + "志着" -> "标 志着" en vez de
    "标志着". Se decide solo por los caracteres justo en el punto de unión,
    no por el bloque completo."""
    if texto_actual and texto_siguiente and _RE_CJK.match(texto_actual[-1]) and _RE_CJK.match(texto_siguiente[0]):
        return ""
    return " "


def _ordenar_bloques_por_columna(bloques: list[tuple], ancho_pagina: float) -> tuple[list[tuple], set[int]]:
    """Devuelve los bloques en orden de lectura y el conjunto de posiciones
    `i` (índice en la lista devuelta) donde hay un salto de columna real:
    ahí el hueco vertical entre `ordenados[i]` y `ordenados[i+1]` no es
    comparable (no son visualmente adyacentes, están lado a lado), así que
    `_separador_entre_bloques` no debe usar su heurística de hueco vertical
    ahí (ver ese docstring para por qué tampoco se puede asumir `\\n\\n`
    ciegamente en cada corte de columna)."""
    if not bloques:
        return [], set()
    punto_medio = ancho_pagina / 2
    cruzan_medio = [b for b in bloques if b[0] < punto_medio < b[2]]
    if len(cruzan_medio) / len(bloques) > _PROPORCION_MAXIMA_BLOQUES_CRUZANDO_MEDIO:
        return sorted(bloques, key=lambda b: (round(b[1], 1), b[0])), set()
    izquierda = sorted((b for b in bloques if b[0] < punto_medio), key=lambda b: b[1])
    derecha = sorted((b for b in bloques if b[0] >= punto_medio), key=lambda b: b[1])
    cortes = {len(izquierda) - 1} if izquierda and derecha else set()
    return izquierda + derecha, cortes


def _altura_linea_bloque(bloque: tuple) -> float | None:
    """Estima la altura de una sola línea dentro de `bloque`, dividiendo su
    altura total por su número de líneas. PyMuPDF termina `bloque[4]` en un
    `\\n` incluso cuando el bloque es de una sola línea visual -- por eso se
    cuenta sobre el texto ya despojado de ese `\\n` final (contarlo sin
    despojar duplicaba el número de líneas estimado y subestimaba a la mitad
    la altura real, ver docs/REVISION_limpieza_P1.md)."""
    alto = bloque[3] - bloque[1]
    num_lineas = bloque[4].strip("\n").count("\n") + 1
    if alto <= 0 or num_lineas <= 0:
        return None
    return alto / num_lineas


def _separador_entre_bloques(actual: tuple, siguiente: tuple, mismo_flujo_columna: bool) -> str:
    """PyMuPDF no siempre agrupa un párrafo entero en un solo `block` — en
    varios PDFs del corpus real (docs/01 §1, "el punto más frágil del
    extractor") devuelve un bloque por línea visual, o corta un párrafo justo
    en el salto de columna de un layout a 2 columnas. Unir *siempre* con
    `\\n\\n` en esos puntos insertaba saltos de párrafo falsos en medio de
    una oración -- a veces en medio de una palabra en CJK, sin espacio que
    la protegiera (visto en el corpus real: F1-AIINDEX-014, "标" | "志着"
    partido al final de una línea; "预" | "训练" partido en un salto de
    columna. Ver docs/REVISION_limpieza_P1.md).

    Regla dura, antes que cualquier heurística geométrica: si el bloque
    actual NO termina en puntuación de cierre de oración, nunca puede ser un
    salto de párrafo real -- se une como continuación (con un espacio), sea
    salto de línea normal o de columna. Partir ahí violaría el requisito de
    completitud lingüística (§3.3) río abajo en el chunker. Solo cuando el
    bloque SÍ termina en una oración completa se decide, por el hueco
    vertical relativo a la altura de línea, si es un párrafo nuevo o solo la
    siguiente oración del mismo párrafo -- y esa comparación de hueco no es
    válida entre columnas distintas."""
    if not _RE_PUNTUACION_FINAL.search(actual[4].strip()):
        return _separador_de_continuacion(actual[4].strip(), siguiente[4].strip())
    if not mismo_flujo_columna:
        return "\n\n"
    hueco = siguiente[1] - actual[3]
    alto_linea = _altura_linea_bloque(actual) or _altura_linea_bloque(siguiente)
    if not alto_linea or hueco > alto_linea * _UMBRAL_HUECO_PARRAFO:
        return "\n\n"
    return _separador_de_continuacion(actual[4].strip(), siguiente[4].strip())


def _texto_bloque_una_linea(bloque: tuple) -> str:
    """Aplana las líneas internas de un bloque multi-línea a un solo
    renglón, decidiendo el espacio entre cada par con el mismo criterio de
    frontera que `_separador_de_continuacion` (evita tanto el espacio
    espurio dentro de una palabra CJK como pegar dos palabras latinas)."""
    lineas = [linea for linea in bloque[4].strip().split("\n") if linea]
    if not lineas:
        return ""
    resultado = lineas[0]
    for linea in lineas[1:]:
        resultado += _separador_de_continuacion(resultado, linea) + linea
    return resultado


def _extraer_texto_en_orden(pagina) -> str:
    bloques = pagina.get_text("blocks")
    bloques_texto = [b for b in bloques if b[6] == _TIPO_BLOQUE_TEXTO and b[4].strip()]
    if not bloques_texto:
        return ""
    ordenados, cortes_columna = _ordenar_bloques_por_columna(bloques_texto, pagina.rect.width)

    partes = [_texto_bloque_una_linea(ordenados[0])]
    for i in range(len(ordenados) - 1):
        actual, siguiente = ordenados[i], ordenados[i + 1]
        separador = _separador_entre_bloques(actual, siguiente, mismo_flujo_columna=i not in cortes_columna)
        partes.append(separador)
        partes.append(_texto_bloque_una_linea(siguiente))
    return "".join(partes)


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
