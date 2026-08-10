"""`CleaningPipeline` — orquesta los 5 pasos de limpieza (Sección 2.2).

Orden fijo:
1. NormalizadorUnicode
2. RemovedorBoilerplate
3. Deshifenador
4. FiltroRuido
5. IdentificadorIdioma

Boilerplate va antes que Deshifenador (invertido respecto al orden original
de docs/03_limpieza_normalizacion.md): `_empalmar_entre_paginas` busca el
guion de corte al final del *texto de la página*, pero si el pie de página y
la numeración todavía no se removieron, esa posición casi nunca es el final
real de la última palabra — el empalme entre páginas fallaba en ~93% de los
casos que debía resolver. La detección de boilerplate no depende de la
deshifenación (compara líneas de encabezado/pie completas, no fragmentos
cortados por guion), así que invertir el orden es seguro
(docs/REVISION_limpieza_P1.md #3).
"""
from __future__ import annotations

from preprocessing.cleaning.base import PasoLimpieza
from preprocessing.cleaning.boilerplate import RemovedorBoilerplate
from preprocessing.cleaning.dehyphenate import Deshifenador
from preprocessing.cleaning.language_id import CODIGO_IDIOMA_INDETERMINADO, IdentificadorIdioma
from preprocessing.cleaning.noise_filter import FiltroRuido
from preprocessing.cleaning.normalizer import NormalizadorUnicode
from preprocessing.models import DocumentoLimpio, ExtractionResult, PaginaExtraida, RegistroInventario

__all__ = [
    "PasoLimpieza",
    "NormalizadorUnicode",
    "Deshifenador",
    "RemovedorBoilerplate",
    "FiltroRuido",
    "IdentificadorIdioma",
    "CleaningPipeline",
    "construir_pipeline_por_defecto",
]

_FIN_ORACION = (".", "!", "?", ":", ";", "»", "”", '"', ")")

# Formatos donde una "página" es un corte físico de PyMuPDF que puede caer a
# mitad de oración (docs/REVISION_limpieza_P1.md #1). En el resto de formatos
# cada `PaginaExtraida` ya es una unidad completa por construcción — una fila
# de CSV/XLSX (docs/01 §2.1: "cada fila puede tratarse como una unidad de
# fragmentación independiente"), un artículo JSON completo, un archivo TXT
# completo — así que aplicarles la heurística de fin de oración pegaría filas
# de tabla que no terminan en puntuación con un espacio en vez de separarlas.
_FORMATOS_CON_CORTE_DE_PAGINA_FISICO = {"pdf"}


def _unir_paginas(paginas: list[PaginaExtraida], formato: str) -> str:
    """Concatena el texto de las páginas.

    Para `_FORMATOS_CON_CORTE_DE_PAGINA_FISICO`: elige el separador según si
    la página anterior cerró una oración. `"\\n\\n".join(...)` a secas
    fabrica fronteras de párrafo falsas: el 49.5% de las páginas de PDF del
    corpus termina a mitad de oración (el corte de página, no de párrafo), y
    `docs/03 §1` documenta que la Sección 3 (chunking) depende de `\\n\\n`
    como señal de fin de párrafo. Insertar `\\n\\n` ahí viola el requisito
    duro §3.3 ("ninguna oración puede quedar partida entre chunks") dos
    etapas más abajo.

    Para el resto de formatos: `\\n\\n` siempre, cada página ya es una unidad
    completa (ver nota de `_FORMATOS_CON_CORTE_DE_PAGINA_FISICO`).
    """
    if formato not in _FORMATOS_CON_CORTE_DE_PAGINA_FISICO:
        return "\n\n".join(p.texto for p in paginas if p.texto.strip())

    partes: list[str] = []
    for pagina in paginas:
        texto = pagina.texto.strip()
        if not texto:
            continue
        if partes:
            fin_anterior = partes[-1].rstrip()
            cierra_oracion = fin_anterior.endswith(_FIN_ORACION)
            empieza_minuscula = texto[:1].islower()
            partes.append("\n\n" if (cierra_oracion and not empieza_minuscula) else " ")
        partes.append(texto)
    return "".join(partes)


class CleaningPipeline:
    def __init__(self, pasos: list[PasoLimpieza]) -> None:
        self.pasos = pasos

    def ejecutar(
        self, resultado: ExtractionResult, registro: RegistroInventario
    ) -> DocumentoLimpio:
        """Aplica los pasos en orden y arma el `DocumentoLimpio` final.

        `registro` se pasa aparte de `resultado` porque `fenomeno` es dato
        del inventario (docs/04), no de la extracción — `ExtractionResult`
        no lo carga (ver docs/00_arquitectura.md §3).
        """
        paginas = resultado.paginas
        advertencias = list(resultado.advertencias)
        paso_idioma: IdentificadorIdioma | None = None

        for paso in self.pasos:
            if not paso.aplica_a(resultado.formato):
                continue
            paginas = paso.aplicar(paginas)
            advertencias.extend(getattr(paso, "ultimas_advertencias", []))
            if isinstance(paso, IdentificadorIdioma):
                paso_idioma = paso

        if paso_idioma is not None:
            idioma_predominante = paso_idioma.idioma_predominante
            idiomas_detectados = paso_idioma.idiomas_detectados
        else:
            idioma_predominante = CODIGO_IDIOMA_INDETERMINADO
            idiomas_detectados = {}

        texto_completo = _unir_paginas(paginas, resultado.formato)

        return DocumentoLimpio(
            doc_id=resultado.doc_id,
            fuente=resultado.fuente,
            fenomeno=registro.fenomeno_numero,
            formato=resultado.formato,
            idioma_predominante=idioma_predominante,
            idiomas_detectados=idiomas_detectados,
            paginas=paginas,
            texto_completo=texto_completo,
            advertencias=advertencias,
            ruta_relativa=registro.ruta_relativa,
        )


def construir_pipeline_por_defecto(
    umbral_repeticion_boilerplate: float = 0.6,
    umbral_ratio_ruido: float = 0.5,
) -> CleaningPipeline:
    return CleaningPipeline(
        [
            NormalizadorUnicode(),
            RemovedorBoilerplate(umbral_repeticion=umbral_repeticion_boilerplate),
            Deshifenador(),
            FiltroRuido(umbral_ratio_ruido=umbral_ratio_ruido),
            IdentificadorIdioma(),
        ]
    )
