"""`CleaningPipeline` — orquesta los 5 pasos de limpieza (Sección 2.2).

Orden fijo, documentado en docs/03_limpieza_normalizacion.md (encabezado):
1. NormalizadorUnicode
2. Deshifenador
3. RemovedorBoilerplate
4. FiltroRuido
5. IdentificadorIdioma
"""
from __future__ import annotations

from preprocessing.cleaning.base import PasoLimpieza
from preprocessing.cleaning.boilerplate import RemovedorBoilerplate
from preprocessing.cleaning.dehyphenate import Deshifenador
from preprocessing.cleaning.language_id import CODIGO_IDIOMA_INDETERMINADO, IdentificadorIdioma
from preprocessing.cleaning.noise_filter import FiltroRuido
from preprocessing.cleaning.normalizer import NormalizadorUnicode
from preprocessing.models import DocumentoLimpio, ExtractionResult, RegistroInventario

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

        texto_completo = "\n\n".join(p.texto for p in paginas if p.texto.strip())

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
        )


def construir_pipeline_por_defecto(
    umbral_repeticion_boilerplate: float = 0.6,
    umbral_ratio_ruido: float = 0.5,
) -> CleaningPipeline:
    return CleaningPipeline(
        [
            NormalizadorUnicode(),
            Deshifenador(),
            RemovedorBoilerplate(umbral_repeticion=umbral_repeticion_boilerplate),
            FiltroRuido(umbral_ratio_ruido=umbral_ratio_ruido),
            IdentificadorIdioma(),
        ]
    )
