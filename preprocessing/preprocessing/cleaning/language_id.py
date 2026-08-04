"""`IdentificadorIdioma` — detección de idioma por página/fragmento.

Ver docs/03_limpieza_normalizacion.md §5.

**Decisión de dependencia**: el documento de diseño recomienda fastText
`lid.176` pero explícitamente permite `langdetect` como alternativa más
liviana ("con la salvedad de que es menos preciso en textos cortos o
mixtos" — aceptable aquí porque cada `PaginaExtraida` suele tener texto
suficiente, y evita fijar una dependencia binaria de ~130MB para un LID que
no es el foco del reto). Se usa `langdetect`, fijando `DetectorFactory.seed`
para resultados reproducibles entre corridas (por defecto es no-determinista
en textos ambiguos).

**Bug real encontrado y corregido durante la calibración**: `langdetect` no
es thread-safe — su estado interno (`DetectorFactory`/generador aleatorio
seedeado) se corrompe bajo llamadas concurrentes. Se verificó empíricamente
procesando el mismo documento real con `ejecucion.num_workers=1` (resultado
correcto: "en" con proporción 1.0) vs `num_workers=4` (resultado corrupto:
"af"/"ca"). `Pipeline` corre con `ThreadPoolExecutor` (ver pipeline.py), así
que aquí se serializa cada llamada a `detect()` con un lock — mismo patrón
que `OCRRouter` usa para sus motores (ver ocr/router.py).
"""
from __future__ import annotations

import threading

from langdetect import DetectorFactory, detect
from langdetect.lang_detect_exception import LangDetectException

from preprocessing.cleaning.base import PasoLimpieza
from preprocessing.models import PaginaExtraida

DetectorFactory.seed = 0
_lock_deteccion = threading.Lock()

# langdetect distingue variantes de chino que la Tabla 1 del reto no pide
# (exige "zh" como código ISO 639-1 único, ver docs/03 §5).
_ALIAS_A_ISO639_1 = {"zh-cn": "zh", "zh-tw": "zh"}

CODIGO_IDIOMA_INDETERMINADO = "und"


def detectar_idioma(texto: str) -> str:
    texto = texto.strip()
    if not texto:
        return CODIGO_IDIOMA_INDETERMINADO
    try:
        with _lock_deteccion:
            codigo = detect(texto)
    except LangDetectException:
        return CODIGO_IDIOMA_INDETERMINADO
    return _ALIAS_A_ISO639_1.get(codigo, codigo)


class IdentificadorIdioma(PasoLimpieza):
    def __init__(self) -> None:
        # Resultados de la última ejecución; `CleaningPipeline` los lee justo
        # después de llamar a `aplicar` para poblar `DocumentoLimpio`.
        self.idioma_predominante: str = CODIGO_IDIOMA_INDETERMINADO
        self.idiomas_detectados: dict[str, float] = {}

    def aplicar(self, paginas: list[PaginaExtraida]) -> list[PaginaExtraida]:
        """No modifica el texto — solo produce metadata (docs/03 §5)."""
        caracteres_por_idioma: dict[str, int] = {}
        total_caracteres = 0

        for pagina in paginas:
            texto = pagina.texto.strip()
            if not texto:
                continue
            idioma = detectar_idioma(texto)
            caracteres_por_idioma[idioma] = caracteres_por_idioma.get(idioma, 0) + len(texto)
            total_caracteres += len(texto)

        if total_caracteres == 0:
            self.idioma_predominante = CODIGO_IDIOMA_INDETERMINADO
            self.idiomas_detectados = {}
        else:
            self.idiomas_detectados = {
                idioma: n / total_caracteres for idioma, n in caracteres_por_idioma.items()
            }
            self.idioma_predominante = max(
                self.idiomas_detectados, key=self.idiomas_detectados.get
            )

        return paginas
