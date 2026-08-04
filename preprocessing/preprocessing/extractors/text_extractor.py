"""`TextExtractor` — archivos `.txt` ya planos (docs/01_extraccion_texto.md §5)."""
from __future__ import annotations

import logging
from pathlib import Path

from charset_normalizer import from_bytes

from preprocessing.extractors.base import BaseExtractor
from preprocessing.models import ExtractionResult, PaginaExtraida, RegistroInventario

logger = logging.getLogger(__name__)


class TextExtractor(BaseExtractor):
    def puede_procesar(self, registro: RegistroInventario) -> bool:
        return registro.tipo == "Texto"

    def extraer(self, registro: RegistroInventario, ruta_absoluta: Path) -> ExtractionResult:
        crudo = ruta_absoluta.read_bytes()
        advertencias: list[str] = []
        try:
            texto = crudo.decode("utf-8")
        except UnicodeDecodeError:
            mejor = from_bytes(crudo).best()
            if mejor is None:
                advertencias.append("no se pudo determinar el encoding, se usó utf-8 con reemplazo de errores")
                texto = crudo.decode("utf-8", errors="replace")
            else:
                advertencias.append(f"encoding detectado como {mejor.encoding} (no era utf-8)")
                texto = str(mejor)

        return ExtractionResult(
            doc_id=registro.doc_id,
            fuente=registro.nombre_estandarizado,
            formato="texto",
            paginas=[PaginaExtraida(numero_pagina=0, texto=texto, metodo="texto_nativo")],
            advertencias=advertencias,
        )
