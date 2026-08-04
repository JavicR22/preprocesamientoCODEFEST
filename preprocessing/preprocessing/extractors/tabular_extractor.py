"""`TabularExtractor` — CSV y XLSX comparten la lógica fila -> texto (docs/01 §3).

Nota de contrato: `PaginaExtraida` (docs/00_arquitectura.md §3) no tiene un
campo `metadata_extra` propio (solo `ExtractionResult` lo tiene, a nivel de
documento completo) — por eso el nombre de hoja de un XLSX multi-hoja
(docs/01 §3 punto 5) se antepone como un par `hoja: <nombre>` más dentro de
la misma serialización `columna: valor` de la fila, en vez de inventar un
campo nuevo en el dataclass compartido.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from preprocessing.extractors.base import BaseExtractor
from preprocessing.models import ExtractionResult, PaginaExtraida, RegistroInventario

logger = logging.getLogger(__name__)

_SEPARADOR = " | "


def _fila_a_texto(fila: dict, prefijo: dict[str, str] | None = None) -> str:
    partes = [f"{c}: {v}" for c, v in (prefijo or {}).items()]
    for columna, valor in fila.items():
        if valor is None or (isinstance(valor, float) and pd.isna(valor)):
            continue
        texto_valor = str(valor).strip()
        if not texto_valor:
            continue
        partes.append(f"{columna}: {texto_valor}")
    return _SEPARADOR.join(partes)


class TabularExtractor(BaseExtractor):
    def puede_procesar(self, registro: RegistroInventario) -> bool:
        return registro.tipo in ("CSV", "Excel")

    def extraer(self, registro: RegistroInventario, ruta_absoluta: Path) -> ExtractionResult:
        if registro.tipo == "CSV":
            return self._extraer_csv(registro, ruta_absoluta)
        return self._extraer_xlsx(registro, ruta_absoluta)

    def _leer_csv(self, ruta_absoluta: Path) -> tuple[pd.DataFrame, list[str]]:
        advertencias: list[str] = []
        try:
            df = pd.read_csv(ruta_absoluta, dtype=str, keep_default_na=False, na_values=[""])
        except UnicodeDecodeError:
            advertencias.append("encoding no era utf-8, se reintentó con latin-1")
            df = pd.read_csv(
                ruta_absoluta, dtype=str, keep_default_na=False, na_values=[""], encoding="latin-1"
            )
        return df, advertencias

    def _extraer_csv(self, registro: RegistroInventario, ruta_absoluta: Path) -> ExtractionResult:
        df, advertencias = self._leer_csv(ruta_absoluta)
        paginas = [
            PaginaExtraida(numero_pagina=i, texto=_fila_a_texto(fila), metodo="texto_nativo")
            for i, fila in enumerate(df.to_dict(orient="records"))
        ]
        if not paginas:
            advertencias.append("CSV sin filas de datos")
        return ExtractionResult(
            doc_id=registro.doc_id,
            fuente=registro.nombre_estandarizado,
            formato="csv",
            paginas=paginas,
            advertencias=advertencias,
            metadata_extra={"columnas": ", ".join(str(c) for c in df.columns)},
        )

    def _extraer_xlsx(self, registro: RegistroInventario, ruta_absoluta: Path) -> ExtractionResult:
        advertencias: list[str] = []
        libro = pd.ExcelFile(ruta_absoluta)
        paginas: list[PaginaExtraida] = []
        contador = 0
        columnas_por_hoja: dict[str, str] = {}
        for nombre_hoja in libro.sheet_names:
            df = libro.parse(nombre_hoja, dtype=str, keep_default_na=False, na_values=[""])
            columnas_por_hoja[nombre_hoja] = ", ".join(str(c) for c in df.columns)
            for fila in df.to_dict(orient="records"):
                texto = _fila_a_texto(fila, prefijo={"hoja": nombre_hoja})
                paginas.append(PaginaExtraida(numero_pagina=contador, texto=texto, metodo="texto_nativo"))
                contador += 1

        if not paginas:
            advertencias.append("XLSX sin filas de datos en ninguna hoja")

        return ExtractionResult(
            doc_id=registro.doc_id,
            fuente=registro.nombre_estandarizado,
            formato="xlsx",
            paginas=paginas,
            advertencias=advertencias,
            metadata_extra={
                "hojas": ", ".join(libro.sheet_names),
                **{f"columnas_{h}": c for h, c in columnas_por_hoja.items()},
            },
        )
