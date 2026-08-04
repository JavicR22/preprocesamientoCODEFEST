"""`JSONExtractor` — artículos/páginas web ya estructurados (docs/01 §2).

954 archivos de observatorios distintos con esquemas de claves distintos. La
resolución de "cuál campo es el cuerpo" es config-driven
(`extraccion.json_field_map` en config.yaml) — nunca hardcodeada por
observatorio en este módulo (docs/01 §2 punto 4).
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

from charset_normalizer import from_bytes

from preprocessing.extractors.base import BaseExtractor
from preprocessing.models import ExtractionResult, PaginaExtraida, RegistroInventario

logger = logging.getLogger(__name__)

_CLAVES_TITULO = ("title", "titulo", "headline", "heading")
# Claves candidatas a "cuerpo" cuando se resuelve un valor anidado (p.ej. cada
# elemento de una lista de secciones tipo CENIA: {"heading":..., "paragraphs": [...]}).
_CLAVES_CUERPO_ANIDADO = ("paragraphs", "body_paragraphs", "body_text", "content", "text")
_CLAVES_METADATA_CONOCIDAS = (
    "url", "date", "fecha", "authors", "author", "tags", "topics", "categories",
    "keywords", "source", "fuente", "doi", "issue",
)


def _resolver_texto(valor: object) -> str:
    """Convierte el valor de un campo JSON (str, lista o dict anidado) en texto,
    preservando el orden (docs/01 §2 punto 1)."""
    if isinstance(valor, str):
        return valor
    if isinstance(valor, list):
        partes = [_resolver_texto(item) for item in valor]
        return "\n\n".join(p for p in partes if p.strip())
    if isinstance(valor, dict):
        encabezado = next(
            (valor[c].strip() for c in _CLAVES_TITULO if isinstance(valor.get(c), str) and valor[c].strip()),
            None,
        )
        cuerpo_anidado = None
        for clave in _CLAVES_CUERPO_ANIDADO:
            if clave in valor:
                cuerpo_anidado = _resolver_texto(valor[clave])
                if cuerpo_anidado.strip():
                    break
        if encabezado and cuerpo_anidado:
            return f"{encabezado}\n\n{cuerpo_anidado}"
        return encabezado or cuerpo_anidado or ""
    return ""  # escalares (int/float/bool/None) no son texto de cuerpo


def _coaccionar_metadata(valor: object) -> str | int | float:
    if isinstance(valor, bool):
        return str(valor)
    if isinstance(valor, (str, int, float)):
        return valor
    if isinstance(valor, list):
        return "; ".join(str(v) for v in valor)
    if isinstance(valor, dict):
        return json.dumps(valor, ensure_ascii=False)
    return str(valor)


class JSONExtractor(BaseExtractor):
    def __init__(self, mapa_campos: dict[str, list[str]]) -> None:
        self.mapa_campos = mapa_campos

    def puede_procesar(self, registro: RegistroInventario) -> bool:
        return registro.tipo == "JSON"

    def _leer_json(self, ruta_absoluta: Path) -> tuple[object, list[str]]:
        crudo = ruta_absoluta.read_bytes()
        advertencias: list[str] = []
        try:
            texto_json = crudo.decode("utf-8")
        except UnicodeDecodeError:
            mejor = from_bytes(crudo).best()
            if mejor is None:
                texto_json = crudo.decode("utf-8", errors="replace")
                advertencias.append("no se pudo determinar el encoding, se usó utf-8 con reemplazo de errores")
            else:
                texto_json = str(mejor)
                advertencias.append(f"encoding detectado como {mejor.encoding} (no era utf-8)")
        return json.loads(texto_json), advertencias

    def extraer(self, registro: RegistroInventario, ruta_absoluta: Path) -> ExtractionResult:
        datos, advertencias = self._leer_json(ruta_absoluta)
        metadata_extra: dict[str, str | int | float] = {}

        if isinstance(datos, dict):
            alias = self.mapa_campos.get(registro.codigo_observatorio, self.mapa_campos["default"])
            campo_usado = next((c for c in alias if c in datos), None)

            cuerpo = ""
            if campo_usado is None:
                advertencias.append(
                    f"esquema JSON no reconocido, ver claves: {sorted(datos.keys())}"
                )
            else:
                cuerpo = _resolver_texto(datos[campo_usado]).strip()
                if not cuerpo:
                    advertencias.append(f"campo '{campo_usado}' presente pero sin texto útil")

            titulo = next(
                (datos[c].strip() for c in _CLAVES_TITULO if isinstance(datos.get(c), str) and datos[c].strip()),
                None,
            )
            if titulo and cuerpo:
                texto_final = f"{titulo}\n\n{cuerpo}"
            else:
                texto_final = titulo or cuerpo

            claves_ya_usadas = {campo_usado, *_CLAVES_TITULO}
            for clave in _CLAVES_METADATA_CONOCIDAS:
                if clave in datos and clave not in claves_ya_usadas:
                    metadata_extra[clave] = _coaccionar_metadata(datos[clave])
        elif isinstance(datos, list):
            advertencias.append(
                f"esquema JSON no reconocido: la raíz es una lista de {len(datos)} elementos, no un objeto"
            )
            texto_final = ""
        else:
            advertencias.append(f"esquema JSON no reconocido: raíz de tipo {type(datos).__name__}")
            texto_final = ""

        return ExtractionResult(
            doc_id=registro.doc_id,
            fuente=registro.nombre_estandarizado,
            formato="json",
            paginas=[PaginaExtraida(numero_pagina=0, texto=texto_final, metodo="texto_nativo")],
            advertencias=advertencias,
            metadata_extra=metadata_extra,
        )
