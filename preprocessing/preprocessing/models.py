"""Dataclasses compartidas entre todos los módulos del pipeline.

Estas son las estructuras que cruzan los límites de módulo descritos en
docs/00_arquitectura.md §3. Ningún módulo debe pasar un `dict` suelto en su
lugar.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class RegistroInventario:
    """Una fila de la hoja 'Inventario de Archivos' del xlsx.

    Es de solo lectura: nunca se modifica, es la fuente de verdad de
    identidad (ver docs/04_identificacion_documentos.md §1).
    """

    fenomeno: str              # "F1" | "F2" | "F3"
    observatorio: str
    codigo_observatorio: str
    doc_id: str                 # p.ej. "F1-AIINDEX-001"
    nombre_estandarizado: str   # nombre de archivo tal como está en disco
    carpeta: str                 # ruta relativa dentro del corpus provisto por ADL
    tipo: str                    # "PDF" | "JSON" | "CSV" | "Excel" | "Imagen" | "Otro" | "Texto"

    @property
    def fenomeno_numero(self) -> int:
        """Normaliza 'F1'/'F2'/'F3' a 1/2/3, tal como exige la Tabla 1 del reto."""
        return int(self.fenomeno.lstrip("Ff"))


@dataclass
class PaginaExtraida:
    """Unidad intermedia para formatos paginados (PDF). No es un chunk."""

    numero_pagina: int           # empieza en 0
    texto: str
    metodo: str                   # "texto_nativo" | "ocr_paddleocr" | "ocr_unlimited" | "ocr_tesseract" | "sin_texto_relevante" | "duplicado_omitido"
    confianza_ocr: float | None = None  # None si no hubo OCR


@dataclass
class ExtractionResult:
    """Salida de cualquier Extractor.

    Formatos no paginados (JSON/CSV/TXT) usan una sola `PaginaExtraida`
    ficticia (numero_pagina=0).
    """

    doc_id: str
    fuente: str
    formato: str                  # valor normalizado: "pdf" | "json" | "csv" | "xlsx" | "imagen" | "texto" | "pbf"
    paginas: list[PaginaExtraida] = field(default_factory=list)
    advertencias: list[str] = field(default_factory=list)
    metadata_extra: dict[str, str | int | float] = field(default_factory=dict)


@dataclass
class ResultadoOCR:
    """Salida de un `BaseOCREngine.reconocer`."""

    texto: str
    confianza: float               # 0.0-1.0, promedio del motor para esta página/imagen
    idioma_detectado: str | None = None  # si el motor lo reporta nativamente


@dataclass
class DocumentoLimpio:
    """Salida final del pipeline para un documento, después de 2.2 y 2.3.

    Es lo que se persiste en `data/corpus_procesado/{doc_id}.json` y lo que
    consumirá el módulo de chunking (fuera de este alcance). No incluye
    campos de chunking (chunk_id, posicion, num_tokens).
    """

    doc_id: str
    fuente: str
    fenomeno: int                  # 1, 2 o 3
    formato: str
    idioma_predominante: str        # código ISO 639-1: "es", "en", "ko", "zh", "pt"
    idiomas_detectados: dict[str, float] = field(default_factory=dict)
    paginas: list[PaginaExtraida] = field(default_factory=list)
    texto_completo: str = ""
    advertencias: list[str] = field(default_factory=list)
