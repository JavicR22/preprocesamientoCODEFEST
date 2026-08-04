"""DocumentRegistry — fuente de verdad de doc_id/fenómeno/carpeta/tipo.

Ver docs/04_identificacion_documentos.md. El inventario (`Indice_Datos_Codefest.xlsx`,
hoja "Inventario de Archivos") manda sobre el disco: un archivo en disco que no
está en el inventario se reporta pero nunca se procesa ni recibe un doc_id
improvisado (docs/00_arquitectura.md §4, principio 3).
"""
from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import openpyxl

from preprocessing.models import RegistroInventario

logger = logging.getLogger(__name__)

NOMBRE_HOJA_INVENTARIO = "Inventario de Archivos"

class InventarioInvalidoError(Exception):
    """Error de datos de entrada en el inventario (p.ej. doc_id duplicado).

    No es un error operativo del pipeline — significa que el xlsx debe
    corregirse antes de correr el pipeline (docs/04 §3, última fila de la tabla).
    """


def _texto_o_vacio(valor: object) -> str:
    """openpyxl devuelve `None` para celdas vacías — `str(None)` produciría
    la cadena literal `"None"`, que rompería p.ej. la resolución de rutas
    para un `Carpeta` vacío (`ruta_raiz / "None" / archivo`)."""
    return "" if valor is None else str(valor).strip()


def _clave_canonica(valor: object) -> str:
    """Reduce un encabezado a una clave comparable, tolerante a dos casos
    reales observados: acentos correctos (xlsx limpio) y acentos corruptos
    por mojibake (el `Indice_Datos_Codefest.xlsx` real trae "Fen�meno",
    "C�digo Observatorio" con el caracter de reemplazo U+FFFD en vez de la
    vocal acentuada).

    Estrategia: quita diacríticos Unicode reales (NFKD), descarta cualquier
    símbolo que no sea letra/dígito/espacio (esto también elimina el
    caracter de reemplazo del mojibake), y finalmente quita las vocales. Como
    la corrupción observada siempre reemplaza una vocal acentuada, quitar
    vocales de ambos lados converge al mismo resultado sin importar si esa
    vocal llegó bien acentuada, sin acento, o como caracter de reemplazo.
    """
    texto = str(valor or "").strip().lower()
    texto = unicodedata.normalize("NFKD", texto)
    texto = "".join(c for c in texto if not unicodedata.combining(c))
    texto = re.sub(r"[^a-z0-9 ]", "", texto)
    texto = re.sub(r"[aeiou\s]", "", texto)
    return texto


# Encabezados esperados de la hoja -> nombre de campo de RegistroInventario,
# indexado por su clave canónica (ver `_clave_canonica`).
_MAPEO_COLUMNAS = {
    _clave_canonica("Fenómeno"): "fenomeno",
    _clave_canonica("Observatorio"): "observatorio",
    _clave_canonica("Código Observatorio"): "codigo_observatorio",
    _clave_canonica("DOC_ID"): "doc_id",
    _clave_canonica("Nombre estandarizado"): "nombre_estandarizado",
    _clave_canonica("Carpeta"): "carpeta",
    _clave_canonica("Tipo"): "tipo",
}


@dataclass(frozen=True)
class EstadoArchivo:
    """Resultado de la reconciliación inventario<->disco para una entrada."""

    doc_id: str | None    # None si el archivo no está en el inventario
    fuente: str
    ruta_absoluta: Path
    estado: str            # "ok" | "archivo_faltante" | "archivo_corrupto" | "no_en_inventario"
    detalle: str | None = None


class DocumentRegistry:
    def __init__(self, ruta_xlsx: Path, ruta_raiz_corpus: Path) -> None:
        self.ruta_xlsx = Path(ruta_xlsx)
        self.ruta_raiz_corpus = Path(ruta_raiz_corpus)
        self._registros: list[RegistroInventario] = []
        self._por_doc_id: dict[str, RegistroInventario] = {}
        self._cargado = False

    def cargar(self) -> None:
        """Lee la hoja 'Inventario de Archivos' y construye el índice interno."""
        wb = openpyxl.load_workbook(self.ruta_xlsx, read_only=True, data_only=True)
        if NOMBRE_HOJA_INVENTARIO not in wb.sheetnames:
            raise InventarioInvalidoError(
                f"El xlsx no tiene la hoja {NOMBRE_HOJA_INVENTARIO!r}; "
                f"hojas disponibles: {wb.sheetnames}"
            )
        ws = wb[NOMBRE_HOJA_INVENTARIO]
        filas = ws.iter_rows(values_only=True)
        encabezado_crudo = next(filas)
        indices: dict[str, int] = {}
        for i, celda in enumerate(encabezado_crudo):
            campo = _MAPEO_COLUMNAS.get(_clave_canonica(celda))
            if campo:
                indices[campo] = i

        faltantes = set(_MAPEO_COLUMNAS.values()) - set(indices.keys())
        if faltantes:
            raise InventarioInvalidoError(
                f"Faltan columnas obligatorias en el inventario: {sorted(faltantes)}"
            )

        registros: list[RegistroInventario] = []
        vistos: dict[str, int] = {}
        for num_fila, fila in enumerate(filas, start=2):
            valores = {campo: fila[idx] for campo, idx in indices.items()}
            if all(v is None for v in valores.values()):
                continue  # fila vacía al final de la hoja
            doc_id = _texto_o_vacio(valores["doc_id"])
            if doc_id in vistos:
                raise InventarioInvalidoError(
                    f"doc_id duplicado en el inventario: {doc_id!r} "
                    f"(filas {vistos[doc_id]} y {num_fila})"
                )
            vistos[doc_id] = num_fila
            registro = RegistroInventario(
                fenomeno=_texto_o_vacio(valores["fenomeno"]),
                observatorio=_texto_o_vacio(valores["observatorio"]),
                codigo_observatorio=_texto_o_vacio(valores["codigo_observatorio"]),
                doc_id=doc_id,
                nombre_estandarizado=_texto_o_vacio(valores["nombre_estandarizado"]),
                carpeta=_texto_o_vacio(valores["carpeta"]),
                tipo=_texto_o_vacio(valores["tipo"]),
            )
            registros.append(registro)

        self._registros = registros
        self._por_doc_id = {r.doc_id: r for r in registros}
        self._cargado = True
        logger.info("Inventario cargado: %d registros", len(registros))

    def _asegurar_cargado(self) -> None:
        if not self._cargado:
            raise RuntimeError("DocumentRegistry.cargar() no se ha llamado todavía")

    def resolver_por_doc_id(self, doc_id: str) -> RegistroInventario | None:
        self._asegurar_cargado()
        return self._por_doc_id.get(doc_id)

    def resolver_ruta_absoluta(self, registro: RegistroInventario) -> Path:
        return self.ruta_raiz_corpus / registro.carpeta / registro.nombre_estandarizado

    def listar_todos(self) -> Iterator[RegistroInventario]:
        self._asegurar_cargado()
        yield from self._registros

    def listar_por_fenomeno(self, fenomeno: str) -> Iterator[RegistroInventario]:
        self._asegurar_cargado()
        for r in self._registros:
            if r.fenomeno == fenomeno:
                yield r

    def reconciliar(self) -> tuple[list[EstadoArchivo], list[Path]]:
        """Cruza inventario <-> disco (docs/04_identificacion_documentos.md §3).

        Devuelve (estados_inventario, archivos_no_en_inventario). El segundo
        elemento nunca lleva doc_id y no pertenece al manifest de documentos.
        """
        self._asegurar_cargado()
        estados: list[EstadoArchivo] = []
        rutas_inventariadas: set[Path] = set()

        for registro in self._registros:
            ruta = self.resolver_ruta_absoluta(registro)
            rutas_inventariadas.add(ruta.resolve()) if ruta.exists() else None
            if not ruta.exists():
                estados.append(
                    EstadoArchivo(
                        doc_id=registro.doc_id,
                        fuente=registro.nombre_estandarizado,
                        ruta_absoluta=ruta,
                        estado="archivo_faltante",
                        detalle="no existe en la ruta esperada del inventario",
                    )
                )
                continue
            try:
                tamano = ruta.stat().st_size
            except OSError as exc:
                estados.append(
                    EstadoArchivo(
                        doc_id=registro.doc_id,
                        fuente=registro.nombre_estandarizado,
                        ruta_absoluta=ruta,
                        estado="archivo_corrupto",
                        detalle=f"no se pudo leer metadata del archivo: {exc}",
                    )
                )
                continue
            if tamano == 0:
                estados.append(
                    EstadoArchivo(
                        doc_id=registro.doc_id,
                        fuente=registro.nombre_estandarizado,
                        ruta_absoluta=ruta,
                        estado="archivo_corrupto",
                        detalle="archivo de 0 bytes",
                    )
                )
                continue
            estados.append(
                EstadoArchivo(
                    doc_id=registro.doc_id,
                    fuente=registro.nombre_estandarizado,
                    ruta_absoluta=ruta,
                    estado="ok",
                )
            )

        no_inventariados: list[Path] = []
        if self.ruta_raiz_corpus.exists():
            for ruta in self.ruta_raiz_corpus.rglob("*"):
                if ruta.is_dir():
                    continue
                if ruta.resolve() not in rutas_inventariadas:
                    no_inventariados.append(ruta)

        return estados, no_inventariados
