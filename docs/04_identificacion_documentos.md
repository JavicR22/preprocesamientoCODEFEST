# 04 — Identificación de documentos (Sección 2.3 del reto)

## 1. El inventario es la fuente de verdad, no el pipeline

El archivo `Indice_Datos_Codefest.xlsx`, hoja **"Inventario de Archivos"**, ya
asigna un `doc_id` único e inmutable a cada uno de los 1826 archivos
(columna `DOC_ID`, formato `F{fenómeno}-{CÓDIGO_OBSERVATORIO}-{NNN}`, p. ej.
`F1-AIINDEX-001`). El pipeline **no genera identificadores nuevos** — su
trabajo en esta sección es:

1. Cargar ese inventario en un `DocumentRegistry`.
2. Para cada documento procesado, adjuntar su `doc_id` y su `fuente`
   (columna `Nombre estandarizado`, que es el nombre de archivo real en
   disco) a la salida final.
3. Detectar y reportar inconsistencias entre inventario y disco (§3).

```python
class DocumentRegistry:
    def __init__(self, ruta_xlsx: Path, ruta_raiz_corpus: Path): ...

    def cargar(self) -> None:
        """Lee la hoja 'Inventario de Archivos' y construye el índice interno."""

    def resolver_por_doc_id(self, doc_id: str) -> RegistroInventario | None: ...

    def resolver_ruta_absoluta(self, registro: RegistroInventario) -> Path:
        """ruta_raiz_corpus / registro.carpeta / registro.nombre_estandarizado"""

    def listar_todos(self) -> Iterator[RegistroInventario]: ...

    def listar_por_fenomeno(self, fenomeno: str) -> Iterator[RegistroInventario]: ...
```

## 2. Por qué `fuente` importa tanto como `doc_id`

La Sección 10.2.1 del PDF del reto es explícita: **el emparejamiento con el
ground truth de evaluación a nivel de documento se hace por el campo
`fuente` (archivo original), no por el `doc_id` que cada equipo/etapa
asigna**. Esto significa que este pipeline debe:

- Preservar `fuente` exactamente como aparece en la columna `Nombre
  estandarizado` del inventario — sin alterar mayúsculas, guiones bajos ni
  extensión.
- Nunca renombrar ni "limpiar" el nombre de archivo al persistirlo como
  metadata — aunque el propio `doc_id` sea el identificador interno cómodo
  para el pipeline, `fuente` es el dato que importa para la evaluación
  posterior del reto.

## 3. Reglas de reconciliación inventario ↔ disco

El `DocumentRegistry`, al cargar, debe cruzar el inventario con lo que
realmente existe en la carpeta raíz del corpus provisto por ADL y clasificar
cada caso:

| Caso | Acción |
|---|---|
| Archivo en inventario y en disco, tamaño > 0 bytes | Procesar normalmente |
| Archivo en inventario pero **ausente** en disco | Registrar en manifest con `estado: "archivo_faltante"`, no interrumpe la corrida |
| Archivo en inventario, presente pero **vacío** (0 bytes) o corrupto (no abre con el parser correspondiente) | Registrar `estado: "archivo_corrupto"` con el detalle de la excepción, no interrumpe la corrida |
| Archivo en disco pero **no** en inventario | Registrar `estado: "no_en_inventario"` en un log aparte (no en el manifest de documentos, porque no tiene `doc_id` válido) — **no se procesa**, no se le asigna un doc_id improvisado |
| `doc_id` duplicado dentro del inventario (no debería pasar, pero valídalo) | Falla rápido con error explícito al cargar el registry — esto sí es un error de datos de entrada que debe corregirse antes de correr el pipeline, no algo que el pipeline deba "resolver" silenciosamente |

## 4. Salida: manifest de trazabilidad (`data/manifest.jsonl`)

Un objeto JSON por línea, uno por cada `doc_id` del inventario (incluso los
que fallaron o se excluyeron — el manifest es el registro completo de qué
pasó con cada uno de los 1826 archivos, no solo los exitosos):

```json
{
  "doc_id": "F1-AIINDEX-014",
  "fuente": "AIINDEX_ai-index-2025-chinese-version.pdf",
  "fenomeno": 1,
  "formato": "pdf",
  "estado": "ok",
  "metodo_extraccion_resumen": {"texto_nativo": 40, "ocr_paddleocr": 3, "vacia": 0},
  "idioma_predominante": "zh",
  "num_paginas": 43,
  "num_caracteres_texto_limpio": 128430,
  "advertencias": ["3 páginas procesadas con OCR", "ocr_baja_confianza: pág. 12"],
  "ruta_salida": "data/corpus_procesado/F1-AIINDEX-014.json",
  "timestamp_procesamiento": "2026-08-03T10:15:00Z"
}
```

Campos obligatorios del manifest por entrada: `doc_id`, `fuente`, `fenomeno`,
`formato`, `estado` (`"ok" | "error" | "archivo_faltante" | "archivo_corrupto" | "excluido"`),
`advertencias`, `timestamp_procesamiento`. El resto de campos son específicos
del resultado y pueden faltar si `estado != "ok"`.

Este manifest cumple dos propósitos:
1. **Checkpointing** para reanudar corridas largas (ver
   `05_configuracion_y_cli.md`).
2. **Auditoría** para el equipo: de un vistazo se puede saber cuántos
   documentos por fenómeno/observatorio quedaron listos, cuántos requirieron
   OCR, y dónde revisar manualmente antes de pasar a la etapa de chunking.

## 5. Relación con el campo `fenomeno` de la Tabla 1

La Tabla 1 del reto (metadata obligatoria por fragmento, Sección 3.4) pide
`fenomeno` como **entero** (1, 2 o 3). El inventario lo da como texto
(`"F1"`, `"F2"`, `"F3"`). El `DocumentRegistry` debe normalizar esto a
entero al construir `RegistroInventario` (o al menos exponer un método
`.fenomeno_numero -> int`), para que el módulo de chunking (fuera de este
alcance, pero consumidor directo de esta salida) no tenga que volver a
parsear el string.
