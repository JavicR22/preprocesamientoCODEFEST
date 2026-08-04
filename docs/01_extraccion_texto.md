# 01 — Extracción de texto (Sección 2.1 del reto)

Un `Extractor` por formato, todos implementando `BaseExtractor`:

```python
class BaseExtractor(ABC):
    @abstractmethod
    def puede_procesar(self, registro: RegistroInventario) -> bool: ...

    @abstractmethod
    def extraer(self, registro: RegistroInventario, ruta_absoluta: Path) -> ExtractionResult: ...
```

`ExtractorFactory` recorre una lista ordenada de extractores registrados y
usa el primero cuyo `puede_procesar` devuelva `True`. Esto permite reglas más
específicas que el campo `Tipo` del inventario cuando haga falta (p. ej. un
`.pbf` cae bajo `Tipo == "Otro"` en el inventario, pero el `PBFExtractor`
lo detecta por extensión real del archivo, no por la columna `Tipo`).

## 1. `PDFExtractor` (759 archivos — el caso más delicado)

Responsabilidad: extraer texto **por página**, preservando orden de lectura,
y decidir página por página si el texto viene de una capa de texto nativa o
si hace falta OCR.

**Librería recomendada para extracción nativa**: `PyMuPDF` (`fitz`). Motivos:
mejor preservación de orden de lectura con `page.get_text("blocks")` que
`pypdf`, acceso directo a la imagen renderizada de la página (necesaria para
enviarla a OCR sin herramientas externas), y es la misma familia que ya se
recomienda en el skill de PDF del entorno.

**Heurística de decisión "¿esta página necesita OCR?"** (por página, no por
documento completo — un PDF puede mezclar páginas nativas y escaneadas):

1. Extraer texto nativo de la página con `get_text()`.
2. Calcular `caracteres_alfanumericos / area_pagina_cm2`. Si está por debajo
   de un umbral configurable (`ocr.umbral_densidad_texto`, default sugerido:
   `~50` caracteres alfanuméricos por cm² de página — calibrar con una
   muestra real del corpus antes de fijarlo en config), la página se
   considera "sin capa de texto útil".
3. Si la página no tiene capa de texto útil **pero sí contiene imágenes**
   (`page.get_images()` no vacío) → enviar la página renderizada
   (`page.get_pixmap(dpi=200..300)`) al `OCRRouter` (ver `02_ocr_multilingue.md`).
4. Si la página no tiene texto nativo ni imágenes → se marca como página
   vacía, se agrega una advertencia, no se envía a OCR (evita gastar cómputo
   en páginas en blanco reales).
5. Si la página **sí** tiene texto nativo suficiente, se usa ese texto
   directamente y `metodo = "texto_nativo"` — nunca se hace OCR de una página
   que ya tiene texto extraíble, incluso si la calidad del texto nativo no es
   perfecta (evita duplicar/mezclar contenido).

**Preservación de orden de lectura**: para documentos con posible layout a
varias columnas (común en artículos científicos: CSET, SIPRI, SWF), no uses
`get_text("text")` a secas — usa `get_text("blocks")` y ordena los bloques
por columna y luego por posición vertical, o usa `get_text("dict")` con
agrupación por columnas detectadas por rango de `x0`. Documenta en el código
qué heurística de columnas usaste, porque es el punto más frágil de todo el
extractor.

**Qué NO extraer como texto**: contenido puramente decorativo de página
(marcas de agua, logos repetidos) y contenido de figuras/gráficos que no
tenga texto legible relevante — la Sección 2.1 del reto lo permite omitir
explícitamente. El `ImageExtractor` (§4) define el criterio para decidir si
una imagen embebida sí aporta texto (p. ej. una infografía) y amerita OCR
selectivo.

## 2. `JSONExtractor` (954 archivos)

Estos son artículos/páginas web ya estructurados (Atlantic Council, Alertas
Tempranas, CEEEP, etc. — observatorios que entregan `Tipo == "JSON"`). Reglas:

1. **No asumas un esquema único** — son 954 archivos de observatorios
   distintos, muy probablemente con claves diferentes. El extractor debe:
   - Inspeccionar las claves del objeto de nivel superior.
   - Buscar por prioridad campos de cuerpo de texto conocidos:
     `body_text`, `body_paragraphs`, `content`, `text`, `full_text`,
     `description` (en ese orden de preferencia si hay varios presentes).
   - Si el cuerpo viene como lista de párrafos, concatenar **preservando el
     orden de la lista**, con un salto de párrafo (`\n\n`) entre elementos.
   - Buscar `title` (o `titulo`, `headline`) y anteponerlo al cuerpo como la
     primera "página" lógica, para que no se pierda como señal semántica.
2. **Metadata descriptiva no se mezcla con el cuerpo**: campos como `url`,
   `date`, `authors`, `tags`, `source` van a `ExtractionResult.metadata_extra`,
   nunca concatenados al texto.
3. Si un archivo JSON no tiene ninguna clave reconocible de cuerpo de texto,
   no adivines — registra una advertencia (`"esquema JSON no reconocido, ver
   claves: [...]"`) y continúa; ese documento queda con texto vacío y será
   visible en el manifest para revisión manual, no se descarta silenciosamente.
4. Dado que hay observatorios con estructuras muy distintas (más de 20), es
   razonable tener un **mapeo de alias de campos por observatorio** en
   configuración (`config.yaml → json_field_map`), no hardcodeado en el
   extractor, para que ajustar un observatorio nuevo no requiera tocar código.

## 3. `TabularExtractor` (26 CSV + 4 XLSX)

CSV y XLSX comparten la misma lógica de serialización (usa `pandas` o
`openpyxl`/`csv` según corresponda, pero la transformación fila→texto es
idéntica, así que debe vivir en una sola clase con dos métodos de lectura).

1. Leer la fila de cabecera → nombres de columna.
2. Cada fila se serializa como una secuencia `columna: valor` separada por un
   delimitador consistente (usa `" | "` para legibilidad y para que no
   choque con comas dentro de los valores). Ejemplo:
   `"country: Colombia | year: 2024 | ai_investment_usd: 120000000"`.
3. Celdas vacías/NaN se omiten de la serialización de esa fila (no se escribe
   `"columna: "`).
4. Cada fila es una **unidad independiente** — en `ExtractionResult`, cada
   fila se representa como una `PaginaExtraida` distinta (aunque el nombre
   "página" es un poco forzado aquí, mantiene el contrato uniforme y facilita
   que el chunking posterior trate cada fila como candidato natural a chunk,
   tal como indica la Sección 2.1 del reto).
5. Para XLSX con varias hojas: procesar cada hoja, y guardar el nombre de hoja
   en `metadata_extra` de cada fila (`{"hoja": "Sheet1"}`), porque el AI Index
   de Stanford (`AIINDEX_lit-covid-ai-covid-literature-xlsx.xlsx`) es
   justamente un caso con datasets multi-hoja.

## 4. `ImageExtractor` (8 jpg + el `.avif` clasificado como "Otro")

Estos archivos son mayormente portadas y figuras sueltas de reportes
(observatorio `SWF_Counterspace`, carpeta `.../images`). Regla explícita del
usuario: **no generar ruido de OCR sobre imágenes decorativas**. Criterio:

1. Renderizar/abrir la imagen y correr una detección rápida de "¿hay texto
   aquí?" **antes** de invocar el motor OCR pesado. Dos opciones válidas,
   ordenadlas por costo:
   - Barata: heurística de densidad de bordes/contraste tipo texto (p. ej.
     `EAST text detector` de OpenCV, o el detector de regiones de texto
     incluido en PaddleOCR como paso de detección, corrido en modo
     "solo detección" sin reconocimiento) — si no hay cajas de texto
     candidatas, se descarta sin gastar OCR completo.
   - Si el equipo prefiere simplicidad: correr directamente el motor OCR
     principal (PaddleOCR-VL) y descartar el resultado si la confianza media
     es muy baja o el texto reconocido es mayormente ruido no lingüístico
     (ver `noise_filter.py` en `03_limpieza_normalizacion.md`).
2. Si se detecta texto con confianza suficiente → se OCRea con el mismo
   `OCRRouter` que usan las páginas de PDF (mismo motor, mismo manejo
   multilingüe — no dupliques lógica de idioma).
3. Si no se detecta texto (fotos, portadas puramente gráficas) → el
   documento se marca con `metodo = "sin_texto_relevante"`, texto vacío, y
   **no entra al corpus procesado** (no tiene sentido indexar un documento
   vacío). Debe seguir apareciendo en el manifest con ese estado explícito
   para que quede trazable por qué no se indexó.
4. El `.avif` (`SWF_..._web.avif`) se trata igual que un `.jpg` — solo
   cambia el decodificador de imagen (verificar que la librería de imágenes
   elegida soporte AVIF nativamente, o convertir primero a un formato
   soportado con `pillow-avif-plugin`).

## 5. `TextExtractor` (1 archivo: `SWF_full-text.txt`)

Trivial: leer como UTF-8 (con detección de encoding de respaldo tipo
`chardet`/`charset-normalizer` por si acaso), una sola `PaginaExtraida`. No
requiere OCR ni parsing especial. Aun así pasa por el mismo `CleaningPipeline`
que los demás formatos (2.2 no es opcional para ningún formato).

## 6. `PBFExtractor` (73 archivos — teselas de mapa vectorial, `Amazon_Underworld`)

Estos son *Mapbox Vector Tiles* (`.pbf`, protobuf), no imágenes ni texto
plano. Usa una librería de decodificación de MVT (p. ej. `mapbox-vector-tile`
en Python) para:

1. Abrir cada tesela y recorrer sus **capas** (`layers`).
2. Dentro de cada capa, recorrer los **features** (municipios, zonas, puntos
   de interés según el dataset de Amazon Underworld).
3. Convertir los atributos de cada feature a texto como pares
   `atributo: valor` (misma convención que el `TabularExtractor`, por
   consistencia en todo el pipeline).
4. **Deduplicación obligatoria entre niveles de zoom**: el inventario muestra
   el mismo dato repetido en `tiles/{z}/{x}` para múltiples niveles `z` (3, 4,
   5, 6...) — es el mismo territorio a distinta resolución. El extractor debe
   quedarse con **una sola versión** por feature (recomendado: el nivel de
   zoom más alto disponible, que suele tener más detalle/atributos), usando
   como clave de deduplicación el identificador del feature si existe en los
   atributos, o una combinación `(capa, geometría simplificada)` si no lo hay.
   Este punto está explícito en la Sección 2.1 del PDF del reto — no es una
   decisión libre del equipo.
5. Cada tesela deduplicada se convierte en un `doc_id` normal dentro del
   inventario (ya tienen su `F3-AMAZONUW-0NN` asignado) — el `PBFExtractor`
   no inventa nuevos identificadores, solo puede marcar como
   `metodo = "duplicado_omitido"` las teselas que se descartan por
   redundancia de zoom, dejándolas trazables en el manifest mas no en el
   corpus final.

## 7. Extractores futuros no incluidos en el inventario actual pero previstos por el reto

El reto (Sección 1.3 y 2.1) menciona HTML y Markdown/TXT como formatos
posibles que ADL podría entregar más adelante, aunque el inventario actual no
tiene archivos `.html` ni `.md` sueltos. Deja el `ExtractorFactory` preparado
para añadir un `HTMLExtractor` (eliminar markup con `BeautifulSoup`,
conservar encabezados/listas como señales para chunking futuro) y un
`MarkdownExtractor` sin tener que rediseñar la factory — es exactamente el
punto que el patrón *Strategy* está resolviendo.
