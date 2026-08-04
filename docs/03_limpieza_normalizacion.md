# 03 — Limpieza y normalización (Sección 2.2 del reto)

Todo el texto, sin importar de qué extractor vino, pasa por el mismo
`CleaningPipeline` antes de convertirse en `DocumentoLimpio`. Es una cadena
de responsabilidad (*pipeline* de pasos), cada paso implementado como una
clase pequeña con un único método `aplicar(texto: str) -> str` (o, para los
pasos que necesitan contexto de todo el documento —boilerplate y deshifenación
entre páginas—, `aplicar(paginas: list[PaginaExtraida]) -> list[PaginaExtraida]`).

```python
class PasoLimpieza(ABC):
    @abstractmethod
    def aplicar(self, paginas: list[PaginaExtraida]) -> list[PaginaExtraida]: ...

class CleaningPipeline:
    def __init__(self, pasos: list[PasoLimpieza]): ...
    def ejecutar(self, resultado: ExtractionResult) -> DocumentoLimpio: ...
```

Orden de ejecución (el orden importa — no lo cambies sin razón documentada):

1. `NormalizadorUnicode`
2. `Deshifenador`
3. `RemovedorBoilerplate`
4. `FiltroRuido`
5. `IdentificadorIdioma` (produce metadata, no modifica el texto)

## 1. `NormalizadorUnicode` (`cleaning/normalizer.py`)

- Normalización Unicode a **NFC** (no NFD) — es la forma esperada por la
  mayoría de tokenizadores/encoders que se usarán después en la Sección 4
  del reto.
- Reparación de mojibake / encoding roto: usa `ftfy` (`fix_text`) antes de
  cualquier otra cosa — es común en HTML/JSON scrapeados de fuentes web con
  encoding declarado incorrectamente.
- Eliminar caracteres de control (categoría Unicode `Cc`) excepto `\n` y
  `\t`, que se normalizan a `\n` y espacio simple respectivamente.
- Colapsar espacios múltiples a uno solo, pero **preservar saltos de
  párrafo** (`\n\n`) — no aplastar toda la estructura a una sola línea, la
  Sección 3 (chunking, fuera de este alcance) depende de esa señal.
- Normalizar guiones/comillas tipográficas variables a una forma consistente
  solo si el corpus muestra inconsistencia real entre observatorios (no
  normalices agresivamente si no hay evidencia de que haga falta — revisa
  una muestra real antes de decidir el conjunto de reemplazos).

## 2. `Deshifenador` (`cleaning/dehyphenate.py`)

Problema específico de PDFs con texto justificado: palabras cortadas al
final de línea con guion, tipo `inter-\nnacional`. Reglas:

- Detectar patrón `palabra-` al final de una línea seguida de línea siguiente
  que empieza en minúscula → unir sin el guion (`internacional`), **solo**
  si al unir se forma una palabra plausible (usa un diccionario de frecuencia
  de palabras por idioma, o una heurística simple de longitud/composición si
  no quieres añadir un diccionario completo por idioma — documenta cuál
  elegiste).
- **No aplicar deshifenación a chino/coreano** — no tienen guionado de fin de
  línea de la misma manera; el paso debe detectar el idioma probable de la
  página (aunque sea con una heurística rápida por rango de código Unicode,
  no hace falta el `IdentificadorIdioma` completo aquí) y saltarse este paso
  para páginas predominantemente CJK.
- Cuidado con falsos positivos: guiones que son parte legítima de una palabra
  compuesta (`co-fundador`) al final de línea por casualidad. Prioriza no
  romper significado sobre "arreglar" todos los casos — es preferible dejar
  algún guion suelto que fusionar mal dos palabras distintas.

## 3. `RemovedorBoilerplate` (`cleaning/boilerplate.py`)

Este paso opera sobre **todas las páginas de un mismo documento a la vez**
(no página por página aislada), porque el boilerplate se detecta por
repetición entre páginas:

1. Para documentos con 3+ páginas: identificar líneas que aparecen, con texto
   idéntico o casi idéntico (permitir variación solo del número de página),
   en más del `boilerplate.umbral_repeticion` de las páginas (sugerido: 60%).
   Esas líneas son candidatas a encabezado/pie de página y se remueven.
2. Detectar y remover patrones de numeración de página aislada en su propia
   línea (`^\s*\d+\s*$`, `Página \d+ de \d+`, `Page \d+`, etc. — cubre
   variantes en los 5 idiomas del corpus).
3. **No aplicar este paso a JSON/CSV/XLSX** — no tienen el concepto de
   encabezado/pie repetido por página, y aplicar la heurística ahí generaría
   falsos positivos sobre datos tabulares legítimos. El paso debe
   verificar `formato in {"pdf"}` (o el conjunto de formatos paginados
   relevantes) antes de actuar, y ser un no-op transparente para el resto.
4. Guarda en `advertencias` cuántas líneas de boilerplate se removieron por
   documento — es información útil para auditar si el umbral está bien
   calibrado.

## 4. `FiltroRuido` (`cleaning/noise_filter.py`)

Específico para texto que vino de OCR (`metodo` distinto de
`"texto_nativo"`), aunque puede correr sin efecto sobre texto nativo:

- Descartar líneas con una proporción muy alta de caracteres no
  alfanuméricos/no lingüísticos (ruido típico de OCR sobre tablas mal
  segmentadas, bordes de figuras, sellos). Umbral configurable
  (`limpieza.umbral_ratio_ruido`, sugerido 0.5 de caracteres no válidos).
- Para páginas con `confianza_ocr` baja (ver umbral en
  `02_ocr_multilingue.md §5`), aplicar el filtro con mayor severidad.
- Este paso **no** intenta corregir errores de OCR carácter por carácter
  (eso sería sobre-ingeniería sin un modelo de corrección dedicado, fuera de
  alcance) — solo descarta líneas que son claramente basura, no reescribe
  contenido.

## 5. `IdentificadorIdioma` (`cleaning/language_id.py`)

- Modelo recomendado: **fastText `lid.176`** (Meta AI, licencia MIT/CC,
  soporta 176 idiomas incluyendo español, inglés, coreano, chino y
  portugués con muy buena precisión y costo de inferencia mínimo — no
  necesita GPU). Alternativa aceptable: `langdetect` si el equipo prefiere
  una dependencia más liviana, con la salvedad de que es menos preciso en
  textos cortos o mixtos.
- Ejecutar la detección **por página/fragmento**, no solo una vez por
  documento completo — varios documentos del corpus mezclan idiomas (p. ej.
  resúmenes en inglés dentro de reportes en español, o el caso confirmado de
  versiones traducidas del mismo AI Index).
- `DocumentoLimpio.idioma_predominante` = idioma con mayor proporción de
  caracteres/texto total del documento.
- `DocumentoLimpio.idiomas_detectados` = diccionario `{idioma: proporción}`
  para dejar visible que un documento es, por ejemplo, `{"es": 0.85, "en": 0.15}`.
- Este campo es **metadata obligatoria adicional** más allá de los campos de
  la Tabla 1 del reto (que no exige idioma explícitamente, pero sí lo permite
  como "campo adicional" — Sección 3.4 del PDF) — inclúyelo siempre, porque
  el chunking y la recuperación posteriores lo necesitarán para el
  requisito de soporte multilingüe (Sección 4.3).

## 6. Qué revisar manualmente antes de fijar umbrales en config

Ningún umbral de este documento (densidad de texto, confianza OCR mínima,
ratio de ruido, repetición de boilerplate) debe quedar fijado a ciegas.
Antes de correr el pipeline completo sobre los 1826 archivos, corre una
muestra representativa (sugerido: 5–10 documentos por observatorio, priorizando
los que se sepan escaneados) e inspecciona manualmente el texto limpio
resultante para calibrar los valores por defecto sugeridos en este documento.
