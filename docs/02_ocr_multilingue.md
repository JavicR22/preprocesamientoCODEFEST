# 02 — OCR multilingüe (es / en / ko / zh / pt)

## 1. Comparación de modelos evaluados (open source, julio 2026)

| Modelo | Tamaño | Licencia | Fortaleza | Riesgo / límite |
|---|---|---|---|---|
| **PaddleOCR-VL-1.6** | ~0.9B | Apache 2.0 | Mejor cobertura multilingüe reportada (incl. CJK y latinas), mejor relación precisión/costo, tablas y layouts complejos, corre en GPU modesta o CPU (lento) | Modelo de propósito general — para documentos escaneados de cientos de páginas se procesa página por página, no en una sola pasada larga |
| **baidu/Unlimited-OCR** | 3B | MIT | Basado en DeepSeek-OCR; parsea documentos muy largos (40+ páginas) en una sola pasada, buen manejo de tablas en HTML | Modelo más pesado, cobertura de idiomas menos documentada de forma independiente que PaddleOCR; requiere más VRAM |
| **Tesseract** | N/A (clásico, no VLM) | Apache 2.0 | Sin GPU, huella mínima (~10MB), paquetes de idioma maduros para es/en/pt/ko/zh (`spa`, `eng`, `por`, `kor`, `chi_sim`/`chi_tra`) | Sin comprensión de layout; peor en tablas, columnas y escaneos de baja calidad; no es un VLM |
| dots.ocr / GOT-OCR2.0 / DeepSeek-OCR | ~1–3B | Variadas (permisivas) | Buen desempeño general, salida en Markdown estructurado | No aportan ventaja clara sobre PaddleOCR-VL para este corpus y añaden una dependencia más que mantener |

**Nota de verificación**: `baidu/Unlimited-OCR` es un modelo real publicado en
HuggingFace (`huggingface.co/baidu/Unlimited-OCR`, arXiv 2606.23050, junio de
2026) — se confirmó su existencia antes de incluirlo aquí, dado que los
nombres de modelos "demasiado nuevos" conviene siempre verificarlos.

## 2. Decisión

- **Motor principal**: `PaddleOCRVLEngine` (PaddleOCR-VL-1.6). Es la opción
  con mejor balance para un corpus que mezcla los cinco idiomas requeridos,
  layouts de informes institucionales, papers académicos con tablas, y
  recursos de cómputo probablemente limitados del equipo (según la Sección
  4.3 del reto, la eficiencia computacional es un criterio explícito incluso
  para los *encoders* de embeddings — el mismo criterio aplica aquí).
- **Motor alterno configurable**: `UnlimitedOCREngine`. Útil específicamente
  para PDFs escaneados muy extensos donde procesar página por página con
  PaddleOCR sea lento o pierda contexto entre páginas (p. ej. atlas o
  reportes de más de 100 páginas totalmente escaneados, si aparecen en el
  corpus). Se activa por configuración, no por defecto.
- **Fallback sin GPU**: `TesseractEngine`. Se usa automáticamente si no hay
  GPU disponible (`torch.cuda.is_available() == False` y no hay MPS) o si el
  equipo decide correr el pipeline en una máquina sin aceleración. Calidad
  menor, pero permite no bloquear el pipeline completo por infraestructura.
- Los tres motores implementan la misma interfaz (`BaseOCREngine`), así que
  cambiar de motor es un cambio de una línea en `config.yaml`, nunca de
  código en los extractores.

## 3. Interfaz común

```python
class BaseOCREngine(ABC):
    idiomas_soportados: ClassVar[set[str]]  # códigos ISO 639-1

    @abstractmethod
    def reconocer(self, imagen: PIL.Image.Image, idioma_hint: str | None) -> ResultadoOCR: ...

@dataclass
class ResultadoOCR:
    texto: str
    confianza: float          # 0.0–1.0, promedio del motor para esta página/imagen
    idioma_detectado: str | None  # si el motor lo reporta nativamente
```

`idioma_hint` es opcional a propósito: no siempre se sabe el idioma antes de
correr OCR (ver §4). Los tres motores deben aceptar `None` y hacer su mejor
esfuerzo (PaddleOCR-VL y Unlimited-OCR son multilingües "out of the box" sin
necesitar seleccionar idioma de antemano; Tesseract sí mejora bastante si se
le da el paquete de idioma correcto, así que para `TesseractEngine`
específicamente, si `idioma_hint is None`, correr primero una pasada rápida
con el paquete combinado `script/Latin` + `chi_sim` + `kor` y usar el
resultado de mayor confianza).

## 4. Enrutamiento por idioma (`ocr/router.py`)

No asumas el idioma de una página antes de procesarla — el corpus mezcla
idiomas incluso dentro de un mismo observatorio (ver
`AIINDEX_ai-index-2025-chinese-version.pdf` junto a las versiones en inglés
del mismo reporte). Estrategia de enrutamiento, en orden:

1. **Pista por nombre de archivo/observatorio** (barata, úsala primero como
   *hint*, nunca como verdad absoluta): si el nombre contiene marcadores como
   `chinese-version`, `-es`, `-pt`, etc., pásalo como `idioma_hint` al motor.
2. **Pista por idioma predominante ya detectado en el propio documento**
   (si otras páginas del mismo PDF ya arrojaron un idioma dominante claro,
   úsalo como hint para las páginas siguientes — coherencia intra-documento).
3. **Sin pista**: se corre el motor en modo multilingüe nativo (PaddleOCR-VL
   y Unlimited-OCR no requieren idioma preseleccionado) y el idioma final se
   determina **después**, en la etapa de limpieza, con el detector de idioma
   dedicado (`cleaning/language_id.py`, ver `03_limpieza_normalizacion.md`)
   sobre el texto ya reconocido — no te fíes solo del campo `idioma_detectado`
   que algunos motores OCR devuelven, porque su detector interno suele ser
   menos confiable que un modelo de LID dedicado sobre texto ya limpio.

## 5. Umbral de confianza y reintento

- Si `ResultadoOCR.confianza` está por debajo de `ocr.umbral_confianza_reintento`
  (configurable, sugerido `0.55`) con el motor principal, reintenta **una
  vez** con el motor alterno si está habilitado en config; si sigue bajo el
  umbral, se acepta el mejor resultado disponible pero se marca la página con
  advertencia `"ocr_baja_confianza"` en el manifest — no se descarta el
  texto, se deja trazable para revisión.
- Nunca reintentar en bucle indefinido ni escalar a un tercer motor
  automáticamente — el corpus es de 1826 archivos y el costo de cómputo debe
  ser predecible.

## 6. Dependencias esperadas (fijar versiones exactas en `pyproject.toml`)

- `paddlepaddle` (o `paddlepaddle-gpu` según el entorno) + `paddleocr` (para
  PaddleOCR-VL-1.6, verificar el nombre exacto del checkpoint publicado en
  PaddleOCR-VL en el momento de implementar, puede haber una versión más
  reciente que la 1.6).
- `transformers` + `torch` (para `baidu/Unlimited-OCR`, siguiendo el
  `README` del repositorio de HuggingFace — usa `AutoModel`/`AutoTokenizer`
  tal como documenta la tarjeta del modelo).
- `pytesseract` + binario `tesseract-ocr` del sistema con paquetes de idioma
  `spa`, `eng`, `por`, `kor`, `chi_sim`, `chi_tra` instalados.
- `pillow` + `pillow-avif-plugin` (para decodificar el `.avif` del inventario).

## 7. Nota de rendimiento y presupuesto de cómputo

759 PDFs no son todos escaneados — la mayoría probablemente tiene capa de
texto nativa (reportes institucionales modernos en PDF/A o exportados desde
Word). El `PDFExtractor` (ver `01_extraccion_texto.md §1`) ya filtra por
página antes de invocar OCR, así que el volumen real de páginas que llegan al
`OCRRouter` debería ser una fracción del total. Aun así, deja en
`config.yaml` un límite configurable de páginas OCR por corrida
(`ocr.max_paginas_por_corrida`) para poder acotar pruebas iniciales antes de
lanzar el corpus completo.
