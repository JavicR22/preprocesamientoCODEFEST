# Revisión del módulo de limpieza — `preprocesamientoCODEFEST` (P1)

Auditoría del `CleaningPipeline` (Sección 2.2 del reto) contra el corpus real.
Método: reimplementé los cinco pasos tal como están en el repo y los corrí sobre **40 PDFs reales (1.650 páginas, 115.956 líneas)**, más una verificación del inventario completo (1826 documentos). Los porcentajes de abajo son medidos, no estimados.

---

## Veredicto

El módulo está **bien construido**: cadena de responsabilidad limpia, `aplica_a()` para desactivar pasos por formato, funciones puras testeables, reanudabilidad por manifest, escritura atómica, y decisiones documentadas en el propio código. Dos cosas que merecen crédito explícito porque son sutiles:

- **Detectar que `langdetect` no es thread-safe** y serializarlo con un lock. Es un bug real, difícil de ver, y estaba corrompiendo la detección de idioma bajo `num_workers=4`.
- **`construir_pipeline_por_defecto()` se llama dentro de `procesar_documento`**, no una vez global. Esto evita una condición de carrera seria: los pasos guardan estado mutable en `self` (`ultimas_advertencias`, `idioma_predominante`) y, si la instancia se compartiera entre hilos, los documentos se contaminarían entre sí. Fui a buscar ese bug esperando encontrarlo y está correctamente evitado.

Dicho eso, hay **cuatro defectos con impacto medible**, uno de ellos serio. Ninguno es de arquitectura; todos son locales y se arreglan en pocas horas.

---

## 1. 🔴 `texto_completo` fabrica fronteras de párrafo falsas

**Dónde:** `cleaning/__init__.py`

```python
texto_completo = "\n\n".join(p.texto for p in paginas if p.texto.strip())
```

**Medición:** **el 49.5% de las páginas (817 de 1.650) termina a mitad de oración** — sin punto ni puntuación terminal. A todas ellas se les inserta `\n\n` al concatenar.

**Por qué importa:** `docs/03 §1` establece explícitamente que se preservan los `\n\n` porque *"la Sección 3 (chunking) depende de esa señal"*. Es decir: el chunker va a interpretar la mitad de los saltos de página como fin de párrafo y va a cortar ahí. Pero el reto tiene un **requisito duro** (§3.3): *"Ningún fragmento puede contener oraciones o frases incompletas... Una oración que comienza en un chunk debe terminar en ese mismo chunk"*.

El resultado es que la limpieza le entrega al chunking una señal envenenada, y el incumplimiento aparece dos etapas más abajo, donde va a ser mucho más difícil de diagnosticar.

**Arreglo:** decidir el separador según cómo termina la página:

```python
def _unir_paginas(paginas):
    partes = []
    for i, p in enumerate(paginas):
        txt = p.texto.strip()
        if not txt:
            continue
        if partes:
            fin = partes[-1].rstrip()
            # ¿la página anterior cerró oración?
            cierra = fin.endswith(('.', '!', '?', ':', ';', '»', '"', '"', ')'))
            empieza_minuscula = txt[:1].islower()
            partes.append("\n\n" if (cierra and not empieza_minuscula) else " ")
        partes.append(txt)
    return "".join(partes)
```

Alternativa más robusta si hay tiempo: no depender de `\n\n` en absoluto y que el chunker segmente con un tokenizador de oraciones real (`pysbd` o `stanza`), usando `\n\n` solo como pista secundaria.

---

## 2. 🔴 `fuente` es solo el nombre de archivo — 186 documentos quedan ambiguos

**Dónde:** `pipeline.py`

```python
"fuente": registro.nombre_estandarizado,
```

**Medición sobre el inventario completo: 59 nombres de archivo están duplicados, afectando a 186 documentos.** Y el caso más grave no es accidental:

```
2x  CSET_center-for-security-and-emerging-technology-10.pdf
      -> CSET_Georgetown/pdfs/Reports/...      (original en inglés)
      -> CSET_Georgetown/pdfs/Translation/...   (traducción)
```

CSET publica el original y su traducción **con el mismo nombre de archivo** en carpetas distintas. Con `fuente` = nombre de archivo, esos dos documentos son indistinguibles — y son justamente los pares que más importan en un reto donde las 50 consultas están en español y el corpus mayoritariamente en inglés.

**Arreglo:** `fuente` = ruta relativa completa (`carpeta + "/" + nombre_estandarizado`). Es lo que ya usa `00_base/catalogo_documentos.jsonl` y lo que resuelve unívocamente los 1826. Cambio de una línea.

---

## 3. 🟠 El empalme de guion entre páginas es código muerto en la práctica

**Dónde:** `cleaning/dehyphenate.py::_empalmar_entre_paginas`, combinado con el orden del pipeline.

`_RE_HIFEN_FIN_TEXTO = r"([^\W\d_]{2,})-$"` busca el guion **al final del texto de la página**. Pero el `Deshifenador` es el paso 2 y el `RemovedorBoilerplate` el paso 3: cuando el deshifenador corre, el pie de página y la numeración **todavía están ahí**, ocupando la última línea.

**Medición:**

| | Páginas | % |
|---|---:|---:|
| Terminan en `palabra-` → el empalme sí dispara | 10 | 0.61% |
| Tienen guion de corte en las últimas líneas, tapado por el pie | 128 | **7.76%** |

Es decir, **se está perdiendo alrededor del 93% de los casos que la función pretende resolver**.

**Arreglo:** invertir los pasos 2 y 3 → `Normalizador → RemovedorBoilerplate → Deshifenador → FiltroRuido → IdentificadorIdioma`. La detección de boilerplate no depende de la deshifenación (compara líneas de encabezado/pie, que no vienen cortadas), así que el cambio es seguro. `docs/03` pide no reordenar "sin razón documentada" — esta es la razón documentada.

---

## 4. 🟠 El patrón de número de página borra datos legítimos

**Dónde:** `cleaning/boilerplate.py` — `_PATRONES_NUMERACION[0] = r"^\s*\d+\s*$"` se aplica a **cualquier línea de la página**, no solo a la zona de encabezado/pie.

**Medición por observatorio:**

| Observatorio | Líneas borradas |
|---|---:|
| **AIINDEX** | **16.5%** (4.905 / 29.775) |
| RESDAL | 7.7% |
| SWF | 6.1% |
| CSIS | 5.7% |
| UNOOSA | 5.6% |

El AI Index son reportes de gráficas y tablas: al extraerlos, cada celda numérica cae en su propia línea y el patrón se las come. Se está perdiendo **una de cada seis líneas** de la fuente más cuantitativa del Fenómeno 1 — y las 16 consultas de F1 son todas sobre IA.

**Arreglo:** aplicar los patrones de numeración solo a las **primeras 2 y últimas 2 líneas no vacías** de cada página. Mejor aún, ya que el extractor usa PyMuPDF: usar las coordenadas de los bloques (`page.get_text("blocks")`) y tratar como pie/encabezado solo lo que caiga en el 10% superior o inferior de la página. Eso elimina la heurística por completo.

---

## 5. 🟡 Detalles menores

- **Umbral de boilerplate en documentos cortos.** Con `>= 0.6 * num_paginas`, en un documento de 3 páginas basta con que una línea aparezca en 2 (67%) para borrarla. Un título de sección repetido se pierde. Sugerencia: exigir además un mínimo absoluto (p. ej. 3 apariciones) además del porcentaje.
- **`langdetect` bajo lock global.** El lock es correcto, pero serializa **todas** las llamadas de **todos** los hilos, y se llama una vez por página. Sobre ~34.000 páginas eso convierte el paso 5 en un cuello de botella global que anula `num_workers`. Opciones: detectar sobre una muestra de páginas en vez de todas, o cambiar a `fasttext lid.176` (thread-safe, y era la recomendación original de `docs/03 §5`).
- **`FiltroRuido` está bien calibrado — no lo toquen.** Medido: descarta solo el **0.13%** de las líneas (152 de 115.956). El umbral 0.5 es conservador y correcto. Único detalle cosmético: las comillas tipográficas `" " ' '` no están en `_CARACTERES_VALIDOS_EXTRA` y el normalizador tampoco las convierte, pero el impacto medido es nulo.

---

## Orden de arreglo sugerido

| # | Arreglo | Esfuerzo | Riesgo si no se hace |
|---|---|---|---|
| 1 | `fuente` = ruta relativa | 5 min | 186 documentos con trazabilidad ambigua |
| 2 | Invertir pasos 2 y 3 | 10 min | Se pierde el 93% de los empalmes de guion |
| 3 | Numeración solo en zona de encabezado/pie | 1 h | 16.5% del AI Index borrado |
| 4 | Unión de páginas sensible a fin de oración | 1–2 h | El chunking viola el requisito duro §3.3 |

Los cuatro suman menos de un día y ninguno toca la arquitectura.

---

## Nota de alcance

El repo cubre 2.1–2.3 y lo declara explícitamente. El defecto #1 se **manifiesta** en el chunking, que está fuera de ese alcance, pero se **origina** aquí. Conviene que P1 y quien tome el chunking acuerden hoy el contrato de `texto_completo`: si el chunker va a confiar en `\n\n` como frontera de párrafo, la limpieza tiene que garantizar que esos `\n\n` son reales.
