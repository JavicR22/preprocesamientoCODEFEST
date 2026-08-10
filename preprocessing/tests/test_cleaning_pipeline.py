"""Tests de `CleaningPipeline.ejecutar` (orquestación de los 5 pasos) y de
`construir_pipeline_por_defecto`. Cubren los arreglos de docs/REVISION_limpieza_P1.md
que solo son observables end-to-end, no en un paso aislado:
- #1: unión de páginas sensible a fin de oración.
- #2: `fuente` = ruta relativa completa.
- #3: orden Boilerplate -> Deshifenador (antes al revés)."""
from __future__ import annotations

from preprocessing.cleaning import CleaningPipeline, construir_pipeline_por_defecto
from preprocessing.models import ExtractionResult, PaginaExtraida, RegistroInventario


def _registro(carpeta: str = "obs/pdfs", nombre: str = "doc.pdf") -> RegistroInventario:
    return RegistroInventario(
        fenomeno="F1",
        observatorio="ObsPrueba",
        codigo_observatorio="TEST",
        doc_id="F1-TEST-001",
        nombre_estandarizado=nombre,
        carpeta=carpeta,
        tipo="PDF",
    )


def _resultado(paginas: list[PaginaExtraida], formato: str = "pdf") -> ExtractionResult:
    return ExtractionResult(doc_id="F1-TEST-001", fuente="doc.pdf", formato=formato, paginas=paginas)


class TestUnionDePaginas:
    def test_pagina_que_cierra_oracion_se_une_con_salto_de_parrafo(self):
        pipeline = construir_pipeline_por_defecto()
        paginas = [
            PaginaExtraida(numero_pagina=0, texto="Esta es la primera página.", metodo="texto_nativo"),
            PaginaExtraida(numero_pagina=1, texto="Este es un párrafo nuevo.", metodo="texto_nativo"),
        ]
        documento = pipeline.ejecutar(_resultado(paginas), _registro())
        assert "página.\n\nEste" in documento.texto_completo

    def test_pagina_que_corta_a_mitad_de_oracion_se_une_con_espacio(self):
        pipeline = construir_pipeline_por_defecto()
        paginas = [
            PaginaExtraida(numero_pagina=0, texto="La oración continúa en la página", metodo="texto_nativo"),
            PaginaExtraida(numero_pagina=1, texto="siguiente sin interrupción.", metodo="texto_nativo"),
        ]
        documento = pipeline.ejecutar(_resultado(paginas), _registro())
        assert "página siguiente" in documento.texto_completo
        assert "página\n\nsiguiente" not in documento.texto_completo


class TestUnionDePaginasSoloAplicaFinDeOracionAPDF:
    def test_filas_de_csv_se_separan_con_salto_de_parrafo_aunque_no_terminen_en_puntuacion(self):
        # Cada PaginaExtraida de un CSV/XLSX es una fila completa (docs/01
        # §2.1) — no un corte físico de página — así que debe separarse
        # siempre con "\n\n", incluso si el texto de la fila no termina en
        # puntuación (lo usual: "col: valor | col2: valor2").
        pipeline = construir_pipeline_por_defecto()
        paginas = [
            PaginaExtraida(numero_pagina=0, texto="nombre: Colombia | poblacion: 52000000", metodo="texto_nativo"),
            PaginaExtraida(numero_pagina=1, texto="nombre: Perú | poblacion: 34000000", metodo="texto_nativo"),
        ]
        documento = pipeline.ejecutar(_resultado(paginas, formato="csv"), _registro(nombre="datos.csv"))
        assert "52000000\n\nnombre" in documento.texto_completo
        assert "52000000 nombre" not in documento.texto_completo


class TestRutaRelativaDesambiguaFuenteDuplicada:
    def test_fuente_preserva_nombre_estandarizado_exacto(self):
        # docs/04_identificacion_documentos.md §2: `fuente` debe preservarse
        # exactamente como en la columna "Nombre estandarizado" — el ground
        # truth de evaluación del reto empareja por ese valor tal cual.
        pipeline = construir_pipeline_por_defecto()
        paginas = [PaginaExtraida(numero_pagina=0, texto="contenido", metodo="texto_nativo")]
        resultado = _resultado(paginas)
        documento = pipeline.ejecutar(
            resultado, _registro(carpeta="CSET_Georgetown/pdfs/Translation", nombre="reporte.pdf")
        )
        assert documento.fuente == resultado.fuente == "doc.pdf"

    def test_ruta_relativa_incluye_carpeta(self):
        pipeline = construir_pipeline_por_defecto()
        paginas = [PaginaExtraida(numero_pagina=0, texto="contenido", metodo="texto_nativo")]
        documento = pipeline.ejecutar(
            _resultado(paginas), _registro(carpeta="CSET_Georgetown/pdfs/Translation", nombre="reporte.pdf")
        )
        assert documento.ruta_relativa == "CSET_Georgetown/pdfs/Translation/reporte.pdf"

    def test_dos_documentos_con_mismo_nombre_en_carpetas_distintas_son_distinguibles_por_ruta_relativa(self):
        pipeline = construir_pipeline_por_defecto()
        paginas = [PaginaExtraida(numero_pagina=0, texto="contenido", metodo="texto_nativo")]
        original = pipeline.ejecutar(
            _resultado(paginas), _registro(carpeta="CSET_Georgetown/pdfs/Reports", nombre="mismo.pdf")
        )
        traduccion = pipeline.ejecutar(
            _resultado(paginas), _registro(carpeta="CSET_Georgetown/pdfs/Translation", nombre="mismo.pdf")
        )
        assert original.fuente == traduccion.fuente  # ambiguo, es el comportamiento exigido por docs/04
        assert original.ruta_relativa != traduccion.ruta_relativa


class TestOrdenBoilerplateAntesDeDeshifenador:
    def test_empalme_de_guion_entre_paginas_sobrevive_al_pie_de_pagina(self):
        # Sin invertir el orden (Deshifenador antes de RemovedorBoilerplate),
        # el "1" del pie de página queda al final del texto y
        # `_RE_HIFEN_FIN_TEXTO` nunca encuentra el guion.
        pipeline = construir_pipeline_por_defecto()
        paginas = [
            PaginaExtraida(
                numero_pagina=0,
                texto="INFORME ANUAL 2024\nel desarrollo inter-\n1",
                metodo="texto_nativo",
            ),
            PaginaExtraida(
                numero_pagina=1,
                texto="INFORME ANUAL 2024\nnacional avanza\n2",
                metodo="texto_nativo",
            ),
            PaginaExtraida(
                numero_pagina=2,
                texto="INFORME ANUAL 2024\notro contenido más\n3",
                metodo="texto_nativo",
            ),
        ]
        documento = pipeline.ejecutar(_resultado(paginas), _registro())
        assert "internacional" in documento.texto_completo

    def test_orden_de_pasos_es_boilerplate_antes_que_deshifenador(self):
        pasos = construir_pipeline_por_defecto().pasos
        nombres = [type(p).__name__ for p in pasos]
        assert nombres.index("RemovedorBoilerplate") < nombres.index("Deshifenador")
