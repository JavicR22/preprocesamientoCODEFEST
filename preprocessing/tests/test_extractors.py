from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from preprocessing.extractors.image_extractor import ImageExtractor
from preprocessing.extractors.json_extractor import JSONExtractor
from preprocessing.extractors.pbf_extractor import PBFExtractor
from preprocessing.extractors.pdf_extractor import (
    PDFExtractor,
    _extraer_texto_en_orden,
    _ordenar_bloques_por_columna,
    _separador_entre_bloques,
)
from preprocessing.extractors.tabular_extractor import TabularExtractor
from preprocessing.extractors.text_extractor import TextExtractor
from preprocessing.models import RegistroInventario, ResultadoOCR

FIXTURES = Path(__file__).parent / "fixtures"

_MAPA_CAMPOS_DEFECTO = {
    "default": ["body_text", "body_paragraphs", "content", "text", "full_text", "description"]
}


def _registro(doc_id: str, nombre: str, tipo: str, codigo_obs: str = "TEST") -> RegistroInventario:
    return RegistroInventario(
        fenomeno="F1",
        observatorio="ObsPrueba",
        codigo_observatorio=codigo_obs,
        doc_id=doc_id,
        nombre_estandarizado=nombre,
        carpeta="",
        tipo=tipo,
    )


class TestTextExtractor:
    def test_extrae_texto_plano(self):
        registro = _registro("F1-TEST-001", "texto.txt", "Texto")
        resultado = TextExtractor().extraer(registro, FIXTURES / "texto.txt")
        assert len(resultado.paginas) == 1
        assert "Texto plano de prueba" in resultado.paginas[0].texto
        assert resultado.paginas[0].metodo == "texto_nativo"
        assert resultado.formato == "texto"

    def test_puede_procesar_solo_tipo_texto(self):
        extractor = TextExtractor()
        assert extractor.puede_procesar(_registro("x", "a.txt", "Texto"))
        assert not extractor.puede_procesar(_registro("x", "a.pdf", "PDF"))


class TestJSONExtractor:
    def test_extrae_titulo_y_cuerpo(self):
        registro = _registro("F1-TEST-002", "articulo.json", "JSON", codigo_obs="ATLCOUNCIL")
        resultado = JSONExtractor(_MAPA_CAMPOS_DEFECTO).extraer(registro, FIXTURES / "articulo.json")
        texto = resultado.paginas[0].texto
        assert "Título de artículo de prueba" in texto
        assert "Primer párrafo del cuerpo" in texto
        assert resultado.metadata_extra["url"] == "https://example.org/articulo-de-prueba"
        assert not resultado.advertencias

    def test_esquema_no_reconocido_deja_texto_vacio(self, tmp_path):
        ruta = tmp_path / "raro.json"
        ruta.write_text(json.dumps({"clave_desconocida": "valor"}), encoding="utf-8")
        registro = _registro("F1-TEST-003", "raro.json", "JSON")
        resultado = JSONExtractor(_MAPA_CAMPOS_DEFECTO).extraer(registro, ruta)
        assert resultado.paginas[0].texto == ""
        assert any("no reconocido" in a for a in resultado.advertencias)

    def test_raiz_lista_es_esquema_no_reconocido(self, tmp_path):
        """Calibrado contra el corpus real: catálogos tipo DAIO/RUTAN son listas
        de metadata en la raíz, no cuerpos de artículo (ver docs/01 §2)."""
        ruta = tmp_path / "catalogo.json"
        ruta.write_text(json.dumps([{"title": "x", "url": "y"}]), encoding="utf-8")
        registro = _registro("F1-TEST-004", "catalogo.json", "JSON")
        resultado = JSONExtractor(_MAPA_CAMPOS_DEFECTO).extraer(registro, ruta)
        assert resultado.paginas[0].texto == ""
        assert any("lista" in a for a in resultado.advertencias)

    def test_alias_por_observatorio_resuelve_estructura_anidada(self, tmp_path):
        """Calibrado contra CENIA real: 'sections': [{heading, paragraphs}]."""
        ruta = tmp_path / "cenia.json"
        ruta.write_text(
            json.dumps(
                {
                    "title": "Página CENIA",
                    "sections": [
                        {"heading": "Sección Uno", "paragraphs": ["texto a", "texto b"]},
                    ],
                }
            ),
            encoding="utf-8",
        )
        mapa = {**_MAPA_CAMPOS_DEFECTO, "CENIA": ["sections", "lists"]}
        registro = _registro("F1-TEST-005", "cenia.json", "JSON", codigo_obs="CENIA")
        resultado = JSONExtractor(mapa).extraer(registro, ruta)
        texto = resultado.paginas[0].texto
        assert "Sección Uno" in texto
        assert "texto a" in texto and "texto b" in texto


class TestTabularExtractor:
    def test_csv_una_fila_por_pagina(self):
        registro = _registro("F1-TEST-006", "datos.csv", "CSV")
        resultado = TabularExtractor().extraer(registro, FIXTURES / "datos.csv")
        assert len(resultado.paginas) == 3
        assert "country: Colombia" in resultado.paginas[0].texto
        assert "ai_investment_usd: 120000000" in resultado.paginas[0].texto

    def test_csv_omite_celdas_vacias(self):
        registro = _registro("F1-TEST-007", "datos.csv", "CSV")
        resultado = TabularExtractor().extraer(registro, FIXTURES / "datos.csv")
        tercera_fila = resultado.paginas[2].texto
        assert "country:" not in tercera_fila  # país vacío en esa fila
        assert "ai_investment_usd:" not in tercera_fila  # NaN en esa fila

    def test_xlsx_multihoja_incluye_nombre_de_hoja(self):
        registro = _registro("F1-TEST-008", "datos.xlsx", "Excel")
        resultado = TabularExtractor().extraer(registro, FIXTURES / "datos.xlsx")
        assert len(resultado.paginas) == 3  # 2 filas Hoja1 + 1 fila Hoja2
        assert all("hoja:" in p.texto for p in resultado.paginas)
        nombres_hoja = {p.texto.split(" | ")[0] for p in resultado.paginas}
        assert nombres_hoja == {"hoja: Hoja1", "hoja: Hoja2"}


class TestImageExtractor:
    def test_con_texto_relevante(self):
        router = MagicMock()
        router.reconocer.return_value = ResultadoOCR(texto="TEXTO DE PRUEBA VISIBLE", confianza=0.95)
        router.ultimo_motor_usado = "ocr_paddleocr"
        registro = _registro("F1-TEST-009", "con_texto.jpg", "Imagen")
        resultado = ImageExtractor(router).extraer(registro, FIXTURES / "con_texto.jpg")
        assert resultado.paginas[0].texto == "TEXTO DE PRUEBA VISIBLE"
        assert resultado.paginas[0].metodo == "ocr_paddleocr"
        assert not resultado.advertencias

    def test_sin_texto_relevante_no_entra_al_corpus(self):
        router = MagicMock()
        router.reconocer.return_value = ResultadoOCR(texto="", confianza=0.0)
        router.ultimo_motor_usado = "ocr_paddleocr"
        registro = _registro("F1-TEST-010", "sin_texto.jpg", "Imagen")
        resultado = ImageExtractor(router).extraer(registro, FIXTURES / "sin_texto.jpg")
        assert resultado.paginas[0].texto == ""
        assert resultado.paginas[0].metodo == "sin_texto_relevante"
        assert any("sin texto relevante" in a for a in resultado.advertencias)

    def test_avif_detectado_por_extension_no_por_tipo(self):
        """El .avif está clasificado Tipo=='Otro' en el inventario real, igual
        que el .pbf (docs/01 §4 punto 4)."""
        router = MagicMock()
        extractor = ImageExtractor(router)
        registro = _registro("F2-TEST-011", "SWF_algo_web.avif", "Otro")
        assert extractor.puede_procesar(registro) is True


class TestPDFExtractor:
    def test_pagina_nativa_no_llama_ocr(self):
        router = MagicMock()
        registro = _registro("F1-TEST-012", "nativo.pdf", "PDF")
        resultado = PDFExtractor(router).extraer(registro, FIXTURES / "nativo.pdf")
        assert len(resultado.paginas) == 2
        assert all(p.metodo == "texto_nativo" for p in resultado.paginas)
        assert "Texto nativo en español" in resultado.paginas[0].texto
        router.reconocer.assert_not_called()

    def test_pagina_escaneada_usa_ocr_router(self):
        router = MagicMock()
        router.reconocer.return_value = ResultadoOCR(texto="texto reconocido por ocr", confianza=0.9)
        router.ultimo_motor_usado = "ocr_paddleocr"
        router.umbral_confianza_reintento = 0.55
        registro = _registro("F1-TEST-013", "escaneado.pdf", "PDF")
        resultado = PDFExtractor(router).extraer(registro, FIXTURES / "escaneado.pdf")
        assert len(resultado.paginas) == 1
        assert resultado.paginas[0].metodo == "ocr_paddleocr"
        assert resultado.paginas[0].texto == "texto reconocido por ocr"
        router.reconocer.assert_called_once()


def _bloque(x0: float, y0: float, x1: float, y1: float, texto: str) -> tuple:
    return (x0, y0, x1, y1, texto, 0, 0)


class TestUnionDeBloquesPDF:
    """Regresión: PyMuPDF a veces devuelve un bloque por línea visual en vez
    de por párrafo, o corta un párrafo justo en el salto de columna de un
    layout a 2 columnas (docs/01 §1). Unir siempre con `\\n\\n` insertaba
    saltos de párrafo falsos en medio de una oración/palabra (visto en el
    corpus real: `docs/REVISION_limpieza_P1.md`, caso F1-AIINDEX-014, "标" |
    "志着" partido al final de línea, "预" | "训练" partido en un salto de
    columna). `_separador_entre_bloques` nunca trata un bloque que no
    termina en puntuación de cierre de oración como fin de párrafo -- sea
    salto de línea o de columna -- y solo entre esos usa el hueco vertical
    para decidir entre "misma oración" y "párrafo nuevo"."""

    def test_bloque_sin_puntuacion_final_nunca_es_salto_de_parrafo(self):
        # Aunque el hueco vertical sea grande, si el bloque no termina en
        # una oración completa nunca puede ser un salto de párrafo real.
        actual = _bloque(50, 100, 250, 112, "el texto continúa sin punto")
        siguiente = _bloque(50, 150, 250, 162, "en la siguiente línea.")
        assert _separador_entre_bloques(actual, siguiente, mismo_flujo_columna=True) == " "

    def test_bloque_sin_puntuacion_final_en_salto_de_columna_no_es_parrafo(self):
        # El caso real: "...文本到图像的预" | "训练、视频预训练..." partido
        # justo en el salto de columna -- nunca debe forzarse "\n\n" ahí, y
        # en CJK se une sin espacio (no hay espacio entre caracteres).
        actual = _bloque(64, 340, 290, 351, "础模型（图2.3.9）。该模型采用三步流程：文本到图像的预")
        siguiente = _bloque(316, 188, 544, 199, "训练、视频预训练以及高质量视频的微调。")
        assert _separador_entre_bloques(actual, siguiente, mismo_flujo_columna=False) == ""

    def test_palabras_latinas_incrustadas_en_bloque_cjk_no_quedan_pegadas(self):
        # La decisión de espacio es por los caracteres justo en la frontera,
        # no por si el bloque es "predominantemente" CJK -- si no, un corte
        # entre dos palabras latinas dentro de un párrafo chino (p.ej.
        # "Stable Video" | "Diffusion") quedaría sin espacio ("VideoDiffusion").
        actual = _bloque(64, 300, 290, 311, "推出了其Stable Video")
        siguiente = _bloque(64, 321, 290, 332, "Diffusion 模型，这是该公司首个")
        assert _separador_entre_bloques(actual, siguiente, mismo_flujo_columna=True) == " "

    def test_hueco_de_una_linea_se_une_con_espacio(self):
        # Altura del bloque = 12 (una sola línea) -> línea siguiente pegada
        # justo debajo (hueco=1) es el renglón siguiente del mismo párrafo.
        actual = _bloque(50, 100, 250, 112, "primera línea de la oración.")
        siguiente = _bloque(50, 113, 250, 125, "Continúa en la siguiente línea.")
        assert _separador_entre_bloques(actual, siguiente, mismo_flujo_columna=True) == " "

    def test_hueco_grande_se_une_con_doble_salto(self):
        actual = _bloque(50, 100, 250, 112, "fin de un párrafo.")
        siguiente = _bloque(50, 150, 250, 162, "Inicio de un párrafo nuevo.")
        assert _separador_entre_bloques(actual, siguiente, mismo_flujo_columna=True) == "\n\n"

    def test_salto_de_columna_con_oracion_completa_es_parrafo_nuevo(self):
        actual = _bloque(64, 340, 290, 351, "Fin de la sección en la columna izquierda.")
        siguiente = _bloque(316, 188, 544, 199, "Nueva sección en la columna derecha.")
        assert _separador_entre_bloques(actual, siguiente, mismo_flujo_columna=False) == "\n\n"

    def test_ordenar_bloques_marca_el_corte_de_columna(self):
        izquierda_1 = _bloque(10, 10, 140, 22, "col izq línea 1")
        izquierda_2 = _bloque(10, 24, 140, 36, "col izq línea 2")
        derecha_1 = _bloque(160, 10, 290, 22, "col der línea 1")
        ordenados, cortes = _ordenar_bloques_por_columna(
            [izquierda_1, izquierda_2, derecha_1], ancho_pagina=300
        )
        assert ordenados == [izquierda_1, izquierda_2, derecha_1]
        # El corte va tras el último bloque de la columna izquierda (índice 1):
        # el hueco vertical entre izquierda_2 y derecha_1 no es comparable.
        assert cortes == {1}

    def test_extraer_texto_no_rompe_palabra_en_salto_de_linea_envuelto(self):
        pagina = MagicMock()
        pagina.rect.width = 300
        pagina.get_text.return_value = [
            _bloque(20, 20, 280, 32, "El resultado se conside"),
            _bloque(20, 33, 280, 45, "ra satisfactorio en general."),
        ]
        texto = _extraer_texto_en_orden(pagina)
        assert "\n\n" not in texto
        assert texto == "El resultado se conside ra satisfactorio en general."

    def test_extraer_texto_preserva_parrafo_nuevo_con_hueco_grande(self):
        pagina = MagicMock()
        pagina.rect.width = 300
        pagina.get_text.return_value = [
            _bloque(20, 20, 280, 32, "Primer párrafo completo."),
            _bloque(20, 70, 280, 82, "Segundo párrafo completo."),
        ]
        texto = _extraer_texto_en_orden(pagina)
        assert texto == "Primer párrafo completo.\n\nSegundo párrafo completo."


class TestPBFExtractor:
    def test_extrae_features_de_tesela_unica(self):
        registro = _registro("F3-TEST-014", "tesela.pbf", "Otro", codigo_obs="AMAZONUW")
        registro = dataclasses.replace(registro, carpeta="tiles/5/1")
        extractor = PBFExtractor(
            registros_pbf=[registro], resolver_ruta=lambda r: FIXTURES / r.nombre_estandarizado
        )
        resultado = extractor.extraer(registro, FIXTURES / "tesela.pbf")
        assert "feature-1" in resultado.paginas[0].texto
        assert "Zona Uno" in resultado.paginas[0].texto
        assert resultado.paginas[0].metodo == "texto_nativo"

    def test_puede_procesar_por_extension(self):
        extractor = PBFExtractor(registros_pbf=[], resolver_ruta=lambda r: Path("."))
        assert extractor.puede_procesar(_registro("x", "algo.pbf", "Otro")) is True
        assert extractor.puede_procesar(_registro("x", "algo.jpg", "Imagen")) is False

    def test_features_separadas_por_frontera_de_parrafo(self):
        """Regresión: unir features con un solo "\\n" hace que el chunker las
        vea como un único párrafo sin puntuación de fin de oración y emita la
        tesela entera como un solo chunk gigante (docs/06_chunking.md #2)."""
        registro = _registro("F3-TEST-014", "tesela.pbf", "Otro", codigo_obs="AMAZONUW")
        registro = dataclasses.replace(registro, carpeta="tiles/5/1")
        extractor = PBFExtractor(
            registros_pbf=[registro], resolver_ruta=lambda r: FIXTURES / r.nombre_estandarizado
        )
        resultado = extractor.extraer(registro, FIXTURES / "tesela.pbf")
        assert "\n\n" in resultado.paginas[0].texto

    def test_dedup_entre_dos_teselas_con_zoom_distinto(self):
        """Simula el caso real Amazon Underworld: la misma feature aparece en
        una tesela de zoom bajo y otra de zoom alto; debe quedarse con la de
        zoom más alto (docs/01 §6 punto 4)."""
        registro_zoom_bajo = _registro("F3-TEST-015", "tesela.pbf", "Otro", codigo_obs="AMAZONUW")
        registro_zoom_bajo = dataclasses.replace(registro_zoom_bajo, carpeta="tiles/3/1")
        registro_zoom_alto = _registro("F3-TEST-016", "tesela.pbf", "Otro", codigo_obs="AMAZONUW")
        registro_zoom_alto = dataclasses.replace(registro_zoom_alto, carpeta="tiles/6/1")

        def resolver(r):
            return FIXTURES / "tesela.pbf"

        extractor = PBFExtractor(registros_pbf=[registro_zoom_bajo, registro_zoom_alto], resolver_ruta=resolver)

        resultado_bajo = extractor.extraer(registro_zoom_bajo, FIXTURES / "tesela.pbf")
        assert resultado_bajo.paginas[0].metodo == "duplicado_omitido"
        assert resultado_bajo.paginas[0].texto == ""

        resultado_alto = extractor.extraer(registro_zoom_alto, FIXTURES / "tesela.pbf")
        assert resultado_alto.paginas[0].metodo == "texto_nativo"
        assert "feature-1" in resultado_alto.paginas[0].texto
