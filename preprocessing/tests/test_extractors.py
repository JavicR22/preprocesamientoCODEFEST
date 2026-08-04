from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from preprocessing.extractors.image_extractor import ImageExtractor
from preprocessing.extractors.json_extractor import JSONExtractor
from preprocessing.extractors.pbf_extractor import PBFExtractor
from preprocessing.extractors.pdf_extractor import PDFExtractor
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
