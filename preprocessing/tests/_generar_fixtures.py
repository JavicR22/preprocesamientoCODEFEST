"""Script de un solo uso para (re)generar las fixtures binarias de tests/fixtures/.

No es parte de la suite de tests (no empieza con test_) — se corre manualmente
cuando hace falta regenerar alguna fixture, p.ej.:
    .venv/Scripts/python.exe tests/_generar_fixtures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import fitz
import mapbox_vector_tile
import openpyxl
import pandas as pd
from PIL import Image, ImageDraw

RUTA_FIXTURES = Path(__file__).parent / "fixtures"


def generar_pdf_nativo() -> None:
    """Página pequeña (300x300pt) con suficiente texto para superar el umbral
    de densidad calibrado (0.5 caracteres/cm², ver pdf_extractor.py) — una
    página A4 casi vacía con 2 líneas sueltas, como tenía esta fixture antes,
    da una densidad ~0.1, indistinguible de ruido real del corpus."""
    parrafo = (
        "Texto nativo en español para calibrar la extracción de PyMuPDF. "
        "Este párrafo se repite varias veces para alcanzar una densidad de "
        "texto realista dentro de una página pequeña de prueba. "
    ) * 4
    doc = fitz.open()
    for i in range(2):
        pagina = doc.new_page(width=300, height=300)
        pagina.insert_textbox(
            fitz.Rect(20, 20, 280, 280), f"Página {i + 1}. {parrafo}", fontsize=8
        )
    doc.save(RUTA_FIXTURES / "nativo.pdf")
    doc.close()


def generar_pdf_escaneado() -> None:
    """1 página sin capa de texto, solo una imagen (simula un escaneo)."""
    imagen = Image.new("RGB", (800, 1000), color="white")
    dibujo = ImageDraw.Draw(imagen)
    dibujo.text((50, 50), "texto dentro de una imagen (no es texto nativo del PDF)", fill="black")
    ruta_imagen_temporal = RUTA_FIXTURES / "_temp_escaneado.png"
    imagen.save(ruta_imagen_temporal)

    doc = fitz.open()
    pagina = doc.new_page(width=800, height=1000)
    pagina.insert_image(fitz.Rect(0, 0, 800, 1000), filename=str(ruta_imagen_temporal))
    doc.save(RUTA_FIXTURES / "escaneado.pdf")
    doc.close()
    ruta_imagen_temporal.unlink()


def generar_json_tipico() -> None:
    datos = {
        "url": "https://example.org/articulo-de-prueba",
        "title": "Título de artículo de prueba",
        "date": "2026-01-15",
        "authors": ["Autora Uno", "Autor Dos"],
        "tags": ["ia", "prueba"],
        "body_paragraphs": [
            "Primer párrafo del cuerpo del artículo de prueba.",
            "Segundo párrafo con más contenido de ejemplo.",
        ],
        "body_text": "Primer párrafo del cuerpo del artículo de prueba.\n\nSegundo párrafo con más contenido de ejemplo.",
    }
    (RUTA_FIXTURES / "articulo.json").write_text(
        json.dumps(datos, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def generar_csv() -> None:
    df = pd.DataFrame(
        {
            "country": ["Colombia", "Chile", ""],
            "year": [2024, 2024, 2023],
            "ai_investment_usd": [120000000, 80000000, None],
        }
    )
    df.to_csv(RUTA_FIXTURES / "datos.csv", index=False)


def generar_xlsx() -> None:
    libro = openpyxl.Workbook()
    hoja1 = libro.active
    hoja1.title = "Hoja1"
    hoja1.append(["pais", "valor"])
    hoja1.append(["Colombia", 10])
    hoja1.append(["Peru", 20])

    hoja2 = libro.create_sheet("Hoja2")
    hoja2.append(["categoria", "total"])
    hoja2.append(["salud", 5])

    libro.save(RUTA_FIXTURES / "datos.xlsx")


def generar_imagenes() -> None:
    con_texto = Image.new("RGB", (400, 200), color="white")
    dibujo = ImageDraw.Draw(con_texto)
    dibujo.text((20, 80), "TEXTO DE PRUEBA VISIBLE", fill="black")
    con_texto.save(RUTA_FIXTURES / "con_texto.jpg")

    sin_texto = Image.new("RGB", (400, 200), color=(120, 150, 200))
    sin_texto.save(RUTA_FIXTURES / "sin_texto.jpg")


def generar_txt() -> None:
    (RUTA_FIXTURES / "texto.txt").write_text(
        "Texto plano de prueba ya extraído, listo para limpieza.\n", encoding="utf-8"
    )


def generar_pbf() -> None:
    capa = {
        "name": "capa_prueba",
        "features": [
            {
                "geometry": "POLYGON ((0 0, 0 10, 10 10, 10 0, 0 0))",
                "properties": {"id_concatenated": "feature-1", "nombre": "Zona Uno"},
            },
            {
                "geometry": "POLYGON ((20 20, 20 30, 30 30, 30 20, 20 20))",
                "properties": {"id_concatenated": "feature-2", "nombre": "Zona Dos"},
            },
        ],
    }
    datos_codificados = mapbox_vector_tile.encode([capa])
    (RUTA_FIXTURES / "tesela.pbf").write_bytes(datos_codificados)


if __name__ == "__main__":
    RUTA_FIXTURES.mkdir(parents=True, exist_ok=True)
    generar_pdf_nativo()
    generar_pdf_escaneado()
    generar_json_tipico()
    generar_csv()
    generar_xlsx()
    generar_imagenes()
    generar_txt()
    generar_pbf()
    print("Fixtures generadas en", RUTA_FIXTURES)
