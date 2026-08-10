from __future__ import annotations

from preprocessing.chunking.sentence_splitter import segmentar_oraciones


class TestSegmentadorLatino:
    def test_divide_oraciones_simples_en_espanol(self):
        resultado = segmentar_oraciones("Esta es la primera oración. Esta es la segunda oración.")
        assert resultado == ["Esta es la primera oración.", "Esta es la segunda oración."]

    def test_divide_oraciones_en_ingles_con_signos_variados(self):
        resultado = segmentar_oraciones("Is this real? Yes it is! Great.")
        assert resultado == ["Is this real?", "Yes it is!", "Great."]

    def test_no_divide_despues_de_abreviatura_conocida(self):
        resultado = segmentar_oraciones("El Dr. Pérez llegó tarde. Se disculpó luego.")
        assert resultado == ["El Dr. Pérez llegó tarde.", "Se disculpó luego."]

    def test_texto_sin_puntuacion_reconocible_devuelve_una_sola_unidad(self):
        texto = "un texto largo sin ningun signo de puntuacion terminal aqui"
        assert segmentar_oraciones(texto) == [texto]

    def test_texto_vacio_devuelve_lista_vacia(self):
        assert segmentar_oraciones("") == []
        assert segmentar_oraciones("   ") == []

    def test_no_divide_numeros_decimales(self):
        resultado = segmentar_oraciones("El valor fue de 3.14 en la medición. Es constante.")
        assert resultado == ["El valor fue de 3.14 en la medición.", "Es constante."]


class TestSegmentadorCJK:
    def test_divide_oraciones_en_chino(self):
        resultado = segmentar_oraciones("这是第一句话。这是第二句话！这是第三句吗？")
        assert resultado == ["这是第一句话。", "这是第二句话！", "这是第三句吗？"]

    def test_divide_oraciones_en_coreano(self):
        resultado = segmentar_oraciones("이것은 첫 번째 문장입니다. 이것은 두 번째 문장입니다.")
        assert len(resultado) == 2
        assert resultado[0].endswith("문장입니다.")


class TestSegmentadorArabe:
    def test_divide_oraciones_con_punto_final_arabe(self):
        resultado = segmentar_oraciones("هذه هي الجملة الأولى. هذه هي الجملة الثانية.")
        assert resultado == ["هذه هي الجملة الأولى.", "هذه هي الجملة الثانية."]

    def test_divide_con_signo_de_interrogacion_arabe(self):
        resultado = segmentar_oraciones("هل تتحدث العربية؟ نعم، قليلاً.")
        assert resultado == ["هل تتحدث العربية؟", "نعم، قليلاً."]

    def test_no_colapsa_varias_oraciones_arabes_largas_en_una_sola(self):
        parrafo = " ".join(
            [
                "هذا نص طويل باللغة العربية يحتوي على عدة جمل متتالية لاختبار التجزئة.",
                "الجملة الثانية تضيف المزيد من السياق حول الموضوع المطروح هنا.",
                "والجملة الثالثة تختتم الفقرة بفكرة إضافية ذات صلة بالموضوع السابق.",
            ]
        )
        resultado = segmentar_oraciones(parrafo)
        assert len(resultado) == 3
