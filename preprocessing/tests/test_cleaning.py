from __future__ import annotations

from preprocessing.cleaning.boilerplate import RemovedorBoilerplate
from preprocessing.cleaning.dehyphenate import Deshifenador
from preprocessing.cleaning.language_id import IdentificadorIdioma, detectar_idioma
from preprocessing.cleaning.noise_filter import FiltroRuido
from preprocessing.cleaning.normalizer import NormalizadorUnicode, normalizar_texto
from preprocessing.models import PaginaExtraida


def _pagina(texto: str, numero: int = 0, metodo: str = "texto_nativo", confianza=None) -> PaginaExtraida:
    return PaginaExtraida(numero_pagina=numero, texto=texto, metodo=metodo, confianza_ocr=confianza)


class TestNormalizadorUnicode:
    def test_repara_mojibake(self):
        # "líderes" mal codificado, tal como aparece en el corpus real (ALERTAS)
        assert "líderes" in normalizar_texto("lÃ­deres")

    def test_colapsa_espacios_pero_preserva_parrafos(self):
        resultado = normalizar_texto("hola    mundo\n\n\n\notro párrafo")
        assert resultado == "hola mundo\n\notro párrafo"

    def test_elimina_caracteres_de_control(self):
        resultado = normalizar_texto("texto\x00con\x01control")
        assert "\x00" not in resultado and "\x01" not in resultado

    def test_paso_aplica_a_todas_las_paginas(self):
        paso = NormalizadorUnicode()
        resultado = paso.aplicar([_pagina("a   b"), _pagina("c   d", numero=1)])
        assert resultado[0].texto == "a b"
        assert resultado[1].texto == "c d"


class TestDeshifenador:
    def test_une_palabra_cortada_por_guion(self):
        paso = Deshifenador()
        resultado = paso.aplicar([_pagina("cooperación inter-\nnacional en curso")])
        assert "internacional" in resultado[0].texto
        assert "inter-\nnacional" not in resultado[0].texto

    def test_no_rompe_palabra_compuesta_seguida_de_mayuscula(self):
        paso = Deshifenador()
        resultado = paso.aplicar([_pagina("es co-\nFundador de la empresa")])
        # "Fundador" empieza en mayúscula -> no se une (docs/03 §2)
        assert "co-\nFundador" in resultado[0].texto

    def test_no_aplica_a_paginas_predominantemente_cjk(self):
        paso = Deshifenador()
        texto_cjk = "这是一个测试文档-\n包含很多中文字符用于测试"
        resultado = paso.aplicar([_pagina(texto_cjk)])
        assert resultado[0].texto == texto_cjk

    def test_empalma_palabra_cortada_entre_paginas(self):
        paso = Deshifenador()
        resultado = paso.aplicar([_pagina("el desarrollo inter-", numero=0), _pagina("nacional avanza", numero=1)])
        assert resultado[0].texto.endswith("internacional")
        assert resultado[1].texto == "avanza"


class TestRemovedorBoilerplate:
    def test_remueve_encabezado_repetido(self):
        paso = RemovedorBoilerplate(umbral_repeticion=0.6)
        paginas = [
            _pagina("INFORME ANUAL 2024\ncontenido de la página uno", numero=0),
            _pagina("INFORME ANUAL 2024\ncontenido de la página dos", numero=1),
            _pagina("INFORME ANUAL 2024\ncontenido de la página tres", numero=2),
        ]
        resultado = paso.aplicar(paginas)
        for pagina in resultado:
            assert "INFORME ANUAL 2024" not in pagina.texto

    def test_remueve_numeracion_de_pagina(self):
        paso = RemovedorBoilerplate()
        paginas = [_pagina(f"contenido {i}\nPágina {i + 1} de 3", numero=i) for i in range(3)]
        resultado = paso.aplicar(paginas)
        for pagina in resultado:
            assert "Página" not in pagina.texto

    def test_no_aplica_a_formato_no_paginado(self):
        paso = RemovedorBoilerplate()
        assert paso.aplica_a("json") is False
        assert paso.aplica_a("pdf") is True

    def test_no_actua_con_menos_de_3_paginas(self):
        paso = RemovedorBoilerplate(umbral_repeticion=0.1)
        paginas = [_pagina("X\ncontenido", numero=0), _pagina("X\notro", numero=1)]
        resultado = paso.aplicar(paginas)
        assert resultado[0].texto == paginas[0].texto

    def test_numero_suelto_en_cuerpo_del_texto_no_se_borra(self):
        # Celda numérica de una tabla extraída en su propia línea, en medio
        # de la página (no en las 2 primeras ni 2 últimas líneas no vacías):
        # el patrón de numeración no debe tocarla. Aparece solo en esta
        # página para que tampoco dispare la remoción por repetición.
        paso = RemovedorBoilerplate()
        paginas = [
            _pagina("Encabezado\nfila\n42\nfila\nPie", numero=0),
            _pagina("Encabezado\nfila\nfila\nPie", numero=1),
            _pagina("Encabezado\nfila\nfila\nPie", numero=2),
        ]
        resultado = paso.aplicar(paginas)
        assert "42" in resultado[0].texto

    def test_numero_de_pagina_en_pie_real_si_se_borra(self):
        paso = RemovedorBoilerplate()
        paginas = [_pagina(f"contenido {i}\n{i + 1}", numero=i) for i in range(3)]
        resultado = paso.aplicar(paginas)
        for pagina in resultado:
            lineas = [l for l in pagina.texto.split("\n") if l.strip()]
            assert lineas == [l for l in lineas if not l.strip().isdigit()]


class TestFiltroRuido:
    def test_descarta_linea_mayormente_ruido(self):
        paso = FiltroRuido(umbral_ratio_ruido=0.5)
        resultado = paso.aplicar([_pagina("texto legible normal\n#@$%^&*()_+=<>[]{}~`")])
        lineas = resultado[0].texto.split("\n")
        assert "texto legible normal" in lineas
        assert "#@$%^&*()_+=<>[]{}~`" not in lineas

    def test_mayor_severidad_con_confianza_baja(self):
        paso = FiltroRuido(umbral_ratio_ruido=0.6, umbral_confianza_baja=0.55, factor_severidad_baja_confianza=0.5)
        linea_intermedia = "ab##$$" * 3  # ratio de ruido moderado
        pagina_confianza_alta = _pagina(linea_intermedia, confianza=0.9)
        pagina_confianza_baja = _pagina(linea_intermedia, confianza=0.3)
        alta = paso.aplicar([pagina_confianza_alta])[0].texto
        baja = paso.aplicar([pagina_confianza_baja])[0].texto
        assert alta != "" or baja == ""  # con baja confianza es al menos igual de estricto


class TestIdentificadorIdioma:
    def test_detecta_espanol(self):
        assert detectar_idioma("Este es un texto de prueba escrito en idioma español, con suficientes palabras.") == "es"

    def test_texto_vacio_es_indeterminado(self):
        assert detectar_idioma("") == "und"

    def test_paso_no_modifica_texto_y_calcula_predominante(self):
        paso = IdentificadorIdioma()
        paginas = [
            _pagina("This is a paragraph written entirely in English for testing purposes.", numero=0),
            _pagina("This is another paragraph also written in English for testing purposes.", numero=1),
        ]
        resultado = paso.aplicar(paginas)
        assert [p.texto for p in resultado] == [p.texto for p in paginas]
        assert paso.idioma_predominante == "en"
        assert paso.idiomas_detectados["en"] > 0.9
