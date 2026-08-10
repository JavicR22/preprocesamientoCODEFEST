"""Tests de `EstrategiaHibrida` (docs/06_chunking.md #2-#3), sin red ni
modelo real: se inyecta un contador de tokens falso (cuenta palabras por
espacios) para que el empaquetado sea determinista y rápido de verificar.
"""
from __future__ import annotations

from preprocessing.chunking.hybrid import EstrategiaHibrida
from preprocessing.chunking.sentence_splitter import segmentar_oraciones
from preprocessing.models import DocumentoLimpio


class _ContadorTokensFalso:
    """Cuenta "tokens" como palabras separadas por espacio — no es el
    tokenizador real de BAAI/bge-m3 (ese se prueba aparte, marcado `slow`,
    en test_tokenizer_bge_m3.py), pero permite verificar la lógica de
    empaquetado sin red ni el modelo real."""

    def contar(self, texto: str) -> int:
        return len(texto.split())


def _documento(texto_completo: str, doc_id: str = "F1-TEST-001") -> DocumentoLimpio:
    return DocumentoLimpio(
        doc_id=doc_id,
        fuente="archivo.pdf",
        fenomeno=1,
        formato="pdf",
        idioma_predominante="es",
        texto_completo=texto_completo,
    )


class TestEmpaquetadoBasico:
    def test_documento_corto_produce_un_solo_chunk(self):
        estrategia = EstrategiaHibrida(_ContadorTokensFalso(), max_tokens_chunk=10, min_tokens_chunk=3)
        documento = _documento("Hola mundo. Esto es una prueba.")
        fragmentos = estrategia.fragmentar(documento)

        assert len(fragmentos) == 1
        assert fragmentos[0].texto == "Hola mundo. Esto es una prueba."
        assert fragmentos[0].num_tokens == 6
        assert fragmentos[0].chunk_id == "F1-TEST-001-chunk-000"
        assert fragmentos[0].doc_id == "F1-TEST-001"
        assert fragmentos[0].fuente == "archivo.pdf"
        assert fragmentos[0].formato == "pdf"
        assert fragmentos[0].fenomeno == 1
        assert fragmentos[0].idioma == "es"
        assert fragmentos[0].posicion == 0

    def test_documento_vacio_no_produce_chunks(self):
        estrategia = EstrategiaHibrida(_ContadorTokensFalso())
        assert estrategia.fragmentar(_documento("")) == []


class TestFronteraDeParrafoPreferida:
    def test_cierra_chunk_en_frontera_de_parrafo_si_ya_alcanzo_el_minimo(self):
        # Sin solapamiento para aislar el efecto de la frontera de párrafo.
        estrategia = EstrategiaHibrida(
            _ContadorTokensFalso(), max_tokens_chunk=50, min_tokens_chunk=3, oraciones_solapamiento=0
        )
        texto = "Parrafo uno primera oracion corta.\n\nParrafo dos con contenido adicional."
        fragmentos = estrategia.fragmentar(_documento(texto))

        assert len(fragmentos) == 2
        assert fragmentos[0].texto == "Parrafo uno primera oracion corta."
        assert fragmentos[1].texto == "Parrafo dos con contenido adicional."

    def test_no_cierra_en_parrafo_corto_que_no_alcanza_el_minimo(self):
        estrategia = EstrategiaHibrida(
            _ContadorTokensFalso(), max_tokens_chunk=50, min_tokens_chunk=40, oraciones_solapamiento=0
        )
        texto = "Corto.\n\nTambién corto."
        fragmentos = estrategia.fragmentar(_documento(texto))

        assert len(fragmentos) == 1
        assert fragmentos[0].texto == "Corto. También corto."


class TestLimiteDeTamanoYSolapamiento:
    def test_respeta_max_tokens_y_repite_la_ultima_oracion_como_solapamiento(self):
        estrategia = EstrategiaHibrida(
            _ContadorTokensFalso(), max_tokens_chunk=10, min_tokens_chunk=4, oraciones_solapamiento=1
        )
        texto = "Uno dos. Tres cuatro. Cinco seis. Siete ocho. Nueve diez. Once doce."
        fragmentos = estrategia.fragmentar(_documento(texto))

        assert len(fragmentos) == 2
        assert fragmentos[0].texto == "Uno dos. Tres cuatro. Cinco seis. Siete ocho. Nueve diez."
        assert fragmentos[0].num_tokens == 10
        assert fragmentos[1].texto == "Nueve diez. Once doce."
        assert fragmentos[1].num_tokens == 4
        assert fragmentos[0].chunk_id == "F1-TEST-001-chunk-000"
        assert fragmentos[1].chunk_id == "F1-TEST-001-chunk-001"

    def test_ninguna_oracion_queda_partida_entre_chunks(self):
        # Requisito duro S3.3: cada oracion completa del texto original debe
        # aparecer entera dentro de exactamente un chunk (o repetida solo
        # por el solapamiento intencional), nunca cortada a la mitad.
        estrategia = EstrategiaHibrida(
            _ContadorTokensFalso(), max_tokens_chunk=7, min_tokens_chunk=2, oraciones_solapamiento=1
        )
        texto = (
            "Primera frase corta. Segunda frase un poco mas larga aqui. "
            "Tercera frase tambien con contenido. Cuarta frase final del texto."
        )
        oraciones_originales = set(segmentar_oraciones(texto))
        fragmentos = estrategia.fragmentar(_documento(texto))

        oraciones_en_chunks: set[str] = set()
        for fragmento in fragmentos:
            for oracion in segmentar_oraciones(fragmento.texto):
                oraciones_en_chunks.add(oracion)

        assert oraciones_originales <= oraciones_en_chunks


class TestOracionHuerfana:
    def test_oracion_mas_larga_que_el_presupuesto_se_emite_completa_y_sola(self):
        estrategia = EstrategiaHibrida(
            _ContadorTokensFalso(), max_tokens_chunk=10, min_tokens_chunk=3, oraciones_solapamiento=1
        )
        oracion_gigante = "Palabra " * 20 + "final."
        texto = f"Corto aqui. {oracion_gigante} Final aqui."
        fragmentos = estrategia.fragmentar(_documento(texto))

        assert len(fragmentos) == 3
        assert fragmentos[0].texto == "Corto aqui."
        assert fragmentos[1].texto == oracion_gigante.strip()
        assert fragmentos[1].num_tokens > estrategia.max_tokens_chunk
        assert fragmentos[2].texto == "Final aqui."  # sin arrastrar solapamiento de antes de la huérfana
        assert estrategia.oraciones_huerfanas_ultima_corrida == 1


class _ContadorTokensFalsoConLimiteDuro(_ContadorTokensFalso):
    """Igual que `_ContadorTokensFalso`, pero además expone `limite_modelo` y
    `dividir_por_tokens` -- permite probar el mecanismo de última instancia
    de `EstrategiaHibrida.fragmentar` (docs/06_chunking.md #3) sin red ni el
    tokenizador real de BAAI/bge-m3 (ese caso real se cubre aparte en
    test_chunking_arabe_corpus.py, marcado `slow`, contra F3-CEOBS-030)."""

    def __init__(self, limite: int) -> None:
        self._limite = limite

    def limite_modelo(self) -> int:
        return self._limite

    def dividir_por_tokens(self, texto: str, tamano_ventana: int) -> list[str]:
        palabras = texto.split()
        return [
            " ".join(palabras[i : i + tamano_ventana])
            for i in range(0, len(palabras), tamano_ventana)
        ]


class TestOracionHuerfanaSuperaLimiteDuro:
    def test_se_parte_por_ventana_de_tokens_en_vez_de_emitirse_entera(self):
        contador = _ContadorTokensFalsoConLimiteDuro(limite=15)
        estrategia = EstrategiaHibrida(contador, max_tokens_chunk=10, min_tokens_chunk=3, oraciones_solapamiento=0)
        # "oracion" de 20 palabras: supera max_tokens_chunk (10) Y el limite
        # duro simulado (15) -- no un caso de oracion legitima larga, sino
        # el escenario de texto ilegible (fuente de PDF rota) donde no hay
        # ningun limite de oracion confiable que respetar. Empieza en
        # mayuscula (como "Palabra" en TestOracionHuerfana) para que quede
        # separada de "Corto aqui." como su propia unidad, sin restos en
        # minuscula que enganchen con ella (ver `_RE_LIMITE_LATINO`).
        oracion_gigante = " ".join(f"Palabra{i}" for i in range(20))
        texto = f"Corto aqui. {oracion_gigante} Final aqui."
        fragmentos = estrategia.fragmentar(_documento(texto))

        # La oracion gigante se parte en ventanas de 10 ("palabra0".."palabra9",
        # "palabra10".."palabra19") en vez de un solo chunk de 20 tokens.
        textos_medio = [f.texto for f in fragmentos if f.texto not in ("Corto aqui.", "Final aqui.")]
        assert len(textos_medio) == 2
        assert all(f.num_tokens <= 10 for f in fragmentos)
        assert estrategia.huerfanas_partidas_por_limite_duro_ultima_corrida == 1
        # Ninguna palabra del contenido original se pierde.
        assert " ".join(textos_medio) == oracion_gigante

    def test_oracion_huerfana_bajo_el_limite_duro_no_se_parte(self):
        contador = _ContadorTokensFalsoConLimiteDuro(limite=1000)
        estrategia = EstrategiaHibrida(contador, max_tokens_chunk=10, min_tokens_chunk=3, oraciones_solapamiento=0)
        oracion_gigante = "Palabra " * 20 + "final."
        texto = f"Corto aqui. {oracion_gigante} Final aqui."
        fragmentos = estrategia.fragmentar(_documento(texto))

        assert fragmentos[1].texto == oracion_gigante.strip()
        assert estrategia.huerfanas_partidas_por_limite_duro_ultima_corrida == 0


class TestValidacionDeConfiguracion:
    def test_min_mayor_que_max_lanza_error(self):
        import pytest

        with pytest.raises(ValueError):
            EstrategiaHibrida(_ContadorTokensFalso(), max_tokens_chunk=10, min_tokens_chunk=20)
