"""`ContadorTokens` -- mide `num_tokens` con el tokenizador real del encoder
objetivo (ver docs/06_chunking.md #1).

No importa `transformers` a nivel de modulo: la carga del tokenizador es
perezosa (primera llamada a `contar`) para que el resto del paquete
`chunking` (segmentador, empaquetado) sea testeable sin red ni la dependencia
pesada, y para no pagar el costo de carga en comandos de CLI que no
fragmentan nada.
"""
from __future__ import annotations

import logging
import threading

logger = logging.getLogger(__name__)

MODELO_POR_DEFECTO = "BAAI/bge-m3"


class ContadorTokens:
    def __init__(self, modelo: str = MODELO_POR_DEFECTO) -> None:
        self.modelo = modelo
        self._tokenizer = None
        # Los tokenizadores "fast" (Rust, `tokenizers`) son thread-safe para
        # `encode` una vez cargados; el lock solo protege la carga perezosa
        # inicial contra una carrera si dos hilos llaman a `contar` a la vez.
        self._lock = threading.Lock()

    def _obtener_tokenizer(self):
        if self._tokenizer is None:
            with self._lock:
                if self._tokenizer is None:
                    from transformers import AutoTokenizer

                    logger.info("Cargando tokenizador de %s (primera llamada)", self.modelo)
                    self._tokenizer = AutoTokenizer.from_pretrained(self.modelo)
        return self._tokenizer

    def contar(self, texto: str) -> int:
        if not texto.strip():
            return 0
        tokenizer = self._obtener_tokenizer()
        return len(tokenizer.encode(texto, add_special_tokens=True))

    def limite_modelo(self) -> int:
        """Límite duro real del encoder (8192 para BAAI/bge-m3) -- a
        diferencia de `max_tokens_chunk` (límite blando, configurable), este
        es el punto en el que el encoder trunca o falla, sin importar la
        configuración del chunker."""
        return self._obtener_tokenizer().model_max_length

    def dividir_por_tokens(self, texto: str, tamano_ventana: int) -> list[str]:
        """Último recurso cuando ni una unidad linguistica atomica (oracion
        huerfana) respeta el limite duro del encoder -- ver `hybrid.py`. No
        hay frontera de oracion confiable que respetar en ese caso (tipico
        de texto ilegible por una fuente de PDF mal codificada, ver
        docs/06_chunking.md #3): se parte por ventana de tokens para que el
        encoder pueda procesar el contenido completo, en vez de truncarlo
        silenciosamente y perder la mayor parte.
        """
        tokenizer = self._obtener_tokenizer()
        ids = tokenizer.encode(texto, add_special_tokens=False)
        ventanas = [ids[i : i + tamano_ventana] for i in range(0, len(ids), tamano_ventana)]
        return [tokenizer.decode(v, skip_special_tokens=True).strip() for v in ventanas]
