"""`RelacionesPorPatrones` -- extracción de relaciones (Sección 7.2, paso 2)
mediante heurísticas/patrones lingüísticos, no un modelo de clasificación de
relaciones ni un LLM (CLAUDE.md §5). Ver docs/07_grafo_conocimiento.md §3.

Estrategia de dos capas sobre pares de entidades ya detectadas en el mismo
chunk (PDF §7.2: "entre pares de entidades dentro del mismo fragmento o
párrafo"):

1. **Patrón verbal tipado**: si el texto entre dos entidades (en orden de
   aparición) contiene, como palabra completa, uno de los verbos/frases de
   `PATRONES_POR_DEFECTO`, se emite una tripleta con ese predicado —
   p.ej. "China desarrolla un sistema antisatélite" -> (China, DESARROLLA,
   sistema antisatélite).
2. **Co-ocurrencia genérica**: como red de seguridad, cualquier otro par de
   entidades distintas dentro del mismo chunk que no matcheó un patrón se
   relaciona con el predicado genérico RELACIONADO_CON. Esto es más ruidoso
   pero asegura que el grafo capture la señal de que dos entidades aparecen
   juntas en el mismo contexto, incluso sin un verbo reconocido entre ellas —
   el PDF (§7.1) mismo trata la co-ocurrencia y las relaciones explícitas como
   complementarias, no exige que cada arista tenga un predicado específico.
"""
from __future__ import annotations

import re

from preprocessing.grafo.base import ExtractorRelaciones
from preprocessing.grafo.normalizacion import normalizar_texto_entidad
from preprocessing.models import EntidadDetectada, Fragmento, RelacionDetectada

PREDICADO_GENERICO = "RELACIONADO_CON"

# (predicado, patrones ES/EN). Se buscan como palabra completa (case-insensitive)
# en el texto entre dos entidades. El orden importa: se evalúa de arriba a
# abajo y se usa el primer predicado que matchee.
PATRONES_POR_DEFECTO: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("DESARROLLA", ("desarrolla", "desarrollan", "desarrolló", "desarrollaron", "develops", "developed", "developing")),
    ("FINANCIA", ("financia", "financian", "financió", "finance", "finances", "funds", "funded")),
    ("CONTROLA", ("controla", "controlan", "controló", "controls", "controlled")),
    ("AMENAZA", ("amenaza", "amenazan", "threatens", "threatened")),
    ("ATACA", ("ataca", "atacan", "atacó", "attacks", "attacked")),
    ("REGULA", ("regula", "regulan", "regulates", "regulated")),
    ("UTILIZA", ("utiliza", "utilizan", "emplea", "emplean", "uses", "used", "employs")),
    ("OPERA_EN", ("opera en", "operan en", "operates in", "based in", "ubicado en", "ubicada en")),
    ("COLABORA_CON", ("colabora con", "coopera con", "collaborates with", "cooperates with")),
    ("PERTENECE_A", ("pertenece a", "pertenecen a", "lidera", "lideran", "leads", "led by")),
    ("RECLUTA", ("recluta", "reclutan", "recruits", "recruited")),
)

# Fuera de esta ventana de caracteres entre dos entidades no se intenta
# emparejar ni con patrón ni con co-ocurrencia: más allá de esto ya no hay
# garantía razonable de que sigan en la misma oración/idea (PDF §7.2:
# "dentro del mismo fragmento o párrafo", no el chunk entero sea cual sea su
# tamaño).
MAX_DISTANCIA_CARACTERES = 240


def _compilar_patrones(
    patrones: tuple[tuple[str, tuple[str, ...]], ...],
) -> list[tuple[str, re.Pattern]]:
    compilados = []
    for predicado, frases in patrones:
        alternativas = "|".join(re.escape(f) for f in frases)
        compilados.append((predicado, re.compile(rf"\b(?:{alternativas})\b", re.IGNORECASE)))
    return compilados


class RelacionesPorPatrones(ExtractorRelaciones):
    def __init__(
        self,
        patrones: tuple[tuple[str, tuple[str, ...]], ...] = PATRONES_POR_DEFECTO,
        max_distancia_caracteres: int = MAX_DISTANCIA_CARACTERES,
    ) -> None:
        self._patrones = _compilar_patrones(patrones)
        self._max_distancia = max_distancia_caracteres

    def extraer(
        self, fragmento: Fragmento, entidades: list[EntidadDetectada]
    ) -> list[RelacionDetectada]:
        if len(entidades) < 2:
            return []

        ordenadas = sorted(entidades, key=lambda e: e.inicio)
        texto = fragmento.texto
        relaciones: list[RelacionDetectada] = []
        pares_vistos: set[tuple[str, str, str]] = set()

        for i in range(len(ordenadas)):
            for j in range(i + 1, len(ordenadas)):
                a, b = ordenadas[i], ordenadas[j]
                if b.inicio - a.fin > self._max_distancia:
                    break  # ordenadas por inicio: ningún k > j va a estar más cerca

                sujeto = normalizar_texto_entidad(a.texto)
                objeto = normalizar_texto_entidad(b.texto)
                if not sujeto or not objeto or sujeto == objeto:
                    continue

                clave = (sujeto, objeto, a.tipo + b.tipo)
                if clave in pares_vistos:
                    continue
                pares_vistos.add(clave)

                entre = texto[a.fin : b.inicio]
                predicado = self._predicado_por_patron(entre) or PREDICADO_GENERICO

                relaciones.append(
                    RelacionDetectada(
                        sujeto=sujeto,
                        tipo_sujeto=a.tipo,
                        predicado=predicado,
                        objeto=objeto,
                        tipo_objeto=b.tipo,
                        chunk_id=fragmento.chunk_id,
                        doc_id=fragmento.doc_id,
                        fenomeno=fragmento.fenomeno,
                    )
                )

        return relaciones

    def _predicado_por_patron(self, texto_entre: str) -> str | None:
        for predicado, patron in self._patrones:
            if patron.search(texto_entre):
                return predicado
        return None
