"""Detección de español peninsular (España) para mantener el corpus en español latinoamericano.

Solo usa marcadores INEQUÍVOCOS de España. Se excluyen a propósito palabras que también se usan en
LATAM ("vale verga", "tronco" en el futbol, "tío", "coño", "cabrón", "joder", "en plan"), para no
quitar texto mexicano por error.
"""
from __future__ import annotations

import re

MARCADORES = {
    "vosotros": r"\b(?:vosotr[oa]s|vuestr[oa]s?)\b",
    "verbo en 2.ª plural (vosotros)": r"\b(?:sois|erais|estáis|estabais|tenéis|teníais|habéis|podéis|queréis|vais|"
                                      r"hacéis|decís|sabéis|seáis|váis|iros|idos|mirad|venid|callaos|"
                                      r"\w{3,}(?:áis|éis|ábais|íais))\b",
    "os como pronombre": r"\bos\s+(?:he|ha|han|has|había|voy|vais|va|lo|la|los|las|digo|dije|quiero|odio|"
                         r"deseo|mando|pido|veo|juro|cuento|aviso|recuerdo|pasa|pasáis|importa|gusta|toca|"
                         r"\w+(?:é|ó|aré|eré|iré))\b",
    "léxico de España": r"\b(?:gilipollas|hostias?|ostias?|guay|chaval(?:es|a|as)?|flip(?:ando|ante|as|o)|"
                        r"capull[oa]s?|pringad[oa]s?|mol(?:a|an|aba|ó)|me la suda|ordenador(?:es)?|"
                        r"tío bueno|currando|curro|majete|pijo(?:s|a|as)?|cutre|mogollón|vaya tela)\b",
}
_EXCEPCIONES = re.compile(r"\b(?:monsiv[aá]is|pa[ií]s(?:es)?|ma[ií]z)\b", re.IGNORECASE)  # nombres/palabras LATAM
_PATRON = re.compile("|".join(f"(?:{v})" for v in MARCADORES.values()), re.IGNORECASE)


def es_peninsular(texto: str) -> bool:
    return bool(_PATRON.search(_EXCEPCIONES.sub(" ", str(texto))))


def motivo(texto: str) -> str | None:
    texto = _EXCEPCIONES.sub(" ", str(texto))
    for nombre, p in MARCADORES.items():
        m = re.search(p, texto, re.IGNORECASE)
        if m:
            return f"{nombre}: «{m.group(0)}»"
    return None
