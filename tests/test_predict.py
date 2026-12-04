import numpy as np

from ofensivo.predict import Clasificador

ARTE = "⣿⣿⣿⠛⠛⠉⠄⠁⠄⠄⠉⠛⢿⣿⣿⣿"


def _falso(probs, etiquetas=("no_ofensivo", "ofensivo")):
    c = Clasificador.__new__(Clasificador)  # sin cargar modelo
    c.etiquetas, c.umbral = list(etiquetas), 0.5
    c.probabilidades = lambda textos: np.asarray(probs)
    return c


def test_predecir_binario_con_y_sin_arte():
    r = _falso([0.9, 0.1, 0.2]).predecir(["eres un pendejo", "hola", ARTE])
    assert [x["etiqueta"] for x in r] == ["ofensivo", "no_ofensivo", "no_ofensivo"]
    assert "aviso" not in r[0] and "aviso" not in r[1]
    assert r[2]["aviso"] == "arte_braille"


def test_predecir_multiclase():
    r = _falso([[0.1, 0.7, 0.2], [0.8, 0.1, 0.1]], ("a", "b", "c")).predecir(["x", ARTE])
    assert [x["etiqueta"] for x in r] == ["b", "a"] and r[1]["aviso"] == "arte_braille"
