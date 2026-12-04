"""Inferencia con un modelo entrenado.

    python -m ofensivo.predict --modelo models/mlp_binaria "Eres un inútil" "Qué chingón quedó"
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np

from .preprocess import limpiar_corpus


class Clasificador:
    def __init__(self, carpeta: str | Path):
        carpeta = Path(carpeta)
        self.meta = json.loads((carpeta / "meta.json").read_text(encoding="utf-8"))
        self.etiquetas = self.meta["etiquetas"]
        self.umbral = self.meta["umbral"]
        modelo = self.meta["config"]["modelo"]
        self._cnn = modelo in ("cnn", "cnn_char")
        if modelo in ("logreg", "nb", "svm"):
            d = joblib.load(carpeta / "modelo.joblib")
            self._vect, self._clf, self._keras = d["vectorizador"], d["clasificador"], None
        else:
            from tensorflow import keras

            self._keras = keras.models.load_model(carpeta / "modelo.keras")
            self._vect = None if self._cnn else joblib.load(carpeta / "vectorizador.joblib")

    def probabilidades(self, textos: list[str]) -> np.ndarray:
        limpios = limpiar_corpus(textos)
        if self._keras is None:
            p = self._clf.predict_proba(self._vect.transform(limpios))
            return p[:, 1] if p.shape[1] == 2 else p
        if self._cnn:
            import tensorflow as tf

            p = self._keras.predict(tf.constant(limpios), verbose=0)
        else:
            p = self._keras.predict(self._vect.transform(limpios).astype(np.float32).toarray(), verbose=0)
        return p.ravel() if p.shape[-1] == 1 else p

    def predecir(self, textos: list[str]) -> list[dict]:
        from .preprocess import tiene_arte_braille

        p = self.probabilidades(textos)
        salida = []
        for t, pi in zip(textos, p):
            if np.ndim(pi) == 0:
                idx = int(pi >= self.umbral)
                r = {"texto": t, "etiqueta": self.etiquetas[idx], "probabilidad_ofensivo": float(pi)}
            else:
                idx = int(np.argmax(pi))
                r = {"texto": t, "etiqueta": self.etiquetas[idx], "probabilidad": float(pi[idx])}
            if tiene_arte_braille(t):
                r["aviso"] = "arte_braille"
            salida.append(r)
        return salida


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", required=True, help="carpeta en models/")
    ap.add_argument("textos", nargs="*")
    ap.add_argument("--csv", help="CSV con columnas texto,etiqueta: imprime aciertos y errores")
    a = ap.parse_args()
    clf = Clasificador(a.modelo)
    if a.csv:
        import pandas as pd

        df = pd.read_csv(a.csv)
        res = clf.predecir(df["texto"].astype(str).tolist())
        ok = 0
        for r, real in zip(res, df["etiqueta"].astype(int)):
            acierto = clf.etiquetas.index(r["etiqueta"]) == real
            ok += acierto
            p = r.get("probabilidad_ofensivo", r.get("probabilidad"))
            print(f"{'✅' if acierto else '❌'} {p:5.0%}  real={clf.etiquetas[real]:12} {r['texto']}")
        print(f"\nAciertos: {ok}/{len(df)} ({ok / len(df):.0%})")
    for r in clf.predecir(a.textos) if a.textos else []:
        print(json.dumps(r, ensure_ascii=False))


if __name__ == "__main__":
    main()
