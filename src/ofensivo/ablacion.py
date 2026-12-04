"""Estudio de ablación de regularización: el mismo MLP con y sin L1, L2 y Dropout.

    python -m ofensivo.ablacion --datos data/publicos/mex_a3t.csv --test-externo data/test_externo.csv

Escribe reports/ablacion.md. La brecha train-val mide sobreajuste
(ojo: la accuracy de train se mide con Dropout activo, así que sale un poco subestimada).
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .train import Config, entrenar

EXPERIMENTOS = {
    "Sin regularización": dict(dropout=0.0, l2=0.0),
    "Solo L2 (Ridge)": dict(dropout=0.0, l2=1e-3),
    "Solo L1 (Lasso)": dict(dropout=0.0, l2=0.0, l1_entrada=1e-4),
    "Solo Dropout 0.5": dict(dropout=0.5, l2=0.0),
    "L2 + Dropout": dict(dropout=0.5, l2=1e-3),
    "L1 + L2 + Dropout (Elastic Net)": dict(dropout=0.5, l2=1e-3, l1_entrada=1e-4),
    "Regresión logística + L2": dict(ocultas=(), dropout=0.0, l2=1e-3),
    "MLP (64, 32) + L2 + Dropout": dict(ocultas=(64, 32), dropout=0.5, l2=1e-3),
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--datos", nargs="+", default=["data/publicos/mex_a3t.csv"])
    p.add_argument("--test-externo", default=None)
    a = p.parse_args()
    ext = a.test_externo is not None
    filas = ["| Configuración | F1 ofensivo (test) | " + ("F1 ofensivo (externo) | " if ext else "")
             + "Acc train | Acc val | Brecha | Mejor época |",
             "|---|---|" + ("---|" if ext else "") + "---|---|---|---|"]
    for i, (nombre, kw) in enumerate(EXPERIMENTOS.items()):
        m = entrenar(Config(datos=tuple(a.datos), modelo="mlp", test_externo=a.test_externo,
                            nombre=f"ablacion_{i}", **kw))
        f = f"| {nombre} | {m['f1_ofensivo']:.3f} | " + (f"{m['externo']['f1_ofensivo']:.3f} | " if ext else "")
        f += (f"{m['acc_train']:.3f} | {m['acc_val']:.3f} | {m['acc_train'] - m['acc_val']:+.3f} | "
              f"{m['mejor_epoca']} de {m['epocas']} |")
        filas.append(f)
        print(f, flush=True)
    Path("reports").mkdir(exist_ok=True)
    Path("reports/ablacion.md").write_text("\n".join(filas) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
