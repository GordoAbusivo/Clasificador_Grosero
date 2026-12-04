"""Comparación sistemática de modelos SENCILLOS, regularización y arquitectura (todo en CPU).

Requisitos de la práctica: solo una red neuronal sencilla entrenada desde cero y solo español latinoamericano.

Fase 1 — ¿qué modelo?  (regresión logística, Naive Bayes, SVM, MLP, CNN de carácter)
    python -m ofensivo.experimentos modelos --semillas 42 13 7 --test-externo textos_test.csv

Fase 2 — ¿qué regularización? (L1, L2, dropout, early stopping, sobre la mejor red de la fase 1)
    python -m ofensivo.experimentos regularizacion --base auto --semillas 42 13 7

Fase 3 — ¿qué tamaño de red? (neuronas, capas, activación, vocabulario; con la mejor regularización)
    python -m ofensivo.experimentos arquitectura --semillas 42 13 7

Rehacer tablas y gráficas:   python -m ofensivo.experimentos tabla
Resultados: reports/experimentos/{modelos,reg_mlp,arq_mlp}.{md,csv,png} y mejor_*.json

Cómo se elige: por **F1 de la clase ofensiva en VALIDACIÓN** (promedio entre semillas). El test interno,
el test externo y las pruebas de sesgo y casos especiales solo se REPORTAN: elegir con el test lo
convertiría en otro conjunto de entrenamiento y las métricas saldrían optimistas.

Es reanudable: cada corrida guarda `reports/experimentos/corridas/<nombre>.json` y se salta si ya existe.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
DIR = RAIZ / "reports" / "experimentos"

DATOS = ["data/publicos/mex_a3t.csv", "data/seed_mx.csv", "data/complemento_mx.csv",
         "data/casos_especiales.csv", "data/propio_mx.csv"]
SOBRE = ["complemento_mx=5", "seed_mx=5", "casos_especiales=5", "propio_mx=5"]
PRUEBAS = {"sesgo": "data/prueba_sesgo.csv", "especiales": "data/prueba_especiales.csv"}

# ----------------------------------------------------------------- fase 1: modelos
MODELOS = {
    "Regresión logística": ("clasico", ["--modelo", "logreg"]),
    "Naive Bayes": ("clasico", ["--modelo", "nb"]),
    "SVM lineal": ("clasico", ["--modelo", "svm"]),
    "MLP (TF-IDF)": ("clasico", ["--modelo", "mlp"]),
    "CNN de carácter": ("clasico", ["--modelo", "cnn_char"]),
}

# ----------------------------------------------------------------- fase 2: regularización
# MLP / CNN (Keras): L2 en las capas densas, L1 en la primera capa, dropout, early stopping (paciencia 15).
REG_CLASICO = {
    "Sin regularización": ["--l2", "0", "--dropout", "0", "--sin-early-stopping", "--epocas", "40"],
    "Solo L2 (1e-3)": ["--l2", "1e-3", "--dropout", "0", "--sin-early-stopping", "--epocas", "40"],
    "Solo L1 (1e-4)": ["--l2", "0", "--dropout", "0", "--l1-entrada", "1e-4", "--sin-early-stopping", "--epocas", "40"],
    "Solo dropout 0.5": ["--l2", "0", "--dropout", "0.5", "--sin-early-stopping", "--epocas", "40"],
    "Solo early stopping": ["--l2", "0", "--dropout", "0"],
    "L2 + dropout + early stopping": ["--l2", "1e-3", "--dropout", "0.5"],
    "L2 fuerte (1e-2) + dropout + ES": ["--l2", "1e-2", "--dropout", "0.5"],
    "Elastic net (L1 + L2) + dropout + ES": ["--l2", "1e-3", "--dropout", "0.5", "--l1-entrada", "1e-4"],
    "Dropout moderado (0.3) + L2 + ES": ["--l2", "1e-3", "--dropout", "0.3"],
}

# ----------------------------------------------------------------- fase 3: arquitectura (sigue siendo "sencilla")
ARQUITECTURA = {
    "16 neuronas": ["--ocultas", "16"],
    "32 neuronas": ["--ocultas", "32"],
    "64 neuronas": ["--ocultas", "64"],
    "128 neuronas": ["--ocultas", "128"],
    "2 capas (64, 32)": ["--ocultas", "64", "32"],
    "32 neuronas, tanh": ["--ocultas", "32", "--activacion", "tanh"],
    "Sin capa oculta (= regresión logística)": ["--ocultas"],
    "32 neuronas, vocabulario 2×": ["--ocultas", "32", "--max-palabras", "6000", "--max-chars", "6000"],
    "64 neuronas, vocabulario 2×": ["--ocultas", "64", "--max-palabras", "6000", "--max-chars", "6000"],
}


def _clave(nombre: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", nombre.lower().translate(str.maketrans("áéíóúñ", "aeioun"))).strip("_")
    return s[:40]


def _env():
    return {**os.environ, "PYTHONPATH": str(RAIZ / "src"), "TF_CPP_MIN_LOG_LEVEL": "3"}


def _aciertos(modelo_dir: Path, csv: str) -> float | None:
    r = subprocess.run([sys.executable, "-m", "ofensivo.predict", "--modelo", str(modelo_dir), "--csv", str(RAIZ / csv)],
                       capture_output=True, text=True, env=_env(), cwd=RAIZ)
    m = re.search(r"Aciertos: (\d+)/(\d+)", r.stdout)
    return int(m[1]) / int(m[2]) if m else None


def correr(fase: str, etiqueta: str, tipo: str, args: list[str], semilla: int, comunes: list[str],
           conservar: bool = False) -> dict | None:
    nombre = f"exp_{fase}_{_clave(etiqueta)}_s{semilla}"
    destino = DIR / "corridas" / f"{nombre}.json"
    if destino.exists():
        print(f"✓ ya existe: {etiqueta} (semilla {semilla})", flush=True)
        return json.loads(destino.read_text(encoding="utf-8"))

    modulo = "ofensivo.train"
    args = list(args)
    cmd = [sys.executable, "-m", modulo, *args, *comunes, "--semilla", str(semilla), "--nombre", nombre]
    print(f"▶ {etiqueta} (semilla {semilla})", flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True, env=_env(), cwd=RAIZ)
    resumen = RAIZ / "reports" / nombre / "resumen.json"
    if r.returncode != 0 or not resumen.exists():
        print(f"  ✗ falló:\n{(r.stderr or r.stdout)[-1500:]}", flush=True)
        return None
    m = json.loads(resumen.read_text(encoding="utf-8"))
    modelo_dir = RAIZ / "models" / nombre
    fila = {"fase": fase, "modelo": etiqueta, "tipo": tipo, "semilla": semilla, "args": " ".join(args),
            "f1_val": m.get("f1_val"), "f1_test": m.get("f1_ofensivo"), "precision_test": m.get("precision_ofensivo"),
            "recall_test": m.get("recall_ofensivo"), "pr_auc_test": m.get("pr_auc"),
            "f1_externo": (m.get("externo") or {}).get("f1_ofensivo"),
            "acc_train": m.get("acc_train"), "acc_val": m.get("acc_val"),
            "mejor_epoca": m.get("mejor_epoca"), "epocas": m.get("epocas"), "tiempo_s": m.get("tiempo_s")}
    for k, csv in PRUEBAS.items():
        fila[k] = _aciertos(modelo_dir, csv)
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(json.dumps(fila, indent=2, ensure_ascii=False), encoding="utf-8")
    if not conservar:
        shutil.rmtree(modelo_dir, ignore_errors=True)
    print(f"  F1 val {fila['f1_val']:.3f} | test {fila['f1_test']:.3f}"
          + (f" | externo {fila['f1_externo']:.3f}" if fila["f1_externo"] is not None else "")
          + f" | {fila['tiempo_s']:.0f}s", flush=True)
    return fila


def resumir(fase: str) -> pd.DataFrame | None:
    filas = [json.loads(f.read_text(encoding="utf-8")) for f in sorted((DIR / "corridas").glob(f"exp_{fase}_*.json"))]
    filas = [f for f in filas if f.get("fase") == fase]
    if not filas:
        return None
    df = pd.DataFrame(filas)
    df["brecha"] = df["acc_train"] - df["acc_val"]
    metricas = ["f1_val", "f1_test", "precision_test", "recall_test", "f1_externo", "sesgo", "especiales",
                "brecha", "mejor_epoca", "tiempo_s"]
    g = df.groupby("modelo", sort=False)
    tabla = g[metricas].mean()
    std = g[["f1_val", "f1_test", "f1_externo"]].std()
    tabla["semillas"] = g.size()
    tabla["tipo"] = g["tipo"].first()
    tabla["args"] = g["args"].first()
    for c in ["f1_val", "f1_test", "f1_externo"]:
        tabla[c + "_std"] = std[c]
    tabla = tabla.sort_values("f1_val", ascending=False)
    DIR.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(DIR / f"{fase}.csv")
    _markdown(tabla, fase)
    _grafica(tabla, fase)
    mejor = tabla.index[0]
    (DIR / f"mejor_{fase}.json").write_text(json.dumps(
        {"modelo": mejor, "tipo": tabla.loc[mejor, "tipo"], "args": tabla.loc[mejor, "args"],
         "f1_val": float(tabla.loc[mejor, "f1_val"])}, indent=2, ensure_ascii=False), encoding="utf-8")
    return tabla


def _pm(media, desv):
    if pd.isna(media):
        return "—"
    return f"{media:.3f}" + (f" ± {desv:.3f}" if pd.notna(desv) and desv > 0 else "")


def _markdown(t: pd.DataFrame, fase: str) -> None:
    lineas = ["| Modelo | F1 val (elige) | F1 test | Precisión | Recall | F1 externo | Sesgo | Especiales | Brecha train-val | Mejor época | Tiempo |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for i, (n, r) in enumerate(t.iterrows()):
        nombre = f"**{n}** 🏆" if i == 0 else n
        pct = lambda v: "—" if pd.isna(v) else f"{v:.0%}"
        lineas.append(f"| {nombre} | {_pm(r.f1_val, r.f1_val_std)} | {_pm(r.f1_test, r.f1_test_std)} | {r.precision_test:.3f} | "
                      f"{r.recall_test:.3f} | {_pm(r.f1_externo, r.f1_externo_std)} | {pct(r.sesgo)} | {pct(r.especiales)} | "
                      f"{'—' if pd.isna(r.brecha) else f'{r.brecha:+.3f}'} | {'—' if pd.isna(r.mejor_epoca) else f'{r.mejor_epoca:.0f}'} | {r.tiempo_s / 60:.1f} min |")
    (DIR / f"{fase}.md").write_text("\n".join(lineas) + "\n", encoding="utf-8")


def _grafica(t: pd.DataFrame, fase: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    t = t.iloc[::-1]  # el mejor arriba
    y = np.arange(len(t))
    cols = [("f1_val", "F1 validación", "#2a6fdb"), ("f1_test", "F1 test interno", "#7aa6ef"), ("f1_externo", "F1 test externo", "#e0812f")]
    cols = [c for c in cols if t[c[0]].notna().any()]
    h = 0.8 / len(cols)
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(t) + 1.6))
    for i, (c, etq, color) in enumerate(cols):
        ax.barh(y + (i - (len(cols) - 1) / 2) * h, t[c].fillna(0), h, xerr=t.get(c + "_std", None),
                label=etq, color=color, error_kw={"elinewidth": 0.8, "capsize": 2})
    ax.set_yticks(y, t.index)
    lo = max(0.0, np.nanmin(t[[c for c, *_ in cols]].values) - 0.08)
    ax.set_xlim(lo, 1.0)
    ax.set_xlabel("F1 de la clase ofensiva")
    ax.set_title({"modelos": "Comparación de modelos"}.get(fase, ("Efecto de la regularización" if fase.startswith("reg_")
                                                                else "Efecto de la arquitectura") + f" ({fase[4:]})"))
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(DIR / f"{fase}.png", dpi=150)
    plt.close(fig)


def _base_auto() -> str:
    f = DIR / "modelos.csv"
    if not f.exists():
        sys.exit("Primero corre la fase 1: python -m ofensivo.experimentos modelos")
    tabla = pd.read_csv(f, index_col=0)  # ordenada por F1 de validación
    neuronales = tabla[tabla.args.str.split().str[-1].isin(["mlp", "cnn_char", "cnn"])]
    if neuronales.empty:
        sys.exit("La fase 1 no incluye redes neuronales (MLP o CNN).")
    elegido = neuronales.index[0]
    base = neuronales.loc[elegido, "args"].split()[-1]
    nota = "" if elegido == tabla.index[0] else f" (el 1.º general fue {tabla.index[0]}, que no es una red neuronal)"
    print(f"Red neuronal con mejor F1 de validación en la fase 1: {elegido} ({base}){nota}")
    return base


def _reg_ganadora(base: str) -> list[str]:
    f = DIR / f"mejor_reg_{base}.json"
    if not f.exists():
        print("Sin resultados de la fase 2: uso L2 + dropout + early stopping.")
        return REG_CLASICO["L2 + dropout + early stopping"]
    r = json.loads(f.read_text(encoding="utf-8"))
    print(f"Regularización ganadora de la fase 2: {r['modelo']}")
    return REG_CLASICO[r["modelo"]]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for nombre in ("modelos", "regularizacion", "arquitectura"):
        s = sub.add_parser(nombre)
        s.add_argument("--semillas", type=int, nargs="+", default=[42])
        s.add_argument("--datos", nargs="+", default=DATOS)
        s.add_argument("--sobremuestrear", nargs="*", default=SOBRE)
        s.add_argument("--test-externo", default=None)
        s.add_argument("--conservar", action="store_true", help="no borrar los modelos de cada corrida")
        s.add_argument("--configs", nargs="*", default=None, help="subconjunto por nombre")
    for nombre in ("regularizacion", "arquitectura"):
        sub.choices[nombre].add_argument("--base", default="auto", help="auto (mejor red de la fase 1) | mlp | cnn_char")
    sub.add_parser("tabla")
    a = p.parse_args()

    if a.cmd == "tabla":
        fases = ["modelos"] + sorted({json.loads(f.read_text(encoding="utf-8"))["fase"]
                                      for f in (DIR / "corridas").glob("exp_*.json")} - {"modelos"})
        for fase in fases:
            if resumir(fase) is not None:
                print((DIR / f"{fase}.md").read_text(encoding="utf-8"))
        return

    datos = [d for d in a.datos if (RAIZ / d).exists()]
    comunes = ["--datos", *datos]
    if a.sobremuestrear:
        comunes += ["--sobremuestrear", *a.sobremuestrear]
    if a.test_externo and Path(a.test_externo).exists():
        comunes += ["--test-externo", str(Path(a.test_externo).resolve())]

    if a.cmd == "modelos":
        fase, grid = "modelos", {k: v[1] for k, v in MODELOS.items()}
    else:
        base = _base_auto() if a.base == "auto" else a.base
        if a.cmd == "regularizacion":
            fase, grid = f"reg_{base}", {k: ["--modelo", base] + v for k, v in REG_CLASICO.items()}
        else:
            reg = [x for x in _reg_ganadora(base) if True]
            fase, grid = f"arq_{base}", {k: ["--modelo", base] + reg + v for k, v in ARQUITECTURA.items()}
    for semilla in a.semillas:
        for etq, args in grid.items():
            if a.configs is not None and etq not in a.configs:
                continue
            correr(fase, etq, "clasico", args, semilla, comunes, a.conservar)
    if resumir(fase) is not None:
        print(f"\nResultados en reports/experimentos/{fase}.md / .csv / .png\n")
        print((DIR / f"{fase}.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
