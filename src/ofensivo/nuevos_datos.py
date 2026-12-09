"""Prueba de datasets nuevos con la MLP desde cero (sin transformers ni modelos preentrenados).

Uso:
    python -m ofensivo.nuevos_datos preparar --sintetico dataset_ofensivo_mx.csv --redes comentarios_redes_1.csv
    python -m ofensivo.nuevos_datos comparar --semillas 42 13 7
    python -m ofensivo.nuevos_datos tabla

Reglas que se respetan:
  * Solo se usan etiquetas que NO vienen de un modelo preentrenado. En comentarios_redes la columna
    `origen_clase` dice quién puso cada etiqueta: `modelo:pysentimiento`, `modelo:consenso` y
    `modelo:activo` vienen de transformers (Robertuito/TweetDetox) o LLMs, así que se descartan.
    Se usan: las etiquetas `manual` (solo como PRUEBA real) y el TEXTO sin etiqueta, que etiqueta
    nuestra propia MLP (autoentrenamiento).
  * Solo español latinoamericano (filtro de variante.py).
  * Sin fuga: duplicados y casi-duplicados (Jaccard >= 0.6) de cualquier conjunto de prueba se quitan.
  * Todas las configuraciones se evalúan en los MISMOS conjuntos de prueba fijos.
  * No se guardan nombres de usuario (se quitan `cuenta`, `archivo`, `id` y las @menciones).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

D = Path("data/privado/nuevos")
TEST_EXTERNO = Path("data/privado/textos_test.csv")
MLP_ARGS = ["--modelo", "mlp", "--l2", "0", "--dropout", "0", "--ocultas", "32",
            "--max-palabras", "6000", "--max-chars", "6000"]
BASE = [str(D / "mex_a3t_train.csv"), "data/seed_mx.csv", "data/complemento_mx.csv",
        "data/casos_especiales.csv", "data/propio_mx.csv"]
SOBRE = ["complemento_mx=5", "seed_mx=5", "casos_especiales=5", "propio_mx=5"]

# nombre -> (descripción, CSV extra que se suman a la base)
CONFIGS = {
    "A": ("Base (datos actuales)", []),
    "B": ("Base + sintético", ["sintetico.csv"]),
    "C": ("Base + redes con reglas de léxico", ["redes_reglas.csv"]),
    "D": ("Base + redes autoetiquetadas por la MLP", ["auto_{s}.csv"]),
    "E": ("Base + sintético + redes autoetiquetadas", ["sintetico.csv", "auto_{s}.csv"]),
}
PRUEBAS = {
    "mex_a3t": D / "prueba_mex_a3t.csv",           # tweets mexicanos reales (15 % fijo, nunca se entrena)
    "redes_manual": D / "prueba_redes_manual.csv",  # comentarios X/Reddit LATAM etiquetados a mano
    "externo": TEST_EXTERNO,                         # bullying de otra fuente (si existe)
    "sintetico": D / "prueba_sintetico.csv",        # 20 % del sintético (mide si memoriza plantillas)
}


# ---------------------------------------------------------------- utilidades
def norm(t: str) -> str:
    t = unicodedata.normalize("NFD", str(t).lower())
    t = "".join(c for c in t if unicodedata.category(c) != "Mn")
    t = re.sub(r"@\w+|https?://\S+|<url>", "", t)
    t = re.sub(r"(.)\1{2,}", r"\1", t)
    return " ".join(re.sub(r"[^a-zñ0-9 ]+", " ", t).split())


def _toks(t: str) -> set:
    return set(norm(t).split())


class Fuga:
    """Detecta textos iguales o casi iguales (Jaccard >= 0.6) a los de prueba."""

    def __init__(self, textos):
        textos = [str(t) for t in textos]
        self.exactos = {norm(t) for t in textos}
        self.conjuntos = [s for s in (_toks(t) for t in textos) if s]
        self.indice: dict[str, list[int]] = {}
        for i, s in enumerate(self.conjuntos):
            for w in s:
                self.indice.setdefault(w, []).append(i)

    def __call__(self, t: str) -> bool:
        if norm(t) in self.exactos:
            return True
        a = _toks(t)
        if len(a) < 3:
            return False
        cand = {i for w in a for i in self.indice.get(w, [])}
        return any(len(a & self.conjuntos[i]) / len(a | self.conjuntos[i]) >= 0.6 for i in cand)


def _protegidos(extra=()) -> list[str]:
    rutas = [TEST_EXTERNO, Path("data/prueba_sesgo.csv"), Path("data/prueba_especiales.csv"), *extra]
    return [t for r in rutas if Path(r).exists() for t in pd.read_csv(r)["texto"].astype(str)]


def _leer(ruta) -> pd.DataFrame:
    """Lee un CSV aunque venga con BOM, con ';' (Excel) o con nombres de columna en mayúsculas o con espacios."""
    df = None
    for kw in ({}, {"sep": ";"}, {"sep": "\t"}, {"sep": None, "engine": "python"}):
        try:
            df = pd.read_csv(ruta, encoding="utf-8-sig", **kw)
        except Exception:
            try:
                df = pd.read_csv(ruta, encoding="latin-1", **kw)
            except Exception:
                continue
        df.columns = [str(c).strip().lower().lstrip("\ufeff") for c in df.columns]
        if "texto" in df.columns:
            return df
    cols = list(df.columns) if df is not None else []
    raise SystemExit(f"{ruta}: no encontré la columna 'texto'. Columnas que trae: {cols[:20]}")


# ---------------------------------------------------------------- preparar
def preparar(sintetico: str, redes: str) -> dict:
    from sklearn.model_selection import train_test_split

    from .variante import es_peninsular

    D.mkdir(parents=True, exist_ok=True)
    rep: dict = {}

    # MEX-A3T: 15 % fijo de prueba, igual para todas las configuraciones
    m = pd.read_csv("data/publicos/mex_a3t.csv")
    mtr, mte = train_test_split(m, test_size=0.15, stratify=m.etiqueta, random_state=0)
    mtr.to_csv(D / "mex_a3t_train.csv", index=False)
    mte[["texto", "etiqueta"]].to_csv(D / "prueba_mex_a3t.csv", index=False)

    # comentarios de redes: solo etiquetas manuales (prueba) y texto sin etiqueta de modelos
    r = _leer(redes)
    if "categoria" in r.columns and "origen_clase" not in r.columns and "pais" not in r.columns:
        raise SystemExit(f"{redes} parece ser el dataset SINTÉTICO (tiene 'categoria'). ¿Intercambiaste los archivos?")
    print("Columnas de redes:", list(r.columns))
    rep["redes_filas"] = len(r)
    for c in ("origen_clase", "pais", "sugerencia", "terminos_lexico", "usar_entrenamiento", "etiqueta"):
        if c not in r.columns:
            r[c] = np.nan
    if r["origen_clase"].isna().all():
        print("⚠️  El archivo de redes no trae 'origen_clase' (quién puso cada etiqueta). Sin eso no se sabe cuáles "
              "etiquetas son manuales y cuáles de transformers, así que NO se usa ninguna etiqueta: solo el texto "
              "(autoentrenamiento D/E). Se omiten la prueba 'redes_manual' y la configuración C.")
    rep["redes_origen_etiquetas"] = r["origen_clase"].fillna("sin etiqueta").astype(str).str.split(":").str[0].value_counts().to_dict()
    r = r.drop(columns=[c for c in ("id", "cuenta", "archivo", "fecha", "usuario", "autor") if c in r])
    r["texto"] = r["texto"].astype(str).str.replace(r"@\w+", "@usuario", regex=True)
    r = r[r["texto"].str.len().between(3, 600)]
    esp = r["texto"].map(es_peninsular)
    rep["redes_espana_eliminados"] = int(esp.sum())
    r = r[~esp]
    r["n"] = r["texto"].map(norm)
    r = r[r["n"].str.len() > 0]

    fuga = Fuga(_protegidos())
    man = r[r["origen_clase"] == "manual"].dropna(subset=["etiqueta"])
    man = man[man.groupby("n")["etiqueta"].transform("nunique") == 1].drop_duplicates("n")
    man = man[~man["texto"].map(fuga)]
    ruta_man = D / "prueba_redes_manual.csv"
    if len(man):
        man = man.assign(etiqueta=man["etiqueta"].astype(int))
        man[["texto", "etiqueta", "pais"]].to_csv(ruta_man, index=False)
        rep["prueba_redes_manual"] = f"{len(man)} ({int(man.etiqueta.sum())} ofensivos)"
    else:
        ruta_man.unlink(missing_ok=True)
        rep["prueba_redes_manual"] = "no disponible"

    fuga = Fuga(_protegidos([ruta_man]))
    resto = r[(r["origen_clase"] != "manual") & r["usar_entrenamiento"].ne("no")]
    resto = resto.drop_duplicates("n")
    resto = resto[~resto["texto"].map(fuga)]
    resto[["texto", "pais"]].to_csv(D / "redes_textos.csv", index=False)
    rep["redes_textos_sin_etiqueta"] = len(resto)

    # variante con reglas de léxico (sin ningún modelo): ofensivo si una regla lo marcó,
    # no ofensivo si no trae ningún término del léxico
    ofe = resto[resto["origen_clase"].fillna("").astype(str).str.startswith("regla")]
    ruta_reg = D / "redes_reglas.csv"
    if len(ofe):
        vacio = resto["terminos_lexico"].isna() | (resto["terminos_lexico"].astype(str).str.strip() == "")
        neg = resto[(resto["sugerencia"] == "candidato_no_ofensivo") & vacio & ~resto.index.isin(ofe.index)]
        neg = neg.sample(min(len(neg), 2 * len(ofe)), random_state=0)
        pd.concat([ofe.assign(etiqueta=1), neg.assign(etiqueta=0)])[["texto", "etiqueta"]].to_csv(ruta_reg, index=False)
        rep["redes_reglas"] = f"{len(ofe)} ofensivos + {len(neg)} no ofensivos"
    else:
        ruta_reg.unlink(missing_ok=True)
        rep["redes_reglas"] = "no disponible (se omite la configuración C)"

    # sintético: quitar casi-duplicados, España y fuga; 20 % de prueba
    s = _leer(sintetico)
    if "categoria" not in s.columns or "etiqueta" not in s.columns:
        raise SystemExit(f"{sintetico}: el sintético debe tener 'texto', 'etiqueta' y 'categoria'. Trae: {list(s.columns)}")
    rep["sintetico_filas"] = len(s)
    s["n"] = s["texto"].map(norm)
    s = s[~s["texto"].map(es_peninsular)].drop_duplicates("n")
    rep["sintetico_sin_casi_duplicados"] = len(s)
    fuga = Fuga(_protegidos([D / "prueba_redes_manual.csv"]))
    s = s[~s["texto"].map(fuga)]
    strn, stst = train_test_split(s, test_size=0.2, stratify=s["categoria"], random_state=0)
    strn[["texto", "etiqueta", "categoria"]].to_csv(D / "sintetico.csv", index=False)
    stst[["texto", "etiqueta", "categoria"]].to_csv(D / "prueba_sintetico.csv", index=False)
    rep["sintetico_entrenamiento"] = len(strn)
    rep["sintetico_prueba"] = len(stst)
    (D / "reporte_preparacion.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2))
    return rep


# ---------------------------------------------------------------- entrenar / evaluar
def _probs(clf, textos, lote=2000) -> np.ndarray:
    p = []
    for i in range(0, len(textos), lote):
        p += [x["probabilidad_ofensivo"] for x in clf.predecir(textos[i:i + lote])]
    return np.array(p)


def autoetiquetar(maestro: str, salida: Path, alto=0.9, bajo=0.1) -> str:
    """La MLP maestra etiqueta los comentarios de redes; se quedan solo los casos muy seguros."""
    from .predict import Clasificador

    d = pd.read_csv(D / "redes_textos.csv")
    p = _probs(Clasificador(f"models/{maestro}"), d["texto"].astype(str).tolist())
    pos = d[p >= alto].assign(etiqueta=1)
    neg = d[p <= bajo].assign(etiqueta=0)
    neg = neg.sample(min(len(neg), 2 * len(pos)), random_state=0)
    pd.concat([pos, neg])[["texto", "etiqueta"]].to_csv(salida, index=False)
    return f"{len(pos)} ofensivos (p>={alto}) + {len(neg)} no ofensivos (p<={bajo}) de {len(d)}"


def entrenar(nombre: str, semilla: int, extra: list[str]) -> None:
    cmd = [sys.executable, "-m", "ofensivo.train", *MLP_ARGS, "--datos", *BASE, *extra,
           "--sobremuestrear", *SOBRE, "--semilla", str(semilla), "--nombre", nombre]
    env = {**os.environ, "TF_CPP_MIN_LOG_LEVEL": "3", "PYTHONPATH": "src"}
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    Path("reports").mkdir(exist_ok=True)
    Path(f"reports/{nombre}.log").write_text(r.stdout + r.stderr)
    if r.returncode != 0:
        raise RuntimeError(f"Falló el entrenamiento {nombre}:\n{r.stderr[-2000:]}")


def evaluar_fijo(nombre: str) -> dict:
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

    from .predict import Clasificador

    c = Clasificador(f"models/{nombre}")
    out = {"modelo": nombre, "umbral": round(float(c.umbral), 3)}
    for k, ruta in {**PRUEBAS, "sesgo": Path("data/prueba_sesgo.csv"),
                    "especiales": Path("data/prueba_especiales.csv")}.items():
        if not Path(ruta).exists():
            continue
        d = pd.read_csv(ruta).dropna(subset=["texto", "etiqueta"])
        y = d["etiqueta"].astype(int).to_numpy()
        yp = (_probs(c, d["texto"].astype(str).tolist()) >= c.umbral).astype(int)
        if k in ("sesgo", "especiales"):
            out[f"aciertos_{k}"] = round(float((y == yp).mean()), 3)
            continue
        out[f"f1_{k}"] = round(f1_score(y, yp), 3)
        out[f"precision_{k}"] = round(precision_score(y, yp, zero_division=0), 3)
        out[f"recall_{k}"] = round(recall_score(y, yp), 3)
        out[f"accuracy_{k}"] = round(accuracy_score(y, yp), 3)
        out[f"cm_{k}"] = confusion_matrix(y, yp, labels=[0, 1]).tolist()
    r = json.loads(Path(f"reports/{nombre}/resumen.json").read_text())
    out.update(brecha=round(r["acc_train"] - r["acc_val"], 3), n_train=r["n_train"], tiempo_s=r["tiempo_s"])
    return out


def comparar(semillas, configs=tuple(CONFIGS)) -> pd.DataFrame:
    res = D / "resultados.jsonl"
    hechos = set()
    if res.exists():
        hechos = {json.loads(line)["modelo"] for line in res.read_text().splitlines() if line.strip()}
    for s in semillas:
        for cfg in configs:
            nombre = f"cmp_{cfg}_s{s}"
            if nombre in hechos:
                print(f"{nombre}: ya estaba (se reutiliza)")
                continue
            if cfg == "C" and not (D / "redes_reglas.csv").exists():
                print("C: se omite (el archivo de redes no trae etiquetas por reglas)")
                continue
            extra = []
            for f in CONFIGS[cfg][1]:
                ruta = D / f.format(s=f"s{s}")
                if f.startswith("auto") and not ruta.exists():
                    maestro = f"cmp_B_s{s}"
                    if not Path(f"models/{maestro}/meta.json").exists():
                        entrenar(maestro, s, [str(D / "sintetico.csv")])
                    print(f"  autoetiquetado con {maestro}:", autoetiquetar(maestro, ruta))
                extra.append(str(ruta))
            entrenar(nombre, s, extra)
            fila = evaluar_fijo(nombre)
            with res.open("a") as fh:
                fh.write(json.dumps(fila, ensure_ascii=False) + "\n")
            print(f"{nombre}: F1 MEX-A3T {fila.get('f1_mex_a3t')}  F1 redes {fila.get('f1_redes_manual')}"
                  f"  F1 externo {fila.get('f1_externo', '-')}")
    return tabla()


def tabla() -> pd.DataFrame:
    filas = [json.loads(line) for line in (D / "resultados.jsonl").read_text().splitlines() if line.strip()]
    df = pd.DataFrame(filas)
    df["config"] = df["modelo"].str.extract(r"cmp_(\w)_s")[0]
    cols = [c for c in df.columns if c.startswith(("f1_", "precision_", "recall_", "aciertos_")) or c in ("brecha",)]
    g = df.groupby("config")[cols].agg(["mean", "std"])
    t = pd.DataFrame(index=g.index)
    for c in cols:
        t[c] = g[c]["mean"].round(3).astype(str) + " ± " + g[c]["std"].fillna(0).round(3).astype(str)
    t.insert(0, "descripcion", [CONFIGS[c][0] for c in t.index])
    t.insert(1, "semillas", df.groupby("config").size())
    return t


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("preparar")
    a.add_argument("--sintetico", required=True)
    a.add_argument("--redes", required=True)
    b = sub.add_parser("comparar")
    b.add_argument("--semillas", type=int, nargs="+", default=[42, 13, 7])
    b.add_argument("--configs", nargs="+", default=list(CONFIGS))
    sub.add_parser("tabla")
    args = p.parse_args()
    pd.set_option("display.width", 250)
    if args.cmd == "preparar":
        print(json.dumps(preparar(args.sintetico, args.redes), ensure_ascii=False, indent=2))
    elif args.cmd == "comparar":
        print(comparar(args.semillas, args.configs).to_string())
    else:
        print(tabla().to_string())


if __name__ == "__main__":
    main()
