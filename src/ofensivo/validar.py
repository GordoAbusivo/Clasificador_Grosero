"""Revisa un dataset propio ANTES de entrenar.

    python -m ofensivo.validar data/propio_mx.csv
    python -m ofensivo.validar data/propio_mx.csv --test-externo /content/textos_test.csv
    python -m ofensivo.validar data/propio_mx.csv --corregir      # quita vacíos y duplicados exactos

Formato: texto,etiqueta[,categoria,palabra]   (etiqueta 1 = ofensivo, 0 = no ofensivo)

Revisa:
  - errores de formato: columnas, etiquetas que no son 0/1, textos vacíos
  - español de España (vosotros, «guay», «gilipollas»…): solo se permite español latinoamericano
  - duplicados dentro del archivo y contra los otros datasets de entrenamiento
  - FUGA: textos casi iguales a los de las pruebas (prueba_sesgo, prueba_especiales, test externo);
    si una frase de prueba también está en el entrenamiento, la métrica sale inflada
  - pares mínimos: cada `palabra` debería tener ejemplos ofensivos Y no ofensivos; si solo tiene
    de una clase, el modelo aprende que la palabra misma decide (como pasó con "negro")
  - balance de clases y frases muy repetitivas (misma estructura cambiando una palabra)
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
ENTRENAMIENTO = ["data/publicos/mex_a3t.csv", "data/seed_mx.csv", "data/complemento_mx.csv", "data/casos_especiales.csv"]
PRUEBAS = ["data/prueba_sesgo.csv", "data/prueba_especiales.csv"]
UMBRAL_FUGA = 0.6

_TOK = re.compile(r"\w+|[^\w\s]")


def tokens(t: str) -> frozenset:
    return frozenset(_TOK.findall(str(t).lower()))


def jaccard(a: frozenset, b: frozenset) -> float:
    return len(a & b) / len(a | b) if a or b else 0.0


def _leer(ruta) -> pd.DataFrame | None:
    ruta = Path(ruta)
    if not ruta.is_absolute():
        ruta = RAIZ / ruta
    return pd.read_csv(ruta) if ruta.exists() else None


def _filas_descuadradas(ruta) -> list[int]:
    """Filas con más o menos columnas que el encabezado (casi siempre: una coma sin comillas)."""
    import csv

    with open(ruta, encoding="utf-8", newline="") as f:
        filas = list(csv.reader(f))
    if not filas:
        return []
    n = len(filas[0])
    return [i + 1 for i, r in enumerate(filas[1:], 1) if r and len(r) != n]


def validar(ruta: str, test_externo: str | None = None, corregir: bool = False) -> dict:
    malas_filas = _filas_descuadradas(ruta)
    if malas_filas:
        return {"errores": [f"{len(malas_filas)} filas con columnas de más o de menos (líneas {malas_filas[:10]}). "
                            'Casi siempre es una coma dentro del texto: pon el texto entre comillas, '
                            'p. ej. "ya deja de tragar, rascacazuelas",1,, — o edítalo en Google Sheets y descarga como CSV.'],
                "avisos": [], "n": 0}
    df = pd.read_csv(ruta, dtype=str, keep_default_na=False)
    errores, avisos = [], []

    faltan = {"texto", "etiqueta"} - set(df.columns)
    if faltan:
        return {"errores": [f"Faltan columnas: {', '.join(sorted(faltan))}"], "avisos": [], "n": len(df)}

    df["texto"] = df["texto"].str.strip()
    vacios = df.index[df["texto"] == ""].tolist()
    if vacios:
        errores.append(f"{len(vacios)} textos vacíos (filas {[i + 2 for i in vacios[:10]]})")
    malas = df.index[~df["etiqueta"].str.strip().isin(["0", "1"])].tolist()
    if malas:
        errores.append(f"{len(malas)} etiquetas que no son 0/1 (filas {[i + 2 for i in malas[:10]]}): "
                       f"{sorted(set(df.loc[malas, 'etiqueta']))[:5]}")

    from .variante import motivo

    esp = [(i + 2, motivo(t)) for i, t in enumerate(df["texto"]) if motivo(t)]
    if esp:
        errores.append(f"{len(esp)} textos con español de ESPAÑA (solo se permite LATAM): "
                       + "; ".join(f"fila {i} ({m})" for i, m in esp[:5]))

    clave = df["texto"].str.lower().str.strip(" .!?¡¿")
    dup = df[clave.duplicated(keep=False) & (df["texto"] != "")]
    if len(dup):
        conflicto = dup.groupby(clave[dup.index])["etiqueta"].nunique()
        n_conf = int((conflicto > 1).sum())
        avisos.append(f"{clave[dup.index].nunique()} textos repetidos dentro del archivo"
                      + (f", {n_conf} de ellos con etiquetas DISTINTAS (decidan cuál es la correcta)" if n_conf else ""))

    otros = set()
    for f in ENTRENAMIENTO:
        d = _leer(f)
        if d is not None and Path(f).resolve() != Path(ruta).resolve():
            otros |= set(d["texto"].astype(str).str.lower().str.strip(" .!?¡¿"))
    ya = df[clave.isin(otros)]
    if len(ya):
        avisos.append(f"{len(ya)} textos ya existen en otros datasets de entrenamiento: {ya.texto.head(3).tolist()}")

    pruebas = []
    for f in PRUEBAS + ([test_externo] if test_externo else []):
        d = _leer(f)
        if d is not None:
            pruebas += [(Path(f).name, t, tokens(t)) for t in d["texto"].astype(str)]
    fugas = []
    for t in df["texto"]:
        tt = tokens(t)
        if not tt:
            continue
        s, nombre, tp = max(((jaccard(tt, tk), n, p) for n, p, tk in pruebas), default=(0, "", ""))
        if s >= UMBRAL_FUGA:
            fugas.append((round(s, 2), t, tp, nombre))
    if fugas:
        ej = "; ".join(f"'{a}' ≈ '{b}' ({n}, {s})" for s, a, b, n in fugas[:3])
        errores.append(f"{len(fugas)} textos casi iguales a frases de PRUEBA (fuga de datos): {ej}")

    ok = df[df["etiqueta"].isin(["0", "1"]) & (df["texto"] != "")]
    n1, n0 = int((ok.etiqueta == "1").sum()), int((ok.etiqueta == "0").sum())
    if ok.empty:
        errores.append("No hay filas válidas")
    elif min(n0, n1) / max(n0, n1) < 0.5:
        avisos.append(f"Clases desbalanceadas: {n1} ofensivos vs {n0} no ofensivos (ideal: entre 40 % y 60 %)")

    if "palabra" in ok.columns:
        por = ok[ok["palabra"].str.strip() != ""].groupby(ok["palabra"].str.strip().str.lower())["etiqueta"].agg(set)
        una = sorted(p for p, s in por.items() if len(s) == 1)
        if una:
            avisos.append(f"{len(una)} palabras con ejemplos de UNA sola clase (agrega el par contrario): {una[:10]}")

    inicios = Counter(" ".join(t.lower().split()[:3]) for t in ok["texto"] if len(t.split()) >= 4)
    repetidos = [(k, v) for k, v in inicios.most_common(3) if v >= max(5, len(ok) * 0.08)]
    if repetidos:
        avisos.append(f"Frases muy repetitivas (mismo inicio): {repetidos}. Varíen la estructura, no solo una palabra.")

    if corregir:
        limpio = df[(df["texto"] != "") & df["etiqueta"].isin(["0", "1"])]
        limpio = limpio[~limpio["texto"].str.lower().str.strip(" .!?¡¿").duplicated()]
        limpio.to_csv(ruta, index=False)
        avisos.append(f"--corregir: quedaron {len(limpio)} filas (de {len(df)})")

    return {"errores": errores, "avisos": avisos, "n": len(df), "ofensivos": n1, "no_ofensivos": n0}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("archivo")
    p.add_argument("--test-externo", default=None)
    p.add_argument("--corregir", action="store_true")
    a = p.parse_args()
    r = validar(a.archivo, a.test_externo, a.corregir)
    print(f"{a.archivo}: {r['n']} filas · {r.get('ofensivos', 0)} ofensivos · {r.get('no_ofensivos', 0)} no ofensivos")
    for e in r["errores"]:
        print("❌", e)
    for w in r["avisos"]:
        print("⚠️ ", w)
    if not r["errores"] and not r["avisos"]:
        print("✅ Todo bien")
    sys.exit(1 if r["errores"] else 0)


if __name__ == "__main__":
    main()
