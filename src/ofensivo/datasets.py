"""Descarga y conversión de datasets públicos de español de México.

    python -m ofensivo.datasets descargar            # baja todo a data/publicos/
    python -m ofensivo.datasets descargar mex_a3t
    python -m ofensivo.datasets info

Todos se convierten al formato del proyecto:  texto,etiqueta,categoria,fuente
(etiqueta 1 = ofensivo). Los archivos ya vienen en data/publicos/; este comando los vuelve a generar.
Cada dataset tiene su propia licencia y sus autores piden citarlos.
"""
from __future__ import annotations

import argparse
import io
import sys
import urllib.request
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
RAW = RAIZ / "data" / "publicos"

_GH = "https://raw.githubusercontent.com"


def _bajar(url: str) -> str:
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read().decode("utf-8")


def mex_a3t() -> pd.DataFrame:
    """MEX-A3T (IberLEF): tuits mexicanos etiquetados como agresivos / no agresivos.

    Copia pública del split train+val en github.com/IvonneMont/UDA_text_Mex-a3t.
    """
    base = f"{_GH}/IvonneMont/UDA_text_Mex-a3t/main/text/data/mex-a3t"
    filas = []
    for parte in ("train", "val"):
        textos = _bajar(f"{base}/mex_{parte}.txt").splitlines()
        etiquetas = _bajar(f"{base}/mex_{parte}_labels.txt").split()
        if len(textos) != len(etiquetas):
            raise RuntimeError(f"MEX-A3T {parte}: {len(textos)} textos vs {len(etiquetas)} etiquetas")
        filas += [(t, int(e)) for t, e in zip(textos, etiquetas)]
    df = pd.DataFrame(filas, columns=["texto", "etiqueta"])
    df["categoria"] = df["etiqueta"].map({1: "agresividad", 0: "neutro"})
    return df


def homo_mex() -> pd.DataFrame:
    """HOMO-MEX 2024 (IberLEF), track 1: discurso LGBT+fóbico en tuits mexicanos.

    P = fóbico (1); NP = menciona a la comunidad sin odio (0, negativo difícil);
    NR = no relacionado (0). Copia en github.com/MysticShadow427/homo-mex-2024.
    """
    url = f"{_GH}/MysticShadow427/homo-mex-2024/main/data/public_data_train_phase/track_1_train.csv"
    df = pd.read_csv(io.StringIO(_bajar(url)))
    df = df.rename(columns={"content": "texto"})
    df = df[df["label"].isin(["P", "NP", "NR"])]
    df["etiqueta"] = (df["label"] == "P").astype(int)
    df["categoria"] = df["label"].map({"P": "homofobia", "NP": "neutro", "NR": "neutro"})
    return df[["texto", "etiqueta", "categoria"]]


DATASETS = {
    "mex_a3t": (mex_a3t, "Álvarez-Carmona et al. (2018). Overview of MEX-A3T at IberEval 2018. CEUR-WS Vol-2150."),
    "homo_mex": (homo_mex, "Gómez-Adorno et al. (2024). Overview of HOMO-MEX at IberLEF 2024. "
                           "Procesamiento del Lenguaje Natural 73: 393-405."),
}


def descargar(nombres: list[str] | None = None) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for nombre in nombres or list(DATASETS):
        funcion, cita = DATASETS[nombre]
        print(f"Descargando {nombre}...", flush=True)
        df = funcion()
        df["texto"] = df["texto"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
        df = df[df["texto"].str.len() > 0].drop_duplicates("texto")
        from .variante import es_peninsular

        n0 = len(df)
        df = df[~df["texto"].map(es_peninsular)]  # solo español latinoamericano
        print(f"  {n0 - len(df)} textos con español de España eliminados")
        df["fuente"] = nombre
        destino = RAW / f"{nombre}.csv"
        df.to_csv(destino, index=False)
        print(f"  {len(df)} textos ({int(df.etiqueta.sum())} ofensivos) -> {destino.relative_to(RAIZ)}")
        print(f"  Cita: {cita}")


def info() -> None:
    for nombre, (_, cita) in DATASETS.items():
        ruta = RAW / f"{nombre}.csv"
        estado = "no descargado"
        if ruta.exists():
            d = pd.read_csv(ruta)
            estado = f"{len(d)} textos, {int(d.etiqueta.sum())} ofensivos"
        print(f"{nombre:10} {estado:35} {cita}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("descargar")
    d.add_argument("nombres", nargs="*", help=f"opciones: {', '.join(DATASETS)} (vacío = todos)")
    sub.add_parser("info")
    a = p.parse_args()
    if a.cmd == "descargar":
        desconocidos = set(a.nombres) - set(DATASETS)
        if desconocidos:
            sys.exit(f"Dataset desconocido: {', '.join(desconocidos)}. Opciones: {', '.join(DATASETS)}")
        try:
            descargar(a.nombres or None)
        except OSError as e:
            sys.exit(f"Error de red: {e}. Si persiste, descarga los archivos a mano (ver docs/datasets.md).")
    else:
        info()


if __name__ == "__main__":
    main()
