"""Etiquetado con aprendizaje activo: etiquetas solo lo que el modelo NO sabe.

1) Elegir qué etiquetar (el modelo puntúa todo y se queda con los dudosos):
    python -m ofensivo.etiquetar seleccionar --modelo models/mlp --n 400

2) Etiquetar con botones (interfaz web; en Colab usa --share):
    python -m ofensivo.etiquetar app --share

Archivos (todos en data/privado/, que no se sube a git):
    youtube_crudo.csv          comentarios descargados (ofensivo.youtube)
    por_etiquetar.csv          selección del paso 1, con la probabilidad del modelo
    youtube_etiquetado.csv     tus etiquetas -> texto,etiqueta,categoria,fuente (listo para --datos)
    youtube_dudosos.csv        lo que marcaste como dudoso (no se usa para entrenar)

Por qué así: con datos al azar, la mayoría de los comentarios son obvios ("jajaja", "buen video")
y el modelo ya los acierta. Los que quedan cerca del umbral son los que más le enseñan
(muestreo por incertidumbre). Se agrega una parte de los "muy seguros" para cazar errores
confiados y otra al azar para no sesgar la muestra.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
PRIV = RAIZ / "data" / "privado"
CRUDO = PRIV / "youtube_crudo.csv"
POR_ETIQUETAR = PRIV / "por_etiquetar.csv"
ETIQUETADO = PRIV / "youtube_etiquetado.csv"
DUDOSOS = PRIV / "youtube_dudosos.csv"

CATEGORIAS = ["", "insulto_directo", "clasismo", "racismo", "misoginia_acoso", "homofobia", "apariencia",
              "exclusion", "amenaza", "sarcasmo_hostil", "sexual", "groseria_no_ofensiva", "queja_sin_victima",
              "neutro"]


def _ya_vistos() -> set[str]:
    vistos = set()
    for f in (ETIQUETADO, DUDOSOS):
        if f.exists():
            vistos |= set(pd.read_csv(f)["texto"].astype(str))
    return vistos


def elegir(probs: np.ndarray, umbral: float, n: int, frac_dudosos: float = 0.7, frac_seguros: float = 0.15,
           semilla: int = 42) -> np.ndarray:
    """Índices a etiquetar: los más cercanos al umbral + los más 'seguros de ofensivo' + al azar."""
    rng = np.random.default_rng(semilla)
    n = min(n, len(probs))
    restantes = np.arange(len(probs))
    elegidos: list[int] = []

    k = int(n * frac_dudosos)
    dudosos = restantes[np.argsort(np.abs(probs - umbral))][:k]
    elegidos += dudosos.tolist()

    k = int(n * frac_seguros)
    libres = np.setdiff1d(restantes, elegidos)
    seguros = libres[np.argsort(-probs[libres])][:k]  # posibles falsos positivos confiados
    elegidos += seguros.tolist()

    libres = np.setdiff1d(restantes, elegidos)
    k = n - len(elegidos)
    if k > 0 and len(libres):
        elegidos += rng.choice(libres, size=min(k, len(libres)), replace=False).tolist()
    return np.array(elegidos[:n])


def seleccionar(modelo: str, entrada: Path, n: int) -> pd.DataFrame:
    from .predict import Clasificador

    df = pd.read_csv(entrada)
    df = df[~df["texto"].astype(str).isin(_ya_vistos())].reset_index(drop=True)
    if df.empty:
        raise SystemExit("No hay comentarios nuevos por etiquetar.")
    clf = Clasificador(modelo)
    print(f"Puntuando {len(df)} comentarios con {modelo}...", flush=True)
    probs = np.asarray(clf.probabilidades(df["texto"].astype(str).tolist()), dtype=float)
    idx = elegir(probs, clf.umbral, n)
    sel = df.iloc[idx].copy()
    sel["prob_modelo"] = probs[idx].round(3)
    sel = sel.sample(frac=1, random_state=0).reset_index(drop=True)  # orden aleatorio: no sesga al etiquetar
    POR_ETIQUETAR.parent.mkdir(parents=True, exist_ok=True)
    sel.to_csv(POR_ETIQUETAR, index=False)
    print(f"{len(sel)} comentarios a {POR_ETIQUETAR.relative_to(RAIZ)}")
    print(f"  Distribución de probabilidades de todo el lote: {np.percentile(probs, [10, 50, 90]).round(2)} (p10, p50, p90)")
    print(f"  En la selección: {(sel.prob_modelo.between(0.3, 0.7)).mean():.0%} entre 0.3 y 0.7")
    return sel


# ---------------------------------------------------------------------- interfaz

class Sesion:
    """Estado del etiquetado; separado de Gradio para poder probarlo."""

    def __init__(self, por_etiquetar: Path = POR_ETIQUETAR, etiquetado: Path = ETIQUETADO, dudosos: Path = DUDOSOS):
        self.f_pend, self.f_et, self.f_dud = Path(por_etiquetar), Path(etiquetado), Path(dudosos)
        if not self.f_pend.exists():
            raise SystemExit(f"No existe {self.f_pend}. Corre primero: python -m ofensivo.etiquetar seleccionar")
        self.pend = pd.read_csv(self.f_pend)
        self.historial: list[tuple[str, str]] = []  # (archivo, texto) para deshacer

    def _leer(self, f: Path) -> pd.DataFrame:
        return pd.read_csv(f) if f.exists() else pd.DataFrame(columns=["texto", "etiqueta", "categoria", "fuente"])

    def _vistos(self) -> set[str]:
        return set(self._leer(self.f_et)["texto"].astype(str)) | set(self._leer(self.f_dud)["texto"].astype(str))

    def actual(self) -> dict | None:
        vistos = self._vistos()
        for _, fila in self.pend.iterrows():
            if str(fila["texto"]) not in vistos:
                return fila.to_dict()
        return None

    def progreso(self) -> str:
        et = self._leer(self.f_et)
        hechos = len(self._vistos() & set(self.pend["texto"].astype(str)))
        n_of = int(et["etiqueta"].sum()) if len(et) else 0
        return (f"**{hechos} / {len(self.pend)}** revisados · {len(et)} etiquetados "
                f"({n_of} ofensivos, {len(et) - n_of} no ofensivos)")

    def guardar(self, etiqueta: int | None, categoria: str = "") -> None:
        fila = self.actual()
        if fila is None:
            return
        destino = self.f_dud if etiqueta is None else self.f_et
        df = self._leer(destino)
        nueva = {"texto": fila["texto"], "etiqueta": etiqueta if etiqueta is not None else "",
                 "categoria": categoria or "", "fuente": "youtube"}
        df = pd.concat([df, pd.DataFrame([nueva])], ignore_index=True)
        destino.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(destino, index=False)
        self.historial.append((str(destino), str(fila["texto"])))

    def deshacer(self) -> None:
        if not self.historial:
            return
        destino, texto = self.historial.pop()
        df = pd.read_csv(destino)
        coincide = df.index[df["texto"].astype(str) == texto]
        if len(coincide):
            df.drop(coincide[-1]).to_csv(destino, index=False)


def crear_app(sesion: Sesion):
    import gradio as gr

    def vista():
        fila = sesion.actual()
        if fila is None:
            return "### 🎉 ¡Terminaste! Ya puedes reentrenar con `data/privado/youtube_etiquetado.csv`.", "", sesion.progreso()
        p = float(fila.get("prob_modelo", float("nan")))
        pista = f"El modelo dice: {p:.0%} ofensivo" if p == p else ""
        return f"## {fila['texto']}", pista, sesion.progreso()

    def accion(etiqueta, categoria):
        sesion.guardar(etiqueta, categoria)
        return (*vista(), "")

    def deshacer():
        sesion.deshacer()
        return (*vista(), "")

    with gr.Blocks(title="Etiquetar comentarios") as app:
        gr.Markdown("# 🏷️ Etiquetar comentarios\n**Ofensivo** = dirigido a humillar, excluir, amenazar o discriminar a alguien "
                    "(aunque no tenga groserías). **No ofensivo** = todo lo demás, incluidas groserías sin víctima, "
                    "quejas contra equipos o gobierno, y bromas entre amigos. Si no se entiende o depende de un contexto "
                    "que no ves, usa **Dudoso**. Criterios completos: `docs/guia_dataset.md`.")
        progreso = gr.Markdown()
        texto = gr.Markdown()
        with gr.Accordion("Ver lo que opina el modelo (mejor después de decidir)", open=False):
            pista = gr.Markdown()
        categoria = gr.Dropdown(CATEGORIAS, value="", label="Categoría (opcional)")
        with gr.Row():
            b1 = gr.Button("🚫 Ofensivo", variant="stop")
            b0 = gr.Button("✅ No ofensivo", variant="primary")
            bd = gr.Button("🤷 Dudoso")
            bu = gr.Button("↩️ Deshacer")
        salidas = [texto, pista, progreso, categoria]
        b1.click(lambda c: accion(1, c), categoria, salidas)
        b0.click(lambda c: accion(0, c), categoria, salidas)
        bd.click(lambda c: accion(None, c), categoria, salidas)
        bu.click(deshacer, None, salidas)
        app.load(lambda: (*vista(), ""), None, salidas)
    return app


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("seleccionar")
    s.add_argument("--modelo", default="models/mlp")
    s.add_argument("--entrada", default=str(CRUDO))
    s.add_argument("--n", type=int, default=400)
    a_ = sub.add_parser("app")
    a_.add_argument("--share", action="store_true")
    a_.add_argument("--puerto", type=int, default=7861)
    a = p.parse_args()
    if a.cmd == "seleccionar":
        seleccionar(a.modelo, Path(a.entrada), a.n)
    else:
        crear_app(Sesion()).launch(share=a.share, server_name="0.0.0.0", server_port=a.puerto)


if __name__ == "__main__":
    main()
