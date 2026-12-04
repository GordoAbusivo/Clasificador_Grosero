"""Entrenamiento y evaluación.

Ejemplos:
    python -m ofensivo.train --modelo mlp
    python -m ofensivo.train --modelo cnn_char --augment 2
    python -m ofensivo.train --modelo mlp --tarea categoria
"""
from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from .augment import aumentar
from .evaluate import errores, evaluar, graficar_historial, predecir_clases, umbral_por_f1, umbral_por_recall
from .features import crear_vectorizador
from .preprocess import limpiar_corpus

MODELOS = ("logreg", "nb", "svm", "mlp", "cnn", "cnn_char")
SKLEARN = ("logreg", "nb", "svm")


@dataclass
class Config:
    datos: tuple = ("data/seed_mx.csv",)  # uno o varios CSV; se concatenan
    modelo: str = "mlp"            # logreg | nb | svm | mlp | cnn | cnn_char
    tarea: str = "binaria"         # binaria | categoria
    ocultas: tuple = (32,)         # () = regresión logística en Keras
    activacion: str = "relu"
    dropout: float = 0.5
    l2: float = 1e-3
    l1_entrada: float = 0.0
    epocas: int = 150
    batch: int = 32
    augment: int = 0               # copias ruidosas por texto (solo train)
    sobremuestreo: tuple = ()      # ("complemento_mx=5",): repite esa fuente en train
    recall_min: float = 0.85
    criterio_umbral: str = "f1"    # f1 = maximiza F1 en validación | recall = el más alto con recall >= recall_min
    sin_early_stopping: bool = False
    max_palabras: int = 3000       # tamaño del vocabulario TF-IDF de palabras (1-2 gramas)
    max_chars: int = 3000          # y de n-gramas de caracteres (2-5)
    semilla: int = 42
    nombre: str | None = None
    test_externo: str | None = None
    salida_modelos: str = "models"
    salida_reportes: str = "reports"


def _fijar_semillas(s: int) -> None:
    random.seed(s)
    np.random.seed(s)
    try:
        import tensorflow as tf

        tf.keras.utils.set_random_seed(s)
    except ImportError:
        pass


def cargar_datos(rutas, tarea: str, con_fuente: bool = False):
    if isinstance(rutas, (str, Path)):
        rutas = [rutas]
    partes = []
    for ruta in rutas:
        if not Path(ruta).exists():
            raise SystemExit(f"No existe {ruta}. Para los públicos: python -m ofensivo.datasets descargar")
        d = pd.read_csv(ruta)
        if "fuente" not in d:
            d["fuente"] = Path(ruta).stem
        partes.append(d)
    df = pd.concat(partes, ignore_index=True).dropna(subset=["texto", "etiqueta"])
    from .variante import es_peninsular

    peninsular = df["texto"].astype(str).map(es_peninsular)
    if peninsular.any():  # requisito: solo español latinoamericano
        print(f"Filtro LATAM: {int(peninsular.sum())} textos con español de España eliminados")
        df = df[~peninsular]
    df = df.drop_duplicates(subset="texto").reset_index(drop=True)  # evita fuga por duplicados
    print("Datos:", df.groupby("fuente")["etiqueta"].agg(textos="size", ofensivos="sum").to_dict("index"))
    if tarea == "categoria":
        if "categoria" not in df:
            raise SystemExit("La tarea 'categoria' requiere una columna 'categoria' en el CSV.")
        df = df.dropna(subset=["categoria"]).reset_index(drop=True)
        etiquetas = sorted(df["categoria"].unique())
        y = df["categoria"].map({e: i for i, e in enumerate(etiquetas)}).to_numpy()
    else:
        etiquetas = ["no_ofensivo", "ofensivo"]
        y = df["etiqueta"].astype(int).to_numpy()
    if con_fuente:
        return df["texto"].astype(str).to_numpy(), y, etiquetas, df["fuente"].astype(str).to_numpy()
    return df["texto"].astype(str).to_numpy(), y, etiquetas


def parsear_factores(pares) -> dict:
    """["complemento_mx=5", "seed_mx=3"] -> {"complemento_mx": 5, "seed_mx": 3}"""
    factores = {}
    for par in pares or []:
        nombre, _, k = par.partition("=")
        factores[nombre] = int(k or 1)
    return factores


def sobremuestrear(idx_train, fuentes, factores: dict):
    """Repite los ejemplos de TRAIN de ciertas fuentes (después de dividir: no hay fuga al test).

    Sirve para que un dataset pequeño (p. ej. 300 textos propios) no se pierda entre 6 mil de MEX-A3T.
    """
    partes = [idx_train]
    for fuente, k in factores.items():
        sel = idx_train[fuentes[idx_train] == fuente]
        if len(sel) == 0:
            print(f"AVISO: la fuente '{fuente}' no tiene ejemplos en train")
        partes += [sel] * (k - 1)
    return np.concatenate(partes)


def dividir(y, semilla: int):
    """70 % train / 15 % validación / 15 % prueba, estratificado si es posible."""
    idx = np.arange(len(y))
    try:
        tr, resto = train_test_split(idx, test_size=0.30, random_state=semilla, stratify=y)
        va, te = train_test_split(resto, test_size=0.50, random_state=semilla, stratify=y[resto])
    except ValueError:
        tr, resto = train_test_split(idx, test_size=0.30, random_state=semilla)
        va, te = train_test_split(resto, test_size=0.50, random_state=semilla)
    return tr, va, te


def _probs_keras(modelo, X, cnn: bool, batch: int):
    if cnn:
        import tensorflow as tf

        p = modelo.predict(tf.data.Dataset.from_tensor_slices(list(X)).batch(batch), verbose=0)
    else:
        p = modelo.predict(X, verbose=0)
    return p.ravel() if p.shape[-1] == 1 else p


def entrenar(cfg: Config) -> dict:
    _fijar_semillas(cfg.semilla)
    nombre = cfg.nombre or f"{cfg.modelo}_{cfg.tarea}"
    dir_modelo = Path(cfg.salida_modelos) / nombre
    dir_rep = Path(cfg.salida_reportes) / nombre
    dir_modelo.mkdir(parents=True, exist_ok=True)
    dir_rep.mkdir(parents=True, exist_ok=True)

    X_raw, y, etiquetas, fuentes = cargar_datos(cfg.datos, cfg.tarea, con_fuente=True)
    n_clases = len(etiquetas)
    tr, va, te = dividir(y, cfg.semilla)
    tr = sobremuestrear(tr, fuentes, parsear_factores(cfg.sobremuestreo))

    X_tr_raw, y_tr = X_raw[tr], y[tr]
    if cfg.augment:
        X_tr_raw, y_tr = aumentar(X_tr_raw, y_tr, cfg.augment, cfg.semilla)  # después de dividir
    X_tr, X_va, X_te = limpiar_corpus(X_tr_raw), limpiar_corpus(X_raw[va]), limpiar_corpus(X_raw[te])
    y_va, y_te = y[va], y[te]

    meta = {"config": asdict(cfg), "etiquetas": etiquetas, "umbral": 0.5, "nombre": nombre}
    info_hist = {}
    es_cnn = cfg.modelo in ("cnn", "cnn_char")

    t_inicio = time.time()
    if cfg.modelo in SKLEARN:
        vect = crear_vectorizador(cfg.max_palabras, cfg.max_chars)
        A_tr = vect.fit_transform(X_tr)
        if cfg.modelo == "logreg":
            clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000)
        elif cfg.modelo == "nb":
            from sklearn.naive_bayes import ComplementNB  # NB para texto, robusto al desbalance

            clf = ComplementNB(alpha=0.5)
        else:
            from sklearn.calibration import CalibratedClassifierCV
            from sklearn.svm import LinearSVC

            # SVM lineal (regularización L2, C=1); se calibra para obtener probabilidades
            clf = CalibratedClassifierCV(LinearSVC(C=0.5, class_weight="balanced"), cv=3)
        clf.fit(A_tr, y_tr)
        prob = lambda X: (clf.predict_proba(vect.transform(X))[:, 1] if n_clases == 2
                          else clf.predict_proba(vect.transform(X)))
        joblib.dump({"vectorizador": vect, "clasificador": clf}, dir_modelo / "modelo.joblib")
    else:
        from tensorflow import keras

        from .models import construir_cnn, construir_mlp

        pesos = dict(enumerate(compute_class_weight("balanced", classes=np.unique(y_tr), y=y_tr)))
        parada = (keras.callbacks.Callback() if cfg.sin_early_stopping else
                  keras.callbacks.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True))
        if es_cnn:
            import tensorflow as tf

            modelo = construir_cnn(X_tr, n_clases, nivel="caracter" if cfg.modelo == "cnn_char" else "palabra",
                                   dropout=cfg.dropout, l2=cfg.l2)
            ds_tr = tf.data.Dataset.from_tensor_slices((X_tr, y_tr)).shuffle(len(X_tr)).batch(cfg.batch)
            ds_va = tf.data.Dataset.from_tensor_slices((X_va, y_va)).batch(cfg.batch)
            hist = modelo.fit(ds_tr, validation_data=ds_va, epochs=cfg.epocas, callbacks=[parada],
                              class_weight=pesos, verbose=0)
        else:
            vect = crear_vectorizador(cfg.max_palabras, cfg.max_chars)
            A_tr = vect.fit_transform(X_tr).astype(np.float32).toarray()
            A_va = vect.transform(X_va).astype(np.float32).toarray()
            modelo = construir_mlp(A_tr.shape[1], n_clases, tuple(cfg.ocultas), cfg.activacion,
                                   cfg.dropout, cfg.l2, cfg.l1_entrada)
            hist = modelo.fit(A_tr, y_tr, validation_data=(A_va, y_va), epochs=cfg.epocas,
                              batch_size=cfg.batch, callbacks=[parada], class_weight=pesos, verbose=0)
            joblib.dump(vect, dir_modelo / "vectorizador.joblib")
        graficar_historial(hist.history, dir_rep)
        h = hist.history
        # Sin early stopping el modelo se queda con la ÚLTIMA época: la brecha se mide ahí (es donde se ve el sobreajuste)
        mejor = len(h["loss"]) - 1 if cfg.sin_early_stopping else int(np.argmin(h["val_loss"]))
        info_hist = {"epocas": len(h["loss"]), "mejor_epoca": mejor + 1,
                     "acc_train": float(h["accuracy"][mejor]), "acc_val": float(h["val_accuracy"][mejor])}
        modelo.save(dir_modelo / "modelo.keras")
        if es_cnn:
            prob = lambda X: _probs_keras(modelo, X, True, cfg.batch)
        else:
            prob = lambda X: _probs_keras(modelo, vect.transform(X).toarray(), False, cfg.batch)

    # Umbral elegido en VALIDACIÓN (nunca en test) para priorizar recall del ofensivo.
    if n_clases == 2:
        p_va = prob(X_va)
        meta["umbral"] = (umbral_por_f1(y_va, p_va) if cfg.criterio_umbral == "f1"
                          else umbral_por_recall(y_va, p_va, cfg.recall_min))
    (dir_modelo / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    p_te = prob(X_te)
    metricas = evaluar(y_te, p_te, etiquetas, dir_rep, meta["umbral"], titulo=f"({nombre})")
    errores(X_te, y_te, predecir_clases(p_te, meta["umbral"]), etiquetas, dir_rep)

    if cfg.test_externo and n_clases == 2:
        ext = pd.read_csv(cfg.test_externo).dropna(subset=["texto", "etiqueta"])
        p_ext = prob(limpiar_corpus(ext["texto"].astype(str)))
        metricas["externo"] = evaluar(ext["etiqueta"].astype(int), p_ext, etiquetas,
                                      dir_rep / "externo", meta["umbral"], titulo="(externo)")
    metricas.update(info_hist)
    if n_clases == 2:  # F1 en validación: es el que se usa para ELEGIR modelos (el test solo se reporta)
        from sklearn.metrics import f1_score

        metricas["f1_val"] = float(f1_score(y_va, (np.asarray(prob(X_va)) >= meta["umbral"]).astype(int)))
    metricas["tiempo_s"] = round(time.time() - t_inicio, 1)
    metricas["nombre"] = nombre
    metricas["n_train"], metricas["n_test"] = len(X_tr), len(X_te)
    (dir_rep / "resumen.json").write_text(json.dumps(metricas, indent=2, ensure_ascii=False), encoding="utf-8")
    return metricas


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datos", nargs="+", default=list(Config.datos), help="uno o varios CSV")
    p.add_argument("--modelo", choices=MODELOS, default="mlp")
    p.add_argument("--tarea", choices=("binaria", "categoria"), default="binaria")
    p.add_argument("--ocultas", type=int, nargs="*", default=[32], help="neuronas por capa; vacío = regresión logística")
    p.add_argument("--activacion", default="relu", choices=("relu", "tanh", "sigmoid", "linear"))
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--l2", type=float, default=1e-3)
    p.add_argument("--l1-entrada", type=float, default=0.0)
    p.add_argument("--epocas", type=int, default=150)
    p.add_argument("--augment", type=int, default=0)
    p.add_argument("--sobremuestrear", nargs="*", default=[], metavar="FUENTE=K",
                   help="repite K veces en train los textos de esa fuente, p. ej. complemento_mx=5")
    p.add_argument("--recall-min", type=float, default=0.85)
    p.add_argument("--criterio-umbral", choices=("f1", "recall"), default="f1",
                   help="f1: maximiza F1 en validación; recall: prioriza no dejar pasar ofensas (recall >= --recall-min)")
    p.add_argument("--sin-early-stopping", action="store_true")
    p.add_argument("--semilla", type=int, default=42)
    p.add_argument("--max-palabras", type=int, default=3000, help="vocabulario TF-IDF de palabras")
    p.add_argument("--max-chars", type=int, default=3000, help="vocabulario TF-IDF de n-gramas de caracteres")
    p.add_argument("--test-externo", default=None, help="CSV (texto,etiqueta) escrito a mano o real, NO sintético")
    p.add_argument("--nombre", default=None)
    a = p.parse_args()
    cfg = Config(datos=tuple(a.datos), modelo=a.modelo, tarea=a.tarea, ocultas=tuple(a.ocultas),
                 activacion=a.activacion, dropout=a.dropout, l2=a.l2, l1_entrada=a.l1_entrada,
                 epocas=a.epocas, augment=a.augment, sobremuestreo=tuple(a.sobremuestrear), recall_min=a.recall_min,
                 criterio_umbral=a.criterio_umbral,
                 test_externo=a.test_externo, nombre=a.nombre,
                 sin_early_stopping=a.sin_early_stopping, semilla=a.semilla,
                 max_palabras=a.max_palabras, max_chars=a.max_chars)
    m = entrenar(cfg)
    print(json.dumps({k: v for k, v in m.items() if k != "matriz_confusion"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
