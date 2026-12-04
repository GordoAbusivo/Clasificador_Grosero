"""Interfaz tipo chat para probar el clasificador.

    python -m ofensivo.app                                  # usa el mejor modelo disponible
    python -m ofensivo.app --modelo models/mlp
    python -m ofensivo.app --share                          # link público (útil en Colab)

Escribe un mensaje y el bot responde si es ofensivo y con qué probabilidad.
Varias líneas = varios mensajes clasificados a la vez.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

PREFERENCIA = ["mlp", "mlp_mex_a3t"]

EJEMPLOS = [
    "eres un pinche inútil, nadie te quiere aquí",
    "qué chingón quedó tu proyecto, felicidades",
    "se nota de qué colonia vienes con esa ropa",
    "estoy hasta la madre del tráfico",
    "ni lo inviten, nomás estorba el rarito ese 🤡",
    "gracias por pasarme los apuntes wey",
]


def elegir_modelo(raiz: Path = Path("models")) -> Path:
    for nombre in PREFERENCIA:
        if (raiz / nombre / "meta.json").exists():
            return raiz / nombre
    candidatos = sorted(p.parent for p in raiz.glob("*/meta.json"))
    if not candidatos:
        raise SystemExit("No hay modelos en models/. Entrena uno: python -m ofensivo.train --modelo mlp")
    return candidatos[0]


def describir(meta: dict) -> str:
    c = meta["config"]
    return {"mlp": "MLP sobre TF-IDF", "logreg": "Regresión logística sobre TF-IDF", "nb": "Naive Bayes sobre TF-IDF", "svm": "SVM lineal sobre TF-IDF",
            "cnn": "CNN 1D de palabra", "cnn_char": "CNN 1D de carácter"}.get(c["modelo"], c["modelo"])


def barra(p: float, n: int = 20) -> str:
    llenos = round(p * n)
    return "█" * llenos + "░" * (n - llenos)


def formatear(r: dict, umbral: float) -> str:
    p = r["probabilidad_ofensivo"]
    if r["etiqueta"] == "ofensivo":
        icono, titulo = "🚫", "**Ofensivo**"
    elif p >= umbral * 0.8:
        icono, titulo = "⚠️", "**No ofensivo** (pero cerca del umbral)"
    else:
        icono, titulo = "✅", "**No ofensivo**"
    salida = f"{icono} {titulo}\n\n`{barra(p)}` {p:.0%} de probabilidad de ser ofensivo"
    if r.get("aviso") == "arte_braille":
        salida += ("\n\n⚠️ **Contiene un dibujo hecho con símbolos braille.** Evalué el texto que lo acompaña, "
                   "pero no puedo saber qué representa el dibujo: requiere revisión humana.")
    return salida


def crear_app(carpeta: Path):
    import gradio as gr

    from .predict import Clasificador

    clf = Clasificador(carpeta)
    umbral = clf.umbral
    nombre = describir(clf.meta)

    def responder(mensaje, historial):
        from .preprocess import tiene_arte_braille

        # El arte braille ocupa varias líneas: es UN mensaje, no se separa por renglón.
        if tiene_arte_braille(mensaje):
            textos = [str(mensaje).strip()]
        else:
            textos = [t.strip() for t in str(mensaje).splitlines() if t.strip()]
        if not textos:
            return "Escribe un mensaje para clasificarlo."
        resultados = clf.predecir(textos)
        if len(resultados) == 1:
            return formatear(resultados[0], umbral)
        partes = [f"**{i}.** _{r['texto']}_\n\n{formatear(r, umbral)}" for i, r in enumerate(resultados, 1)]
        n_of = sum(r["etiqueta"] == "ofensivo" for r in resultados)
        return "\n\n---\n\n".join(partes) + f"\n\n---\n\n**Resumen:** {n_of} de {len(resultados)} ofensivos."

    descripcion = (f"**Modelo:** {nombre} · `{carpeta.name}` · umbral {umbral:.2f}\n\n"
                   "Escribe un mensaje en español de México. Puedes pegar varios, uno por línea.")
    return gr.ChatInterface(
        fn=responder,
        title="🛡️ Clasificador_Grosero",
        description=descripcion,
        examples=EJEMPLOS,
        chatbot=gr.Chatbot(height=480, placeholder="¿Es ofensivo o no? Escribe algo abajo."),
        textbox=gr.Textbox(placeholder="Escribe un mensaje...", lines=1),
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modelo", default=None, help="carpeta en models/ (por defecto, la mejor disponible)")
    p.add_argument("--share", action="store_true", help="crea un link público temporal (Colab)")
    p.add_argument("--puerto", type=int, default=7860)
    a = p.parse_args()
    carpeta = Path(a.modelo) if a.modelo else elegir_modelo()
    if not (carpeta / "meta.json").exists():
        raise SystemExit(f"No encuentro el modelo en {carpeta}/ (falta meta.json). En Colab: corre el paso 3 con "
                         "ENTRENAR = False para copiarlo desde Drive, o entrena uno con ofensivo.train.")
    print("Usando", carpeta, "-", describir(json.loads((carpeta / "meta.json").read_text(encoding="utf-8"))))
    crear_app(carpeta).launch(share=a.share, server_name="0.0.0.0", server_port=a.puerto)


if __name__ == "__main__":
    main()
