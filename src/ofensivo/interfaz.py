"""Interfaz para usar el modelo YA ENTRENADO (no entrena nada).

    python -m ofensivo.interfaz            # abre en http://localhost:7860
    python -m ofensivo.interfaz --share    # link público temporal (Colab)

Pestañas:
  1. Analizar mensaje: decide ofensivo / no ofensivo, la probabilidad, el texto tal como lo ve la red
     después del preprocesamiento y, si está la segunda red (models/categorias), el tipo de ofensa.
  2. Analizar archivo: sube un CSV con columna `texto` (y opcionalmente `etiqueta` 0/1) y descarga las
     predicciones; si trae etiquetas, calcula accuracy, precisión, recall, F1 y la matriz de confusión.
  3. Acerca del modelo: arquitectura, umbral y resultados.

Modelos: models/mlp (red 1, binaria) y, si existe, models/categorias (red 2, tipo de ofensa).
Ambos son MLP entrenadas desde cero sobre TF-IDF; no se usa ningún modelo preentrenado.
"""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

EJEMPLOS = [
    "eres un naco muerto de hambre",
    "qué chingón quedó tu proyecto, felicidades",
    "se nota de qué colonia vienes con esa ropa",
    "te voy a partir la madre saliendo de clase",
    "ya me harté de la tarea, qué pinche hueva",
    "boludo, te quiero mucho",
    "eres un p3nd3j0 🤡",
    "gracias por pasarme los apuntes wey",
]

TIPOS = {"insulto": "Insulto", "amenaza": "Amenaza", "albur": "Albur / doble sentido sexual",
         "groseria_dirigida": "Grosería dirigida a alguien", "groseria_amistosa": "Grosería amistosa",
         "doble_sentido_literal": "Doble sentido (uso literal)", "positivo": "Positivo", "neutral": "Neutral"}

CSS = """
.veredicto {font-size: 1.6rem; font-weight: 700; padding: 14px 18px; border-radius: 10px; text-align: center}
.ofensivo {background: #fbebeb; color: #9b1c1c; border: 1px solid #f3b4b4}
.inofensivo {background: #e5f4e4; color: #1e6b2a; border: 1px solid #a8d8ad}
.aviso {background: #f9eeda; color: #7a4b00; border: 1px solid #f0cf8f}
"""


class Analizador:
    def __init__(self, raiz: Path = Path("models")):
        from .predict import Clasificador

        self.red1 = Clasificador(raiz / "mlp")
        self.umbral = float(self.red1.umbral)
        cat = raiz / "categorias"
        self.red2 = Clasificador(cat) if (cat / "meta.json").exists() else None
        self.meta = json.loads((raiz / "mlp" / "meta.json").read_text(encoding="utf-8"))

    def mensaje(self, texto: str):
        from .preprocess import limpiar

        texto = (texto or "").strip()
        if not texto:
            return ("<div class='veredicto aviso'>Escribe un mensaje</div>", {}, "", "")
        r = self.red1.predecir([texto])[0]
        p = float(r["probabilidad_ofensivo"])
        ofensivo = r["etiqueta"] == "ofensivo"
        cerca = abs(p - self.umbral) < 0.08
        if ofensivo:
            html = "<div class='veredicto ofensivo'>🔴 OFENSIVO</div>"
        else:
            html = "<div class='veredicto inofensivo'>🟢 NO OFENSIVO</div>"
        if cerca:
            html += "<p style='margin-top:8px'>⚠️ Está cerca del umbral: la red no está muy segura.</p>"
        if r.get("aviso") == "arte_braille":
            html += ("<div class='veredicto aviso' style='font-size:1rem;margin-top:8px'>Contiene un dibujo hecho con "
                     "puntos braille: se evaluó el texto, pero no qué representa el dibujo. Requiere revisión humana.</div>")
        probs = {"ofensivo": p, "no ofensivo": 1 - p}
        tipo = ""
        if self.red2 is not None and ofensivo:
            t = self.red2.predecir([texto])[0]
            tipo = (f"**{TIPOS.get(t['etiqueta'], t['etiqueta'])}** ({t['probabilidad']:.0%})  \n"
                    "_Orientativo: la red 2 se entrenó con frases sintéticas._")
        elif self.red2 is not None:
            tipo = "—"
        detalle = (f"Probabilidad de ofensivo: **{p:.1%}** · umbral **{self.umbral:.3f}**  \n"
                   f"Texto que ve la red después del preprocesamiento:  \n`{limpiar(texto)}`")
        return html, probs, detalle, tipo

    def archivo(self, ruta):
        from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

        if ruta is None:
            return "Sube un CSV con una columna `texto`.", None, None
        df = pd.read_csv(ruta, encoding="utf-8-sig", sep=None, engine="python")
        df.columns = [str(c).strip().lower() for c in df.columns]
        if "texto" not in df.columns:
            return f"El CSV necesita una columna `texto`. Trae: {list(df.columns)}", None, None
        df = df.dropna(subset=["texto"]).reset_index(drop=True)
        textos = df["texto"].astype(str).tolist()
        p = []
        for i in range(0, len(textos), 2000):
            p += [x["probabilidad_ofensivo"] for x in self.red1.predecir(textos[i:i + 2000])]
        df["probabilidad_ofensivo"] = np.round(p, 3)
        df["prediccion"] = (np.array(p) >= self.umbral).astype(int)
        if self.red2 is not None:
            df["tipo"] = [x["etiqueta"] if o else "" for x, o in
                          zip(self.red2.predecir(textos), df["prediccion"])]
        resumen = f"**{len(df)} mensajes** · {int(df.prediccion.sum())} ofensivos · umbral {self.umbral:.3f}"
        if "etiqueta" in df.columns and df["etiqueta"].dropna().isin([0, 1]).all():
            y, yp = df["etiqueta"].astype(int), df["prediccion"]
            cm = confusion_matrix(y, yp, labels=[0, 1])
            resumen += (f"\n\n| Métrica | Valor |\n|---|---|\n| Accuracy | {accuracy_score(y, yp):.3f} |\n"
                        f"| Precisión (ofensivo) | {precision_score(y, yp, zero_division=0):.3f} |\n"
                        f"| Recall (ofensivo) | {recall_score(y, yp):.3f} |\n| F1 (ofensivo) | {f1_score(y, yp):.3f} |\n\n"
                        f"**Matriz de confusión** (filas = real, columnas = predicho)\n\n"
                        f"| | no ofensivo | ofensivo |\n|---|---|---|\n| **no ofensivo** | {cm[0,0]} | {cm[0,1]} |\n"
                        f"| **ofensivo** | {cm[1,0]} | {cm[1,1]} |")
        salida = Path(tempfile.mkdtemp()) / "predicciones.csv"
        df.to_csv(salida, index=False, encoding="utf-8-sig")
        vista = df.assign(prediccion=df["prediccion"].map({1: "ofensivo", 0: "no ofensivo"}))
        orden = [c for c in ("prediccion", "probabilidad_ofensivo", "tipo", "etiqueta", "texto") if c in vista]
        return resumen, vista[orden].head(200), str(salida)

    def acerca(self) -> str:
        c = self.meta.get("config", {})
        return f"""
### Red 1: ¿ofensivo o no? (`models/mlp`)
| | |
|---|---|
| Entrada | TF-IDF de palabras (1–2 gramas) + caracteres (2–5 gramas), {c.get('max_palabras', 6000)} + {c.get('max_chars', 6000)} rasgos |
| Capa oculta | {', '.join(map(str, c.get('ocultas', [32])))} neuronas ReLU |
| Salida | 1 neurona sigmoide = probabilidad de ofensivo |
| Regularización | early stopping (L2 = {c.get('l2', 0)}, dropout = {c.get('dropout', 0)}) |
| Umbral | {self.umbral:.3f} (maximiza el F1 en validación) |
| Entrenamiento | desde cero, sin modelos preentrenados |

**Resultados (semilla 42):** F1 prueba 0.742 (P 0.651, R 0.864) · F1 test externo 0.792 · sesgo 19/20 · casos especiales 47/53.
Con los 298 comentarios LATAM etiquetados a mano: F1 0.753 ± 0.003 (3 semillas).

### Red 2: tipo de ofensa (`models/categorias`)
{"Misma arquitectura con salida softmax de 8 clases, entrenada con frases sintéticas. Accuracy 0.996 en su prueba sintética; en texto real es orientativa." if self.red2 else "No está disponible en esta copia del repo."}

Repositorio: [GordoAbusivo/Clasificador_Grosero](https://github.com/GordoAbusivo/Clasificador_Grosero)
"""


def crear_interfaz(raiz: Path = Path("models")):
    import gradio as gr

    a = Analizador(raiz)
    estilo = dict(css=CSS, theme=gr.themes.Soft())
    gr6 = int(gr.__version__.split(".")[0]) >= 6  # en Gradio 6 el estilo va en launch()
    with gr.Blocks(title="Clasificador_Grosero", **({} if gr6 else estilo)) as demo:
        gr.Markdown("# 🛡️ Clasificador_Grosero\nMLP entrenada desde cero que decide si un mensaje en español "
                    "latinoamericano es **ofensivo** o **no ofensivo**.")
        with gr.Tab("Analizar mensaje"):
            with gr.Row():
                with gr.Column(scale=3):
                    entrada = gr.Textbox(label="Mensaje", lines=3, placeholder="Escribe o pega un mensaje…")
                    boton = gr.Button("Analizar", variant="primary")
                    gr.Examples(EJEMPLOS, inputs=entrada, label="Ejemplos")
                with gr.Column(scale=2):
                    veredicto = gr.HTML()
                    probs = gr.Label(label="Probabilidad", num_top_classes=2)
                    tipo = gr.Markdown(label="Tipo de ofensa (red 2)")
            detalle = gr.Markdown()
            for ev in (boton.click, entrada.submit):
                ev(a.mensaje, entrada, [veredicto, probs, detalle, tipo])
        with gr.Tab("Analizar archivo"):
            gr.Markdown("Sube un CSV con columna `texto`. Si además trae `etiqueta` (0 = no ofensivo, 1 = ofensivo), "
                        "se calculan las métricas.")
            csv = gr.File(label="CSV", file_types=[".csv"], type="filepath")
            boton2 = gr.Button("Clasificar archivo", variant="primary")
            resumen = gr.Markdown()
            tabla = gr.Dataframe(label="Predicciones (primeras 200 filas)", wrap=True)
            descarga = gr.File(label="Descargar predicciones")
            boton2.click(a.archivo, csv, [resumen, tabla, descarga])
        with gr.Tab("Acerca del modelo"):
            gr.Markdown(a.acerca())
    demo.estilo_launch = estilo if gr6 else {}
    return demo


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modelos", default="models", help="carpeta con mlp/ (y opcionalmente categorias/)")
    p.add_argument("--share", action="store_true", help="link público temporal (Colab)")
    p.add_argument("--puerto", type=int, default=7860)
    a = p.parse_args()
    raiz = Path(a.modelos)
    if not (raiz / "mlp" / "meta.json").exists():
        raise SystemExit(f"No encuentro {raiz}/mlp/meta.json. Clona el repo completo: el modelo entrenado viene incluido.")
    demo = crear_interfaz(raiz)
    demo.launch(share=a.share, server_name="0.0.0.0", server_port=a.puerto, **demo.estilo_launch)


if __name__ == "__main__":
    main()
