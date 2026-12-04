# Qué red usar (y por qué)

## Restricciones de la práctica

1. **Solo español latinoamericano**, nada de español de España.
2. **Solo una red neuronal sencilla**, entrenada desde cero con nuestros datos.

## Modelo final: MLP de una capa oculta sobre TF-IDF

```
texto → limpieza → TF-IDF (6 000 rasgos de palabras 1-2 + 6 000 de caracteres 2-5)
      → Dense(32, ReLU) → Dense(1, sigmoide)          early stopping sobre la pérdida de validación
```

| Pieza | Para qué |
|---|---|
| **Limpieza** (`preprocess.py`) | Revierte leetspeak (`p3nd3j0`), decodifica la censura (`p*ta`), une letras separadas (`p e n d e j o`), traduce arte ASCII (`.\|.`, `8==D`) y braille, convierte **cada emoji en un token** con su nombre Unicode, expande abreviaturas (`ptm`, `hdp`) y quita acentos. **No** quita stopwords: "no", "tú", "eres" cambian el sentido. |
| **TF-IDF de palabras** | Qué palabras y pares de palabras aparecen ("tu jefa", "eres un"). |
| **TF-IDF de caracteres** | Robustez a faltas y variantes ("pndejo", "cabronazooo") sin listas de sinónimos. |
| **Capa oculta (32, ReLU)** | Combina rasgos de forma no lineal. Más neuronas o capas no ayudaron (fase 3). |
| **Salida sigmoide + entropía cruzada binaria** | Probabilidad de "ofensivo". Sin capa oculta, esto *es* una regresión logística. |
| **Early stopping** | La regularización que más aportó (fase 2): se queda con la época de menor pérdida de validación. |
| **Pesos de clase, label smoothing (0.05), umbral elegido en validación** | Desbalance, etiquetas ruidosas y equilibrio entre precisión y recall. |

Se eligió con un experimento de tres fases y 3 semillas ([`experimentos.md`](experimentos.md)).

## Activaciones: qué equivale a qué

| Idea | Equivalencia | Uso aquí |
|---|---|---|
| Sigmoide ≈ regresión logística | 1 neurona sigmoide sin capa oculta + entropía cruzada **es** regresión logística | Capa de **salida** binaria |
| Softmax | Regresión logística multinomial | Salida para `--tarea categoria` |
| Lineal ≈ regresión lineal | Neurona lineal + MSE **es** regresión lineal | Solo con una gravedad numérica, no para clases |
| ReLU | — | **Capa oculta** (por defecto) |
| Tanh | — | Alternativa; en la fase 3 empató con ReLU |
| Lineal en ocultas | Colapsa a regresión logística | No aporta |

## Regularización: dónde vive cada técnica

| Técnica | En el MLP | Opción |
|---|---|---|
| **L2 (Ridge)** | Penaliza Σw² en las capas densas | `--l2` |
| **L1 (Lasso)** | Penaliza Σ\|w\| en la primera capa: apaga palabras inútiles | `--l1-entrada` |
| **Dropout** | Apaga neuronas al azar al entrenar | `--dropout` |
| **Early stopping** | Para cuando la pérdida de validación deja de bajar (paciencia 15) y restaura la mejor época | por defecto; `--sin-early-stopping` lo quita |

## Límite de una red sencilla

El MLP ve el texto como una **bolsa de palabras y n-gramas**, sin orden ni significado. Entonces:
- **Contexto:** "tu jefa 🐷" y "el 🐷 de peluche" se distinguen solo por las palabras vecinas, no por entender la frase.
- **Sarcasmo y cumplidos envenenados:** "qué bonito vestido, se nota que es de segunda mano" son los más difíciles.
- **El techo lo ponen los datos:** cambiar la arquitectura casi no movió el F1 (fase 3). Lo que más ayuda es agregar **pares mínimos** al dataset: la misma palabra o emoji en uso ofensivo y en uso inocente ([`guia_dataset.md`](guia_dataset.md), sección 9).
