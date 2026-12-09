# Clasificador_Grosero

Clasificador de mensajes **ofensivos / no ofensivos** en **español latinoamericano**: groserías dirigidas, clasismo, racismo, exclusión, sarcasmo, burlas de apariencia y amenazas, incluso escritas con **símbolos, emojis, leetspeak, letras separadas, abreviaturas o arte ASCII**. Las groserías sin víctima ("qué chingón quedó tu proyecto") y la autocrítica ("soy un pendejo, olvidé mis llaves") **no** cuentan como ofensivas.

**Restricciones de la práctica:** solo una **red neuronal sencilla entrenada desde cero** y solo **español latinoamericano** (cero español de España). Proyecto de Machine Learning, ESCOM-IPN.

## Inicio rápido (Colab)

**Solo usar el modelo ya entrenado (interfaz):** [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GordoAbusivo/Clasificador_Grosero/blob/main/notebooks/Interfaz.ipynb) · local: `PYTHONPATH=src python -m ofensivo.interfaz`


[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GordoAbusivo/Clasificador_Grosero/blob/main/notebooks/Clasificador_Grosero.ipynb)

**Ejecutar todo** con la configuración por defecto: usa el modelo que viene en el repo, muestra las pruebas y abre un **chat** para probarlo. ~2 min, en CPU. Con `ENTRENAR = True` se reentrena en ~1 min.

## Modelo

```
texto → limpieza → TF-IDF (6 000 rasgos de palabras + 6 000 de caracteres) → Dense(32, ReLU) → Dense(1, sigmoide)
```

Regularización: **early stopping** (la que más aportó), pesos de clase, *label smoothing*, umbral elegido en validación. Por qué esta red: [`docs/recomendacion_modelos.md`](docs/recomendacion_modelos.md).

### Cómo se eligió

[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GordoAbusivo/Clasificador_Grosero/blob/main/notebooks/Comparacion_modelos.ipynb)

Experimento de tres fases, con 3 semillas y el mismo split y pruebas para todos, elegido por **F1 en validación** ([`docs/experimentos.md`](docs/experimentos.md)):

| Fase | Qué se comparó | Conclusión |
|---|---|---|
| 1. Modelos | Regresión logística, Naive Bayes, SVM, **MLP**, CNN de carácter | Los 4 sobre TF-IDF empatan (F1 val 0.71–0.73); el MLP es la mejor red neuronal |
| 2. Regularización | Sin regularización, solo L1, solo L2, solo dropout, solo early stopping y combinaciones | Sin regularización la brecha train-val llega a +0.26 y el F1 externo cae a 0.66; **early stopping** es la que más aporta |
| 3. Arquitectura | 16–128 neuronas, 1 o 2 capas, tanh, vocabulario 2× | Ninguna diferencia concluyente: el límite son la representación y los datos |

### Resultados del modelo final

| | Test interno | Test externo de bullying |
|---|---|---|
| F1 clase ofensiva | **0.742** | **0.792** |
| Precisión / Recall | 0.651 / 0.864 | 0.700 / 0.913 |

Sesgo por términos de identidad: 19/20 · Casos especiales (símbolos, emojis…): 47/53. Análisis de errores: [`docs/resultados.md`](docs/resultados.md).

<img src="docs/experimentos/reg_mlp.png" width="560">

## Datos

| Archivo | Textos | Qué es |
|---|---|---|
| `data/publicos/mex_a3t.csv` | 6 145 | Tuits mexicanos agresivos / no agresivos (MEX-A3T). Se quitaron 14 con español de España |
| `data/complemento_mx.csv` | 527 | Sintético revisado: insultos cortos, clasismo, racismo, exclusión, cumplidos envenenados, negativos difíciles y contrafactuales de identidad |
| `data/casos_especiales.csv` | 206 | Escrituras raras en versión ofensiva **e** inofensiva: leetspeak, censura, letras separadas, emojis, abreviaturas, inglés, arte ASCII y braille |
| `data/propio_mx.csv` | 13+ | **Tu dataset propio** (plantilla; súbelo a Drive y el notebook usa el tuyo). Guía: [`docs/guia_dataset.md`](docs/guia_dataset.md) |
| `data/seed_mx.csv` | 100 | Semilla original por categorías |
| `data/prueba_sesgo.csv`, `data/prueba_especiales.csv` | 20, 53 | Pruebas que **no** se usan para entrenar |
| `data/publicos/homo_mex.csv` | 8 769 | HOMO-MEX (disponible; no se usa en el modelo final) |
| `data/privado/` | — | Tus comentarios de YouTube y etiquetas (**no se sube a git**) |

**Solo LATAM:** `src/ofensivo/variante.py` detecta rasgos inequívocos de España (vosotros, «guay», «gilipollas», «chaval»…). Se aplica al cargar cualquier dataset, y el validador lo marca como error. Licencias y limitaciones: [`docs/datasets.md`](docs/datasets.md).

### Prueba de datasets nuevos (sintético + comentarios de X/Reddit)
[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GordoAbusivo/Clasificador_Grosero/blob/main/notebooks/Nuevos_datasets.ipynb)

Compara 5 configuraciones × 3 semillas con la misma MLP en conjuntos de prueba fijos. Solo usa etiquetas manuales o puestas por la propia MLP, nunca las de transformers. Además entrena una **segunda MLP** que dice el tipo de ofensa (insulto, amenaza, albur…). Resultado: ningún dataset nuevo supera a la base en texto real (F1 0.753 en 298 comentarios LATAM etiquetados a mano) y el sintético se memoriza. Detalles: [`docs/nuevos_datasets.md`](docs/nuevos_datasets.md).

### Mejorarlo con datos reales de YouTube
Descarga comentarios de **11 regiones de LATAM** con la **API oficial de YouTube** (también solo los que contengan ciertas palabras o modismos), elige los que el modelo no sabe clasificar (**aprendizaje activo**) y abre una **interfaz con botones para etiquetarlos**: [`docs/youtube.md`](docs/youtube.md).

## Estructura

```
notebooks/
  Clasificador_Grosero.ipynb   flujo principal: probar, reentrenar, YouTube, chat
  Comparacion_modelos.ipynb    experimento de 3 fases (modelos, regularización, arquitectura)
src/ofensivo/
  preprocess.py    limpieza: leetspeak, censura (p*ta), letras separadas, arte ASCII (.|., 8==D), braille, emojis, abreviaturas
  variante.py      detector de español de España (filtro LATAM)
  features.py      TF-IDF de palabras + caracteres
  models.py        MLP y CNN (Keras)
  train.py         entrenamiento: MLP, CNN, regresión logística, Naive Bayes, SVM
  experimentos.py  comparación sistemática reanudable (elige por validación)
  evaluate.py      métricas, matriz de confusión, curva PR, umbral, errores
  predict.py       inferencia (texto o CSV)
  app.py           interfaz de chat (Gradio)
  youtube.py       comentarios con la API oficial de YouTube (anonimizados)
  etiquetar.py     aprendizaje activo + interfaz de etiquetado
  validar.py       revisa tu dataset propio: formato, español de España, duplicados, fuga, pares mínimos
  ablacion.py, compare.py, augment.py, datasets.py
models/mlp/        modelo final (4.9 MB)
docs/   data/   tests/
```

## Uso local

```bash
pip install -r requirements.txt
export PYTHONPATH=src                         # Windows PowerShell: $env:PYTHONPATH="src"

python -m ofensivo.predict --modelo models/mlp "eres un inútil" "qué chingón quedó"
python -m ofensivo.predict --modelo models/mlp --csv data/prueba_sesgo.csv
python -m ofensivo.app                        # chat en http://localhost:7860

# Reentrenar con la configuración ganadora
python -m ofensivo.train --modelo mlp --l2 0 --dropout 0 --ocultas 32 --max-palabras 6000 --max-chars 6000 \
    --datos data/publicos/mex_a3t.csv data/seed_mx.csv data/complemento_mx.csv data/casos_especiales.csv data/propio_mx.csv \
    --sobremuestrear complemento_mx=5 seed_mx=5 casos_especiales=5 propio_mx=5 --nombre mlp --test-externo tu_test.csv

# Experimento completo (~1 h en CPU con 3 semillas)
python -m ofensivo.experimentos modelos --semillas 42 13 7
python -m ofensivo.experimentos regularizacion --base auto --semillas 42 13 7
python -m ofensivo.experimentos arquitectura --base auto --semillas 42 13 7

# Dataset propio y YouTube
python -m ofensivo.validar data/propio_mx.csv
export YOUTUBE_API_KEY=...
python -m ofensivo.youtube
python -m ofensivo.etiquetar seleccionar --modelo models/mlp --n 300
python -m ofensivo.etiquetar app

pytest -q
```

Formato de los CSV: `texto,etiqueta[,categoria,palabra]`, con `etiqueta` 1 = ofensivo.

## Citar en el reporte

- Álvarez-Carmona, M. Á. et al. (2018). *Overview of MEX-A3T at IberEval 2018: Authorship and aggressiveness analysis in Mexican Spanish tweets*. CEUR-WS Vol-2150.
- Dixon, L. et al. (2018). *Measuring and Mitigating Unintended Bias in Text Classification*. AIES 2018.
- Gómez-Adorno, H. et al. (2024). *Overview of HOMO-MEX at IberLEF 2024*. Procesamiento del Lenguaje Natural, 73, 393-405 (si usas `homo_mex.csv`).

`complemento_mx.csv` y `casos_especiales.csv` son **sintéticos**, generados con ayuda de IA y revisados; decláralo así en el reporte.
