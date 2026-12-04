# Comparación de modelos, regularización y arquitectura

`notebooks/Comparacion_modelos.ipynb` (o `python -m ofensivo.experimentos`) responde tres preguntas con el **mismo split 70/15/15, los mismos datos y las mismas pruebas** para todos. Corre en CPU.

## Metodología

- **Se elige con validación y se reporta con test.** Con el F1 de la clase ofensiva en **validación** (15 %) se elige el modelo y la configuración. El test interno (15 %), el test externo (`textos_test.csv`, 276 mensajes de bullying de otra fuente) y las pruebas de sesgo (20) y casos especiales (53) **solo se reportan**. Si se eligiera con el test, dejaría de medir la generalización.
- **Tres semillas (42, 13, 7):** cada una cambia el split y la inicialización. Se reporta promedio ± desviación. Si dos configuraciones difieren menos que su desviación, **la diferencia no es concluyente**.
- **Brecha train-val:** accuracy de entrenamiento menos la de validación en la época con la que se queda el modelo (la mejor con early stopping, la última sin él). Mide el sobreajuste.
- **Datos:** MEX-A3T (6 145 tuits mexicanos, tras quitar 14 con español de España), `complemento_mx` (527), `casos_especiales` (206), `seed_mx` (100) y `propio_mx` (13); los datasets propios ×5 solo en train.

## Fase 1: ¿qué modelo?

![](experimentos/modelos.png)

| Modelo | F1 val (elige) | F1 test | F1 externo | Sesgo | Especiales | Brecha |
|---|---|---|---|---|---|---|
| SVM lineal | **0.727 ± 0.003** | 0.724 | 0.784 | 100 % | 89 % | — |
| Regresión logística | 0.721 ± 0.008 | 0.726 | **0.800** | 100 % | **91 %** | — |
| **MLP (TF-IDF)** | 0.712 ± 0.023 | **0.731** | 0.794 | 100 % | 85 % | +0.091 |
| Naive Bayes | 0.685 ± 0.006 | 0.694 | 0.775 | 83 % | 84 % | — |
| CNN de carácter | 0.677 ± 0.017 | 0.685 | 0.743 | 90 % | 75 % | +0.051 |

**Lectura:**
- **Los cuatro modelos sobre TF-IDF quedan casi empatados.** SVM, regresión logística y MLP están dentro de la desviación del MLP.
- **Naive Bayes y la CNN de carácter quedan atrás.** La CNN aprende desde cero sus propias representaciones y, con ~7 000 textos, no le alcanza.
- **El MLP es la red neuronal con mejor F1 de validación,** así que es el que pasa a las fases 2 y 3. Tiene la mayor variación entre semillas y la brecha más grande, que es justo lo que la regularización debe atacar.

## Fase 2: ¿qué regularización? (MLP de 32 neuronas)

![](experimentos/reg_mlp.png)

| Configuración | F1 val | F1 externo | Sesgo | Brecha | Época |
|---|---|---|---|---|---|
| **Solo early stopping** | **0.719 ± 0.019** | 0.799 | 100 % | +0.099 | 2 |
| Dropout 0.3 + L2 + ES | 0.713 ± 0.021 | 0.796 | 100 % | +0.090 | 3 |
| L2 + dropout 0.5 + ES | 0.712 ± 0.023 | 0.794 | 100 % | +0.091 | 4 |
| Solo L2 (1e-3) | 0.703 ± 0.024 | 0.749 | 97 % | +0.196 | 40 |
| L2 fuerte (1e-2) + dropout + ES | 0.703 ± 0.019 | 0.794 | 98 % | +0.057 | 17 |
| Solo L1 (1e-4) | 0.702 ± 0.020 | 0.744 | 90 % | +0.167 | 40 |
| Elastic net (L1 + L2) + dropout + ES | 0.695 ± 0.027 | **0.804** | 100 % | **+0.053** | 4 |
| Solo dropout 0.5 | 0.686 ± 0.015 | 0.718 | 83 % | +0.225 | 40 |
| Sin regularización | 0.654 ± 0.013 | 0.664 | 75 % | **+0.260** | 40 |

**Lectura:**
- **Sin regularización, el MLP memoriza.** Con 40 épocas llega a una brecha de +0.26 y el F1 externo cae a 0.66, contra ~0.80 regularizado.
- **Cada técnica sola reduce la brecha:** dropout +0.23, L2 +0.20, L1 +0.17, early stopping +0.10. El early stopping es la que más aporta por sí sola: con TF-IDF, el MLP aprende lo útil en 2–4 épocas y después solo memoriza.
- **Combinar técnicas da la brecha más baja** (elastic net +0.05). Pero el F1 de validación de las tres mejores queda dentro de la desviación: entre "solo ES" y "L2 + dropout + ES" no hay diferencia concluyente.
- **Las pruebas de sesgo y casos especiales** también empeoran sin regularización: 75 % y 77 %.

## Fase 3: ¿qué tamaño de red? (con solo early stopping)

![](experimentos/arq_mlp.png)

| Arquitectura | F1 val | F1 externo | Brecha |
|---|---|---|---|
| **32 neuronas, vocabulario 2× (6 000 + 6 000)** | **0.724 ± 0.006** | 0.784 | +0.113 |
| Sin capa oculta (= regresión logística) | 0.724 ± 0.014 | 0.801 | +0.129 |
| 32 neuronas | 0.719 ± 0.019 | 0.799 | +0.099 |
| 32 neuronas, tanh | 0.719 ± 0.016 | 0.794 | +0.103 |
| 64 neuronas, vocabulario 2× | 0.717 ± 0.015 | 0.796 | +0.030 |
| 2 capas (64, 32) | 0.712 ± 0.017 | 0.792 | +0.024 |
| 16 neuronas | 0.712 ± 0.017 | 0.799 | +0.091 |
| 128 neuronas | 0.711 ± 0.030 | 0.801 | +0.029 |
| 64 neuronas | 0.706 ± 0.019 | 0.804 | +0.026 |

**Lectura:**
- **Ninguna diferencia es concluyente:** las nueve quedan dentro de ~0.02. El tamaño de la red no es el cuello de botella; lo son la representación (bolsa de n-gramas) y los datos.
- **La ganadora tiene la desviación más baja** (±0.006): es la más estable entre semillas.
- **Más neuronas bajan la brecha medida pero no el F1:** con 64 o 128 neuronas el early stopping corta en la época 1.

## Modelo final

`--modelo mlp --l2 0 --dropout 0 --ocultas 32 --max-palabras 6000 --max-chars 6000` (early stopping), con el **umbral que maximiza el F1 en validación** (0.337). Ese criterio dio F1 val 0.723, contra 0.718 con el criterio anterior de recall ≥ 0.85, que bajaba la precisión. Resultados en [`resultados.md`](resultados.md).

## Uso por terminal

```bash
python -m ofensivo.experimentos modelos --semillas 42 13 7 --test-externo tu_test.csv
python -m ofensivo.experimentos regularizacion --base auto --semillas 42 13 7 --test-externo tu_test.csv
python -m ofensivo.experimentos arquitectura --base auto --semillas 42 13 7 --test-externo tu_test.csv
python -m ofensivo.experimentos tabla
```

Las tablas y gráficas de esta página se copiaron de `reports/experimentos/` a `docs/experimentos/`.
