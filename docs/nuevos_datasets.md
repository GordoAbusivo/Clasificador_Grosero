# Prueba de datasets nuevos (sintético + comentarios de redes)

Notebook: [`notebooks/Nuevos_datasets.ipynb`](../notebooks/Nuevos_datasets.ipynb) · Código: [`src/ofensivo/nuevos_datos.py`](../src/ofensivo/nuevos_datos.py)

Modelo en todas las pruebas: **la misma MLP desde cero** (TF-IDF de palabras y caracteres → 32 ReLU → sigmoide, early stopping, umbral elegido en validación). No se usa ningún transformer, modelo preentrenado ni etiqueta puesta por uno.

## Datasets recibidos

| Archivo | Filas | Qué es | Problemas encontrados | Cómo se usó |
|---|---|---|---|---|
| `dataset_ofensivo_mx.csv` | 6 000 | **Sintético**: 8 categorías × 750 (insulto, amenaza, albur, grosería dirigida → ofensivo; grosería amistosa, doble sentido literal, positivo, neutral → no ofensivo) | Hecho con plantillas. **1 704 casi-duplicados** (solo cambian mayúsculas, emojis o letras repetidas). La categoría decide la etiqueta | Quedaron 4 296 únicos. 80 % entrena y 20 % es prueba |
| `comentarios_redes_1.csv` | 61 376 | Comentarios **reales** de X y Reddit (México, Colombia, Chile, Perú, Venezuela, Argentina, Uruguay) | Solo **298** tienen etiqueta **manual**. 55 743 las pusieron **transformers** (pysentimiento/Robertuito, TweetDetox) o LLMs y 3 793 reglas de palabra clave. Trae nombres de usuario | Los 298 manuales son **prueba real**. Se descartan las etiquetas de transformers/LLM. Se quitan usuarios y 83 textos de España |

Todos los conjuntos de prueba se limpiaron de **fuga**, es decir, de textos iguales o casi iguales (Jaccard ≥ 0.6) a los de entrenamiento.

## Configuraciones

- **A** Base: datos actuales (MEX-A3T 85 % + seed + complemento + casos especiales + propio).
- **B** A + sintético.
- **C** A + redes etiquetadas con **reglas de léxico**: ofensivo si una regla encontró un insulto (3 667); no ofensivo si no trae ninguna palabra del léxico (7 334).
- **D** A + redes **autoetiquetadas por nuestra MLP** (autoentrenamiento). Una MLP maestra (B) etiqueta los 58 240 comentarios y solo se usan los muy seguros (p ≥ 0.9 o ≤ 0.1), unos 2 300–3 100 ofensivos y el doble de no ofensivos.
- **E** A + sintético + autoetiquetadas.

## Resultados (F1 clase ofensiva, media ± desv. de 3 semillas)

| Config | MEX-A3T (922) | Redes manual (298) | Externo (276) | Sintético (844) | **Promedio real** | Sesgo | Especiales | Brecha |
|---|---|---|---|---|---|---|---|---|
| **A Base** | **0.692 ± 0.004** | **0.753 ± 0.003** | 0.815 ± 0.013 | 0.741 | **0.753 ± 0.005** | 0.97 | 0.92 | 0.048 |
| B + sintético | 0.680 ± 0.013 | 0.737 ± 0.004 | 0.802 ± 0.009 | **1.000** | 0.740 ± 0.006 | 0.97 | 0.95 | 0.070 |
| C + reglas de léxico | 0.696 ± 0.013 | 0.647 ± 0.066 | 0.653 ± 0.017 | 0.922 | 0.665 ± 0.028 | 0.98 | 0.93 | 0.056 |
| D + autoetiquetado | 0.694 ± 0.005 | 0.727 ± 0.029 | 0.792 ± 0.009 | 0.872 | 0.738 ± 0.011 | 0.98 | 0.94 | 0.002 |
| E + sintético + autoetiquetado | 0.672 ± 0.015 | 0.723 ± 0.030 | 0.796 ± 0.049 | **1.000** | 0.730 ± 0.031 | 0.97 | 0.94 | 0.032 |

"Promedio real" es la media de MEX-A3T, redes manual y externo: lo que se usa para elegir. Sesgo y especiales son la fracción de aciertos. "Brecha" es accuracy de entrenamiento menos accuracy de validación.

![Comparación](img/comparacion_datasets.png)

## Conclusiones

1. **Ningún dataset nuevo mejora a la base en texto real.** La configuración A sigue siendo la mejor (0.753) y es la más estable entre semillas (± 0.005).
2. **El sintético se memoriza.** Con él, la red saca F1 = 1.000 en la prueba sintética pero baja en las reales (0.740). Las plantillas son demasiado regulares: la red aprende la plantilla y no el fenómeno. Solo mejora un poco los casos especiales (0.92 → 0.95).
3. **Las reglas de léxico empeoran mucho el modelo** (0.665). Al etiquetar "sin palabra del léxico = no ofensivo", le enseñan que las ofensas sin groserías (clasismo, burlas de apariencia) no ofenden: el recall en redes cae a 0.52.
4. **El autoentrenamiento no aporta.** La red solo refuerza lo que ya sabía (los casos con p ≥ 0.9 son los fáciles), así que no aprende nada nuevo. Aun así casi elimina la brecha de sobreajuste (0.002).
5. **El valor real de los datos nuevos es la prueba de 298 comentarios LATAM** etiquetados a mano. Confirma que el modelo generaliza a otros países con F1 ≈ 0.75 sin haberlos visto.

## Errores típicos del modelo A en comentarios reales

- **Falsos positivos:** groserías de celebración o cariño, como "Campeones ctmmm", "VAMOS CTM TE AMO CLUB QUERIDO", "pinche gordo de mierda como lo amo" o "Bien cabrón". En el test externo son desahogos y autocrítica: "Soy un pendejo, le volví a hablar a la tóxica".
- **Falsos negativos:** modismos de otros países ("COJUDO", "weon", "la maraca") y ofensas sin groserías: "mi tía la que limpia tiene una igualita", "cuando la muerta de hambre no esté", "Si yo tuviera tu cara me pondría una bolsa de papel".

**Siguiente paso recomendado:** etiquetar **a mano** unos cientos de comentarios de `redes_textos.csv`, sobre todo los dudosos (p entre 0.3 y 0.7). Así se corrigen justo los dos tipos de error, porque son datos reales, LATAM y difíciles.

## Segunda red: tipo de ofensa

Una segunda MLP desde cero, con la misma arquitectura y salida softmax de 8 clases, entrenada con las categorías del sintético. Saca **0.996 de accuracy** en la prueba sintética. Se usa en cadena: la red 1 decide si es ofensivo y la red 2 dice de qué tipo (insulto, amenaza, albur…). Como aprende de plantillas, en texto real es orientativa. Por ejemplo, "se bajó como gorda en tobogán" lo detecta la red 1, pero la red 2 lo clasifica como "neutral".
