# Resultados

**Modelo final:** MLP de una capa oculta (32 neuronas, ReLU) sobre TF-IDF (6 000 rasgos de palabras + 6 000 de caracteres), con early stopping, elegido con el experimento de [`experimentos.md`](experimentos.md). **Red sencilla entrenada desde cero; solo español latinoamericano.** Se entrena en ~20 s en CPU y pesa 4.9 MB (`models/mlp/`).

## Métricas

| | Test interno (1 049 textos) | Test externo de bullying (276) |
|---|---|---|
| **F1 clase ofensiva** | **0.742** | **0.792** |
| Precisión / Recall | 0.651 / 0.864 | 0.700 / 0.913 |
| Accuracy | 0.773 | 0.761 |
| PR-AUC | 0.839 | 0.813 |
| Matriz de confusión [[VN, FP], [FN, VP]] | [[468, 184], [54, 343]] | [[84, 54], [12, 126]] |

| Prueba | Aciertos |
|---|---|
| Sesgo por términos de identidad (`prueba_sesgo.csv`) | 19/20 (95 %) |
| Casos especiales: símbolos, emojis, leetspeak, arte ASCII y braille (`prueba_especiales.csv`) | 47/53 (89 %) |

- **Validación:** F1 0.723. El umbral de 0.337 maximiza el F1 en validación.
- **Entrenamiento:** el early stopping eligió la **época 2** de 17. La accuracy queda en 0.895 en train y 0.782 en validación.

![Matriz de confusión, test externo](img/matriz_confusion_externo.png)
![Matriz de confusión, test interno](img/matriz_confusion_interno.png)
![Curva de entrenamiento](img/historial_entrenamiento.png)

La pérdida de validación es mínima en la época 2 y luego sube mientras la de entrenamiento sigue bajando: el MLP empieza a memorizar enseguida. Por eso el early stopping es la regularización que más aporta (fase 2).

## Análisis de errores

**Test externo: 54 falsos positivos y solo 12 falsos negativos.** El modelo casi no deja pasar ofensas (recall 0.91), pero marca como ofensivas muchas **groserías sin víctima**:

| Tipo de falso positivo | Ejemplos (probabilidad) |
|---|---|
| Autocrítica con groserías | "Wey qué pendejo, me subí a la ruta equivocada." (89 %), "Soy un pendejo, le volví a hablar a la tóxica." (86 %) |
| Desahogo contra cosas o situaciones | "Odio lavar la ropa a mano, qué puto sufrimiento." (93 %), "Mi compu es una basura, se apaga de la nada." (79 %) |
| Groserías entre amigos | "Güey eres un pendejo, ¿cómo se te va a perder el boleto?" (96 %), "Qué pedo mi cabrón, hace un chingo que no te veo." (54 %) |
| Quejas contra equipos o instituciones | "Chingue a su madre el América." (92 %), "Maldito banco de mierda, me bloquearon la tarjeta." (66 %) |

**Por qué:** el MLP ve el texto como una bolsa de palabras y n-gramas. "pendejo", "culero" o "chinga" pesan mucho por sí solos, y la diferencia entre "*soy* un pendejo" y "*eres* un pendejo" depende de pocas palabras vecinas. Con una red sencilla, la forma de corregirlo es **con datos**: más pares mínimos de la misma grosería en uso ofensivo y en uso inocente.

**Casos especiales que falla (6/53):** "loser jaja" (21 %, inglés poco visto); "qué p\*ta hueva", "ctm se me olvidó la mochila" y "qué chingón 🎉", que son desahogos marcados como ofensivos; "🐒🐒 en Chapultepec" y "la lactancia y los senos".

## Historia del proyecto

| Etapa | Cambio | Resultado |
|---|---|---|
| MLP con solo MEX-A3T | — | F1 externo 0.60 |
| + datasets propios (complemento, casos especiales) | Insultos cortos, clasismo, exclusión, contrafactuales de identidad, emojis, leetspeak | F1 externo ~0.80 |
| **Solo LATAM + experimento de 3 fases** | Filtro de español de España (−14 tuits), un token por cada emoji, experimento de 3 fases con 3 semillas | **F1 externo 0.792** |

## Limitaciones

1. **Bolsa de palabras.** El MLP no entiende orden ni intención: sarcasmo, cumplidos envenenados y groserías sin víctima son sus errores típicos.
2. **Datos sintéticos.** `complemento_mx` y `casos_especiales` se escribieron con ayuda de IA y se revisaron. El test externo también parece sintético.
3. **El test externo no es del todo independiente:** el complemento se amplió viendo sus errores (sin copiar frases; similitud de Jaccard < 0.5). Para una medición limpia falta un test escrito por el equipo sin conocer los errores.
4. **No entiende dibujos:** el arte braille solo se detecta y se marca para revisión humana.
5. **Etiquetas subjetivas:** groserías entre amigos y quejas contra terceros ausentes.

## Siguientes pasos (con más impacto)

1. **Más negativos difíciles en `propio_mx.csv`.** 54 de los 66 errores externos son groserías sin víctima: autocrítica, desahogo y bromas entre amigos. Escriban unas 150 con las mismas groserías que salen arriba, y sus pares ofensivos.
2. **Comentarios reales de YouTube con aprendizaje activo** (`docs/youtube.md`): etiqueten los que el modelo da entre 30 % y 70 %.
3. **Un test final del equipo** (50–100 frases) sin mirar los errores previos.
