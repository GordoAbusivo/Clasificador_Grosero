# Guía para construir el dataset propio

El profesor pidió español de México y sugirió crear el dataset propio. La calidad de los datos pesa más que la arquitectura.

## 0. Variante: solo español latinoamericano

Requisito de la práctica: **cero español de España**, pero **sí de toda LATAM**. Escriban como se escribe en México, Argentina, Colombia, Chile, Perú, Venezuela, Centroamérica, el Caribe… (ustedes, no vosotros; "chido", "bacán" o "chévere", no "guay"). El validador marca ❌ cualquier texto con rasgos peninsulares, y al entrenar se eliminan automáticamente de todas las fuentes (`src/ofensivo/variante.py`). En MEX-A3T eso quitó 14 de 6 159 tuits.

## 1. Definir "ofensivo" antes de etiquetar

Escriban una guía de una página y úsenla todos. Propuesta:

- **Ofensivo (1)**: texto dirigido a una persona o grupo para humillar, excluir, amenazar, acosar o discriminar (por clase, aspecto, origen, género…). Puede no tener ninguna grosería.
- **No ofensivo (0)**: todo lo demás, **incluidas groserías** sin víctima (hipérbole, desahogo, autocrítica, halago coloquial, conversación *sobre* el bullying).

**Mensajes de una sola palabra:** un insulto suelto mandado a alguien ("pendejo", "idiota") cuenta como ofensivo, porque en un chat va dirigido a quien lo recibe. Una interjección suelta ("no mames", "a la verga", "puta madre") no lo es.

**Quejas sin víctima:** insultar a una institución, un equipo, un animal o un objeto ("pinche gobierno ratero", "chingue a su madre el América", "pinche perro escandaloso") o desahogarse contra alguien ausente sin buscar humillarlo cuenta como **no ofensivo**: no hay una persona a la que se esté acosando. (MEX-A3T sí los etiqueta como agresivos; para un detector de bullying usamos esta regla.)

**Exclusión organizada:** pedirle al grupo que excluya a alguien ("hagan un chat sin él", "díganle que se canceló") **es ofensivo** aunque no tenga groserías ni se le hable a la víctima.

Categorías (columna `categoria`): `groseria_dirigida`, `clasismo`, `racismo`, `misoginia_acoso`, `apariencia`, `exclusion`, `amenaza`, `sarcasmo_hostil`, `neutro`, `groseria_no_ofensiva`.

Etiqueten una muestra de 100 textos entre dos personas y calculen Cohen's κ (`sklearn.metrics.cohen_kappa_score`). Si κ < 0.6, la guía es ambigua. Ese número lo puedes poner en el reporte.

## 2. Fuentes (de más a menos recomendable)

| Fuente | Ventajas | Cuidado |
|---|---|---|
| Escritura propia del equipo | Español de ustedes, control total | Sesgo a "su" forma de hablar; varíen autores. |
| Generación con un LLM **+ revisión humana** | Rápido, escala | Ver abajo. |
| Comentarios públicos copiados a mano (anonimizados) | Realismo | Quitar usuarios, nombres y links; no subirlos al repo. |
| Scraping / APIs | Volumen | X exige API de pago, Reddit pide aprobación, Meta lo bloquea; además hay términos de uso y privacidad. Si lo hacen, guarden en `data/raw/` (ya ignorado por git). |
| Datasets públicos | Gratis | Casi todos son de España o en inglés; úsenlos solo como apoyo, citando la fuente. |

### Sobre las "groserías ñoñas" del LLM

El riesgo que menciona el profesor es real: un LLM suele producir insultos genéricos y pulcros que nadie escribe. Para mitigarlo:

1. Dale 15–20 ejemplos **reales** del equipo como *few-shot* y pide variedad de registro (mensaje de WhatsApp, comentario de TikTok, chat de videojuego).
2. Pide **pares mínimos**: la misma grosería en un caso ofensivo y en otro no.
3. Pide ofensas **sin groserías** (clasismo, sarcasmo) en proporción alta.
4. Revisen a mano y borren lo que "suene a robot". Descarten el 20–30 %.
5. **Nunca midan solo sobre datos sintéticos**: armen un conjunto de prueba aparte (≥150–200 textos) escrito o recolectado a mano y úsenlo con `--test-externo`.

## 3. Cómo evitar resultados inflados

- Deduplicar antes de dividir (el código lo hace).
- **Dividir primero, aumentar después**, solo en train (`--augment`).
- No repetir una misma frase cientos de veces para "reforzar" un patrón: aparece en train **y** en test y la métrica sube sin que el modelo aprenda nada.
- Evitar que plantillas casi idénticas (misma frase con otro nombre) queden en ambos lados.
- Equilibrio de clases razonable; si no, usar pesos de clase (el código ya los calcula).

## 4. Símbolos, emoticones y leetspeak

- `p*ta`, `ch#ngada` → se resuelven contra `data/lexicon_groserias_mx.txt` (amplíenlo).
- `p3nd3j0`, `idio7a` → reversión de leet.
- `🤡`, `🖕`, `💩`, `🐷` → tokens `emoji_*` (editar `EMOJI_MAP` en `preprocess.py`). Borrarlos pierde señal; un 🤡 tras una frase cambia el sentido.
- Un diccionario de emoticones con groserías sirve como **característica adicional**, no como reemplazo del clasificador.

## 5. El complemento incluido

`data/complemento_mx.csv` (527 textos, escritos a mano por el equipo con ayuda de IA y **sintéticos**) cubre lo que MEX-A3T no tiene: insultos cortos directos, clasismo, exclusión, sarcasmo, apariencia y amenazas, junto con negativos difíciles con las mismas palabras (autocrítica, desahogo, groserías entre amigos y conversaciones *sobre* el bullying). Se usa así:

```bash
--datos data/publicos/mex_a3t.csv data/seed_mx.csv data/complemento_mx.csv --sobremuestrear complemento_mx=5 seed_mx=5
```

### Sesgo por términos de identidad

Con solo MEX-A3T, el modelo marcaba como ofensivo "negro" (98 %), "tu piel es blanca" (95 %) o "abuelita" (63 %): en los datos esas palabras aparecían casi siempre dentro de insultos y el modelo aprendió que la palabra **misma** ofende (*identity term bias*, Dixon et al., 2018). El complemento incluye **contrafactuales**: las mismas palabras en uso neutral ("mi gato es negro", "voy con mi abuelita", "mi amigo es gay") y en uso ofensivo dirigido ("pinche negro, regrésate…"). `data/prueba_sesgo.csv` (20 frases que no están en el entrenamiento) mide este sesgo:

```bash
python -m ofensivo.predict --modelo models/mlp --csv data/prueba_sesgo.csv
```

Con el MLP, el F1 en un test externo de bullying (276 textos de otra fuente) subió de 0.60 a 0.78. Revísenlo y amplíenlo con frases reales.

## 6. Tamaño razonable

`data/seed_mx.csv` (100 textos) es solo una **semilla de ejemplo** para que el código corra. Con 100 ejemplos las métricas son ruido (el test tiene 15 filas). Apunten a ≥2 000 textos por clase para el binario y ≥150 por categoría si quieren clasificar categorías.

## 7. Control de casi-duplicados con el test externo

Antes de agregar frases al complemento se mide su similitud (Jaccard de palabras) contra el test externo y se quitan las que pasan de 0.5. En la tercera ronda eso eliminó 6 frases (p. ej. "pinche lluvia, me arruinó los tenis" vs. "Pinche lluvia me arruinó los tenis nuevos alv."), 4 de ellas de rondas anteriores: los resultados externos de v2 y v3 pudieron estar ligeramente inflados por esos casos.

## 8. Casos especiales: símbolos, emojis, leetspeak, abreviaturas

`data/casos_especiales.csv` (208 textos, 110 ofensivos) cubre las formas "raras" de escribir. **Cada forma aparece en las dos clases**, para que el modelo aprenda que el símbolo no es la ofensa:

| Forma | Ofensivo | No ofensivo |
|---|---|---|
| Leetspeak | "eres un p3nd3j0" | "soy un p3nd3j0, olvidé la tarea xd" |
| Censura con símbolos | "ch!nga tu madre" | "ch!ngue a su madre el tráfico" |
| Letras separadas | "c a l l a t e  p e n d e j o" | — (el preprocesamiento las une) |
| Alargamientos y mayúsculas | "CÁLLATE YA GORDAAA" | "NO MAMEEEES qué golazo" |
| Abreviaturas | "ctm wey", "hdp", "stfu gorda" | "ptm se me olvidó", "tqm amiga", "nmms qué buen gol" |
| Emojis | "mírate 🐷🐷", "🐒 regrésate a la selva" | "🐷🐷 qué bonitos cerditos en la granja", "compré 🍆 para la cena" |
| Inglés mezclado | "fuck you pendejo", "eres un loser" | "oh shit, se me cayó el café" |
| Arte ASCII | ".\|. para ti", "8==D chúpalo" | — |
| Emoticones | — | ":)", "uwu gracias", "¯\\_(ツ)_/¯" |

**Dibujo obsceno ≠ palabra anatómica.** `8==D`, `C==8` y `(.)(.)` se traducen a la marca `dibujo_obsceno` (no a "pene"/"senos") y se etiquetan **ofensivos aunque vayan solos**: un dibujo así no tiene uso biológico, y mandarlo sin que te lo pidan es acoso sexual (igual que `.|.`). La palabra "pene" o "senos" se deja tal cual y depende del contexto: biología, salud o educación sexual = no ofensivo; dirigida a alguien para acosar = ofensivo.

**Arte braille** (`⣿⣿⠛⠄…`): dibujos hechos con caracteres braille de Unicode. Un clasificador de texto **no puede saber qué representa el dibujo** (puede ser un meme inocente o algo obsceno), así que el preprocesamiento cambia cada bloque de 10 o más caracteres braille por la marca `arte_braille` y el modelo clasifica el texto que lo acompaña. El dibujo solo se etiqueta **no ofensivo**; con un insulto al lado, **ofensivo**. El chat y `predict` agregan el aviso *"requiere revisión humana"* siempre que hay arte braille. Es una limitación conocida: detectar el contenido del dibujo requeriría convertirlo en imagen y usar un modelo de visión.

**`data/prueba_especiales.csv`** (53 frases, 26 ofensivas) tiene las mismas formas con frases **distintas** (similitud máxima de palabras ≤ 0.58 con cualquier texto de entrenamiento). Mide si el modelo generaliza a escrituras raras nuevas y **no se usa para entrenar**.

Preprocesamiento relacionado (`src/ofensivo/preprocess.py`): une letras separadas (`p e n d e j o`, `p.e.n.d.e.j.o`), revierte leetspeak (incluida la `@` final: `ch1ng@` → `chinga`), decodifica la censura con el léxico y traduce el arte ASCII. Cada emoji se convierte en un token con su nombre Unicode (🐄 → `emoji_cow`, 🍆 → `emoji_aubergine`), así el MLP los ve todos y aprende de los ejemplos cuáles pesan.

**Límite del MLP:** trabaja con una bolsa de palabras y n-gramas (TF-IDF), así que el contexto lo ve solo a través de las palabras vecinas: "tu jefa 🐷" y "el 🐷 de peluche" se distinguen por "tu jefa" vs. "de peluche", no por entender la frase. Por eso los **pares mínimos** (la misma palabra o emoji en uso ofensivo y en uso inocente) son tan importantes en el dataset.

## 9. Cómo hacer tu propio dataset (`data/propio_mx.csv`)

Este es el dataset que más vale en el reporte: lo escriben ustedes, en su español, sin IA.

### Formato

| texto | etiqueta | categoria | palabra |
|---|---|---|---|
| ya deja de tragar, rascacazuelas | 1 | insulto_directo | rascacazuelas |
| mi abuela le decía rascacazuelas a mi tío porque siempre repetía plato | 0 | metalinguistico | rascacazuelas |

- **`etiqueta`:** 1 = ofensivo, 0 = no ofensivo. Es obligatoria.
- **`categoria`:** opcional (lista en la sección 1). Sirve para el análisis de errores del reporte.
- **`palabra`:** opcional, la palabra "difícil" de la frase. El validador la usa para revisar que tenga ejemplos de las dos clases.

### Lo más fácil: Google Sheets

1. Crea una hoja con esas 4 columnas y compártela con tu equipo.
2. Cada quien escribe sus frases. Usen la plantilla del repo como ejemplo (`data/propio_mx.csv`).
3. **Archivo → Descargar → Valores separados por comas (.csv)**. Sheets pone las comillas solo; si lo escriben a mano en un `.csv` y el texto tiene comas, va entre comillas: `"ya deja de tragar, rascacazuelas",1,,`.
4. Sube el archivo a tu Drive como `Mi unidad/Clasificador_Grosero/propio_mx.csv`. El notebook lo toma de ahí, lo valida y entrena con él (×5).

### Las 6 reglas que más importan

1. **Pares mínimos.** Por cada palabra difícil, al menos una frase ofensiva y una no ofensiva. Con "rascacazuelas": un insulto dirigido ("ya deja de tragar, rascacazuelas"), una que habla de la palabra ("mi abuela decía rascacazuelas…") y autocrítica ("hoy fui un rascacazuelas en la boda"). Si una palabra solo aparece en una clase, el modelo aprende que **la palabra** decide, como pasó con "negro" y "mafia de gatitos".
2. **Frases completas, no listas de palabras.** El modelo aprende de contexto. Una lista de insultos sirve como punto de partida para escribir frases, no para entrenar.
3. **Varíen la estructura.** "eres un X" ×50 cambiando la palabra enseña la plantilla, no el significado. Mezclen mensajes de WhatsApp, comentarios de TikTok, chat de videojuego, frases largas y cortas, con y sin faltas.
4. **Escriban como en el chat real**: sin acentos, con "wey", "xd", emojis, abreviaturas. Es lo que verá el modelo.
5. **Varios autores.** Cada persona escribe distinto; si lo escribe una sola, el modelo aprende su estilo.
6. **No copien las pruebas.** Si escriben frases para corregir un error que vieron en el chat, escriban una frase **distinta** de la que probaron. El validador avisa (❌ fuga) si algo se parece demasiado a `prueba_sesgo.csv`, `prueba_especiales.csv` o al test externo.

### De dónde sacar palabras difíciles

- **Insultos poco comunes o regionales:** *Diccionario de mexicanismos* (Academia Mexicana de la Lengua) y *Diccionario del español de México* (El Colegio de México), que marcan los usos despectivos. También pregunten a familiares de otras regiones o generaciones.
- **Palabras inocentes que el modelo marca mal:** pruébenlas en el chat. Ya salieron "bonachón", "mafia de gatitos" y "tus problemas no son mis problemas".
- **Casos especiales:** símbolos, emojis y leetspeak, sección 8.

### Validar antes de entrenar

```bash
python -m ofensivo.validar data/propio_mx.csv --test-externo tu_test.csv
python -m ofensivo.validar data/propio_mx.csv --corregir     # quita vacíos y duplicados exactos
```

Revisa formato (comas sin comillas, etiquetas que no son 0/1, vacíos), duplicados y etiquetas contradictorias, **fuga** hacia las pruebas, pares mínimos por `palabra`, balance de clases y frases repetitivas. En el notebook corre solo antes de entrenar, y se detiene si hay ❌ errores.

### Cuánto escribir

| Meta | Frases |
|---|---|
| Mínimo útil | 150–200 (≈50 % ofensivas) |
| Bueno | 500+ |
| Test final del equipo (aparte, **nunca** para entrenar) | 50–100, escritas sin ver los errores del modelo |

## 10. Variedad de toda LATAM: modismos y pares por país

Un dataset solo mexicano aprende que "boludo" o "weón" son palabras raras y las adivina. Para que no se sesgue, cada país necesita sus groserías **en las dos clases**: muchas son insulto en un contexto y trato de cariño entre amigos en otro.

| País | Palabra | No ofensivo (entre amigos / desahogo) | Ofensivo (dirigido a humillar) |
|---|---|---|---|
| Argentina, Uruguay | boludo | "boludo, ¿venís al asado?" | "sos un boludo, nadie te soporta" |
| Chile | weón / culiao | "weón, qué bacán el carrete" | "cállate weón culiao, das asco" |
| Perú | huevón / causa | "huevón, ya llegué, causa" | "eres un huevón inútil, lárgate" |
| Colombia | marica / gonorrea | "marica, ¿vamos por unas polas?" | "esa gonorrea no sirve para nada" |
| Venezuela | mamagüevo / chamo | "chamo, qué arrecho ese gol" | "mamagüevo, nadie te invitó" |
| México | pendejo / güey | "güey, qué pendejo, se me olvidó" | "eres un pendejo, cállate ya" |
| Centroamérica, Caribe | cerote / mamao | "qué onda, cerote" | "pinche cerote, vete de aquí" |

**Modismos y dichos** ("se bajó como gorda en tobogán", "ni que fuera monedita de oro"): la regla es la misma que para las groserías. Si **no van dirigidos a alguien** para humillarlo, son **no ofensivos** aunque tengan palabras fuertes; si se usan **contra alguien** ("tú te bajas como gorda en tobogán" en tono de burla por su peso), son ofensivos. Lo importante es que el equipo decida la regla una vez y la aplique igual en todos los casos dudosos.

**Cómo juntarlos sin inventarlos:**
1. `python -m ofensivo.youtube --paises AR --terminos "boludo"`: comentarios reales con esa palabra, en sus dos usos.
2. Etiquetarlos con `python -m ofensivo.etiquetar app` (sección 5 de `docs/youtube.md`).
3. Completar a mano los pares que falten en `propio_mx.csv`, con la columna `palabra` llena para que el validador revise que cada una tenga las dos clases.
4. Revisar el balance por país en el notebook (`youtube_crudo.csv` tiene la columna `pais`): que no sea 90 % México.
