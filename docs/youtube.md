# Datos reales de YouTube + etiquetado con aprendizaje activo

El modelo ya acierta los casos obvios. Lo que más lo mejora son **comentarios reales donde duda**, etiquetados por personas. El flujo:

```
YouTube (API oficial) → comentarios crudos → el modelo puntúa todo → eliges ~300 dudosos → los etiquetas con botones → reentrenas
```

Todo está en el notebook (`notebooks/Clasificador_Grosero.ipynb`, pasos 9 y 10). Abajo explico cada parte.

## 1. Conseguir la API key (gratis, ~5 minutos)

1. Entra a <https://console.cloud.google.com/> con tu cuenta de Google.
2. Arriba, **Seleccionar proyecto → Proyecto nuevo**, ponle un nombre (p. ej. `clasificador-grosero`) y créalo.
3. Menú ☰ → **APIs y servicios → Biblioteca**, busca **YouTube Data API v3** y da clic en **Habilitar**.
4. **APIs y servicios → Credenciales → Crear credenciales → Clave de API**. Copia la llave.
5. (Recomendado) En la llave, **Restringir clave → Restricciones de API → YouTube Data API v3**.

No pide tarjeta. **No subas la llave a GitHub ni la pegues en el notebook**: en Colab guárdala en 🔑 **Secretos** (barra izquierda) con el nombre `YOUTUBE_API_KEY` y activa el acceso del notebook.

## 2. Cuota

La cuota gratuita es de **10 000 unidades al día** y se renueva a medianoche, hora del Pacífico.

| Llamada | Costo |
|---|---|
| Buscar videos (`search.list`) | 100 |
| Página de 100 comentarios (`commentThreads.list`) | 1 |

La corrida por defecto (37 búsquedas en 11 regiones × 4 videos × hasta 150 comentarios) gasta **unas 4 000 unidades** y trae miles de comentarios. Si se acaba la cuota, el script lo dice y lo descargado hasta ese momento no se pierde (se acumula entre corridas).

## 3. Descargar (toda LATAM)

```bash
python -m ofensivo.youtube                                      # las 11 regiones
python -m ofensivo.youtube --paises AR CL --videos 6            # solo algunas
python -m ofensivo.youtube --paises CL --terminos "weón" "culiao"   # solo comentarios con esas palabras
python -m ofensivo.youtube --consultas "roast peruano" --paises PE  # búsquedas propias
python -m ofensivo.youtube --video-ids ID1 ID2                  # videos concretos
```

| Código | Región de YouTube | Búsquedas de ejemplo |
|---|---|---|
| MX | México | roasts, clásico América-Chivas, standup, freestyle |
| AR | Argentina | Boca-River, Gran Hermano, streamers, freestyle |
| CO | Colombia | humor "parce", Nacional-Millonarios, realities |
| CL | Chile | humor "weón", Colo-Colo vs. U de Chile, freestyle |
| PE | Perú | humor "causa", Alianza-Universitario, *Esto es guerra* |
| VE | Venezuela | humor "chamo", reacciones |
| EC | Ecuador | humor "ñaño", Barcelona-Emelec |
| CA | Centroamérica (búsqueda en GT) | humor chapín, catracho, guanaco |
| CARIBE | Caribe (búsqueda en DO) | humor dominicano, puertorriqueño, cubano |
| UY | Uruguay | humor "bo", Peñarol-Nacional |
| BO_PY | Bolivia y Paraguay | humor boliviano y paraguayo |

Las búsquedas están en `PAISES`, dentro de `src/ofensivo/youtube.py`; agreguen las suyas. Se eligieron temas donde hay **tanto** insultos como groserías amistosas, para que el dataset tenga negativos difíciles de cada país.

- **`--terminos`** usa el filtro de búsqueda de comentarios de la propia API (`searchTerms`): trae solo los hilos que contienen esas palabras. Sirve para juntar ejemplos reales de un modismo o insulto concreto, en uso ofensivo **y** en uso inofensivo.
- **Qué se guarda:** solo el **texto** del comentario y de sus respuestas, el id del video, la búsqueda y el país. **No** se guardan nombres ni IDs de usuario; las `@menciones` pasan a `@usuario` y los links a `url`.
- **Solo LATAM:** los comentarios con español de España (que también aparecen en videos latinos) se descartan al descargar.
- **Dónde quedan:** en `data/privado/youtube_crudo.csv`, que **no se sube a git**. En Colab vive en tu Drive.

**¿Y Twitter/X o Reddit?** No se usan. X cobra por su API, y hacer scraping viola sus términos; Reddit cerró su API a nuevos usuarios en 2025 y la aprobación es casi siempre negada. Los clones de GitHub que se saltan esas restricciones violan los términos de esas plataformas y exponen a bloqueos o demandas. YouTube tiene API oficial y gratuita, con comentarios de toda LATAM.

## 4. Elegir qué etiquetar (aprendizaje activo)

```bash
python -m ofensivo.etiquetar seleccionar --modelo models/mlp --n 300
```

El modelo puntúa todos los comentarios y elige:

| Proporción | Qué | Para qué |
|---|---|---|
| 70 % | Los más cercanos al umbral | Donde el modelo duda: son los que más le enseñan (*uncertainty sampling*) |
| 15 % | Los que da por ofensivos con más seguridad | Cazar errores confiados (falsos positivos con 99 %) |
| 15 % | Al azar | Que la muestra no quede sesgada |

Los comentarios que ya etiquetaste no se vuelven a elegir, así que puedes hacer varias rondas.

## 5. Etiquetar

```bash
python -m ofensivo.etiquetar app            # http://localhost:7861   (en Colab: --share)
```

Muestra un comentario a la vez con botones **Ofensivo / No ofensivo / Dudoso / Deshacer** y una categoría opcional. La opinión del modelo está oculta en un desplegable, para no influir en tu decisión. Cada clic se guarda en `data/privado/youtube_etiquetado.csv` (formato `texto,etiqueta,categoria,fuente`). Lo dudoso va a `youtube_dudosos.csv` y no se usa para entrenar.

**Criterio de etiquetado:** el mismo de `docs/guia_dataset.md`. Si etiquetan entre varias personas, primero etiqueten 50 comentarios en común y calculen el acuerdo (Cohen's κ, ver la guía).

## 6. Reentrenar

El notebook agrega `youtube_etiquetado.csv` solo, con `--sobremuestrear youtube=3`. A mano:

```bash
python -m ofensivo.train --modelo mlp \
  --datos data/publicos/mex_a3t.csv data/seed_mx.csv data/complemento_mx.csv data/casos_especiales.csv \
          data/propio_mx.csv data/privado/youtube_etiquetado.csv \
  --sobremuestrear complemento_mx=5 seed_mx=5 casos_especiales=5 propio_mx=5 youtube=3 --nombre mlp
```

Repite el ciclo (descargar → seleccionar → etiquetar → reentrenar) 2 o 3 veces. Cada ronda el modelo duda de cosas distintas.

**Solo LATAM:** los comentarios con rasgos de español de España (vosotros, «guay», «gilipollas»…) se descartan solos al entrenar (`src/ofensivo/variante.py`). Las búsquedas usan la región de cada país (`regionCode`) y temas locales.

## Privacidad y términos

- Los comentarios son de personas reales: **no los publiquen en el repo ni en el reporte con nombres**. Para el reporte, citen ejemplos parafraseados o sin datos identificables.
- Usen solo la API oficial (no *scrapers* que se salten restricciones) y respeten los [Términos de los Servicios API de YouTube](https://developers.google.com/youtube/terms/api-services-terms-of-service).
- Si el profesor pide entregar el dataset, entreguen `youtube_etiquetado.csv` en privado (Drive), no en GitHub.
