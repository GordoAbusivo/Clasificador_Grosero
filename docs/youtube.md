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

La corrida por defecto (18 búsquedas × 5 videos × hasta 150 comentarios) gasta **unas 2 000 unidades** y trae miles de comentarios. Si se acaba la cuota, el script lo dice y lo descargado hasta ese momento no se pierde (se acumula entre corridas).

## 3. Descargar

```bash
python -m ofensivo.youtube                                   # temas mexicanos predeterminados
python -m ofensivo.youtube --consultas "roast mexicano" "pelea prepa" --videos 8
python -m ofensivo.youtube --video-ids ID1 ID2               # videos concretos
```

- **Qué guarda:** solo el **texto** del comentario y de sus respuestas (ahí suele estar la pelea), el id del video y la búsqueda. **No guarda nombres ni IDs de usuario.**
- **Anonimización:** las `@menciones` se cambian a `@usuario` y los links a `url`. Se quitan duplicados y comentarios muy cortos o muy largos.
- **Dónde queda:** en `data/privado/youtube_crudo.csv`. `data/privado/` **no se sube a git**; en Colab es un enlace a tu Drive.

Las búsquedas predeterminadas (roasts, futbol, gameplays, outfit checks, rap battles, vlogs de CDMX…) están en `CONSULTAS` dentro de `src/ofensivo/youtube.py`. Elegimos temas donde hay **tanto** insultos como groserías amistosas, para que el dataset tenga negativos difíciles.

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

**Solo LATAM:** los comentarios con rasgos de español de España (vosotros, «guay», «gilipollas»…) se descartan solos al entrenar (`src/ofensivo/variante.py`). Las búsquedas predeterminadas ya están en temas mexicanos, con `regionCode=MX`.

## Privacidad y términos

- Los comentarios son de personas reales: **no los publiquen en el repo ni en el reporte con nombres**. Para el reporte, citen ejemplos parafraseados o sin datos identificables.
- Usen solo la API oficial (no *scrapers* que se salten restricciones) y respeten los [Términos de los Servicios API de YouTube](https://developers.google.com/youtube/terms/api-services-terms-of-service).
- Si el profesor pide entregar el dataset, entreguen `youtube_etiquetado.csv` en privado (Drive), no en GitHub.
