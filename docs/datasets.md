# Datasets de español de México

## Descarga

```bash
python -m ofensivo.datasets descargar   # regenera data/publicos/ desde las fuentes
python -m ofensivo.datasets info
```

Los CSV ya vienen en `data/publicos/` (copias de distribuciones públicas en GitHub), así que no necesitas descargarlos. Cada dataset tiene sus propios términos: úsalos solo con fines académicos y **cítalos en el reporte**.

Todos se convierten a `texto,etiqueta,categoria,fuente` (etiqueta 1 = ofensivo).

## Incluidos en el descargador

| Nombre | Qué es | Textos | Ofensivos | Etiqueta 1 | Cita |
|---|---|---|---|---|---|
| `mex_a3t` | Tuits mexicanos, tarea de agresividad de MEX-A3T (IberEval/IberLEF) | 6 145 | 2 195 | agresivo | Álvarez-Carmona et al. (2018), *Overview of MEX-A3T at IberEval 2018*, CEUR-WS Vol-2150 |
| `homo_mex` | Tuits mexicanos sobre la comunidad LGBT+, track 1 de HOMO-MEX 2024 | 8 769 | 1 071 | LGBT+fóbico | Gómez-Adorno et al. (2024), *Overview of HOMO-MEX at IberLEF 2024*, Procesamiento del Lenguaje Natural 73: 393-405 |

**Fuentes de las copias:** las distribuciones oficiales piden registro en la competencia. El descargador usa copias que publicaron participantes en GitHub: [IvonneMont/UDA_text_Mex-a3t](https://github.com/IvonneMont/UDA_text_Mex-a3t), con los splits de train y val de MEX-A3T, y [MysticShadow427/homo-mex-2024](https://github.com/MysticShadow427/homo-mex-2024), con el track 1 de train. El split de dev de HOMO-MEX ya está contenido en el de train, por eso no se descarga.

### Lo que aporta cada uno

- **MEX-A3T:** groserías, insultos y amenazas reales, con muchos **negativos difíciles** ("estoy hasta la verga de…", etiquetado 0).
- **HOMO-MEX:** las clases `NP` y `NR` son tuits que **mencionan** "gay", "lesbiana", etc. **sin odio**. Enseñan al modelo que la palabra sola no es la ofensa.

### Limitaciones (para el reporte)

- **Agresividad no es bullying:** MEX-A3T etiqueta *agresividad* en general, que no es lo mismo que *bullying* (exclusión, sarcasmo, burlas de apariencia o de clase). Por eso un modelo entrenado solo con MEX-A3T baja en un test de bullying.
- **Un solo tema:** HOMO-MEX cubre un solo eje de discriminación.
- **Clasismo:** ninguno de los dos cubre bien el clasismo. Esa parte tiene que venir del dataset propio.
- **Etiquetas incompatibles por categoría:** las etiquetas de categoría de las fuentes no coinciden entre sí (`agresividad` vs `homofobia` vs las categorías del dataset propio). Para `--tarea categoria`, usa solo tu dataset propio o unifica las categorías antes.

## Combinar fuentes

```bash
python -m ofensivo.train --datos data/publicos/mex_a3t.csv data/publicos/homo_mex.csv data/propio.csv --modelo mlp \
    --test-externo data/test_externo.csv
```

Se concatenan, se quitan duplicados y se imprime cuántos textos aporta cada fuente. Si los mezclas, compara siempre contra el **mismo** test externo: el test interno cambia con cada mezcla y no es comparable.

## No incluidos (y por qué)

| Dataset | Motivo |
|---|---|
| DIMEMEX 2025 (memes de Facebook de México, con subcategoría de **clasismo**) | Son imágenes y el acceso es por registro en IberLEF. Útil si el profesor acepta multimodal. |
| HOMO-MEX, repositorio oficial ([juanmvsa/HOMO-MEX](https://github.com/juanmvsa/HOMO-MEX)) | Solo publica los IDs de los tuits (hay que "hidratarlos" con la API de X, que es de pago). |
| Díaz-Torres et al. (2020), *Defining Linguistic Criteria to build a Mexican Spanish Dataset*, TRAC | No es para entrenar, pero sus criterios sirven para justificar tu guía de etiquetado. |
