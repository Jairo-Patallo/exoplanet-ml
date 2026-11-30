# Guía para redactar: encontrar el tránsito sin catálogo (BLS)

## La sección en 30 segundos

Hasta aquí, el modelo recibía del catálogo el **periodo y el momento del tránsito** (la efeméride). Pero en un telescopio nuevo, o con la curva de un aficionado, no hay catálogo: hay que encontrar el tránsito en la propia curva. Para eso implementaste **BLS** (*Box Least Squares*). BLS encuentra el periodo correcto en ~2 de cada 3 casos, pero cuando el modelo usa la efeméride de BLS su nota **se hunde de ~0,86 a ~0,50**. El motivo: el ruido, plegado en el mejor pico de BLS, **parece un tránsito**, y el modelo nunca había visto algo así. Conclusión: el modelo pasa a ser un **clasificador de señales ya detectadas**.

Si el lector solo se queda con una frase: *«los datos de entrenamiento deben parecerse a cómo se va a usar el modelo»*.

## Cómo está organizada la sección

Cada punto: **Qué hiciste** · **Por qué** · **Qué salió** · **Para escribirlo**.

---

## 1. Qué es BLS

**Qué hace, en palabras sencillas.**
1. Prueba **miles de periodos** posibles.
2. Para cada uno, pliega la curva y busca una **caída con forma de caja** (un rectángulo: baja, se mantiene, sube).
3. Apunta cómo de bien encaja esa caja. El resultado es el **periodograma**: un gráfico de «calidad del encaje» frente al periodo.
4. El periodo con el **pico más alto** es el candidato.

La **SDE** (*Signal Detection Efficiency*) mide **cuánto sobresale ese pico respecto al resto**. Un pico que sobresale mucho = señal probable; un pico como los demás = ruido.

**Qué hiciste tú.** Lo implementaste con: aplanado de la curva a ciegas (sin saber dónde está el tránsito), búsqueda por bandas de periodo, rejilla gruesa + refinado, y periodograma aplanado.

**Para escribirlo.**
- Usa una figura con un periodograma y la curva plegada en el mejor periodo.
- Frase para arrancar: *«En un telescopio nuevo no existe un catálogo que diga dónde están los tránsitos. Para encontrarlos usé BLS, un algoritmo que…»*

---

## 2. Problemas prácticos que resolviste (opcional)

**Qué pasó.**
- En Kepler, dos trimestres separados por años obligaban a probar **millones de periodos**. Lo resolviste con una rejilla gruesa y luego refinando alrededor del mejor.
- Sin aplanar el periodograma, BLS elegía **siempre el periodo más corto** (los periodos cortos encajan mejor por casualidad).

**Para escribirlo.** Sé breve: preséntalos como problemas reales que aparecen al pasar de la teoría a los datos.

---

## 3. ¿Acierta BLS el periodo?

**Qué salió.**
- Acierta el **65–69 %** en Kepler y TESS.
- Los FP dan más **alias de ½**: BLS encuentra la mitad del periodo real. Pasa con binarias que tienen dos eclipses parecidos: BLS cree que son dos tránsitos del mismo objeto.
- En K2, en los planetas solo el **31 %**: el telescopio tiene artefactos cada ~6 h (corrige su apuntado) que BLS confunde con tránsitos.
- La SDE **sí** distingue señal de ruido (ROC-AUC 0,82–0,87).

**Para escribirlo.** Separa dos preguntas:
1. ¿Encuentra BLS **que hay** una señal? → sí, bastante bien (SDE).
2. ¿Encuentra el **periodo correcto**? → solo en 2 de cada 3.

---

## 4. El golpe

**Qué hiciste.** Cogiste las estrellas de validación, las plegaste con la efeméride de **BLS** en lugar de la del catálogo (también las «sin señal», en su mejor pico) y les pasaste **el mismo modelo**.

**Qué salió.**

Con la efeméride del catálogo, el macro-F1 rondaba **0,86**. Con la de BLS:

| Misión | Macro-F1 con BLS |
|---|---|
| Kepler | 0,50 |
| K2 | 0,45 |
| TESS | 0,44 |

Casi todo el desplome viene de la clase «sin señal»: en Kepler pasa del **97 % al 26 %** de acierto.

**Para escribirlo.**
- Preséntalo como sorpresa: misma red, mismas estrellas; solo cambia de dónde sale la efeméride.
- Una matriz de confusión antes/después lo hace muy visible.

---

## 5. Por qué pasa (la lección de la sección)

**Qué pasaba.**
- **Al entrenar**, los «sin señal» se plegaban con una efeméride **al azar** → curva **plana**. El modelo aprendió: «plano = sin señal».
- **Con BLS**, los «sin señal» se pliegan en **el mejor pico del ruido** → BLS ha buscado justo el sitio donde el ruido más se parece a un tránsito → la curva muestra una **caída débil**. El modelo nunca había visto algo así y lo llama planeta o FP.

**Conclusión.** El 97 % anterior en «sin señal» era **optimista**: el examen era más fácil que la realidad.

**Lección general.** Los datos de entrenamiento deben parecerse a los datos con los que se usará el modelo. En la industria se llama ***train/serve skew*** (diferencia entre entrenamiento y servicio).

**Para escribirlo.**
- Pon lado a lado una curva plana (efeméride al azar) y un pico de ruido de BLS.
- Frase para arrancar: *«La causa está en cómo se construyeron los ejemplos sin señal…»*

---

## 6. Cuando BLS acierta, el modelo funciona

**Qué salió.** Si BLS encuentra el periodo correcto, el modelo acierta los planetas **igual o mejor** (92 % → 96 %).

**Para escribirlo.** Úsalo como prueba de que el problema **no es la red**, sino la entrada.

---

## 7. La decisión: ¿qué es el producto?

**Las opciones.**

| Opción | Qué es | Pros | Contras |
|---|---|---|---|
| **A** | clasificador de señales ya detectadas (otro programa da la efeméride) | funciona bien; es lo que hacen AstroNet y ExoMiner | no busca por sí solo |
| **B** | de principio a fin: reentrenar con efemérides de BLS | sirve sin catálogo | mucho más trabajo; depende de la calidad de BLS |
| **C** | poner un umbral de SDE delante del modelo | sencillo | solo filtra, no arregla los negativos |

**Qué decidiste.** **A**, como AstroNet y ExoMiner.

**Consecuencia.** La clase «sin señal» cambia de significado: ya no es «esta estrella no tiene nada», sino **«la efeméride que me das no corresponde a un tránsito real»**.

**Para escribirlo.** Tabla de opciones + justificación (literatura y alcance del proyecto) + el cambio de significado de «sin señal».

---

## Glosario rápido

- **Efeméride:** periodo, época (momento de un tránsito) y duración.
- **BLS:** algoritmo que busca caídas en forma de caja probando muchos periodos.
- **Periodograma:** calidad del encaje frente al periodo probado.
- **SDE:** cuánto sobresale el mejor pico del periodograma.
- **Alias del periodo:** encontrar ½ o 2 veces el periodo real.
- **Vetting frente a detección:** clasificar una señal ya encontrada frente a encontrarla.
- **Train/serve skew:** diferencia entre los datos de entrenamiento y los de uso real.

## Datos clave para citar

BLS acierta el 65–69 % (Kepler y TESS) · macro-F1 0,86 → 0,50 · «sin señal» 97 % → 26 % · coste ~3,5 s por estrella en TESS y ~15 s en Kepler.

## Figuras

**¿Encuentra BLS el periodo?** (punto 3):

![BLS periodo](../docs/figuras/f28_bls_periodo.png)

**El mismo modelo con catálogo o con BLS** (la figura clave, punto 4):

![BLS frente a catálogo](../docs/figuras/f17_bls.png)

## Limitaciones que mencionar

- Solo se probó con el modelo entrenado con negativos «fáciles»; los negativos difíciles se probaron después (sección 11).
- K2 tiene muy pocas estrellas en val (54).

## Código

`src/exoplanet/bls.py`, `scripts/data/build_bls_views.py` y `scripts/models/eval_bls.py`.

## Fuentes

- Kovács, Zucker y Mazeh (2002), BLS: https://arxiv.org/abs/astro-ph/0206099
- astropy, `BoxLeastSquares`: https://docs.astropy.org/en/stable/timeseries/bls.html
- Vanderburg y Johnson (2014), artefactos de K2: https://arxiv.org/abs/1408.3853
- Dattilo et al. (2019), AstroNet-K2 con un BLS propio: https://arxiv.org/abs/1903.10507
