# Guía para redactar: análisis exploratorio de los datos (EDA)

## La sección en 30 segundos

Antes de entrenar ningún modelo miraste los datos a fondo y descubriste una trampa: **se podía adivinar si una señal era planeta o falso positivo sin mirar la curva de luz**, solo sabiendo qué columnas del catálogo estaban vacías o de qué telescopio venía. Por eso decidiste que el modelo usaría **solo la curva de luz**. Esa es la decisión más importante del proyecto y esta sección la justifica.

Si el lector solo se queda con una frase, que sea esta: *«un modelo puede sacar buena nota aprendiendo de qué telescopio viene cada estrella, sin entender nada de física; por eso solo uso la curva»*.

## Cómo está organizada la sección

Cada punto de abajo tiene el mismo esquema:

- **Qué hiciste:** lo que hiciste, contado sin jerga.
- **Por qué:** qué problema resolvía.
- **Qué salió:** los números que puedes citar.
- **Para escribirlo:** las preguntas que tu texto debe responder y una frase para arrancar (cámbiala a tu estilo).

---

## 1. De dónde vienen los datos

**Qué hiciste.** Usaste el dataset de Hugging Face *exoplanet-transit-detection*. Cada fila es una **señal**: una estrella más una efeméride (el periodo y el momento en que ocurre el tránsito). Cada señal tiene una de tres etiquetas:
- **planeta** (confirmado o candidato fiable),
- **falso positivo (FP)**: hay una bajada de brillo, pero no es un planeta (p. ej. una binaria eclipsante),
- **sin señal**: no hay tránsito.

Vienen de tres telescopios: Kepler, K2 y TESS.

Toda la exploración se hizo **solo con la parte de entrenamiento** (18 853 estrellas). La validación solo se usó para los «modelos tramposos» del punto 4 y el test no se tocó.

**Por qué.** Si miras el test para tomar decisiones, el test deja de ser una prueba honesta: es como ver el examen antes de estudiar.

**Qué salió.** Kepler domina la muestra y las clases no están equilibradas (ver figura de la muestra).

**Para escribirlo.**
- ¿Qué es una señal y qué significan las tres clases?
- ¿Cuántos datos hay de cada misión y clase? (comenta la figura)
- ¿Por qué solo miraste train?
- Frase para arrancar: *«Los datos proceden del dataset exoplanet-transit-detection, que reúne señales de tres misiones espaciales: Kepler, K2 y TESS. Cada señal…»*

---

## 2. Cómo mediste si una variable sirve para distinguir planetas de FP

**Qué hiciste.** Para cada variable del catálogo (profundidad del tránsito, duración, temperatura de la estrella…) querías saber: *¿esta variable, por sí sola, ayuda a distinguir un planeta de un falso positivo?* Para medirlo usaste el **AUC**.

**El AUC explicado con un ejemplo.** Imagina que coges un planeta al azar y un FP al azar y comparas su profundidad. El AUC responde: *¿en qué porcentaje de esas parejas el planeta tiene el valor más alto?*

Ejemplo de juguete con 3 planetas y 2 FP:

| | Profundidad |
|---|---|
| Planeta A | 5 |
| Planeta B | 8 |
| Planeta C | 2 |
| FP X | 4 |
| FP Y | 9 |

Hay 3 × 2 = 6 parejas planeta–FP. El planeta gana en A>X, B>X → 2 de 6. AUC = 2/6 ≈ 0,33.

Cómo se lee:
- **AUC = 0,5** → la variable no sirve: es como tirar una moneda.
- **AUC cerca de 1** → los planetas casi siempre tienen valores más altos.
- **AUC cerca de 0** → también separa, pero al revés (los FP tienen valores más altos). Lo que importa es **cuánto se aleja de 0,5**.

**¿Y qué pinta «Mann-Whitney»?** Es el nombre del test estadístico clásico que hace exactamente ese recuento de parejas. El AUC es su resultado dividido entre el número de parejas. No hace falta que entres en fórmulas: basta con decir que el AUC «se calcula con el estadístico de Mann-Whitney», y citar el ejemplo.

**Por qué el AUC y no, por ejemplo, la diferencia de medias.**
- No depende de las unidades: puedes comparar una variable en días con otra en grados.
- No le afectan los valores extremos: solo mira quién es mayor, no por cuánto.
- No necesitas elegir un umbral.

**Por qué todo se calculó por misión.** Kepler, K2 y TESS son telescopios distintos (sensibilidad, tipo de estrellas, tiempo de observación). Si los mezclas, puedes ver relaciones que no existen dentro de ninguno de ellos. Esto lo demuestras en el punto 5 (efecto Simpson).

**Para escribirlo.**
- ¿Qué pregunta querías responder para cada variable?
- ¿Qué es el AUC? (usa el ejemplo de las parejas, o uno tuyo)
- ¿Por qué el AUC y no otra cosa?
- ¿Por qué por misión? (anuncia que lo verás en el punto 5)
- Frase para arrancar: *«Para saber si una variable ayuda por sí sola a distinguir planetas de falsos positivos, utilicé el AUC. La idea es sencilla: si tomo al azar un planeta y un falso positivo…»*

---

## 3. Problemas de calidad que encontraste

**Qué hiciste.** Buscaste valores imposibles o raros en los datos.

**Qué salió** (de menos a más grave):
1. **Pocos errores de catálogo:** duraciones ≤ 0 y profundidades > 100 % (una estrella no puede perder más del 100 % de su luz).
2. **28 «planetas» con radio > 100 radios terrestres.** Júpiter mide unos 11, así que es físicamente imposible: o la etiqueta está mal o el radio de la estrella está mal medido. Más adelante se limpian (umbral de 22 radios terrestres, sección 04).
3. **Un artefacto en los bordes de las curvas del dataset:** las curvas ya plegadas que traía el dataset tenían algo raro en los extremos que se llevaba el 67 % de la variación en la PCA (punto 7). No era física, era un defecto del procesado. Desapareció cuando hiciste tu propio plegado.

**Por qué importa.** Un modelo aprende los errores de los datos como si fueran física. Si hay planetas «gigantes» imposibles, el modelo aprende que existen planetas así.

**Para escribirlo.** Para cada problema, tres frases: **qué viste → por qué le afecta al modelo → qué hiciste.**
- Frase para arrancar: *«El primer paso fue comprobar si los datos tenían errores que el modelo pudiera aprender como si fueran ciertos.»*

---

## 4. El hallazgo principal: el atajo de los valores faltantes

*Es el punto más importante de la sección; dale espacio.*

**Qué viste.** Algunas columnas del catálogo están vacías según el telescopio:
- En TESS **siempre** faltan la masa de la estrella, la metalicidad y el ruido.
- En K2 falta el ruido.
- La masa falta más en planetas (59 %) que en FP (23 %).

**Tu sospecha.** Si una columna vacía delata el telescopio, y cada telescopio tiene una proporción distinta de planetas y FP, el modelo podría acertar solo mirando qué columnas faltan, sin entender nada.

**Cómo lo comprobaste.** Entrenaste modelos «tramposos» a los que no les diste ningún valor físico:

| Modelo | Qué ve | Macro-F1 |
|---|---|---|
| Dummy | nada (referencia mínima) | 0,384 |
| Tramposo 1 | solo qué columnas están vacías | 0,687 |
| Tramposo 2 | solo de qué misión viene | 0,687 |

(*Macro-F1*: la media de lo bien que acierta cada clase, dando a todas el mismo peso. «Vetting» = la tarea de separar planeta de FP.)

**Conclusión.** Los dos tramposos sacan **exactamente la misma nota**: los valores faltantes son **la misión disfrazada**. Un modelo que viera el catálogo aprendería «si es de TESS, probablemente es X», no física.

**Consecuencias.**
- El listón real a superar es **0,687**, no 0,384. Un modelo que saque 0,65 parece bueno frente al dummy, pero es peor que adivinar el telescopio.
- Se decide **no usar nada del catálogo: solo la curva de luz**.
- En un telescopio nuevo el patrón de columnas vacías sería otro y el modelo fallaría sin avisar.
- Ojo: incluso solo con la curva, un modelo puede adivinar la misión (figura de fuga de misión). Por eso más tarde se evalúa en misiones que el modelo no ha visto (protocolo LOMO, sección 03).

**Para escribirlo.** Cuéntalo como un mini experimento: **observación → sospecha → prueba → conclusión.**
- Frase para arrancar: *«Al revisar los valores faltantes encontré un patrón llamativo: en TESS faltaban siempre las mismas columnas…»*

---

## 5. Qué variables separan, y el efecto Simpson

**Qué es el efecto Simpson.** Cuando juntas grupos distintos, una relación puede desaparecer o invertirse respecto a lo que pasa dentro de cada grupo.

**El ejemplo: la profundidad del tránsito.**
- Con las tres misiones juntas: AUC 0,50 → parece que no sirve para nada.
- Mirando cada misión por separado sí separa, pero **en sentidos opuestos**: en Kepler y K2 los FP son más profundos (en K2, AUC 0,07); en TESS es al revés (AUC 0,59).
- Al mezclar, los dos efectos se cancelan y parece que no hay nada.

**Otro engaño: la magnitud (brillo de la estrella).** Parece que separa, pero solo porque las estrellas de TESS son más brillantes y TESS tiene otra proporción de clases. Es otra vez la misión disfrazada.

**Variables que se comportan igual en las tres misiones:** relación duración/periodo, forma de la entrada y salida del tránsito, temperatura de la estrella y periodo. Son las que tienen sentido físico y deberían funcionar en cualquier telescopio.

**Para escribirlo.**
- Explica el efecto Simpson con una frase.
- Usa la figura de histogramas: profundidad global (no separa) frente a profundidad por misión (separa al revés).
- Si no tienes explicación física de los signos opuestos, preséntalo como hallazgo y da la consecuencia práctica: **nunca mezclar misiones al analizar**.
- Cierra con las variables estables.
- Frase para arrancar: *«Un resultado sorprendente apareció con la profundidad del tránsito…»*

---

## 6. Reglas físicas clásicas (opcional, pero conecta con la astronomía)

**Qué hiciste.** Probaste las reglas sencillas que usan los astrónomos para descartar falsos positivos, para ver hasta dónde llegan sin ML.

| Regla | Lógica física | Precisión | Comentario |
|---|---|---|---|
| Profundidad > 2 % → FP | una bajada tan grande suele ser una estrella, no un planeta | 0,75 | |
| Radio implícito R★·√δ > 22 R⊕ → FP | un planeta no puede medir más de ~2 Júpiter | 0,86 | |
| Densidad estelar desde el tránsito (Seager y Mallén-Ornelas) | la densidad de la estrella deducida del tránsito debe coincidir con la real | 0,94 | pero solo detecta ~1 de cada 10 FP |
| Forma U frente a V | los eclipses de estrellas tienen forma de V | — | detecta el 36 % de los FP |

(*Precisión*: de los que la regla marca como FP, cuántos lo son de verdad.)

**Patrón a destacar.** Las reglas aciertan mucho **cuando dicen algo**, pero dicen algo en pocos casos. Descartan lo obvio y dejan la mayoría sin resolver → eso justifica usar ML.

**Los tests par/impar y de eclipse secundario.** Son dos tests clásicos (si los tránsitos pares e impares son distintos, o si hay un segundo eclipse más débil, suele ser una binaria). Con las curvas del dataset no funcionaban bien: estaban mal centradas y el ruido «rojo» (variaciones lentas) exageraba los resultados. Con tu propio plegado el secundario se arregló; el par/impar se resolvió más tarde (sección 15, tránsitos individuales).

**Para escribirlo.** Una frase por regla (lógica física + resultado), y cierra con el patrón «precisa pero de poca cobertura».

---

## 7. La forma de la curva y la PCA

**Qué hiciste.** Promediaste las curvas de cada clase para ver su forma típica, y aplicaste una **PCA**: una técnica que resume las curvas en unas pocas «formas básicas» (componentes) que, combinadas, reconstruyen cada curva.

**Qué salió.**
- De media, los FP tienen el fondo más en **V** y los planetas más en **U**.
- Pero ninguna componente de la PCA separa por sí sola (AUC 0,56–0,62, cerca de 0,5).

**Mensaje.** La diferencia existe, pero es **sutil y no lineal**: no se ve con una sola medida ni con una combinación simple. Por eso tiene sentido usar una **red convolucional (CNN)**, que aprende patrones locales (la pendiente de entrada, el fondo en V) estén donde estén en la curva. Esto enlaza con la sección de modelos.

**Para escribirlo.**
- Describe la figura: forma media de cada clase y qué recoge cada componente.
- Explica en una frase qué es la PCA.
- Termina con el puente a la CNN.

---

## 8. Cierre: qué decisiones salen de aquí

Escríbelo como una lista: **decisión → motivo → dónde se aplica.**

| Decisión | Motivo | Se aplica en |
|---|---|---|
| El listón a superar es 0,687 | es lo que saca un modelo que solo adivina la misión | todas las comparaciones de modelos |
| Las métricas siempre por misión | mezclar misiones engaña (Simpson) | secciones 03, 06, 07 |
| Solo la curva como entrada | el catálogo delata la misión | todo el proyecto |
| Quitar los planetas imposibles | el modelo aprendería errores | sección 04 |

Frase de transición a la sección 03: *«Si un modelo puede reconocer la misión incluso desde la curva, la única forma honesta de evaluarlo es probarlo en una misión que no haya visto durante el entrenamiento.»*

---

## Glosario rápido (para ti y para el lector)

- **Señal:** una estrella + un periodo y momento de tránsito candidatos.
- **Falso positivo (FP):** bajada de brillo que no es un planeta.
- **AUC:** probabilidad de que un planeta al azar tenga un valor mayor que un FP al azar. 0,5 = no sirve; cuanto más lejos de 0,5, mejor.
- **Mann-Whitney:** el test estadístico que cuenta esas parejas; de él sale el AUC.
- **Macro-F1:** media del acierto (F1) de cada clase con el mismo peso; no basta con acertar la clase más numerosa.
- **Atajo:** pista que delata la clase sin tener que ver con la física.
- **Efecto Simpson:** una relación que aparece al juntar grupos y desaparece o se invierte dentro de cada grupo.
- **PCA:** resume muchas variables (los puntos de la curva) en unas pocas componentes.
- **Ruido rojo:** ruido con variaciones lentas; hace que los tests estadísticos clásicos exageren.

## Datos clave para citar

18 853 estrellas en train · 28 planetas con radio imposible · atajo de faltantes 0,687 frente a dummy 0,384 · profundidad AUC 0,50 global frente a 0,07 (K2) y 0,59 (TESS) · regla de densidad con precisión 0,94.

## Figuras

**Composición de la muestra** (punto 1):

![Muestra por misión y clase](../docs/figuras/f01_muestra.png)

**Valores faltantes por misión** (punto 4; en TESS faltan columnas enteras):

![Valores faltantes](../results/eda/02_missingness.png)

**Distribución de las variables en planetas y FP** (punto 5; efecto Simpson de la profundidad):

![Histogramas de variables](../results/eda/04_histograms_vetting.png)

**Forma media de las curvas y PCA** (punto 7; U frente a V):

![Formas y PCA](../results/eda/07_curve_shapes_pca.png)

**Cómo se ven las curvas plegadas** (para que el lector entienda qué es una vista local antes de hablar de formas):

![Galería de vistas locales](../docs/figuras/f02_galeria_local.png)

**La misión se adivina desde la curva** (punto 4, enlace con la sección 03):

![Fuga de misión](../docs/figuras/f05_fuga_mision.png)

## Limitaciones que mencionar

- Esta exploración usó las curvas ya plegadas del dataset original; algunas conclusiones (par/impar, secundario) cambiaron con el plegado propio.
- Los resultados de los tests par/impar y secundario con esas curvas no son fiables (mal centradas + ruido rojo).

## Código

`legacy/eda.py` y `legacy/features.py`; la revisión con el plegado propio está en `scripts/checks/recheck_z_features.py`.

## Fuentes

- Dataset: https://huggingface.co/datasets/bingbangboom/exoplanet-transit-detection
- Seager, S. y Mallén-Ornelas, G. (2003), densidad estelar desde el tránsito: https://arxiv.org/abs/astro-ph/0206228
- Mandel, K. y Agol, E. (2002), forma del tránsito: https://arxiv.org/abs/astro-ph/0210099
- Thompson, S. E. et al. (2018), catálogo DR25 de Kepler y Robovetter: https://arxiv.org/abs/1710.06758
