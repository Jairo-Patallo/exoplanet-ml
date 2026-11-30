# Guía para redactar: intentos de mejorar TESS (fase 6)

## La sección en 30 segundos

TESS era la misión más débil (0,72 en test), así que probaste **tres palancas**:
1. **Varios sectores por estrella** (más datos por estrella) → no dio una mejora detectable, aunque el experimento tenía **poca potencia estadística**.
2. **Más etiquetas** de ExoFOP → se aparcaron porque **creaban un atajo**.
3. **Calibrar las probabilidades** (*temperature scaling*) → **sí funcionó**.

El modelo final se queda igual, añadiendo una temperatura por misión.

Si el lector solo se queda con una frase: *«un resultado negativo también es información, siempre que sepas si el experimento podía detectar el efecto»*.

## Cómo está organizada la sección

Cada punto: **Qué hiciste** · **Por qué** · **Qué salió** · **Para escribirlo**.

---

## 1. Varios sectores por estrella

**Por qué.** En la sección 07 viste que a TESS le falta información por estrella: con 2 sectores mejoraba +0,034.

**El atajo que encontraste primero.** El número de sectores **delata la clase**:

| Clase | Mediana de sectores |
|---|---|
| Planeta | 7 |
| FP | 3 |
| Sin señal | 2 |

Solo sabiendo el número de sectores se separa planeta de FP con **AUC 0,71**. (TESS reobserva lo interesante, así que los planetas acumulan más sectores.) Si entrenas con todos los sectores, el modelo podría aprender «muchos datos → planeta».

**La solución.** Cada pareja (positivo + su «sin señal») con **el mismo número de sectores**: 714 parejas, mediana de 2–3 sectores y 16–24 tránsitos. Reentrenaste con 5 semillas, con el **criterio de éxito fijado antes**.

**Qué salió.** 0,784 → 0,765 (**−0,019**, IC [−0,059, +0,018]). El criterio no se cumple.

**La lectura honesta.**
- Las estrellas que **no** ganan sectores bajan casi igual que las que sí → la diferencia es variación entre entrenamientos, no efecto de los sectores.
- Solo **134 estrellas** ganaban sectores. Con tan pocas, un efecto de +0,03 era **indetectable**: el experimento no tenía **potencia estadística**.
- **Potencia estadística** = la probabilidad de que un experimento detecte un efecto que sí existe. Con muestras pequeñas es baja: «no lo he visto» no significa «no existe».

**Lo correcto (pendiente).** Evaluar el modelo actual con las vistas multisector, **estrella a estrella** (comparando la misma estrella con 1 y con varios sectores), sin reentrenar.

**Para escribirlo.**
- Explica el atajo con la tabla y la cifra de 0,71.
- Explica el emparejamiento como solución.
- Interpreta el resultado con el IC y define potencia estadística en una frase.
- Propón el análisis correcto como trabajo pendiente.

---

## 2. Más etiquetas de ExoFOP

**Qué hiciste.** Revisaste los TOIs resueltos en ExoFOP que no estaban en el dataset: **885** nuevos.

**Qué salió.**
- Los que tienen datos de **2 minutos** (curvas de alta cadencia) son casi todos **planetas** conocidos (~412) y solo hay **1 FP**.
- Los **~280 FP** nuevos solo tienen datos de **imágenes completas** (FFI, menor cadencia).

**El problema.** Si los mezclas, el tipo de datos delata la clase: **«imágenes completas → FP»**. Otro atajo. Se **aparcó**.

**Idea alternativa.** Usarlos **solo para evaluar**, como si fueran un **cuarto telescopio**.

**Para escribirlo.**
- Relaciónalo con la sección 05: el tipo de datos también puede delatar la clase.
- Desarrolla la idea del cuarto telescopio.

---

## 3. Calibración con temperature scaling

**Qué es estar calibrado.** Si el modelo dice «80 % planeta» en 100 casos, deberían ser planetas unos 80. Si son 60, está **demasiado confiado**; si son 95, **poco confiado**.

**Qué hace la temperatura.** Un solo número **T** que divide las salidas de la red antes de convertirlas en probabilidades:
- T > 1 → probabilidades más suaves (menos confiado).
- T < 1 → más extremas (más confiado).
- **No cambia la clase predicha** (el orden es el mismo), así que **no cambia el macro-F1**: solo hace las probabilidades más fiables.

Se ajustó una T por misión, **fuera de pliegue** en validación.

**Qué salió.**

| Misión | T | Comentario |
|---|---|---|
| Kepler | 0,77 | era poco confiado (decía 0,86 y acertaba 0,90); ECE 0,039 → 0,017 |
| K2 | 0,68 | también poco confiado |
| TESS | 1,07 | ya estaba casi calibrado |

**Sorpresa.** La sobreconfianza en TESS de la sección 07 era del **modelo LOMO**, no del modelo final.

**ECE** (*Expected Calibration Error*): la distancia media entre lo que dice el modelo y lo que acierta. 0 = calibración perfecta.

**Para escribirlo.**
- Usa el diagrama de fiabilidad antes y después.
- Explica qué es el ECE y por qué la temperatura no cambia el macro-F1.
- Explica por qué importa: la herramienta futura enseñará probabilidades a usuarios.

---

## 4. Cierre

**Qué decidiste.** El modelo final **se queda igual**, añadiendo las temperaturas.

**Para escribirlo.** Resume: fase de resultados **mayoritariamente negativos pero informativa**, y justifica por qué el modelo no cambia.

---

## Glosario rápido

- **Sector:** cada periodo de ~27 días de observación de TESS.
- **Atajo:** pista que delata la clase sin tener que ver con la física (aquí, el número de sectores o el tipo de datos).
- **Potencia estadística:** probabilidad de detectar un efecto que existe; baja con muestras pequeñas.
- **Datos de 2 min / FFI:** curvas de alta cadencia de estrellas seleccionadas / imágenes completas del campo, con menor cadencia.
- **Calibración:** que las probabilidades coincidan con el acierto real.
- **Temperature scaling:** dividir las salidas de la red por un número T para calibrar.
- **ECE:** error medio de calibración.
- **Fuera de pliegue:** ajustar con unos datos y medir con otros, para no hacer trampa.

## Datos clave para citar

Atajo de sectores AUC 0,71 · multisector −0,019 [−0,059, +0,018] · 134 estrellas que ganan sectores · temperaturas: Kepler 0,77, K2 0,68, TESS 1,07 · ECE de Kepler 0,039 → 0,017.

## Figuras

**Multisector, sin efecto detectable** (punto 1; fíjate en lo anchos que son los intervalos):

![Multisector](../docs/figuras/f22_multisector.png)

**Calibración antes y después de la temperatura** (punto 3):

![Calibración final](../results/models/calibration_final.png)

## Limitaciones que mencionar

- El experimento multisector no tenía potencia para decidir.
- Las temperaturas se ajustaron con el modelo entrenado solo con train y se aplican al final (train + val).

## Código

`scripts/data/build_tess_multisector.py`, `scripts/models/tess_multisector.py`, `scripts/checks/tess_multi_compare.py` y `scripts/models/temperature.py`.

## Fuentes

- Guo et al. (2017), *On Calibration of Modern Neural Networks*: https://arxiv.org/abs/1706.04599
- ExoFOP-TESS: https://exofop.ipac.caltech.edu/tess/
- QLP: https://archive.stsci.edu/hlsp/qlp
- Productos de TESS: https://heasarc.gsfc.nasa.gov/docs/tess/data-products.html
