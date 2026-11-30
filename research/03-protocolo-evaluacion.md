# Guía para redactar: cómo se evalúa el modelo (protocolo LOMO y métricas)

## La sección en 30 segundos

La pregunta del proyecto no es «¿acierta el modelo?», sino **«¿acierta en un telescopio que no ha visto nunca?»**. Para responderla sin engañarte, diseñaste un protocolo llamado **LOMO** (*leave-one-mission-out*, «deja una misión fuera»): entrenas con dos misiones y evalúas en la tercera, que no participa en **ninguna** decisión. Además elegiste métricas que tratan igual a todas las clases y a todas las misiones.

Si el lector solo se queda con una frase: *«una partición al azar es un examen con preguntas del libro que has estudiado; LOMO es un examen con un libro que no has leído»*.

## Cómo está organizada la sección

Cada punto tiene el mismo esquema: **Qué hiciste** (sin jerga) · **Por qué** · **Qué salió** · **Para escribirlo** (preguntas a responder y una frase para arrancar).

---

## 1. La pregunta de portabilidad

**Qué hiciste.** Te diste cuenta de que dividir los datos al azar (80 % entrenar, 20 % probar) no responde a tu pregunta.

**Por qué.** Hay dos motivos:
1. **No mide lo que quieres.** Si el modelo ve estrellas de TESS al entrenar, su nota en TESS no dice nada de cómo funcionará en un telescopio futuro como PLATO.
2. **Es fácil hacer trampa sin querer.** Si eliges un hiperparámetro, un umbral o una normalización mirando la misión que vas a evaluar, ya la estás usando para entrenar. La nota sale inflada.

**Para escribirlo.**
- Plantea el escenario real: tienes Kepler, K2 y TESS y quieres usar el modelo en un telescopio futuro.
- Usa la analogía del examen.
- Frase para arrancar: *«El objetivo del proyecto es un modelo que funcione en telescopios que no ha visto durante el entrenamiento. Una partición aleatoria no permite medir esto, por dos motivos…»*

---

## 2. El protocolo LOMO anidado

**Qué hiciste.** Dos bucles, uno dentro del otro («anidado»):

- **Bucle externo (evaluar):** para cada misión, la sacas de todo. No se usa para normalizar, ni para entrenar, ni para elegir hiperparámetros, ni para fijar umbrales. Al final se evalúa en ella **una sola vez**.
- **Bucle interno (elegir el modelo):** con las dos misiones que quedan, entrenas en una y validas en la otra, y luego al revés. Te quedas con la configuración que tenga mejor PR-AUC media en esas dos pruebas.

**Ejemplo concreto** (excluyendo TESS):
1. TESS se aparta. Nadie la toca.
2. Entrenas en Kepler → validas en K2. Entrenas en K2 → validas en Kepler.
3. Eliges la configuración que mejor funciona en esos cruces.
4. Entrenas esa configuración y la evalúas en TESS.

**Por qué el bucle interno también cruza misiones.** Así eliges el modelo que mejor **se transfiere entre telescopios**, no el que mejor memoriza uno.

**La referencia «dentro de misión».** También entrenaste un modelo que sí ve la misión evaluada. La diferencia entre las dos notas (la **brecha**) es la cifra que mide cuánto se pierde al cambiar de telescopio.

**Para escribirlo.**
- Recorre el esquema (figura) con el ejemplo de TESS.
- Insiste: **todo** lo que se ajusta, normalización incluida, se hace sin la misión evaluada. Si no, hay fuga de información.
- Explica qué es la brecha y por qué es tu cifra de portabilidad.
- Frase para arrancar: *«Para medir la portabilidad adopté un protocolo leave-one-mission-out anidado. En el bucle externo, cada misión se excluye por completo…»*

---

## 3. Las estrellas compartidas entre misiones

**Qué hiciste.** TESS volvió a observar zonas del cielo que ya habían visto Kepler y K2, así que algunas estrellas aparecen en dos misiones (con nombres distintos). Las encontraste cruzando por coordenadas (a menos de 2″, segundos de arco) y las quitas del entrenamiento cuando su otra misión es la evaluada.

**Por qué.** Si la misma estrella está en entrenamiento y en evaluación, el modelo podría «reconocerla» en lugar de generalizar. Eso es fuga.

**Para escribirlo.**
- Explica el problema en una frase: la misma estrella vista por dos telescopios.
- Si quieres justificar los 2″, una frase basta: la precisión de las coordenadas de los catálogos es mucho mejor que 2″, así que dos registros tan cercanos son casi seguro la misma estrella.

---

## 4. Las métricas

**Qué hiciste.** Fijaste por escrito, antes de empezar, qué ibas a medir:

| Métrica | Qué pregunta responde | Por qué esta |
|---|---|---|
| **Macro-F1 de 3 clases**, por misión | ¿cuánto acierta en cada clase, con un umbral? | da el mismo peso a las tres clases: no basta con acertar la más numerosa |
| **Media de las 3 misiones** (resumen) | ¿qué tal en general? | si juntaras todas las estrellas, Kepler pesaría más que K2 y TESS juntas |
| **PR-AUC** (secundaria) | ¿ordena bien los casos, sin umbral? | no depende de dónde pongas el corte (ver punto 5) |
| **IC 95 % por bootstrap** | ¿cuánto podría variar la cifra por azar? | da un margen de error |

**El bootstrap explicado.** Repites muchas veces: coges al azar (con repetición) estrellas del conjunto de evaluación y recalculas la métrica. La dispersión de esos valores te da el intervalo de confianza. Se remuestrean **estrellas**, no señales, porque las señales de una misma estrella no son independientes.

**El listón.** Un modelo tonto (dummy) da macro-F1 = 0,22 y PR-AUC = 1/3. Cualquier cifra posterior hay que leerla frente a esto.

**Para escribirlo.**
- Para cada métrica: qué pregunta responde y por qué la elegiste (usa la tabla).
- Explica el listón dummy para que el lector sepa leer las cifras.
- Frase para arrancar: *«La métrica principal es el macro-F1 de las tres clases, calculado por separado en cada misión…»*

---

## 5. El umbral en un telescopio nuevo

**Qué hiciste.** No fijas un umbral de decisión en la misión excluida; en su lugar miras PR-AUC y ROC-AUC, que no necesitan umbral.

**Por qué.** La proporción de FP cambia mucho entre misiones:

| Misión | Proporción de FP |
|---|---|
| Kepler | 0,71 |
| K2 | 0,41 |
| TESS | 0,59 |

Un umbral ajustado donde hay un 71 % de FP (Kepler) aplicado donde hay un 41 % (K2) queda sesgado. En un telescopio nuevo no sabes de antemano esa proporción.

**Idea clave.** Las métricas sin umbral miden la **capacidad de ordenar** (poner los planetas por encima de los FP), y eso es lo que de verdad se transfiere entre telescopios. El umbral se ajusta después, en cada telescopio.

**Para escribirlo.**
- Usa el ejemplo Kepler → K2.
- Frase para arrancar: *«Un problema adicional es el umbral de decisión: la proporción de falsos positivos varía mucho entre misiones…»*

---

## 6. Cuándo se mira el test

**Qué hiciste.** El test de cada misión se mira **una sola vez, al final**. Mientras probabas variantes en la fase de portabilidad, usaste train + val de la misión excluida, para no «gastar» su test (decisión del 2026-11-04).

**Por qué.** Cada vez que miras el test y cambias algo según lo que ves, el test deja de ser independiente. Si lo miras diez veces, la cifra final ya no es honesta.

**Para escribirlo.**
- Explica el riesgo en una frase.
- Menciona la fecha de la decisión: es trazabilidad, lo que haría un equipo real con un registro de decisiones.

---

## 7. CoRoT, la cuarta misión que no pudo ser

**Qué hiciste.** Planteaste usar CoRoT (otro telescopio espacial) como prueba final, pero quedó bloqueado porque su catálogo de etiquetas no estaba disponible.

**Por qué habría sido la mejor prueba.** Un telescopio que no participó en ninguna decisión del proyecto es la prueba de portabilidad más limpia posible.

**Para escribirlo.** Preséntalo como trabajo futuro y di qué haría falta para desbloquearlo (un catálogo de etiquetas de CoRoT accesible y cruzable).

---

## Glosario rápido

- **LOMO** (*leave-one-mission-out*): dejar una misión fuera y evaluar en ella.
- **Validación anidada:** un bucle para elegir el modelo dentro de otro para evaluarlo, de modo que la elección no vea los datos de evaluación.
- **Fuga de información** (*leakage*): que el modelo use, directa o indirectamente, información de los datos con los que se evalúa.
- **Macro-F1:** media del F1 de cada clase con el mismo peso. Necesita un umbral.
- **PR-AUC:** área bajo la curva precisión–exhaustividad. Mide lo bien que ordena, sin umbral.
- **Bootstrap:** remuestrear muchas veces para ver cuánto varía la métrica → intervalo de confianza.
- **Prevalencia:** proporción de una clase. En PR-AUC, un modelo al azar saca exactamente la prevalencia.
- **Brecha:** diferencia entre la nota dentro de misión y la nota LOMO.

## Datos clave para citar

Tamaños del LOMO (estrellas para ajustar / para evaluar):
- Kepler excluida: 3 280 / 9 935.
- K2 excluida: 12 566 / 650.
- TESS excluida: 10 579 / 2 634.

Proporción de FP: Kepler 0,71 · K2 0,41 · TESS 0,59. Dummy: macro-F1 0,22, PR-AUC 1/3.

## Figuras

**Esquema del protocolo** (la figura central, punto 2):

![Esquema LOMO](../docs/figuras/f25_esquema_lomo.png)

**Por qué la misión es un problema** (punto 1; la misión se adivina desde la curva):

![Fuga de misión](../docs/figuras/f05_fuga_mision.png)

## Limitaciones que mencionar

- La clase «sin señal» es ~50 % de cada misión porque se fabricó 1:1. Las métricas sirven para comparar modelos, no como rendimiento en una búsqueda real.
- En K2 y TESS la validación es pequeña: diferencias de ~0,03 pueden ser ruido.

## Código

`src/exoplanet/evaluation.py` (`nested_folds`, `shared_stars`, `point_metrics` y `evaluate_by_mission`) y `tests/test_evaluation.py`.

## Fuentes

- Davis, J. y Goadrich, M. (2006), *The relationship between Precision-Recall and ROC curves*, ICML.
- scikit-learn, `average_precision_score`: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html
- Efron, B. y Tibshirani, R. (1993), *An Introduction to the Bootstrap*, Chapman & Hall.
- Deleuil, M. et al. (2018), catálogo de CoRoT en VizieR: https://vizier.cds.unistra.fr/viz-bin/VizieR?-source=J/A+A/619/A97
