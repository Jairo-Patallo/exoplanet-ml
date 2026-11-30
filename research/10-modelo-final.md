# Guía para redactar: el modelo final y su evaluación en test

## La sección en 30 segundos

Escribiste la **receta completa del modelo final** y la guardaste en git (commit `05a737a`) **antes** de mirar el test. Después evaluaste **una sola vez**. Resultado (macro-F1): **Kepler 0,886, K2 0,928, TESS 0,720**. Y en LOMO, el test dio lo mismo que la validación: lo que mediste antes **no estaba inflado**.

Si el lector solo se queda con una frase: *«fijé la receta antes de ver el examen, y el examen confirmó lo que ya había medido»*.

## Cómo está organizada la sección

Cada punto: **Qué hiciste** · **Por qué** · **Qué salió** · **Para escribirlo**.

---

## 1. Por qué fijar la receta antes de mirar el test

**Qué hiciste.** Escribiste y commiteaste todo: modelo, entrada, datos, configuración, semillas y regla de decisión. Solo después miraste el test.

**Por qué.** El test es la única medida honesta de cómo funcionará el modelo con datos nuevos, **pero solo si no influye en ninguna decisión**. Si miras, cambias algo y vuelves a mirar, ya lo has usado para ajustar.

Es como el **preregistro** en ciencia: dices qué vas a hacer antes de ver los resultados, así no puedes ajustarlo al resultado.

**Para escribirlo.**
- Frase para arrancar: *«Antes de evaluar en test, fijé por escrito la receta completa del modelo y la registré en el repositorio (commit 05a737a). El objetivo es que…»*

---

## 2. La receta, y el porqué de cada elemento

**Qué hiciste.** Esta tabla resume casi todo el proyecto: cada elemento viene de una decisión anterior.

| Elemento | Motivo | Se decidió en |
|---|---|---|
| CNN de dos ramas tipo AstroNet | la mejor de la escalera de modelos | 06 |
| Solo las vistas, **sin profundidad** | la profundidad aportaba +0,003 y delata la misión | 07 |
| Kepler + K2 + TESS juntos | juntar misiones funciona mejor que ajustar fino | 07, 08 |
| TESS con 1 sector | *(completa el motivo con tus notas: 2 sectores mejoraba +0,034 en la sección 07)* | 07 |
| Base 16 y dropout 0,5 | elegidos en validación | 06 |
| 5 semillas promediadas | reduce la varianza (como ExoMiner++ y AstroNet-K2) | 06, 08 |
| Decisión = clase más probable | corregir la mezcla de clases empeoraba | 07 |
| Alcance: clasificador de señales ya detectadas | por lo visto con BLS | 09 |

*(«Base 16» = número de filtros de la primera capa convolucional; «dropout 0,5» = durante el entrenamiento se apaga al azar la mitad de las neuronas para evitar sobreajuste. Compruébalo en `final_model.py` si quieres citarlo.)*

**Cómo se entrenó.** Con train + val juntos y 5 semillas, promediando las probabilidades.

**Para escribirlo.** Pon la tabla y una frase por fila.

---

## 3. Resultado en test por telescopio

**Qué salió** (macro-F1 con IC 95 %):

| Misión | Test | Respecto a validación |
|---|---|---|
| Kepler | 0,886 [0,867–0,906] | sube |
| K2 | 0,928 [0,858–0,983] | sube |
| TESS | 0,720 [0,661–0,772] | baja (val 0,779) |
| **Media** | **0,845** | |

**Cómo leerlo.**
- Kepler y K2 **suben** respecto a validación: el modelo final se entrenó con más datos (train + val) y 5 semillas.
- TESS **baja** un poco (0,779 → 0,720), pero dentro del intervalo de confianza: es variación esperable.
- **K2 tiene solo 81 estrellas** de test: su intervalo es muy ancho, no saques conclusiones finas.

**Para escribirlo.** Tabla con IC, comenta la variación val → test y avisa del tamaño de K2.

---

## 4. La matriz de confusión

**Qué es.** Una tabla que cruza la clase real con la predicha. La diagonal son los aciertos; fuera de ella, los errores y de qué tipo son.

**Qué salió.**
- «Sin señal» va muy bien (F1 0,92–0,96).
- El fallo dominante: en TESS, **34 de 89 FP** se predicen como planeta.
- Lo difícil sigue siendo **planeta frente a FP**.

**Para escribirlo.** Muestra la matriz normalizada por misión, nombra el error dominante y enlaza con el análisis de errores (sección 11).

---

## 5. LOMO en test: ¿estaba inflada la fase de portabilidad?

**Qué hiciste.** Repetiste la misma receta en LOMO, evaluando cada vez en el test de la misión excluida.

**Qué salió** (PR-AUC):

| Misión | Viéndola (test) | Sin verla (LOMO, test) | LOMO en val (sección 07) |
|---|---|---|---|
| Kepler | 0,947 | 0,906 | 0,894 |
| K2 | 0,972 | 0,961 | 0,927 |
| TESS | 0,816 | 0,761 | 0,764 |

**Mensaje.** El test da lo mismo (o algo mejor) que la validación. Las decisiones que tomaste con validación **no estaban sobreajustadas**.

**Para escribirlo.** Explica qué demuestra en dos frases.

---

## 6. La métrica que importa para buscar candidatos

**Qué salió.** Solo planeta frente a FP, en el test de TESS:
- ROC-AUC 0,803 y PR-AUC 0,766.
- Si exiges un **90 % de precisión**, recupera el **34 % de los planetas**.

**Qué significa.** El modelo **prioriza, no confirma**. Un astrónomo con poco tiempo de telescopio quiere una **lista corta y fiable**: el modelo le da un tercio de los planetas con 9 de cada 10 aciertos.

**Para escribirlo.**
- Explica el compromiso precisión–recall con la curva PR: si exiges más precisión, recuperas menos planetas.
- Tradúcelo al usuario real.

---

## Glosario rápido

- **Test reservado:** datos que no se usan para ninguna decisión, solo para la medida final.
- **Preregistro:** fijar el plan antes de ver los resultados.
- **Ensemble de semillas:** promediar varios modelos iguales entrenados con distinta semilla.
- **Matriz de confusión:** clase real frente a clase predicha.
- **Intervalo de confianza por bootstrap:** rango en el que probablemente está la cifra real.
- **Precisión:** de los que el modelo llama planeta, cuántos lo son.
- **Recall:** de los planetas reales, cuántos encuentra.
- **Dropout:** apagar neuronas al azar al entrenar para evitar sobreajuste.

## Datos clave para citar

Test 0,886 / 0,928 / 0,720 (media 0,845) · PR-AUC 0,947 / 0,972 / 0,816 · LOMO en test 0,906 / 0,961 / 0,761 · FP de TESS predichos como planeta: 34 de 89 · planeta frente a FP en TESS: PR-AUC 0,766.

## Figuras

**Resultado en test con intervalos** (punto 3):

![Test final](../docs/figuras/f15_test_final.png)

**Matriz de confusión en test** (punto 4):

![Confusión test](../docs/figuras/f16_confusion_final_test.png)

**Portabilidad** (punto 5; la barra más oscura es este modelo final):

![LOMO](../docs/figuras/f12_lomo.png)

## Limitaciones que mencionar

- K2 tiene pocas estrellas en test.
- La métrica de 3 clases incluye negativos fabricados 1:1; la cifra útil para candidatos es la de planeta frente a FP.

## Código

`scripts/models/final_model.py {select, train, test, val}`; pesos en `data/models/final_seed0.pt` a `final_seed4.pt`.

## Fuentes

- Shallue y Vanderburg (2018), AstroNet: https://arxiv.org/abs/1712.05044
- Valizadegan et al. (2025), ExoMiner++: https://arxiv.org/abs/2502.09790
- Dattilo et al. (2019), AstroNet-K2: https://arxiv.org/abs/1903.10507
- Efron y Tibshirani (1993), *An Introduction to the Bootstrap*, Chapman & Hall.
