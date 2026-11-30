# Guía para redactar: portabilidad entre telescopios (fase 3, LOMO)

## La sección en 30 segundos

Es **el núcleo del proyecto**. Comprobaste si el modelo que solo mira la curva funciona en un telescopio que **no ha visto nunca** (protocolo LOMO de la sección 03). Respuesta: **sí, con una pérdida pequeña**. De media pierde 0,05 de PR-AUC (0,911 → 0,862). TESS es el caso difícil, y su problema está en **los datos** (pocos tránsitos por estrella y otra población de planetas), no en el modelo. Lo único que mejoró TESS fue darle **más datos por estrella**.

Si el lector solo se queda con una frase: *«el modelo se transfiere bien; donde falla, le falta información, no capacidad»*.

## Cómo está organizada la sección

Cada punto: **Qué hiciste** · **Por qué** · **Qué salió** · **Para escribirlo**.

---

## 1. El resultado principal

**Qué hiciste.** Para cada misión, entrenaste con las otras dos y evaluaste en ella. Comparaste con el modelo que **sí** la vio al entrenar.

**Qué salió** (PR-AUC):

| Misión | Viéndola | Sin verla (LOMO) | Pérdida |
|---|---|---|---|
| Kepler | 0,937 | 0,894 | −0,04 |
| K2 | 0,956 | 0,927 | −0,03 |
| TESS | 0,840 | 0,764 | −0,08 |
| **Media** | **0,911** | **0,862** | **−0,05** |

**Cómo leerlo.** En Kepler y K2 casi no se pierde nada. En TESS sí: el resto de la sección intenta entender por qué.

**Para escribirlo.**
- Abre con la tabla.
- Frase para arrancar: *«La pregunta central del proyecto es si un modelo entrenado en unas misiones funciona en otra que no ha visto. La tabla X compara…»*

---

## 2. Qué se transfiere y qué no

**Qué hiciste.** Separaste el problema en dos preguntas:
1. ¿Hay una señal o no?
2. Si la hay, ¿es planeta o FP?

**Qué salió.**
- «¿Hay señal?» se transfiere casi perfecto (F1 0,88–0,94).
- Lo que se degrada es **planeta frente a FP**.

**Para escribirlo.** Divide el problema en dos y muestra que el difícil es el segundo.

---

## 3. Por qué falla TESS: tres hipótesis

*Cuéntalo como una investigación: hipótesis → evidencia → conclusión.*

**Hipótesis 1: ¿es culpa del modelo?**
- Una logística da 0,716 y la CNN 0,764 → la CNN es mejor también aquí.
- Pero la CNN que **sí** vio TESS llega a 0,84 → TESS tiene **patrones propios** que no están en Kepler ni K2.

**Hipótesis 2: pocos tránsitos.**
- TESS observa cada zona ~27 días, así que ve pocos tránsitos: mediana de 5–8 frente a decenas en Kepler.
- Con ≤ 8 tránsitos, el modelo acierta ~30 % de los FP; con más, 52–61 %.
- Con pocos tránsitos, la curva plegada tiene más ruido y los detalles finos se pierden.

**Hipótesis 3: otra población.**
- El 14 % de los planetas de TESS tienen periodo < 2 días; en Kepler y K2 solo el 6–7 %.
- En Kepler y K2, casi todo lo que tiene periodo muy corto es una **binaria**. El modelo aprendió «periodo corto → binaria».
- En TESS falla en la mitad de esos planetas (40 de 82).

**Para escribirlo.** Una subsección por hipótesis, cada una con su figura o tabla (acierto según número de tránsitos, según periodo).

---

## 4. Curva de aprendizaje: ¿cuántos datos de TESS hacen falta?

**Qué es una curva de aprendizaje.** Entrenas con cada vez más datos (10 %, 25 %, 50 %…) y miras cómo sube la nota. Si la curva se aplana, más datos no ayudan; si sigue subiendo, sí.

**Qué hiciste.** Añadiste al entrenamiento cantidades crecientes de etiquetas de TESS.

**Qué salió.** Con pocas etiquetas apenas mejora; **solo con todas** llega a 0,836. Causa probable: 234 estrellas de TESS frente a ~10 000 de Kepler y K2. Las pocas de TESS se «diluyen».

**Trabajo futuro.** Dar más peso a las estrellas de TESS al entrenar (no se probó).

**Para escribirlo.** Explica la curva y el desequilibrio de tamaños.

---

## 5. Intentos de adaptar el modelo a TESS sin etiquetas

**Qué hiciste.** Probaste cuatro técnicas. Cada una pone a prueba una hipótesis distinta:

| Técnica | Qué hace | Qué hipótesis prueba | Resultado |
|---|---|---|---|
| **AdaBN** | recalcula las estadísticas internas de la red con datos de TESS | ¿es un problema de escala? | −0,024 → no |
| **Recortar Kepler/K2 a 27 días** | entrenar con curvas tan cortas como las de TESS | ¿es por la duración? | −0,011 → no (ya veía curvas con pocos tránsitos) |
| **Pseudo-etiquetas** | el modelo etiqueta TESS y se reentrena con ello | ¿aprende solo de TESS? | −0,001 → no (se autoconfirma en lo fácil) |
| **2 sectores** | usar dos periodos de observación de TESS por estrella | ¿le falta información? | **+0,034** [+0,018, +0,048] → **sí** |

**Conclusión.** Lo único que funciona **aporta más información por estrella**; adaptar el modelo no sirve.

**Para escribirlo.** Para cada técnica: qué hipótesis prueba y qué dice el resultado. Usa la figura.

---

## 6. Decisión 1: quitar la profundidad

**Qué decidiste.** El modelo final **no usa la profundidad** del tránsito.

**Por qué.** Quitarla cuesta solo −0,003, y es la variable que **más delata la misión** (recuerda el efecto Simpson de la sección 02). Una pérdida mínima a cambio de no depender de algo que cambia entre telescopios.

**Para escribirlo.** Explica el criterio en dos frases.

---

## 7. Decisión 2: la regla de decisión en un telescopio nuevo

**El problema.** La proporción de planetas y FP cambia entre misiones (sección 03). El modelo aprendió con unas proporciones y se aplica con otras.

**Qué probaste.** Corregir las probabilidades estimando la mezcla de clases del telescopio nuevo (método EM de Saerens). En teoría debería ayudar.

**Qué salió.**
- La corrección **empeora** el macro-F1 en las tres misiones → se usa simplemente la clase más probable.
- En TESS el modelo es **demasiado confiado**: cuando dice 0,75 de probabilidad, acierta solo el 60 %.
- Si exiges precisión 0,9, solo recupera el 12 % de los planetas de TESS.

**Uso práctico.** El modelo sirve para **priorizar** candidatos (ordenarlos), no para **confirmarlos**.

**Para escribirlo.**
- Explica el cambio de proporciones y la idea de Saerens.
- Explica la calibración con el diagrama de fiabilidad (figura): si el modelo fuera perfecto, los puntos caerían en la diagonal.
- Termina con el uso práctico.

---

## 8. Aviso honesto

**Qué pasó.** Todas las variantes se midieron sobre el **mismo** conjunto de TESS (train + val). Probar muchas cosas sobre los mismos datos puede llevar a sobreajustar a ellos.

**Cómo lo mitigaste.** El test de TESS se miró **una sola vez** al final: 0,761, igual que en validación. Eso indica que no sobreajustaste.

**Para escribirlo.** Explica el riesgo y la mitigación en tres frases.

---

## Glosario rápido

- **Portabilidad / cambio de dominio:** que el modelo funcione con datos de otra fuente (otro telescopio).
- **AdaBN:** recalcular las estadísticas internas de la red con datos del nuevo dominio.
- **Pseudo-etiquetas:** el modelo etiqueta datos nuevos y se reentrena con ellos.
- **Curva de aprendizaje:** nota en función de la cantidad de datos de entrenamiento.
- **Cambio de la mezcla de clases** (*prior shift*): la proporción de clases cambia entre entrenamiento y uso.
- **Calibración:** si la probabilidad que dice el modelo coincide con su acierto real.
- **Sector:** cada periodo de ~27 días que TESS observa una zona del cielo.

## Datos clave para citar

LOMO 0,894 / 0,927 / 0,764 · pérdida −0,05 · FP de TESS acertados 42 % · 2 sectores +0,034 · sin profundidad −0,003 · en TESS, recall del 12 % con precisión 0,9.

## Figuras

**Portabilidad** (figura principal, punto 1):

![LOMO](../docs/figuras/f12_lomo.png)

**Intentos de adaptar TESS** (punto 5):

![Adaptación TESS](../docs/figuras/f13_adaptacion_tess.png)

**Curva de aprendizaje de TESS** (punto 4):

![Curva de aprendizaje](../docs/figuras/f14_curva_aprendizaje_tess.png)

**Calibración en LOMO** (punto 7; en TESS el modelo es demasiado confiado):

![Calibración LOMO](../results/models/calibration_lomo.png)

## Limitaciones que mencionar

- La comparación entre «viendo» y «sin ver» la misión es aproximada (los conjuntos de evaluación no son idénticos).
- La selección interna es inestable cuando los pliegues internos son pequeños (con Kepler excluido, val de K2 tiene 69 estrellas).
- Las variantes de adaptación se evaluaron sobre el mismo TESS.

## Código

`scripts/models/` (`lomo.py`, `learning_curve.py`, `adabn.py`, `lomo_crop.py`, `pseudo_labels.py`, `tess_sectors.py` y `calibration.py`) y `scripts/checks/tess_errors.py`.

## Fuentes

- Li, Y. et al. (2016), AdaBN: https://arxiv.org/abs/1603.04779
- Saerens, M. et al. (2002), *Adjusting the outputs of a classifier to new a priori probabilities*, Neural Computation 14(1).
- Lee, D.-H. (2013), *Pseudo-Label*, ICML Workshop.
- Guo, C. et al. (2017), calibración de redes neuronales: https://arxiv.org/abs/1706.04599
- Valizadegan, H. et al. (2025), ExoMiner++ (juntar misiones frente a ajuste fino): https://arxiv.org/abs/2502.09790
