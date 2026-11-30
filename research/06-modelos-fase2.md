# Guía para redactar: los modelos dentro de cada misión (fase 2)

## La sección en 30 segundos

Probaste una **escalera de modelos**, de los más simples a los más complejos, entrenando y validando **dentro de cada misión**. La red convolucional (AstroNet) fue la mejor: macro-F1 0,84 (0,85 promediando 3 semillas). Pero lo más importante es otra cosa: **seis familias de modelos muy distintas acabaron casi en la misma nota**. Eso indica que el límite no está en el modelo, sino en **la información que contiene la curva**. El análisis de errores lo confirma: parte de los falsos positivos son invisibles en la curva (un **techo físico**).

Si el lector solo se queda con una frase: *«cuando modelos muy distintos chocan contra el mismo techo, el techo está en los datos, no en el modelo»*.

## Cómo está organizada la sección

Cada punto: **Qué hiciste** · **Por qué** · **Qué salió** · **Para escribirlo**.

---

## 1. Qué ve cada modelo: el plegado y las dos vistas

**Qué hiciste.** Antes de entrenar, cada curva se **pliega**: como el planeta pasa cada P días, cortas la curva en trozos de longitud P y los superpones. Todos los tránsitos caen en el mismo sitio y se suman, así que la señal destaca sobre el ruido.

De la curva plegada sacas dos «fotos»:
- **Vista global** (201 puntos): la órbita completa. Da contexto: si hay un eclipse secundario, si la estrella varía.
- **Vista local** (81 puntos): zoom sobre el tránsito. Da la forma: U o V, cómo de rápida es la entrada.

Ambas se normalizan para que el fondo de la caída valga −1.

También probaste otra entrada mucho más simple: **5 variables físicas** (números resumen).

**Por qué.** Querías saber si la forma completa de la curva contiene más información que unos pocos números.

**Para escribirlo.**
- Explica el plegado en un párrafo, apoyándote en la galería.
- Explica qué aporta cada vista.
- Frase para arrancar: *«Todos los modelos reciben la curva de luz plegada con el periodo del candidato. Plegar consiste en…»*

---

## 2. Por qué una escalera de modelos

**Qué hiciste.** En vez de ir directo al modelo más complejo, probaste en orden:

regresión logística → kNN → gradient boosting → MLP → CNN de dos ramas (AstroNet) → MOMENT (Transformer preentrenado)

Todo dentro de cada misión, **solo en validación** (el test sin tocar).

**Por qué.** Cada escalón te dice si la complejidad extra aporta algo real. Y los modelos simples te dan **líneas base** honestas: si la CNN no supera a una logística, no vale la pena.

**Para escribirlo.** Una frase que justifique la escalera antes de entrar en los modelos.

---

## 3. Los modelos clásicos

**Qué salió.**

| Modelo | Qué enseña | Macro-F1 |
|---|---|---|
| Logística, 5 variables físicas | | 0,66 (muestra A) |
| Logística, vistas | la forma completa tiene más información que 5 números | 0,80 (muestra A) |
| kNN, vistas | falla por la **maldición de la dimensionalidad** | 0,49 |
| kNN + PCA (~20 componentes) | al reducir dimensiones, funciona | 0,79 |
| Gradient boosting | el mejor clásico con muchos datos (Kepler), sobreajusta en TESS | — |
| MLP | empata con la logística: la parada temprana lo deja casi lineal | — |

Detalles para comentar:
- Los **coeficientes de la logística tienen sentido físico**: el eclipse secundario y la diferencia par/impar empujan hacia FP.
- **Maldición de la dimensionalidad:** con 282 puntos por curva, todas las distancias entre curvas se parecen, así que «el vecino más cercano» deja de significar algo. Con PCA te quedas con ~20 números que resumen la forma, y kNN vuelve a funcionar. Es una buena anécdota para explicar el concepto.

**Ojo con las muestras.** La **muestra A** es un subconjunto que usaste al principio; luego pasaste a la **muestra completa**. No mezcles cifras de las dos en la misma comparación.

**Para escribirlo.**
- Usa una tabla (modelo, entrada, macro-F1) y una frase de lo que enseña cada uno.
- Aclara qué es la muestra A frente a la completa.

---

## 4. La CNN (AstroNet)

**Qué hiciste.** Usaste la arquitectura AstroNet: **dos ramas**, una para la vista global y otra para la local. Cada rama aplica convoluciones y pooling; luego se unen y pasan por unas capas finales que dan la clase.

**Por qué funciona mejor.** No es por tener más parámetros, sino por su **sesgo inductivo** (lo que la arquitectura «asume» de antemano):
- Los puntos vecinos de una curva están relacionados → la convolución mira trozos locales.
- Un filtro que detecta una «bajada brusca» sirve **en cualquier posición** de la curva → se reutiliza.

**Aumento de datos.** Reflejaste las curvas en el tiempo (darles la vuelta), porque un tránsito es simétrico: la curva reflejada sigue siendo un ejemplo válido.

**Para escribirlo.**
- Un esquema de la arquitectura (dos ramas → unión → salida).
- El sesgo inductivo con el ejemplo del filtro de «bajada brusca».
- El aumento de datos justificado por la simetría del tránsito.

---

## 5. Resultados con la muestra completa

**Qué salió.**

| Modelo | Macro-F1 |
|---|---|
| CNN | **0,84** (PR-AUC 0,91) |
| Gradient boosting | 0,82 |
| Resto | 0,78–0,80 |
| Dummy | 0,22 |

CNN por misión: Kepler 0,87 · K2 0,87 · TESS 0,78.

**El mensaje clave.** Kepler tiene **6,5 veces más datos** que las otras y no saca mejor nota que K2. Si más datos no mejoran, el límite no es la cantidad de datos: es la información que hay en la curva.

**Para escribirlo.**
- Tabla de resultados (con IC si los tienes), siempre comparando con el dummy.
- Desarrolla el mensaje clave.

---

## 6. MOMENT, un modelo fundacional

**Qué es.** Un Transformer **preentrenado** con muchísimas series temporales de todo tipo (no de astronomía). La idea: ya «sabe» de series temporales, así que podría servir con pocos datos.

Se usa de dos formas:
- **Congelado:** no se toca; solo se entrena una capa final encima.
- **Ajustado** (*fine-tuning*): se reentrena todo un poco con tus datos.

**Qué salió.**
- Congelado ya mejora a la logística (0,82), **sin haber visto nunca un tránsito**.
- Ajustado no supera a la CNN (0,815 frente a 0,839): sobreajusta.

**Conclusión.** Seis familias de modelos acaban en la misma franja (0,78–0,85 según la muestra y la versión; las mejores, 0,81–0,84). **Techo de la información, no del modelo.**

*(Revisa qué rango citas: en tus notas aparecen 0,78–0,85 y 0,81–0,84; usa uno y di a qué se refiere.)*

**Para escribirlo.**
- Explica qué es un modelo fundacional y congelado frente a ajustado.
- Remata con la frase de las seis familias.

---

## 7. El centroide: rendimiento frente a portabilidad

**Qué es.** El **centroide** es la posición del «centro de luz» en la imagen del telescopio. Si durante el tránsito el centro se desplaza, la bajada de luz probablemente viene de **una estrella vecina** (contaminación), no de la estrella objetivo → FP.

**Qué salió.**
- Kepler: mejora (0,865 → 0,893).
- K2 y TESS: empeora. Sus píxeles son grandes y el apuntado es inestable, así que el centroide es ruidoso.

**Qué decidiste.** El modelo portable usa **solo la curva**. El centroide depende demasiado del instrumento (tamaño de píxel, estabilidad), justo lo contrario de lo que buscas.

**Para escribirlo.** Preséntalo como un compromiso: un poco más de nota en Kepler frente a un modelo que funcione en cualquier telescopio.

---

## 8. Qué errores comete (FP de Kepler)

**Qué salió.** Acierto según el tipo de FP:

| Tipo de FP | Acierto | Con centroide |
|---|---|---|
| Binarias eclipsantes | 88 % | |
| Contaminación (estrella vecina) | 66 % | 80 % |

- Casi la **mitad** de los FP que el modelo confunde con planetas son de contaminación. En la curva son **idénticos** a un planeta: solo el centroide los delata. Eso es el **techo físico**.
- El 22 % de los FP marcados como «no parece un tránsito» el modelo los manda a «sin señal». No es del todo un error: la frontera entre esas etiquetas es difusa.

**Para escribirlo.**
- Tabla de acierto por tipo de FP.
- Separa los errores que un modelo mejor podría arreglar de los que **no se pueden ver** en la curva.

---

## 9. Intentos de mejora

**Qué salió.**
- Añadir canales par/impar o diagnósticos: **no mejora**.
- Promediar 3 semillas (*ensemble*): **sí** (0,833 → 0,850).

**Por qué ayuda promediar semillas.** Cada entrenamiento con una semilla distinta sale un poco diferente (varianza). Promediar las predicciones de varios suaviza esas diferencias.

**Para escribirlo.** Cuenta también lo que no funcionó: un resultado negativo es información.

---

## Glosario rápido

- **Plegado:** superponer todos los tránsitos usando el periodo.
- **Vista global / local:** la órbita completa / zoom en el tránsito.
- **Maldición de la dimensionalidad:** con muchas dimensiones, todas las distancias se parecen.
- **Convolución:** un filtro que recorre la curva buscando un patrón local.
- **Sesgo inductivo:** lo que una arquitectura asume de antemano sobre los datos.
- **Sobreajuste:** aprender de memoria el entrenamiento y fallar en datos nuevos.
- **Parada temprana:** dejar de entrenar cuando la validación deja de mejorar.
- **Modelo preentrenado / fine-tuning:** un modelo entrenado antes con otros datos / reentrenarlo con los tuyos.
- **Centroide:** posición del centro de luz en la imagen.
- **Ensemble de semillas:** promediar varios modelos iguales entrenados con distinta semilla.

## Datos clave para citar

CNN 0,84 (conjunto de 3 semillas: 0,850; PR-AUC 0,91) · boosting 0,82 · MOMENT 0,815–0,82 · logística 0,78 · dummy 0,22 · centroide en Kepler +0,03 · FP de contaminación: 66 % de acierto.

## Figuras

**Qué ve el modelo** (punto 1; vistas local y global por clase y misión):

![Galería local](../docs/figuras/f02_galeria_local.png)

![Galería global](../docs/figuras/f03_galeria_global.png)

**Comparación de todos los modelos** (la figura principal, punto 5):

![Comparación de modelos](../docs/figuras/f06_comparacion_modelos.png)

**PR-AUC por clase** (se ve que «sin señal» es fácil y que lo difícil es planeta frente a FP):

![PR-AUC por clase](../docs/figuras/f07_prauc_por_clase.png)

**Matriz de confusión de cada modelo** (elige una o dos para el texto y deja el resto en un anexo):

![Confusión logística](../docs/figuras/f08_confusion_logistica.png)

![Confusión kNN con PCA](../docs/figuras/f08_confusion_knn_pca.png)

![Confusión boosting](../docs/figuras/f08_confusion_boosting.png)

![Confusión MLP](../docs/figuras/f08_confusion_mlp.png)

![Confusión MOMENT](../docs/figuras/f08_confusion_moment.png)

![Confusión CNN](../docs/figuras/f08_confusion_cnn.png)

![Confusión CNN con centroide](../docs/figuras/f08_confusion_cnn_centroide.png)

**Efecto del centroide** (punto 7):

![Centroide](../docs/figuras/f09_centroide.png)

**Variantes de la CNN** (punto 9):

![Variantes CNN](../docs/figuras/f10_variantes_cnn.png)

**Errores por tipo de FP en Kepler** (punto 8, techo físico):

![Errores FP Kepler](../docs/figuras/f11_errores_fp_kepler.png)

## Limitaciones que mencionar

- Todo es en validación, con una semilla para elegir la configuración (varía 0,01–0,05 entre semillas).
- Algunos resultados se calcularon antes de regenerar 1 031 negativos de TESS; las comparaciones finas hay que hacerlas dentro de la misma tabla.
- Val es pequeño en K2 y TESS: mira siempre el IC.

## Código

`scripts/models/` (`sklearn_models.py`, `mlp.py`, `cnn.py`, `moment_probe.py` y `moment_finetune.py`), `src/exoplanet/cnn.py`, `dataset.py` y `training.py`; `scripts/checks/error_analysis_fp.py`.

## Fuentes

- Shallue, C. J. y Vanderburg, A. (2018), AstroNet: https://arxiv.org/abs/1712.05044
- Goswami, M. et al. (2024), MOMENT: https://arxiv.org/abs/2402.03885
- Ioffe, S. y Szegedy, C. (2015), Batch Normalization: https://arxiv.org/abs/1502.03167
- Loshchilov, I. y Hutter, F. (2017), AdamW: https://arxiv.org/abs/1711.05101
- Beyer, K. et al. (1999), *When is "nearest neighbor" meaningful?*, ICDT.
- Bryson, S. T. et al. (2013), falsos positivos de fondo con el centroide: https://arxiv.org/abs/1303.0052
- Thompson, S. E. et al. (2018), motivos del Robovetter: https://arxiv.org/abs/1710.06758
- scikit-learn, `HistGradientBoostingClassifier`: https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html
