# Guía para redactar: las etiquetas (qué es «planeta» y «falso positivo» en cada misión)

## La sección en 30 segundos

En el dataset, la etiqueta «planeta» **no significaba lo mismo en todas las misiones**: mezclaba planetas confirmados con simples candidatos, y en TESS la mayoría eran candidatos. Fuiste a las fuentes oficiales (NASA Exoplanet Archive), recuperaste el veredicto original de cada objeto y separaste las etiquetas en **fuertes** (seguras) y **débiles** (dudosas). El modelo se evalúa **solo con las fuertes**, para que su nota no mezcle errores del modelo con errores de la etiqueta.

Si el lector solo se queda con una frase: *«si la etiqueta está mal, la nota del modelo también»*.

## Cómo está organizada la sección

Cada punto: **Qué hiciste** · **Por qué** · **Qué salió** · **Para escribirlo**.

---

## 1. El problema: «planeta» mezcla confirmados y candidatos

**Qué viste.** La clase PLANET juntaba dos cosas distintas:
- **Confirmado:** se ha verificado que es un planeta (con otras observaciones).
- **Candidato:** parece un planeta, pero nadie lo ha verificado. Puede acabar siendo un falso positivo.

**Qué salió.**

| Misión | Confirmados | Candidatos |
|---|---|---|
| Kepler | 1 943 | 1 631 (del Robovetter) |
| TESS | 674 | 3 802 |
| K2 | 346 | 899 |

En TESS, **la mayoría** de los «planetas» eran candidatos.

**Por qué importa.** Un candidato que en realidad es un FP es una etiqueta incorrecta (**ruido de etiqueta**). Si evalúas con él, castigas al modelo por acertar.

**Para escribirlo.**
- Explica la diferencia confirmado / candidato en una frase.
- Usa la tabla y destaca TESS.
- Frase para arrancar: *«Al revisar las etiquetas descubrí que la clase planeta no era homogénea: incluía tanto planetas confirmados como candidatos sin verificar…»*

---

## 2. Cómo recuperaste las etiquetas originales

**Qué hiciste.** Cruzaste cada estrella del dataset con las tablas oficiales del NASA Exoplanet Archive:
- TESS → tabla de TOIs (`toi`),
- K2 → tabla de candidatos (`k2pandc`),
- Kepler → tabla de KOIs (`cumulative`).

Si una estrella tenía varios candidatos, elegiste el de **periodo más parecido** al de la señal. De cada uno leíste su **disposición** (el veredicto oficial).

Luego clasificaste cada objeto en:
- **fuerte:** confirmado o FP claro,
- **débil:** candidato,
- **excluido:** ambiguo o contradictorio.

**Por qué.** El dataset es una foto antigua; las tablas oficiales tienen el veredicto actual y su origen.

**Para escribirlo.**
- Describe el cruce: qué tablas, qué identificador, qué columna, qué pasa con los que no cruzan.
- Señala que es reproducible (hay script y fecha de descarga): el catálogo es una foto en el tiempo.

---

## 3. La regla de uso: qué etiquetas sirven para qué

**Qué decidiste.**
- **Evaluar:** solo con etiquetas fuertes. Para medir, necesitas estar seguro de la respuesta correcta.
- **Entrenar:** se planeó una variante «fuertes + débiles» (entrenar tolera algo de ruido), pero **no se llegó a probar**. Menciónalo como mejora pendiente.
- **Candidatos de TESS:** no se usan para entrenar, porque se reservan para la validación prospectiva (sección 16: comprobar si el modelo acierta candidatos que se resolverán en el futuro).

**Para escribirlo.**
- Distingue evaluar de entrenar.
- Explica por qué se reservan los candidatos de TESS: si entrenas con ellos, ya no sirven como prueba.

---

## 4. Las etiquetas cambian con el tiempo

**Qué viste.** 58 objetos que el dataset tenía como planetas de TESS **hoy son FP o falsas alarmas**.

**Qué hiciste.** Los excluiste, en lugar de decidir tú cuál era la etiqueta correcta.

**Por qué es interesante.** Es un ejemplo de **deriva de etiquetas**: el catálogo es un documento vivo que cambia según llegan nuevas observaciones.

**Para escribirlo.**
- Preséntalo como deriva de etiquetas.
- Di qué haría un equipo en producción: versionar el catálogo, re-sincronizarlo periódicamente y registrar los cambios.

---

## 5. Planetas con radio imposible

**Qué hiciste.** Eliminaste los PLANET con radio > **22 radios terrestres** (~2 radios de Júpiter, el máximo de los júpiteres más inflados conocidos). Solo afectó a **13 planetas fuertes**.

**Por qué no es fuga de información** (adelántate a esta objeción):
- El umbral es **físico**, se fijó antes de mirar resultados.
- El modelo **nunca ve** el radio: solo ve la curva.

**Por qué solo a PLANET.** Un FP «gigante» es probablemente una binaria eclipsante: justo lo que el modelo debe aprender a rechazar. Quitarlo sería quitar ejemplos buenos.

**Para escribirlo.**
- Si puedes, muestra la distribución de radios con el umbral marcado.
- Responde a «¿no es fuga usar el radio?» antes de que el lector lo piense.

---

## 6. Consecuencias

**Qué salió.** Al quedarte solo con las fuertes, la proporción de FP sube mucho:

| Misión | FP antes | FP con etiquetas fuertes |
|---|---|---|
| Kepler | 56 % | 70 % |
| K2 | 16 % | 41 % |
| TESS | 17 % | 59 % |

Y el test de K2 se queda en solo **62 estrellas**.

**Qué significa.**
- El problema es **más difícil** (más FP), así que tus cifras no son comparables directamente con trabajos que usan todas las etiquetas.
- Con 62 estrellas, los intervalos de confianza en K2 son anchos: no sobreinterpretes diferencias pequeñas.

**Para escribirlo.** Una frase por consecuencia, con su número.

---

## Glosario rápido

- **Disposición:** el veredicto oficial sobre un candidato: confirmado, candidato, falso positivo o falsa alarma.
- **Robovetter:** el clasificador automático (con reglas) del equipo de Kepler.
- **TFOP:** el grupo de seguimiento de TESS que resuelve sus candidatos.
- **Ruido de etiqueta:** etiquetas incorrectas que confunden al entrenar y al evaluar.
- **Deriva de etiquetas:** las etiquetas cambian con el tiempo.
- **Etiqueta fuerte / débil:** segura (confirmado o FP claro) / dudosa (candidato).

## Datos clave para citar

- Confirmados / candidatos: Kepler 1 943 / 1 631; TESS 674 / 3 802; K2 346 / 899.
- FP fuertes: Kepler 4 638; TESS 968; K2 240.
- 58 conflictos en TESS; 13 planetas fuertes eliminados por radio.

## Figuras

**Fuerza de las etiquetas por misión** (la figura de la sección; en TESS casi todos los «planetas» son candidatos):

![Etiquetas por misión](../docs/figuras/f26_etiquetas.png)

## Limitaciones que mencionar

- Quedarse con las fuertes reduce mucho los datos, sobre todo en K2 y TESS.
- El filtro de radio depende de la etiqueta, así que también limpia val y test (efecto despreciable: 13 casos).
- Las etiquetas de TESS siguen cambiando con el tiempo.

## Código

`src/exoplanet/labels.py`, `scripts/data/fetch_labels.py` y `scripts/checks/label_audit.py`; tests en `tests/test_labels.py`.

## Fuentes

- NASA Exoplanet Archive (tablas `toi`, `k2pandc` y `cumulative`): https://exoplanetarchive.ipac.caltech.edu/
- ExoFOP-TESS (disposiciones del TFOP): https://exofop.ipac.caltech.edu/tess/
- Thompson, S. E. et al. (2018), Robovetter y catálogo DR25 de Kepler: https://arxiv.org/abs/1710.06758
- Guerrero, N. M. et al. (2021), catálogo de TOIs de TESS: https://arxiv.org/abs/2103.12538
