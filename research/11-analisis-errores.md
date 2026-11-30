# Guía para redactar: análisis de errores, negativos difíciles y triaje en búsqueda

## La sección en 30 segundos

Miraste **qué tipo de errores** comete el modelo final, y salieron tres cosas:
1. **En Kepler**, los FP que se escapan son sobre todo de **contaminación** (la señal viene de una estrella vecina). En la curva son invisibles: es un **techo físico**.
2. **En TESS** se escapan **binarias**, que sí se ven en la curva: ahí **hay margen de mejora**.
3. El **ruido realista** engaña al modelo. Entrenar con **negativos difíciles** lo hace más robusto en búsqueda, a cambio de perder algo con catálogo.

Además, probaste el modelo para **buscar sin efeméride** (triaje): recupera el **47 %** de los candidatos dejando pasar solo un 1 % de ruido, y el límite es BLS.

Si el lector solo se queda con una frase: *«una cifra global no dice qué mejorar; el tipo de error sí»*.

## Cómo está organizada la sección

Cada punto: **Qué hiciste** · **Por qué** · **Qué salió** · **Para escribirlo**.

Todo se hizo **en validación** (el test ya estaba gastado), con la receta final entrenada solo con train.

---

## 1. Tipos de falso positivo

**Qué hiciste.** Clasificaste cada FP según su motivo oficial: el del Robovetter en Kepler y los comentarios de ExoFOP en TESS.

| Tipo | Qué es | ¿Se ve en la curva? |
|---|---|---|
| **Binaria eclipsante** | dos estrellas que se eclipsan | **sí** (forma en V, secundario, par/impar) |
| **Contaminación** | binaria de fondo, centroide desplazado o coincidencia de efemérides | **no**: la señal es real, pero viene de **otra estrella** |
| **No tránsito** | la bajada no tiene forma de tránsito | a veces |

**Por qué la contaminación es invisible.** La curva mezcla la luz de la estrella objetivo con la de una vecina. Si la vecina es una binaria, su eclipse aparece diluido en la curva y parece exactamente un planeta pequeño. Solo se delata mirando **dónde** está la luz (centroide), no **cuánta** hay.

**Para escribirlo.** Tabla + la explicación de por qué la contaminación es invisible.

---

## 2. Kepler: el techo físico

**Qué salió.**
- Binarias: **88 %** de acierto.
- Contaminación: **60 %**, y el **29 %** pasa por planeta.
- La **mitad** de los FP que pasan por planeta son de contaminación.

**Qué significa.** Esos errores **no se pueden arreglar** mirando solo la curva, por bueno que sea el modelo. Eso es el **techo físico**.

**Para escribirlo.** Tabla de acierto por tipo y definición de techo físico.

---

## 3. TESS: aquí sí hay margen

**Qué salió.**
- Las binarias pasan por planeta el **31 %** de las veces (en Kepler, el 9 %).
- En test es peor: el **38 %** de los FP pasan por planeta.

**Causa probable.** El modelo no recibe vistas específicas de **par/impar** (comparar los tránsitos pares con los impares) ni del **eclipse secundario**. AstroNet-Vetting y ExoMiner sí las usan. Con pocos tránsitos (TESS), esas diferencias se pierden en la vista global.

**Para escribirlo.** Compara Kepler con TESS, propone la causa y enlaza con la sección 15 (donde se atacó esto).

---

## 4. «No tránsito» → «sin señal»

**Qué salió.** Muchos FP de tipo «no tránsito» el modelo los clasifica como «sin señal».

**Qué significa.** No es del todo un error: la frontera entre esas dos etiquetas es difusa (ambas dicen «aquí no hay un tránsito real»).

**Para escribirlo.** Si puedes, enseña una curva de ejemplo de cada caso para que se vea la ambigüedad.

---

## 5. Lo que pasaría en el cielo real (prevalencia)

**El problema.** En tus datos hay **un «sin señal» por cada positivo** (1:1). En el cielo real hay **muchísimas** más estrellas sin nada que planetas.

**El cálculo a mano.**
- Con los negativos fáciles, solo el **1–3 %** de los «sin señal» pasan por planeta. Parece poco.
- Pero si hay **100 «sin señal» por cada planeta**, el 1–3 % son **1–3 falsos por cada planeta real** → más de la mitad de los «planetas» que da el modelo serían falsos.
- Y con ruido realista (picos de BLS), no es el 1–3 %, sino entre el **20 % y el 43 %**.

**Lección.** La precisión depende de la **prevalencia**. Un buen resultado en un conjunto equilibrado puede ser malo en el cielo real.

**Para escribirlo.** Haz el cálculo en el texto, paso a paso; es muy ilustrativo.

---

## 6. Negativos difíciles

**Qué hiciste.** Reentrenaste añadiendo como «sin señal» **ruido plegado en el pico de BLS** (justo lo que engañaba al modelo en la sección 09).

**Qué salió.**

| | Efecto de los negativos difíciles |
|---|---|
| Ruido que pasa por FP (Kepler) | 69 % → **3 %** |
| Macro-F1 con efeméride de BLS | **sube ~0,2** |
| Macro-F1 con efeméride de catálogo | **baja 0,03–0,04** |

**Qué decidiste.** **Dos modelos según el uso:**
- **Modelo base** → señales con efeméride de catálogo (TOIs).
- **Modelo con negativos difíciles** → búsqueda sin catálogo.

**Para escribirlo.** Preséntalo como compromiso: ningún modelo es el mejor en todo. Explica por qué tener dos.

---

## 7. Triaje sin efeméride

**Qué es el triaje.** Usar el sistema para **ordenar** muchas estrellas y quedarte con las más prometedoras, sin catálogo.

**La métrica.** **Recall con un 1 % de falsas alarmas:** de los candidatos reales, cuántos recuperas si solo dejas pasar el 1 % del ruido. Se elige así porque en el cielo **el ruido es mayoría**: no te puedes permitir dejar pasar mucho.

**Qué salió.**

| Método | Recall con 1 % de falsas alarmas |
|---|---|
| SDE de BLS sola | 0,26 |
| CNN con negativos difíciles | 0,31 |
| **Las dos combinadas** | **0,47** |

**El diagnóstico: el límite es BLS.**
- Si BLS encuentra el periodo correcto (68 % de las veces): recall **0,65**.
- Si no: recall **0,11**.
- Usar los 3 mejores picos de BLS en vez de 1 no ayuda (0,474 → 0,470).

Esto motiva la siguiente sección: un detector que no dependa de BLS.

**Para escribirlo.** Sigue el orden: métrica → SDE → CNN → combinación → diagnóstico → puente a la sección 12.

---

## Glosario rápido

- **Techo físico:** errores imposibles de arreglar con la información disponible.
- **Contaminación:** la señal viene de una estrella vecina, no de la objetivo.
- **Prevalencia:** proporción real de cada clase.
- **Negativos difíciles** (*hard negatives*): ejemplos negativos que se parecen mucho a positivos.
- **Triaje:** ordenar muchos casos para revisar primero los más prometedores.
- **Recall con falsas alarmas fijas:** cuántos positivos recuperas si solo permites un % dado de falsas alarmas.

## Datos clave para citar

Contaminación en Kepler: 60 % de acierto, 29 % → planeta · binarias de TESS → planeta 31 % · ruido realista → planeta 20–43 % · negativos difíciles: +0,2 con BLS y −0,03/−0,04 con catálogo · triaje 0,47 con un 1 % de falsas alarmas.

## Figuras

**Tipos de falso positivo en el modelo final** (puntos 1–3):

![Errores por tipo](../docs/figuras/f19_errores_tipo_final.png)

**Negativos difíciles: catálogo frente a BLS** (punto 6):

![Negativos difíciles](../docs/figuras/f18_negativos_dificiles.png)

**Triaje sin efeméride** (punto 7; las barras superiores son de esta sección y las de abajo, de la siguiente):

![Triaje](../docs/figuras/f20_triaje.png)

## Limitaciones que mencionar

- Las etiquetas de motivo de TESS son ruidosas (un tercio solo dice «TFOP FP»).
- En val hay pocos FP de TESS por tipo (26–32).
- Las precisiones con prevalencias realistas ignoran los FP; son una aproximación.

## Código

`scripts/checks/error_analysis_final.py`, `scripts/models/hard_negatives.py`, `scripts/checks/triage_val.py` y `scripts/data/build_bls_peaks.py`.

## Fuentes

- Thompson et al. (2018), motivos del Robovetter: https://arxiv.org/abs/1710.06758
- ExoFOP-TESS: https://exofop.ipac.caltech.edu/tess/
- Yu et al. (2019), AstroNet-Vetting: https://arxiv.org/abs/1904.02726
- Valizadegan et al. (2022), ExoMiner: https://arxiv.org/abs/2111.10009
- Kovács et al. (2002), BLS y SDE: https://arxiv.org/abs/astro-ph/0206099
