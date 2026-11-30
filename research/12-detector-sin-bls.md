# Guía para redactar: un detector sin BLS (red sobre la curva sin plegar)

## La sección en 30 segundos

En la sección 11 viste que el cuello de botella de la búsqueda era **BLS**: cuando no encontraba el periodo, todo lo demás fallaba. Así que entrenaste una red que **mira la curva entera, sin plegar**, y aprende a detectar tránsitos usando **tránsitos sintéticos** inyectados en curvas reales. Sola supera a BLS + CNN (**0,52 frente a 0,47** de recall con un 1 % de falsas alarmas), y combinando todo llega a **0,56**. Detecta ~90 % de los tránsitos claros (SNR > 30), pero tocó techo y cerraste esta línea.

Si el lector solo se queda con una frase: *«si el cuello de botella es BLS, prueba a prescindir de BLS»*.

## Cómo está organizada la sección

Cada punto: **Qué hiciste** · **Por qué** · **Qué salió** · **Para escribirlo**.

---

## 1. Por qué un detector sin BLS

**Qué pasaba.** BLS no encontraba el periodo correcto en una parte de los candidatos (~25–30 %, según la sección 11), y en esos casos el recall caía a 0,11.

**Idea.** Una red que no necesite plegar: que mire la curva tal cual y diga «aquí hay un tránsito» o no.

**Para escribirlo.** Una frase de enlace con la sección 11 basta.

---

## 2. Cómo funciona

**La entrada.**
- La curva **sin plegar**, aplanada a ciegas (sin saber dónde está el tránsito).
- Agrupada en **bloques de 30 minutos**: hasta 9 216 bloques ≈ 192 días.
- El brillo se expresa **en unidades del ruido de la estrella** (así una caída «vale» lo mismo en una estrella ruidosa que en una tranquila).
- Un segundo canal que **marca los huecos** (donde no hay datos), para que la red no los confunda con caídas.

**La red.** Una CNN 1D de 7 bloques, con **agregación global** al final (resume toda la curva en un vector, esté donde esté el tránsito).

**La clave: inyección de tránsitos sintéticos.**
- En cada época, cada curva «sin señal» recibe un **tránsito falso** con periodo, duración y SNR al azar (SNR entre 5 y 50), y pasa a ser «candidato».
- Ventajas:
  - **Etiquetas gratis:** sabes exactamente dónde está el tránsito porque lo pusiste tú.
  - **Miles de ejemplos** sin buscar nuevos planetas.
  - **Controlas la dificultad** (la SNR).
- Riesgo: los tránsitos inyectados son simples (trapecios) y **no imitan a los FP reales**.

**Para escribirlo.**
- Un esquema sencillo de entrada → red → salida.
- Explica la inyección como la idea central.
- Frase para arrancar: *«Para no depender de BLS entrené una red que recibe la curva completa, sin plegar. El problema es que harían falta miles de ejemplos de tránsitos; la solución fue inyectarlos…»*

---

## 3. Resultados

**Qué salió** (recall con un 1 % de falsas alarmas, 5 semillas):

| Método | Recall |
|---|---|
| SDE de BLS + CNN plegada (sección 11) | 0,473 |
| **Detector sin BLS, solo** | **0,525** |
| **Las tres puntuaciones juntas** | **0,564** |

**Por qué combinar ayuda.** El detector sin BLS mira **cosas distintas** que BLS: se equivocan en casos diferentes. Al combinarlos, uno cubre los fallos del otro.

**Para escribirlo.** Tabla comparativa + la explicación de por qué combinar ayuda.

---

## 4. Sensibilidad según lo clara que es la señal

**Qué es la SNR.** Relación señal/ruido: cuánto destaca el tránsito sobre el ruido de la estrella. SNR alta = tránsito clarísimo; baja = casi invisible.

**Qué salió.**
- SNR > 30: detecta **~90 %**.
- SNR 10–15: **44 %**.
- SNR < 15: menos de la mitad.

**Para escribirlo.** Usa la figura de recall frente a SNR (**curva de completitud**), la figura estándar en búsqueda de planetas.

---

## 5. El precio

**Qué salió.** Si quieres recuperar el **95 %** de los candidatos, tienes que dejar pasar **dos tercios del ruido**.

**Qué significa.** No sirve como filtro de «no se me escapa nada»: para eso dejaría pasar casi todo.

**Para escribirlo.** Una o dos frases con la consecuencia práctica.

---

## 6. Variantes, y una lección sobre las semillas

**Qué probaste.** Inyecciones más débiles, una red el doble de ancha y más semillas. **Ninguna mejora.**

**La lección.** Tu primera prueba dio **0,554**, pero fue una **semilla afortunada**: la media de una sola semilla es **0,498 ± 0,024**.

**Para escribirlo.** Lección metodológica: **informar siempre media ± desviación entre semillas, nunca la mejor**. Si no, sobreestimas.

---

## 7. Cierre de la línea

**Qué decidiste.** Cerrar esta línea:
- Tocó techo.
- La búsqueda ya la hacen mejor las tuberías oficiales (SPOC, QLP) y Planet Hunters TESS.
- Ya existe un Transformer para TESS (Salinas et al. 2025).

**Si se retoma.** Un detector **por punto** (U-Net, como PANOPTICON): en vez de decir «hay tránsito en esta curva», marca **en qué puntos** está.

**Para escribirlo.** Explica que cerrar una línea es una decisión válida de coste/beneficio y deja la puerta abierta.

---

## Glosario rápido

- **Curva sin plegar:** la serie temporal tal cual, sin superponer tránsitos.
- **Inyección y recuperación:** meter señales falsas conocidas para entrenar o medir lo que detecta un sistema.
- **SNR:** relación señal/ruido.
- **Curva de completitud:** porcentaje detectado en función de la SNR.
- **Variabilidad entre semillas:** el mismo modelo, con distinta semilla, da resultados distintos.
- **Agregación global:** resumir toda la serie en un vector (p. ej. con la media o el máximo).
- **U-Net:** red que da una predicción por cada punto de la entrada.

## Datos clave para citar

0,525 sola · 0,564 combinada · 90 % con SNR > 30 · 44 % con SNR 10–15 · media de una semilla 0,498 ± 0,024.

## Figuras

**Triaje: comparación de métodos** (punto 3; las barras inferiores son las de esta sección):

![Triaje](../docs/figuras/f20_triaje.png)

**Sensibilidad por SNR** (punto 4):

![Sensibilidad](../docs/figuras/f21_sensibilidad_snr.png)

## Limitaciones que mencionar

- La SNR de los candidatos reales se estimó con la profundidad de la vista local, que es poco fiable con señales débiles.
- Los tránsitos inyectados son trapezoidales, más simples que los reales.

## Código

`scripts/data/build_series.py`, `scripts/models/series_cnn.py` y `scripts/checks/series_ensemble.py`; series en `data/sample/series`.

## Fuentes

- PANOPTICON (2025): https://arxiv.org/abs/2409.03466
- Salinas et al. (2025), Transformer en TESS, MNRAS 538, 2031.
- Kovács et al. (2002), BLS: https://arxiv.org/abs/astro-ph/0206099
- Mandel y Agol (2002), forma del tránsito: https://arxiv.org/abs/astro-ph/0210099
- Planet Hunters TESS: https://www.zooniverse.org/projects/nora-dot-eisner/planet-hunters-tess
