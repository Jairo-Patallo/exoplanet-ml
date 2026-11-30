# Guía para redactar: tránsitos individuales (¿se pierde información al plegar?)

## La sección en 30 segundos

Al plegar la curva, todos los tránsitos se **promedian en uno**, y se pierden las diferencias entre ellos. Pensabas construir un **Transformer** que mirara cada tránsito por separado, pero eso costaba semanas. Así que primero hiciste una **prueba barata** (menos de un día) para medir si esa información existe y aporta algo. Resultado: en TESS **no aporta nada** a la red (+0,000), así que no se recomienda el Transformer. Pero por el camino conseguiste dos cosas útiles: un **test par/impar mucho mejor calibrado** y una **lista de planetas de Kepler con tránsitos irregulares** (interesante para DIPS Ojos).

Si el lector solo se queda con una frase: *«antes de construir algo caro, comprueba con una prueba barata si hay algo que ganar»*.

## Cómo está organizada la sección

Cada punto: **Qué hiciste** · **Por qué** · **Qué salió** · **Para escribirlo**.

---

## 1. La pregunta: ¿qué borra el plegado?

**Qué pasa al plegar.** Superpones todos los tránsitos y te quedas con la **media**. Si los tránsitos eran distintos entre sí, esa diferencia desaparece.

**Ejemplos de lo que se pierde:**
- **Binaria con periodo a la mitad:** dos estrellas con eclipses de distinta profundidad. Si usas la mitad del periodo real, los eclipses grandes y pequeños se alternan y, al promediar, parecen todos iguales.
- **Un tránsito raro:** un evento aislado distinto al resto (un artefacto, una mancha).
- **Profundidad variable:** tránsitos que cambian con el tiempo.

**Para escribirlo.** Ilustra cada ejemplo con un dibujo o una curva real.
- Frase para arrancar: *«Plegar la curva tiene un coste: todos los tránsitos se resumen en uno medio. ¿Se pierde algo importante?»*

---

## 2. Probar barato antes de construir

**Qué decidiste.** En lugar de construir directamente el Transformer (semanas), calcular unas pocas medidas por tránsito y ver si mejoran la red (menos de un día).

**Por qué.** Si la prueba barata sale negativa, te ahorras semanas. Si sale positiva, ya sabes que vale la pena.

**Para escribirlo.** Explica qué te ahorraste. Es una buena práctica de cualquier equipo.

---

## 3. Cómo mediste cada tránsito

**Qué hiciste.** Para cada tránsito, ajustaste **la forma media de los demás tránsitos** (no la suya propia), dejando libre solo la amplitud (la profundidad). Así sabes si ese tránsito es más profundo, menos o igual que el resto.

**Por qué con los demás.** Si incluyes el propio tránsito en la media, lo estás comparando consigo mismo y las diferencias se reducen artificialmente.

**El fallo de la primera versión.** Al principio medías simplemente la media de los puntos centrales del tránsito. En binarias con forma de V y cadencia de 30 minutos daba **variaciones falsas**: según dónde cayeran los puntos respecto al fondo de la V, la «profundidad» cambiaba. Ajustar la forma completa lo resolvió.

**Para escribirlo.** Incluye una figura de un tránsito individual con su ajuste. Cuenta el fallo como ejemplo de depuración.

---

## 4. El ruido rojo y los «tránsitos falsos»

**Qué es el ruido rojo.**
- **Ruido blanco:** cada punto varía al azar, independiente de sus vecinos. Al promediar varios puntos, se cancela.
- **Ruido rojo:** variaciones **lentas**, los puntos vecinos suben o bajan juntos. Al promediar, **no se cancela** tanto.

**El problema.** Los tests clásicos suponen ruido blanco. Con ruido rojo, subestiman la incertidumbre → los **z salen inflados** → «detectas» diferencias que no existen.

**Qué hiciste.** Mediste el ruido real con **«tránsitos falsos»**: aplicaste el mismo procedimiento en zonas de la curva **sin tránsito**. Lo que varían ahí es ruido puro, y te da la escala correcta.

**Para escribirlo.** Compara ruido blanco y rojo con un ejemplo, y explica la consecuencia (z inflados, falsas detecciones).

---

## 5. Las tres medidas

**Qué calculaste.**

| Medida | Qué detecta |
|---|---|
| **Diferencia par/impar** | si los tránsitos pares son distintos de los impares → binaria con periodo a la mitad |
| **Dispersión entre tránsitos** | si los tránsitos varían más de lo que explica el ruido |
| **Tránsito más desviado** | si hay uno raro |

**Por qué no deben depender del número de tránsitos.** Más tránsitos = más datos = medidas más precisas. Si la medida depende de eso, vuelve a aparecer el **atajo del número de tránsitos** (las clases tienen distinto número de tránsitos, sección 14). Por eso se normalizaron.

**Para escribirlo.** Una frase por medida y cómo se normaliza.

---

## 6. El criterio fijado antes de mirar

**Qué hiciste.** Antes de ver el resultado, escribiste qué mejora mínima tendría que dar para considerar que vale la pena. Comparaste con la red usando **predicciones fuera de muestra** (la red predice casos que no vio al entrenar).

**Por qué.** Si decides el criterio después, es fácil autoengañarse («bueno, +0,005 ya es algo»).

**Para escribirlo.** Di qué mejora mínima esperabas (búscala en tus notas) y por qué fijarla antes.

---

## 7. Resultado

**Qué salió.**

| Misión | ¿Ayudan las medidas por tránsito? |
|---|---|
| TESS | **no**: +0,000 [−0,005, +0,005]; entre los que la red llama planeta, AUC 0,515 (≈ no separa) |
| Kepler y K2 | la dispersión separa sola (AUC ~0,67), **pero la red ya lo sabe**: no añade nada |

**Para escribirlo.** Interpreta con el IC (incluye el 0) y explica que AUC 0,515 ≈ moneda al aire.

---

## 8. Por qué no funcionó en TESS

**Interpretación.**
- En TESS, con **6–9 tránsitos** de un solo sector, **cada tránsito tiene muy poca señal**: no se pueden comparar bien entre sí.
- Las binarias que se escapan en TESS **no** son del tipo de «eclipses alternos»: el par/impar no las iba a pillar.

**Siguiente palanca.** Una **vista del eclipse secundario** y una **vista local de más resolución**.

**Para escribirlo.** Explica por qué no funcionó y propone el siguiente paso con su justificación.

---

## 9. Lo que sí ganaste

**Qué salió.**
- **Un test par/impar calibrado.** En planetas reales (que no deberían dar diferencia par/impar), la proporción con |z| > 3 baja del **14,5 % al 5 %**. Antes, el test «veía» diferencias falsas en 1 de cada 7 planetas.
- **Planetas de Kepler irregulares.** El **19 %** tienen tránsitos más irregulares de lo esperado: candidatos a **manchas estelares** o **TTV** (variaciones en el momento del tránsito causadas por otros planetas). Conecta con DIPS Ojos.

**Para escribirlo.** Preséntalo como **subproducto científico útil**, aunque la hipótesis principal no se cumpliera.

---

## 10. Corrección colateral

**Qué pasó.** El código no encontraba los archivos de la campaña 10 de K2 (44 estrellas). Lo descubriste y lo arreglaste.

**Para escribirlo.** Breve: probar con datos reales descubre errores ocultos.

---

## Glosario rápido

- **Plegado / tránsito medio:** superponer todos los tránsitos y promediarlos.
- **Ruido blanco / rojo:** independiente punto a punto / con variaciones lentas.
- **z:** cuántas desviaciones típicas se aleja una medida de lo esperado. |z| > 3 suele considerarse significativo.
- **TTV** (*Transit Timing Variations*): variaciones del momento del tránsito por la gravedad de otros planetas.
- **Prueba de viabilidad:** experimento barato para decidir si vale la pena uno caro.
- **Predicciones fuera de muestra:** predicciones sobre datos que el modelo no vio al entrenar.

## Datos clave para citar

6 650 estrellas analizadas · ganancia en TESS +0,000 · AUC 0,515 entre los que la red llama planeta · par/impar en planetas 14,5 % → 5 % · 19 % de planetas de Kepler con dispersión > 3.

## Figuras

**Resultado: los rasgos por tránsito no añaden nada a la red** (punto 7):

![Tránsitos individuales](../docs/figuras/f23_transitos_individuales.png)

**El nuevo test par/impar, mejor calibrado** (punto 9):

![Calibración par/impar](../docs/figuras/f29_calibracion_par_impar.png)

## Limitaciones que mencionar

- Que estos tres rasgos no ganen no demuestra que no exista *ninguna* información por tránsito; solo que los mecanismos principales no aportan.
- El test par/impar no llega al 0,3 % teórico (puede ser física real).

## Código

`src/exoplanet/features.py` (función `transit_features`, con 3 tests), `scripts/data/build_transit_feats.py` y `scripts/checks/transit_feats_check.py`.

## Fuentes

- Pont, Zucker y Queloz (2006), ruido rojo en tránsitos: https://arxiv.org/abs/astro-ph/0608597
- Carter y Winn (2009), ruido correlacionado: https://arxiv.org/abs/0909.0747
- Holman y Murray (2005) y Agol et al. (2005), TTV: Science 307 y MNRAS 359.
- Thompson et al. (2018), test par/impar del Robovetter: https://arxiv.org/abs/1710.06758
- DIPS Ojos: https://dipsojos.uniovi.es
