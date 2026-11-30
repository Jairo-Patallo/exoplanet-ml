# Guía para redactar: los ejemplos «sin señal» y los atajos

## La sección en 30 segundos

Para que el modelo aprenda a decir «aquí no hay tránsito», necesitabas ejemplos de estrellas sin tránsito, y los del dataset no servían. Así que **los fabricaste** con estrellas reales sin candidato conocido. Lo difícil fue que el modelo no los distinguiera **por cómo se fabricaron** (más datos, otra campaña, otro brillo) en vez de por la ausencia de tránsito. Para controlarlo, mediste los **atajos** en cada versión y fuiste corrigiendo hasta dejarlos bajos y explicados.

Si el lector solo se queda con una frase: *«si puedes adivinar la clase sin mirar el tránsito, algo va mal»*.

## Cómo está organizada la sección

Cada punto: **Qué hiciste** · **Por qué** · **Qué salió** · **Para escribirlo**.

---

## 1. Por qué hacen falta ejemplos «sin señal»

**Qué viste.** El dataset traía una clase NO_SIGNAL, pero sus curvas plegadas eran **todo ceros**: inservibles. Además, un modelo podría reconocerlos simplemente porque son ceros (un atajo).

**Por qué importa.** Sin ejemplos de «sin señal», el modelo solo sabe decir «planeta» o «FP», nunca «aquí no hay nada». En una búsqueda real, la inmensa mayoría de las estrellas no tienen nada.

**Para escribirlo.**
- Explica para qué sirve la tercera clase.
- Cuenta por qué los del dataset no servían.
- Frase para arrancar: *«Un detector útil debe saber decir también que no hay tránsito. El dataset incluía una clase sin señal, pero…»*

---

## 2. Qué es un atajo y cómo lo mediste

**Qué es un atajo.** Una diferencia artificial entre clases que el modelo aprovecha para acertar **sin aprender física**. Da buena nota en validación y falla en la realidad.

Ejemplo: si los planetas tienen curvas más largas que los «sin señal» (porque TESS observa más lo interesante), el modelo puede aprender «curva larga = planeta».

**El test de atajo.** Entrenas un clasificador que solo ve lo que **no debería importar**: la curva con el tránsito tapado, o los metadatos del proceso (número de puntos, días de datos…). Mides su AUC:
- **AUC ≈ 0,5:** no puede adivinar la clase → no hay atajo.
- **AUC lejos de 0,5:** adivina la clase sin ver el tránsito → hay atajo.

**Para escribirlo.**
- Define atajo con un ejemplo.
- Describe el test en dos frases.
- Frase guía: *«si puedes adivinar la clase sin mirar el tránsito, algo va mal»*.

---

## 3. La historia de cómo quitaste el atajo

*Es una buena historia de depuración: cuéntala como un diario.*

**Qué hiciste.** Cada versión: medir atajo → entender la causa → arreglar → volver a medir.

| Versión | Atajo (AUC) | Qué pasaba / qué cambiaste |
|---|---|---|
| Negativos al azar, con todos los sectores | K2 0,90 · TESS 0,83 | los planetas tienen más sectores de datos, porque TESS vuelve a observar lo interesante |
| 1 segmento por estrella | TESS 0,70 | igualas la cantidad de datos |
| Emparejar cada positivo con una estrella del mismo sector y brillo | TESS 0,51 | ahora solo difieren en la señal |
| Efeméride prestada de un planeta del mismo sector | K2 0,84 · TESS 0,55 | el periodo y momento se toman de un planeta real |

**El fallo curioso de la campaña 10 de K2.** Se publicó en dos mitades pero con un solo número, así que 18 planetas se quedaban sin pareja. Es un buen ejemplo de cómo un detalle de los datos rompe el emparejamiento.

**Para escribirlo.**
- Apóyate en la figura de evolución.
- Formato: hipótesis → arreglo → nueva cifra.
- Remarca que cada arreglo vino de **entender una causa**, no de probar cosas al azar.

---

## 4. Estrellas con dos nombres

**Qué viste.** Algunas «estrellas sin señal» eran en realidad candidatos de **otra misión**, con otro número de catálogo.

**Qué hiciste.** Excluiste todo lo que estuviera a menos de 2″ de cualquier candidato conocido.

**Para escribirlo.** Preséntalo como un problema general: el mismo objeto con nombres distintos en catálogos distintos es un fallo típico al cruzar datos.

---

## 5. Lo que queda: atajo aceptado frente a física legítima

**Qué salió** (muestra completa, tránsito tapado):

| Comparación | AUC (Kepler / K2 / TESS) | ¿Qué es? |
|---|---|---|
| Planetas vs sin señal | 0,60 / 0,59 / 0,55 | atajo **débil y real**: el **sesgo de detección** |
| FP vs sin señal (K2) | 0,84 | **no es atajo**: es física |

- **Sesgo de detección:** los planetas se descubren más fácilmente en estrellas tranquilas (poco ruidosas). Así que «estrella tranquila» se asocia algo a «planeta». No es un error tuyo, es cómo se descubren los planetas. Se **acepta y se declara**.
- **FP vs sin señal:** los FP tienen cosas fuera del tránsito (eclipses secundarios, variabilidad de la estrella). Eso es física que el modelo **debe** aprender.

**Para escribirlo.**
- La idea más madura de la sección: distinguir **atajo** (artefacto del proceso) de **señal física legítima**.
- Explica por qué el sesgo de detección se acepta: quitarlo exigiría negativos menos realistas.

---

## 6. La regla de diseño que sale de aquí

**Qué decidiste.** El modelo **nunca** recibe metadatos del proceso: número de puntos, días de datos, cadencia, número de tránsitos. En K2 todavía delatan la clase.

**Para escribirlo.** Formúlalo como regla general: cualquier dato sobre *cómo se observó* puede delatar la clase; el modelo solo debe ver *lo que se observó*.

---

## 7. Números finales

**Qué salió.** 8 582 negativos (Kepler 6 560, TESS 1 624, K2 398): **uno por cada positivo** (1:1). Reproducibles byte a byte (semillas y listas fijas).

**Para escribirlo.**
- Comenta que 1:1 **no** refleja la realidad, donde hay muchísimas más estrellas sin nada que planetas (enlaza con la sección 11).
- Menciona la reproducibilidad como práctica de producción.

---

## 8. La limitación descubierta después (puente con BLS)

**Qué descubriste más tarde.** Estos negativos son **demasiado fáciles**: una estrella tranquila con una efeméride prestada da una curva casi plana. Pero en una búsqueda real, lo que engaña es el **ruido que parece un tránsito**, que es otra cosa.

**Para escribirlo.** Admítelo como limitación descubierta a posteriori y di que el proyecto la detectó y la trató (negativos difíciles, sección 11).

---

## Glosario rápido

- **Atajo** (*shortcut learning*): pista artificial que permite acertar sin aprender lo que importa.
- **Test de atajo:** tapar lo importante y ver si aún se acierta.
- **Sesgo de detección:** los planetas son más fáciles de encontrar en estrellas poco ruidosas.
- **Emparejamiento:** cada negativo comparte sector y brillo con su positivo, para que solo difieran en la señal.
- **Efeméride:** periodo y momento de un tránsito.
- **Sector / campaña:** cada periodo de observación de TESS / K2.

## Datos clave para citar

- Evolución del atajo en TESS: 0,83 → 0,70 → 0,51 → 0,55.
- Atajo final de los planetas: 0,55–0,60.
- 8 582 negativos 1:1.

## Figuras

**Evolución del atajo** (la figura de la sección, punto 3):

![Evolución del atajo](../docs/figuras/f27_atajos_evolucion.png)

**Atajo final con el tránsito tapado** (punto 5):

![Atajos finales](../docs/figuras/f04_atajos.png)

**Cómo se ve una estrella sin señal frente a un planeta** (fila inferior de la galería):

![Galería global](../docs/figuras/f03_galeria_global.png)

## Limitaciones que mencionar

- Queda un atajo débil para los planetas (sesgo de detección), aceptado.
- Los negativos son «fáciles» frente al ruido real de una búsqueda. Mejora propuesta: usar falsas alarmas reales (los conjuntos invertido y desordenado de Kepler DR25, las FA de TESS).
- No se emparejó por el ruido de la estrella: quitaría el sesgo de detección pero haría los negativos menos realistas.

## Código

`src/exoplanet/negatives.py`, `scripts/data/build_negatives.py`, `scripts/data/build_sample.py --negatives` y `scripts/checks/shortcut_negatives.py`.

## Fuentes

- MAST: https://archive.stsci.edu/
- Lightkurve: https://docs.lightkurve.org/
- Thompson, S. E. et al. (2018), conjuntos invertido y desordenado de DR25: https://arxiv.org/abs/1710.06758
- NASA Exoplanet Archive, datos simulados de Kepler DR25: https://exoplanetarchive.ipac.caltech.edu/docs/KeplerSimulated.html
- Geirhos, R. et al. (2020), *Shortcut learning in deep neural networks*: https://arxiv.org/abs/2004.07780
