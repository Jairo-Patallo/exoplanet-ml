# Guía para redactar: predicciones congeladas (v1) sobre los candidatos abiertos

## La sección en 30 segundos

Predijiste los **3 536 candidatos de TESS sin resolver** que tenían una curva usable. Guardaste las predicciones con **huellas digitales** (hashes) y las publicaste en GitHub con la etiqueta **`v1`**. Así, cuando el TFOP resuelva esos candidatos (meses o años), podrás comprobar si acertaste, y compararte con ExoMiner++ y con las prioridades del TFOP. Por el camino descubriste y resolviste un problema real: la **deriva de la efeméride**.

Si el lector solo se queda con una frase: *«predigo hoy, en un sobre cerrado, lo que se sabrá mañana»*.

## Cómo está organizada la sección

Cada punto: **Qué hiciste** · **Por qué** · **Qué salió** · **Para escribirlo**.

---

## 1. Qué es una validación prospectiva

**La idea.** Toda la evaluación anterior usa casos **con respuesta conocida**, y siempre queda la duda de si alguna decisión se tomó, sin querer, mirándolas. Una **validación prospectiva** elimina esa duda: predices **hoy** casos cuya respuesta **todavía no existe**, y compruebas después.

**Analogía.** Es como rellenar la quiniela, meterla en un sobre cerrado ante notario y abrirla después del partido. Nadie puede decir que la cambiaste.

**Ventaja extra.** Te permite compararte **a ciegas** con ExoMiner++ y con las prioridades del TFOP.

**Para escribirlo.**
- Frase para arrancar: *«Todas las evaluaciones anteriores usan casos cuya respuesta ya se conocía. La prueba más exigente es predecir casos cuya respuesta aún no existe…»*

---

## 2. Qué se predijo

**Qué hiciste.** Para cada TOI en estado PC (candidato planetario sin resolver), descargaste 1 sector de datos de 2 minutos, lo plegaste **igual que al entrenar** y predijiste con el modelo final + la temperatura de TESS.

**El embudo:**

| Paso | Cantidad | Motivo de la pérdida |
|---|---|---|
| TOIs en PC | 4 813 | |
| Con periodo | 4 737 | 76 sin periodo |
| Con curva usable | **3 536** | 756 sin datos de 2 min; 444 con pocos tránsitos o huecos |

**Para escribirlo.** Una figura o tabla de embudo con el motivo de cada pérdida.

---

## 3. Qué guardaste por candidato

**Qué guardaste.**
- Las **3 probabilidades** (planeta, FP, sin señal).
- **P(planeta | señal):** la probabilidad de que sea planeta **sabiendo que hay una señal**. Se calcula como P(planeta) / (P(planeta) + P(FP)).
- La puntuación de **ExoMiner++** (disponible para 2 007 TOIs).
- Las **prioridades del TFOP**.

**Por qué P(planeta | señal) es la cifra útil.** Un TOI ya es una señal detectada; la pregunta real no es «¿hay algo?», sino «¿lo que hay es un planeta o un FP?».

**Para escribirlo.** Explica la probabilidad condicionada con palabras sencillas: «de cada 100 señales como esta, cuántas serían planetas».

---

## 4. Cómo demuestras que no lo cambiaste

**Qué hiciste.** Calculaste el **hash SHA-256** de todo: pesos del modelo, temperatura, vistas, tablas de ExoFOP y ExoMiner++ y predicciones. Lo guardaste en un **manifiesto** y creaste la etiqueta pública **`v1`** en GitHub.

**Qué es un hash.** Una **huella digital** de un archivo: un código corto que cambia por completo si cambias un solo byte. Si dentro de un año alguien recalcula el hash y coincide, el archivo es exactamente el mismo.

**Regla.** Una mejora futura **no** sustituye a v1: se congela aparte como **v2**.

**Para escribirlo.** Explica el hash en una frase y por qué garantiza reproducibilidad y trazabilidad.

---

## 5. El problema de la deriva de la efeméride

*La parte más interesante de la sección: dale espacio.*

**Qué es.** El periodo de un TOI se conoce con un pequeño error. Ese error **se acumula con cada órbita**, como un reloj que atrasa un segundo al día: al cabo de un año, va 6 minutos tarde. Si predices un tránsito muchas órbitas después, puedes estar mirando en el sitio equivocado.

**Cómo apareció.**
- Al principio elegías el sector con **más tránsitos**.
- En el **8 %** de los TOIs, el error acumulado era **mayor que la duración del tránsito**: estabas plegando en el sitio equivocado.
- El **54 %** de esos salía «sin señal» (lógico: no había tránsito donde mirabas).

**Por qué no pasaba al entrenar.** Las efemérides de los objetos ya resueltos están **refinadas** (con muchas observaciones). Las de los TOIs abiertos, no.

**La solución.**
- Elegir el sector con **menor deriva**.
- Marcar como **inciertos** los que superan 0,25 duraciones de deriva.

**Qué salió.**

| Deriva (en duraciones del tránsito) | % «sin señal» |
|---|---|
| Baja | 4 % |
| 0,1–0,25 | 22 % |
| > 1 | 39 % |

**326 TOIs (9 %)** quedan marcados como inciertos.

**Lección.** El fallo **no estaba en el modelo**, sino en el **puente entre el catálogo y los datos**. Y solo aparece cuando usas el modelo con datos reales. Es el tipo de problema que un equipo real encuentra en producción.

**Para escribirlo.** Usa la figura de deriva frente a proporción de «sin señal». Cuéntalo como historia: síntoma → diagnóstico → solución.

---

## 6. Resultado

**Qué salió.** De los **3 210 fiables**:

| Predicción | Cantidad |
|---|---|
| Planeta | 2 564 |
| FP | 493 |
| Sin señal | 153 |

**Frente a ExoMiner++:** coinciden en el **76 %**, con una correlación de **0,37**.

**Por qué una correlación baja no es mala.** ExoMiner++ usa **más información** (centroide, datos de la estrella…). Es esperable que no coincidan en todo. Quién tiene razón se sabrá cuando se resuelvan.

**Para escribirlo.** Tabla de cruce con ExoMiner++ y presenta los resultados como **predicciones pendientes de validar**, no como descubrimientos.

---

## 7. Qué falta

**El plan.**
- **Cruzar periódicamente con ExoFOP** según se resuelvan los TOIs, y calcular las métricas (precisión, recall, PR-AUC) frente a ExoMiner++ y el TFOP.
- **Idea complementaria: validación pseudo-prospectiva por fecha de alerta.** Usar la fecha en que se anunció cada TOI para simular «predecir antes de saber» con casos que ya están resueltos. No es tan limpia como la prospectiva, pero da un resultado **hoy**. *(Concreta en tus notas cómo se definiría el corte de fechas.)*

**Para escribirlo.** Detalla cada cuánto cruzarás, qué métricas calcularás y la ventaja de la pseudo-prospectiva.

---

## Glosario rápido

- **TOI:** candidato de TESS. **PC:** *Planet Candidate*, sin resolver.
- **Disposición:** veredicto oficial (confirmado, FP, etc.).
- **Validación prospectiva:** predecir antes de que exista la respuesta.
- **Hash SHA-256:** huella digital de un archivo.
- **Manifiesto:** lista de archivos con sus hashes.
- **Deriva de la efeméride:** error del periodo acumulado con las órbitas.
- **P(planeta | señal):** probabilidad de planeta sabiendo que hay una señal.

## Datos clave para citar

3 536 TOIs · 3 210 fiables · 326 inciertos · 2 564 / 493 / 153 · coincidencia con ExoMiner++ del 76 % · deriva > 1 → 39 % «sin señal».

## Figuras

**Las predicciones v1:** distribución, comparación con ExoMiner++ y efecto de la deriva (la figura de la sección, puntos 5 y 6):

![TOIs v1](../docs/figuras/f24_tois_v1.png)

## Limitaciones que mencionar

- El corte de 0,25 duraciones se fijó antes de ver los datos; entre 0,1 y 0,25 ya se nota algo (22 % «sin señal»).
- La elección del sector usa la deriva, que el entrenamiento no necesitaba: es la única diferencia con la cadena de entrenamiento.
- Las disposiciones del TFOP tardan meses o años en llegar.

## Código

`scripts/data/build_toi_views.py`, `scripts/models/predict_tois.py` y `scripts/checks/toi_ephemeris_drift.py`; resultados en `results/toi/`.

## Fuentes

- ExoFOP-TESS: https://exofop.ipac.caltech.edu/tess/
- ExoMiner++: https://arxiv.org/abs/2502.09790 ; catálogo: https://doi.org/10.5281/zenodo.15466293
- TFOP: https://heasarc.gsfc.nasa.gov/docs/tess/tfop.html
- Guerrero et al. (2021), catálogo de TOIs: https://arxiv.org/abs/2103.12538
- MAST, curvas de TESS: https://archive.stsci.edu/missions-and-data/tess
