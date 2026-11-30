# Guía para redactar: qué herramientas existen ya

## La sección en 30 segundos

Antes de construir una herramienta propia, **revisaste lo que ya existía**, y casi todo lo que habías planeado **ya estaba hecho**: planificadores de observación, priorización de candidatos, clasificadores mejores que el tuyo (ExoMiner++) y búsqueda oficial. Esto te obligó a **reorganizar el proyecto** y a definir qué aporta de verdad: **portabilidad demostrada, evaluación prospectiva y explicación en español para no expertos**.

Si el lector solo se queda con una frase: *«antes de construir, mira qué existe; lo que quede sin cubrir es tu aportación»*.

## Cómo está organizada la sección

Cada punto: **Qué hiciste** · **Por qué** · **Qué salió** · **Para escribirlo**. Esta sección es de revisión, no de experimentos.

---

## 1. El plan inicial

**Qué querías hacer.** Una herramienta para **aficionados** con tres funciones:
1. **Recomendar** qué candidato observar esta noche.
2. **Informar** de un candidato (con la probabilidad de que sea planeta).
3. **Buscar** tránsitos en una estrella.

**Tu regla.** Fijada de antemano: si algo igual ya existe, se replantea antes de seguir. Construir algo que ya existe es tiempo perdido.

**Para escribirlo.** Explica la motivación (para quién) y la regla.
- Frase para arrancar: *«La idea inicial era construir una herramienta para astrónomos aficionados. Antes de empezar, revisé qué existía ya…»*

---

## 2. Lo que existe

**Qué hiciste.** Búsqueda web de herramientas para aficionados y para profesionales. Para cada una anotaste qué hace, para quién es y con qué parte de tu plan coincide.

**Qué encontraste.**

| Para qué | Herramientas | Para quién |
|---|---|---|
| **Planificar** observaciones | Tapir/Swarthmore Transit Finder, servicio de tránsitos del Exoplanet Archive, ExoClock (Ariel), Exoplanet Watch con EXOTIC | aficionados y profesionales |
| **Priorizar** candidatos | prioridades del TFOP en ExoFOP (de ~5 300 TOIs abiertos, 427 con prioridad máxima) | profesionales (y pro-am) |
| **Clasificar** | ExoMiner++ (~150 000 señales puntuadas), LEO-Vetter, TRICERATOPS | profesionales |
| **Buscar e inspeccionar** | SPOC y QLP (tuberías oficiales), Planet Hunters TESS, LATTE | profesionales y ciencia ciudadana |

**Para escribirlo.** Pon la tabla (añade una columna de enlace si quieres) y cuenta cómo buscaste.

---

## 3. Tu dato propio: ¿cuántos candidatos puede observar un aficionado?

**Qué hiciste.** Con los datos de ExoFOP, contaste:
- **4 813 TOIs sin resolver.**
- De ellos, **~793 asequibles** para un aficionado: estrella con Tmag < 12 (suficientemente brillante) y profundidad > 3 000 ppm (caída de al menos 0,3 %, detectable con un telescopio pequeño).

**Para escribirlo.** Explica por qué esos criterios son realistas para un telescopio de aficionado (revisa en tus notas de dónde salieron los umbrales y cítalo).

---

## 4. La conclusión: ¿qué aportaría cada idea?

**Qué salió.**

| Idea | Qué existe | Qué aportarías | Veredicto |
|---|---|---|---|
| Recomendar qué observar | planificadores + prioridades del TFOP | solo juntarlo para aficionados | sería una integración, no algo nuevo |
| Informar con probabilidades | ExoMiner++ (PR-AUC ~0,98) | tu modelo da 0,70–0,77 | no aporta |
| Buscar tránsitos | SPOC, QLP, Planet Hunters | tu detector tocó techo (sección 12) | lo hacen mejor otros |

**Para escribirlo.** Una frase por idea: qué existe, qué aportarías y el veredicto. Es la parte de «no reinventar la rueda».

---

## 5. Lo que sí es tuyo

**Tres aportaciones que no ofrecen las otras herramientas:**
1. **Portabilidad demostrada:** un modelo que solo usa la curva, medido en telescopios no vistos (sección 07).
2. **Evaluación prospectiva:** comparar tus predicciones con las de ExoMiner++ y el TFOP sobre candidatos que se resolverán en el futuro (sección 16).
3. **Explicación en español para no expertos.**

**Para escribirlo.** Formúlalo como **propuesta de valor**: qué ofrece el proyecto que otros no.

---

## 6. La decisión: reorganizar el proyecto

**Qué decidiste.** Reorganizar el resto del proyecto en fases nuevas:
- **6:** mejora del modelo en TESS.
- **7:** investigación.
- **8:** herramienta explicativa para aficionados y astrónomos.
- **9:** web, ingeniería y documentación.

Posible colaboración con **DIPS Ojos** (Universidad de Oviedo y Sociedad Astronómica Asturiana Omega).

**Para escribirlo.** Preséntalo como una **decisión de producto basada en evidencia**: cambiaste el plan porque los datos (lo que ya existía) lo pedían.

---

## Glosario rápido

- **TOI** (*TESS Object of Interest*): candidato de TESS.
- **TFOP:** programa de seguimiento de TESS que confirma o descarta candidatos.
- **ExoFOP:** plataforma donde se comparten los candidatos y sus prioridades.
- **Tmag:** magnitud (brillo) de la estrella en la banda de TESS; menor = más brillante.
- **ppm:** partes por millón; 3 000 ppm = 0,3 % de caída de brillo.
- **Pro-am:** colaboración entre profesionales y aficionados.

## Datos clave para citar

4 813 TOIs abiertos · 793 asequibles · 427 con prioridad TFOP máxima · ExoMiner++ con ~147 568 señales puntuadas.

## Figuras

Esta sección no necesita una gráfica: funciona mejor con una **tabla** de herramientas (puntos 2 y 4).

## Limitaciones que mencionar

- La revisión se hizo con búsquedas web; algunos detalles, como los criterios de ExoClock, no se pudieron verificar.

## Fuentes

- Swarthmore Transit Finder: https://astro.swarthmore.edu/transits/
- Exoplanet Archive, tránsitos y efemérides: https://exoplanetarchive.ipac.caltech.edu/docs/transit/transit_home.html
- TFOP: https://heasarc.gsfc.nasa.gov/docs/tess/tfop.html y https://tess.mit.edu/followup
- ExoFOP-TESS: https://exofop.ipac.caltech.edu/tess/
- ExoClock (Kokori et al.): https://arxiv.org/abs/2012.07478
- Exoplanet Watch: https://science.nasa.gov/citizen-science/exoplanet-watch/target-lists/
- ExoMiner++: https://arxiv.org/abs/2502.09790
- LEO-Vetter: https://arxiv.org/abs/2509.10619
- TRICERATOPS (Giacalone et al. 2021): https://arxiv.org/abs/2002.00691
- LATTE: https://pypi.org/project/tessLATTE/0.1.14
- Planet Hunters TESS (BAA): https://britastro.org/wp-content/uploads/2019/06/Planet-hunters-TESS.pdf
- Herramientas de TESS (HEASARC): https://heasarc.gsfc.nasa.gov/docs/tess/data-analysis-tools.html
- DIPS Ojos: https://dipsojos.uniovi.es
