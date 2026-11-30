# Guía para redactar: el estado del arte

## La sección en 30 segundos

Desde 2018 varios grupos clasifican tránsitos con redes neuronales: AstroNet, AstroNet-K2, AstroNet-Vetting, ExoMiner y ExoMiner++. **Todos entrenan y evalúan en el mismo telescopio**, y los mejores usan información que tú **no usas a propósito** (centroide, parámetros de la estrella…). Tu aportación no es superarlos en precisión, sino **medir si un modelo que solo mira la curva funciona en un telescopio que no ha visto**.

Si el lector solo se queda con una frase: *«ellos responden "¿cómo de bien funciona en este telescopio?"; yo respondo "¿funciona en otro?"»*.

## Cómo está organizada la sección

Cada punto: **Qué contar** · **Por qué** · **Para escribirlo**. Esta sección es más de lectura que de experimentos.

---

## 1. Los trabajos de referencia

**Qué contar.** Lo mejor es **una tabla**. Columnas sugeridas: trabajo, misión, qué ve el modelo, tipo de negativos, cómo parte los datos, métrica y cifra.

| Trabajo | Misión | Qué aportó | Cifra |
|---|---|---|---|
| **AstroNet** (2018) | Kepler | CNN de dos vistas (global y local). **Tu red es esta.** | ROC-AUC 0,988 |
| **AstroNet-K2** (2019) | K2 | la adapta a K2; con precisión 1 solo recupera el 20 % → «necesita supervisión humana» | ROC-AUC 0,988 |
| **AstroNet-Triage/Vetting** (2019) | TESS | separa planeta de binaria en TESS | AP 0,693 |
| **ExoMiner** (2022) | Kepler | usa además centroide, par/impar, secundario y datos de la estrella | PR-AUC 0,995 |
| **ExoMiner++** (2025) | TESS | publica puntuaciones para ~150 000 señales | PR-AUC 0,976 |

**Para escribirlo.**
- Para cada trabajo, una frase de qué aportó y qué tomaste de él.
- Frase para arrancar: *«La clasificación de tránsitos con redes neuronales comenzó con AstroNet (Shallue y Vanderburg, 2018), una red convolucional que…»*

---

## 2. Por qué no puedes comparar directamente tus cifras con las suyas

**Qué contar.** Cinco motivos. Para cada uno, di **en qué dirección** cambia la cifra:

| Motivo | Efecto en su cifra |
|---|---|
| Prueban en el **mismo telescopio** con el que entrenan | la infla (tú mides en uno no visto) |
| Sus negativos son sobre todo señales que no son tránsitos, **fáciles** de rechazar | la infla |
| AstroNet parte los datos al azar **por señal**: la misma estrella puede estar en entrenamiento y en prueba | la infla (fuga) |
| ExoMiner usa **información extra** (centroide, estrella) | la sube legítimamente, pero no es comparable |
| Parten de la efeméride de una **tubería de detección** del propio telescopio | problema distinto al tuyo |

**Idea general.** Comparar métricas sin comparar protocolos es engañoso.

**Para escribirlo.** La tabla del punto 1 + esta lista. Frase para arrancar: *«Estas cifras no son directamente comparables con las de este trabajo, por cinco motivos…»*

---

## 3. Dónde te sitúas

**Qué contar.**
- Tu LOMO en TESS, solo planeta frente a FP: **PR-AUC 0,704**, parecido al **0,693** de AstroNet-Vetting, que **sí** vio TESS al entrenar. Es la comparación más justa.
- Con el modelo final, en el test de TESS: **0,766**.
- ExoMiner++ (0,976) es el **techo**: la diferencia es lo que aporta la información que tú no usas.

**Para escribirlo.** Sitúate con humildad: la comparación justa es AstroNet-Vetting; ExoMiner++ es el techo con más información.

---

## 4. La laguna que cubres

**Qué contar.** No encontraste ninguna evaluación entre **tres** telescopios como la tuya. Hay indicios aislados:
- **EXOVEIL** aplica un modelo de Kepler a TESS.
- **«Depth-Blind by Design»** analiza un modelo de Kepler congelado aplicado a TESS.

Di que **la búsqueda no fue exhaustiva**.

**Para escribirlo.**
- Formula tu contribución en una sola frase.
- Explica cómo buscaste (fuentes, palabras clave, fecha), para que el lector valore lo de «no exhaustiva».

---

## 5. Lecciones que aplicaste

| Lección | De dónde viene | Dónde la aplicaste |
|---|---|---|
| Promediar varias semillas | AstroNet | sección 06 (ensemble de 3 semillas) |
| Juntar misiones funciona mejor que ajustar fino | ExoMiner++ | sección 07 y modelo final |
| Un modelo solo curva prioriza, no confirma | AstroNet-K2 | sección 07 (regla de decisión) |

**Para escribirlo.** Para cada lección: de qué trabajo viene y dónde se aplicó (revisa que la atribución de cada lección a su trabajo es la correcta).

---

## 6. Trabajos recientes (2025–2026)

**Qué contar.** No hace falta detalle: agrúpalos por tendencia.

| Tendencia | Trabajos |
|---|---|
| Nuevas arquitecturas | PANOPTICON (U-Net para PLATO), Salinas et al. (Transformer en TESS), Hernández-Carnerero et al. (atención para el *vetting*) |
| Aprendizaje sin etiquetas | FALCO, Astromer 2 |
| Incertidumbre | EXOVEIL (predicción conforme) |
| Herramientas de vetting | LEO-Vetter, Chaushev et al. (binarias inyectadas) |
| LLM | AstroMMBench (los LLM leen mal las curvas) |

**Para escribirlo.** Una frase por tendencia y di cuáles podrían servir en fases futuras.

---

## Glosario rápido

- **ROC-AUC frente a PR-AUC:** la PR-AUC es más exigente cuando una clase es rara; la ROC-AUC puede parecer alta aunque el modelo falle mucho en la clase rara.
- **AP** (precisión media): equivale a la PR-AUC.
- **Partición por señal frente a por estrella:** si partes por señal, la misma estrella puede estar en entrenamiento y prueba → fuga.
- **TCE** (*Threshold Crossing Event*): señal detectada automáticamente por la tubería de un telescopio.
- **Vetting:** decidir si un candidato es planeta o falso positivo.

## Datos clave para citar

AstroNet ROC-AUC 0,988 · AstroNet-Vetting AP 0,693 · ExoMiner PR-AUC 0,995 · ExoMiner++ PR-AUC 0,976 · tu LOMO en TESS 0,704 (planeta frente a FP) · tu modelo final en el test de TESS 0,766.

## Figuras

Esta sección funciona mejor con una **tabla comparativa** que con una gráfica, porque las cifras no son directamente comparables. Si quieres una figura, usa la de portabilidad para recordar tu resultado:

![LOMO](../docs/figuras/f12_lomo.png)

## Limitaciones que mencionar

- Algunas cifras de los artículos salen de resúmenes automáticos de tablas; **compruébalas en los PDF antes de citarlas**.
- La búsqueda de trabajos sobre transferencia entre telescopios no fue exhaustiva.

## Fuentes

- Shallue y Vanderburg (2018), AstroNet: https://arxiv.org/abs/1712.05044
- Dattilo et al. (2019), AstroNet-K2: https://arxiv.org/abs/1903.10507
- Yu et al. (2019), AstroNet-Triage/Vetting: https://arxiv.org/abs/1904.02726
- Valizadegan et al. (2022), ExoMiner: https://arxiv.org/abs/2111.10009
- Valizadegan et al. (2025), ExoMiner++: https://arxiv.org/abs/2502.09790 ; catálogo: https://doi.org/10.5281/zenodo.15466293
- Ansdell et al. (2018), Exonet: https://arxiv.org/abs/1810.13434
- EXOVEIL (2026): https://arxiv.org/abs/2606.02778
- Srinivasan (2026), *Depth-Blind by Design* (solo el resumen): https://neurips.cc/virtual/2026/164256
- PANOPTICON (2025): https://arxiv.org/abs/2409.03466
- Salinas et al. (2025), MNRAS 538, 2031.
- Hernández-Carnerero et al. (2025), The Astronomical Journal.
- Thomas et al. (2025): https://arxiv.org/abs/2509.04793
- FALCO (2025): https://arxiv.org/abs/2504.20290
- Astromer 2 (2025): https://arxiv.org/abs/2502.02717
- ExoNet (2026): https://arxiv.org/abs/2604.15560
- LEO-Vetter (2025): https://arxiv.org/abs/2509.10619
- Chaushev et al. (2019): https://arxiv.org/abs/1907.11109
- AstroMMBench (2025): https://arxiv.org/abs/2510.00063
