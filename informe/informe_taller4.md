# Informe — Taller #4: Algoritmo de ML Supervisado

> **Entregable final:** el informe completo, con sus secciones y código ejecutable,
> está en [`informe_taller4.ipynb`](informe_taller4.ipynb).

## Resumen ejecutivo

Se construyó un clasificador supervisado para estimar el riesgo de reprobación en matemáticas a partir del conjunto real *Student Performance* (395 registros, 33 variables). La etiqueta se definió como `riesgo_reprobacion = 1` si `G3 < 10` (32,91 % de la muestra); `G3` se excluyó de los predictores para evitar fuga de información. Se compararon una regresión logística de línea base, un árbol de decisión y un Random Forest, con preprocesamiento dentro de un `Pipeline`, partición estratificada 80/20 y selección de hiperparámetros por validación cruzada de cinco pliegues. El Random Forest, modelo principal, alcanzó en prueba recall 0,8846, precisión 0,8519, F1 0,8679, ROC-AUC 0,9681 y exactitud 0,9114, superando a la línea base en todas las métricas. La caída de F1 entre validación y prueba fue de 0,0192, la menor de los tres modelos. `G2`, `G1` y `failures` concentraron la influencia predictiva. Se concluye que el modelo es útil como apoyo a la detección temprana, siempre con supervisión humana, umbral ajustado al costo del error y salvaguardas de protección de datos.

## 1. Planteamiento del problema

### 1.1 Contexto

El conjunto *Student Performance Data Set* (Cortez & Silva, 2008), disponible en el repositorio UCI Machine Learning, registra 395 estudiantes de dos colegios portugueses (GP y MS) y 33 variables demográficas, sociales y académicas. Se empleó el archivo `student-mat.csv`, correspondiente al curso de matemáticas. Los datos son reales: no se generaron conjuntos sintéticos. El trabajo se enmarca en un curso de Machine Learning de Ingeniería de Sistemas de la Universidad Santiago de Cali, donde ya se han estudiado regresión, árboles de decisión y KNN.

### 1.2 Problema

La calificación final `G3` (0–20) solo se conoce al cierre del periodo, cuando las medidas de apoyo llegan tarde. El problema abordado es la **clasificación binaria del riesgo de reprobación** a partir de información disponible con anterioridad: notas de periodos previos (`G1`, `G2`), historial de reprobaciones, asistencia, dedicación al estudio y contexto sociofamiliar. Se define `aprobado = 1` si `G3 >= 10` y `0` en caso contrario; para que la métrica principal se refiera directamente al riesgo, se modela `riesgo_reprobacion = 1 - aprobado`. `G3` se usa únicamente para construir la etiqueta y se elimina de `X`. Conservarlo como predictor constituiría **fuga de datos** (*data leakage*): el modelo «adivinaría» la respuesta usando el resultado que se pretende predecir, inflando las métricas de forma engañosa.

### 1.3 Objetivos

**General.** Construir un modelo de clasificación supervisada que estime la probabilidad de que un estudiante repruebe, para apoyar la detección temprana.

**Específicos.** (1) Preparar y limpiar el conjunto documentando cada transformación; (2) comparar la regresión logística como línea base con un árbol de decisión y un Random Forest; (3) ajustar hiperparámetros con validación cruzada estratificada; (4) evaluar una sola vez en un conjunto de prueba no visto con métricas adecuadas al desbalance; (5) interpretar las variables influyentes y proponer mejoras.

### 1.4 Importancia de la solución

Una alerta temprana permite dirigir tutorías, seguimiento académico y recursos institucionales hacia estudiantes que aún pueden recuperarse. Para la institución, reduce la deserción y mejora la asignación de apoyos; para el estudiante, abre una ventana de intervención antes del resultado final. La utilidad está condicionada a un uso responsable: el modelo orienta decisiones pedagógicas, no sustituye el criterio docente ni genera sanciones automáticas.

### 1.5 Conceptos clave de IA y ML

- **Aprendizaje supervisado:** el algoritmo aprende una función que mapa entradas (`X`) a salidas conocidas (`y`) usando ejemplos etiquetados; aquí `y` es la clase de riesgo.
- **Clasificación:** predicción de una etiqueta discreta; en este caso binaria (riesgo / aprobación), con probabilidad estimada entre 0 y 1.
- **Línea base (*baseline*):** modelo simple de referencia; si un modelo complejo no la supera, se sospecha de un problema de datos o de diseño.
- **Sobreajuste (*overfitting*):** el modelo memoriza el entrenamiento y generaliza mal; se controla con validación cruzada y poda de los árboles.
- **Validación cruzada estratificada:** el entrenamiento se divide en cinco pliegues conservando la proporción de clases; cada pliegue sirve una vez como validación.
- **Métricas:** exactitud (*accuracy*), precisión, recall, F1 y ROC-AUC; se definen en la sección 3.7.
- **Fuga de datos:** uso de información no disponible en la predicción; se evita ajustando el preprocesamiento solo con entrenamiento.

## 2. Selección del algoritmo

### 2.1 Tipo de datos y tipo de predicción

Los datos son tabulares y pequeños (395 filas), con mezcla de 15 variables numéricas, 9 binarias y 8 nominales tras la limpieza. El objetivo es binario y existe un desbalance moderado: 265 aprobados (67,09 %) frente a 130 estudiantes en riesgo (32,91 %). No se justifica una red neuronal: los modelos tabulares clásicos son más eficientes, interpretables y adecuados para este tamaño.

### 2.2 Algoritmos candidatos y justificación

| Modelo | Rol | Justificación |
|---|---|---|
| Regresión logística | Línea base | Estima probabilidades lineales, rápida e interpretable; requiere escalado de numéricas. Permite detectar si el modelo complejo aporta valor. |
| Árbol de decisión | Referencia intermedia | Captura no linealidades y reglas comprensibles, pero con 395 filas tiende a sobreajustar si no se poda. |
| Random Forest | Modelo principal | Promedia muchos árboles, reduce la varianza del árbol individual, tolera variables mixtas y entrega importancia de predictores. |

La elección del Random Forest responde al tipo de datos (tabulares, mixtos, pocos registros), al objetivo (clasificación binaria) y a la necesidad de interpretabilidad relativa: se conserva la línea base interpretable y se agregan medidas de importancia para discutir el resultado con docentes.

### 2.3 Línea base (baseline)

La regresión logística con `C = 10` y `class_weight = "balanced"` sirve de referencia. En prueba alcanzó recall 0,8077, precisión 0,8077, F1 0,8077 y ROC-AUC 0,9623 (`../resultados/06_metricas_prueba.csv`). Este desempeño es sólido, por lo que cualquier modelo más complejo debe superarlo de forma medible. Elementos de configuración —fuente, semilla, versiones, partición y validación— se documentan en la sección 3.6 y en `../resultados/00_configuracion.csv`.

## 3. Metodología

### 3.1 Fuente de datos y diccionario de variables

Fuente: UCI Machine Learning Repository, *Student Performance Data Set*, archivo `data/student-mat.csv`, separador `;`, 395 × 33, sin valores nulos ni duplicados. Grupos de predictores (detalle en `../resultados/03_columnas.csv`):

| Grupo | Cantidad | Variables | Tratamiento |
|---|---:|---|---|
| Numéricas | 15 | `age, Medu, Fedu, traveltime, studytime, failures, famrel, freetime, goout, Dalc, Walc, health, absences, G1, G2` | `passthrough` en árboles; `StandardScaler` en regresión logística |
| Binarias | 9 | `sex, schoolsup, famsup, paid, activities, nursery, higher, internet, romantic` | `yes/no → 1/0`; `sex: M/F → 1/0` |
| Nominales | 8 | `school, address, famsize, Pstatus, Mjob, Fjob, reason, guardian` | `OneHotEncoder(handle_unknown="ignore")` |
| Objetivo | 1 | `G3` → `aprobado` → `riesgo_reprobacion` | `G3` se elimina de `X` |

`Medu`/`Fedu` son nivel educativo de los padres; `Dalc`/`Walc`, consumo de alcohol; `failures`, reprobaciones previas; `G1`/`G2`, notas de los dos primeros periodos.

### 3.2 Limpieza y exploración

Se convirtieron `G1`, `G2` y `G3` a numérico, se verificó el rango 0–20 y se comprobó la ausencia de nulos, duplicados y notas inválidas: 395 filas originales y 395 filas limpias (`../resultados/02_limpieza.csv`). No fue necesario imputar ni eliminar registros. Se descartaría cualquier fila con notas fuera de rango en lugar de imputarla, para no inventar desempeño académico; los duplicados se eliminarían para evitar que un mismo estudiante aparezca en entrenamiento y prueba.

El desbalance se observa en la Figura 1 (`../figuras/figura01_distribucion_objetivo.png`; datos en `../resultados/01_distribucion_objetivo.csv`). Las correlaciones con `G3` fueron `G2 = 0,905`, `G1 = 0,801`, `failures = 0,360`, `Medu = 0,217` y `age = 0,162` (`../resultados/01_correlaciones.csv`; Figura 2 en `../figuras/figura02_correlaciones.png`). Las medias fueron `G1 = 10,909`, `G2 = 10,714`, `G3 = 10,415`, `absences = 5,709` (máximo 75) y `failures = 0,334` (`../resultados/01_descriptivas.csv`). La Figura 3 (`../figuras/figura03_notas_por_clase.png`) muestra la separación progresiva de notas entre quienes aprueban y reprueban. Estadísticamente, `G2` y `G1` dominan; la correlación no implica causalidad y ambas son anteriores al resultado.

### 3.3 Transformación y división (train/test)

La codificación binaria es determinista. Las nominales se codifican con `OneHotEncoder(handle_unknown="ignore")`, de modo que una categoría nueva en prueba no provoca error. Solo la regresión logística escala las numéricas: los árboles particionan por umbrales y una transformación lineal monótona no cambia sus divisiones. La división 80/20 se realizó con `stratify=y` y `random_state=42` antes de cualquier ajuste: 316 entrenamiento y 79 prueba, ambos con proporción de riesgo 0,3291 (`../resultados/03_particion.csv`).

### 3.4 Pipeline y prevención de fuga de datos

Cada modelo es un `Pipeline` con dos pasos: `preprocesamiento` (`ColumnTransformer`) y `clasificador`. Al llamar `fit` sobre el pipeline, la codificación y el escalado se ajustan únicamente con los datos de entrenamiento de cada pliegue; la prueba solo se transforma. Esto evita que medias, desviaciones o categorías del conjunto de prueba influyan en el ajuste. La división estratificada se ejecuta antes que cualquier `fit`. La prueba se emplea una única vez para evaluar y, posteriormente, para análisis interpretativo, nunca para elegir hiperparámetros.

### 3.5 Entrenamiento y ajuste de hiperparámetros

Se entrenó primero la línea base sin ajuste manual adicional. La selección usó `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`. Se empleó `GridSearchCV` para regresión logística (6 combinaciones) y árbol (24), y `RandomizedSearchCV` con 24 iteraciones para el Random Forest (espacio de 144 combinaciones), con semilla fija. El criterio de refit fue F1 de validación, no recall: optimizar solo recall puede elegir un clasificador trivial que marca a todos como riesgo (recall 1, precisión igual a la prevalencia). El recall se reporta y analiza por separado como métrica principal. Resultados en `../resultados/04_hiperparametros.csv` y `../resultados/05_metricas_cv.csv`.

| Modelo | Mejores hiperparámetros | F1 CV | Recall CV |
|---|---|---:|---:|
| Regresión logística | `C=10`, `class_weight=balanced` | 0,8779 | 0,9048 |
| Árbol de decisión | `max_depth=3`, `min_samples_leaf=1` | 0,8915 | 0,9524 |
| Random Forest | `n_estimators=200`, `max_depth=5`, `min_samples_leaf=2`, `max_features=sqrt`, `class_weight=balanced` | 0,8871 | 0,9429 |

### 3.6 Elementos de configuración del experimento

| Elemento | Valor |
|---|---|
| Fuente | UCI Student Performance, `data/student-mat.csv` (real, no sintética) |
| Semilla global | `SEED = 42` |
| Partición | 80 % entrenamiento / 20 % prueba, estratificada |
| Validación | `StratifiedKFold(5, shuffle=True, random_state=42)` |
| Selección | F1 de validación cruzada; reporte de accuracy, precisión, recall, F1 y ROC-AUC |
| Clase positiva | `riesgo_reprobacion = 1` (`G3 < 10`) |
| Python | 3.12.10 |
| NumPy / pandas | 2.4.6 / 3.0.3 |
| scikit-learn / matplotlib / seaborn | 1.9.1 / 3.10.9 / 0.13.2 |

La semilla fija permite repetir partición, búsqueda y bosques; sin ella, las cifras variarían y no se podría auditar el experimento (CEV2).

### 3.7 Métricas de evaluación

- **Exactitud:** aciertos / total. Engañosa con clases desbalanceadas: predecir «aprueba» siempre daría 0,6709.
- **Precisión:** de los marcados como riesgo, cuántos reprueban realmente.
- **Recall (sensibilidad):** de los que reprueban, cuántos se detectan. Un falso negativo —estudiante en riesgo no alertado— es más costoso que un falso positivo; por eso es la métrica principal.
- **F1:** media armónica de precisión y recall; métrica de apoyo y criterio de selección.
- **ROC-AUC:** capacidad de ordenar casos positivos por encima de negativos; insensible al umbral.

## 4. Resultados

### 4.1 Análisis exploratorio (figuras y tablas)

Figura 1 (`../figuras/figura01_distribucion_objetivo.png`): 265 aprobados y 130 estudiantes en riesgo. Figura 2 (`../figuras/figura02_correlaciones.png`): `G2` y `G1` presentan las correlaciones más altas con `G3`. Figura 3 (`../figuras/figura03_notas_por_clase.png`): las notas de quienes reprueban se concentran por debajo del corte. Tablas: `../resultados/01_*.csv`, `../resultados/02_limpieza.csv`.

### 4.2 Desempeño de la validación cruzada

Promedios y desviaciones estándar de los cinco pliegues (`../resultados/05_metricas_cv.csv`):

| Modelo | Exactitud | Precisión | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Regresión logística | 0,9178 ± 0,0206 | 0,8560 ± 0,0348 | 0,9048 ± 0,0673 | 0,8779 ± 0,0337 | 0,9699 ± 0,0140 |
| Árbol de decisión | 0,9240 ± 0,0325 | 0,8422 ± 0,0609 | 0,9524 ± 0,0738 | 0,8915 ± 0,0487 | 0,9621 ± 0,0283 |
| Random Forest | 0,9209 ± 0,0225 | 0,8421 ± 0,0593 | 0,9429 ± 0,0555 | 0,8871 ± 0,0318 | 0,9615 ± 0,0166 |

El árbol obtiene el mayor recall, pero con la mayor desviación (0,0738), síntoma de inestabilidad entre pliegues.

### 4.3 Desempeño en el conjunto de prueba

Evaluación única sobre 79 registros no vistos (`../resultados/06_metricas_prueba.csv`):

| Modelo | Exactitud | Precisión | Recall (clase riesgo) | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Regresión logística (baseline) | 0,8734 | 0,8077 | 0,8077 | 0,8077 | 0,9623 |
| Árbol de decisión | 0,8861 | 0,7742 | 0,9231 | 0,8421 | 0,9525 |
| Random Forest (principal) | **0,9114** | **0,8519** | 0,8846 | **0,8679** | **0,9681** |

La comparación validación/prueba (`../resultados/08_cv_vs_prueba.csv`) muestra caídas de F1 de −0,0702 (logística), −0,0494 (árbol) y −0,0192 (Random Forest). La caída de recall del Random Forest fue −0,0582. No hay indicios de sobreajuste severo; la diferencia se atribuye al tamaño reducido de la prueba (26 casos de riesgo).

### 4.4 Matriz de confusión y curvas ROC / PR

Matriz del Random Forest (`../resultados/07_matriz_random_forest.csv`; Figura 4c en `../figuras/figura04_cm_random_forest.png`): verdaderos negativos 49, falsos positivos 4, falsos negativos 3, verdaderos positivos 23. De 26 estudiantes con riesgo real se detectaron 23. Para la línea base fueron 5 falsos negativos y 5 falsos positivos (`../resultados/07_matriz_logistica.csv`); para el árbol, 2 y 7 (`../resultados/07_matriz_arbol.csv`). Los reportes de clasificación completos están en `../resultados/07_reporte_*.csv`. La Figura 5 (`../figuras/figura05_curvas_roc_pr.png`) superpone ROC y precisión-recall de los tres modelos; la línea de base en el panel derecho corresponde a la prevalencia 0,3291.

## 5. Interpretación de resultados

### 5.1 Importancia de variables

Por permutación en prueba (`../resultados/09_permutacion_random_forest.csv`; Figura 6 en `../figuras/figura06_importancia_permutacion.png`): `G2 = 0,4952`, `reason = 0,0096`, `G1 = 0,0085`, `Fjob = 0,0048`, `age = 0,0032`, `famsup = 0,0032` y `failures = 0,0032`. Por impureza (`../resultados/09_impureza_random_forest.csv`; Figura 7 en `../figuras/figura07_importancia_impureza.png`): `num__G2 = 0,4068`, `num__G1 = 0,2790`, `num__failures = 0,0397`, `num__absences = 0,0278`, `num__goout = 0,0185`.

Ambas coinciden en el dominio de `G2`, pero difieren en magnitud y orden. La importancia por impureza mide cuánto reduce el criterio de división cada variable dentro de los árboles: favorece a numéricas con muchos puntos de corte y no distingue entre predictores correlacionados. La permutación mide la caída real de F1 al desordenar una variable en prueba: como `G1` y `G2` están correlacionadas (0,801 entre ellas), el modelo puede compensar la pérdida de una con la otra, y su importancia individual baja. Por eso `G1` ocupa el segundo lugar por impureza y el tercero por permutación, y `reason` aparece solo en la segunda.

### 5.2 Análisis de errores

El detalle de los 79 casos está en `../resultados/10_errores_random_forest.csv`; el perfil medio en `../resultados/10_perfiles_errores.csv`. Los tres falsos negativos tienen medias `G1 = 9,667`, `G2 = 10,000`, `failures = 0,333`, `absences = 5,333`, `studytime = 2,333` y probabilidad de riesgo 0,386. Los cuatro falsos positivos: `G1 = 9,000`, `G2 = 9,000`, `failures = 0,000`, `absences = 6,500`, `studytime = 1,500` y probabilidad 0,714. Los errores se concentran en estudiantes frontera con `G2` cercano a 10 y asistencia moderada; no se observa un patrón demográfico dominante, aunque el tamaño (7 errores) impide afirmarlo con robustez.

El compromiso precisión–recall se exploró con predicciones fuera de pliegue **del entrenamiento** (`../resultados/11_umbrales_entrenamiento.csv`): umbral 0,20 da recall 1,0000 y precisión 0,6012; 0,40 da recall 0,9615 y precisión 0,7813; 0,50 da recall 0,9423 y precisión 0,8376; 0,60 reduce recall a 0,9135. Bajar el umbral captura más casos de riesgo a costa de más alertas innecesarias. Estas cifras no se calcularon con la prueba, que se mantuvo reservada para la evaluación final.

### 5.3 Comparación con la línea base

Frente a la regresión logística, el Random Forest mejora recall en 0,0769, precisión en 0,0442, F1 en 0,0602, exactitud en 0,0379 y ROC-AUC en 0,0058. El árbol alcanza mayor recall (0,9231) pero menor precisión (0,7742) y F1 (0,8421), además de inestabilidad en validación. El Random Forest ofrece el mejor equilibrio y justifica su rol como modelo principal.

## 6. Limitaciones

1. La muestra es pequeña (395 registros) y proviene de dos colegios portugueses de un solo curso; la generalización a la institución colombiana no está demostrada.
2. El corte `G3 >= 10` es una convención institucional ajena al dataset; otras instituciones pueden usar criterios distintos.
3. El desbalance (32,91 % de riesgo) hace que la exactitud por sí sola sea engañosa.
4. `G1` y `G2` deben estar disponibles antes de la predicción; si no lo están, el modelo no es aplicable.
5. No se realizó calibración de probabilidades ni validación externa; las probabilidades no deben interpretarse como frecuencias exactas.
6. El análisis de umbrales usa validación cruzada de entrenamiento, no una optimización de costos real; los falsos positivos tienen costes institucionales no cuantificados aquí.
7. La interpretación por permutación es sensible a la correlación entre predictores; no establece causalidad.
8. No se aplicó SHAP; las explicaciones son globales, no individuales por estudiante.

## 7. Posibles mejoras

- **Más datos:** incorporar registros reales de la institución y de varios periodos para validar el corte y reducir la varianza.
- **Ingeniería de características:** promedio de `G1` y `G2`, tendencia `G2 - G1` y número de materias reprobadas; pueden capturar la trayectoria mejor que cada nota aislada.
- **Balanceo:** probar `class_weight="balanced"` ya incluido, o SMOTE aplicado **solo dentro de cada pliegue de entrenamiento**, nunca en prueba.
- **Calibración y umbral:** calibrar con `CalibratedClassifierCV` y fijar el umbral según el costo relativo de un falso negativo frente a un falso positivo, con aprobación del área académica.
- **Monitoreo:** registrar deriva de datos, recalibración y reentrenamiento periódico al llegar nuevo periodo lectivo.
- **Explicabilidad individual:** usar SHAP para justificar alertas concretas ante docentes y familias.

## 8. Conclusiones

La línea base de regresión logística ya resolvía aceptablemente el problema (recall 0,8077), pero el Random Forest mejoró el equilibrio entre detectar riesgo y evitar falsas alarmas, con recall 0,8846, precisión 0,8519, F1 0,8679 y ROC-AUC 0,9681 en un conjunto no visto. La caída de F1 respecto a validación fue la menor de los tres modelos, lo que indica estabilidad razonable. `G2` domina la predicción, seguido de `G1` y `failures`, coherente con la correlación exploratoria. El modelo es viable como apoyo a la detección temprana, no como sustituto del juicio docente; su despliegue exige umbral deliberado, monitoreo y protección de los datos personales.

## 9. Consideraciones de importancia y ética

La detección temprana tiene valor institucional porque permite intervenir antes de la reprobación, pero el uso de variables como `sex`, `Mjob`, `Fjob` o `address` puede reproducir sesgos de género o estrato. Antes de desplegarlo se debe auditar el desempeño por grupo, evitar que la alerta se convierta en etiqueta definitiva y garantizar revisión humana. En Colombia, la Ley 1581 de 2012 regula el tratamiento de datos personales: se requiere base legítima, finalidad definida, minimización de datos, confidencialidad y derechos de acceso y rectificación. El modelo se entrega como herramienta de apoyo, con trazabilidad de versiones y semilla para auditoría (CEV3).

## Referencias

1. Cortez, P. & Silva, A. (2008). *Using Data Mining to Predict Secondary School Student Performance*. UCI Machine Learning Repository, Student Performance Data Set. https://archive.ics.uci.edu/dataset/320/student+performance
2. Breiman, L. (2001). Random Forests. *Machine Learning*, 45, 5–32.
3. Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825–2830. Documentación de `GridSearchCV`, `RandomizedSearchCV` y `permutation_importance`.
4. Congreso de la República de Colombia (2012). Ley 1581 de Protección de Datos Personales.

## Anexo A. Código fuente comentado

El código completo, con docstrings y comentarios en español, está en `../src/datos.py`, `../src/modelos.py`, `../src/evaluacion.py` y `../src/main.py`. Funciones críticas:

```python
# src/datos.py — G3 solo construye la etiqueta; jamás se entrega al modelo.
def crear_objetivo(df):
    aprobado = (df["G3"] >= 10).astype(int)
    riesgo = 1 - aprobado
    predictores = df.drop(columns=["G3", "aprobado", "riesgo_reprobacion"], errors="ignore")
    return predictores, aprobado, riesgo
```

```python
# src/modelos.py — escalado selectivo y codificación para categorías desconocidas.
def construir_pipeline(nombre, numericas, binarias, nominales):
    nombre = ALIAS.get(nombre, nombre)
    numerico = StandardScaler() if nombre == NOMBRES[0] else "passthrough"
    pre = ColumnTransformer([
        ("num", numerico, list(numericas)),
        ("bin", "passthrough", list(binarias)),
        ("cat", OneHotEncoder(handle_unknown="ignore"), list(nominales)),
    ])
    return Pipeline([("preprocesamiento", pre),
                     ("clasificador", estimadores_base()[nombre])])
```

```python
# src/main.py — la prueba se evalúa una sola vez, después del ajuste.
metricas_prueba, probabilidades = evaluar_prueba(ajustados, X_test, y_test)
ev.guardar_tabla(metricas_prueba, R / "06_metricas_prueba.csv")
```

Las pruebas unitarias en `../tests/` verifican exclusión de `G3`, codificación, estratificación 316/79, escalado selectivo, categorías nuevas, reproducibilidad y cálculo de métricas.

## Anexo B. Instrucciones para reproducir el experimento

```powershell
cd taller4_ml_supervisado
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src/main.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Salida esperada: 29 CSV, los registros de ejecución/pruebas y el modelo serializado en `resultados/`, 9 PNG en `figuras/` y un resumen por consola idéntico a `resultados/ejecucion.log`. No se requieren rutas absolutas ni descargas adicionales: el CSV ya está en `data/`.
