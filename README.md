# Taller #4 — Clasificación supervisada de riesgo de reprobación

Solución reproducible con `student-mat.csv` (UCI Student Performance, Cortez & Silva, 2008).
La variable objetivo es `riesgo_reprobacion = 1` si `G3 < 10`. **`G3` nunca es predictor.**

## Estructura

```
taller4_ml_supervisado/
├── data/student-mat.csv          # datos reales, separador ';'
├── figuras/                      # 9 PNG generados
├── resultados/                   # CSV con todas las cifras + ejecucion.log + modelo joblib
├── informe/informe_taller4.md    # informe final (fuente del texto)
├── informe/informe_taller4.ipynb # ENTREGABLE FINAL: informe completo + código ejecutable
├── informe/glosario_taller4.ipynb # glosario de 114 términos del taller
├── src/{datos,modelos,evaluacion,main}.py
├── tests/                        # 24 pruebas unitarias (unittest)
├── requirements.txt              # versiones fijadas
└── .venv/                        # entorno virtual
```

## Reproducción

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src/main.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

En Linux/Mac: usar `.venv/bin/python`. No se necesitan argumentos ni rutas absolutas.

## Informe en formato notebook

`informe/informe_taller4.ipynb` es el **entregable final**: contiene el texto
íntegro de `informe_taller4.md` (resumen, planteamiento, selección del algoritmo,
metodología con todas sus tablas, resultados, interpretación, limitaciones,
mejoras, conclusiones, ética, referencias y anexos) e intercala, en cada sección,
las importaciones, el código fuente comentado (con `inspect.getsource`), la
ejecución real de cada función y las 9 figuras incrustadas con
`IPython.display.Image`. Está guardado **ya ejecutado**: 40 celdas (18 Markdown y
22 de código), 9 salidas de imagen y sin errores.

Para verlo o volver a ejecutarlo:

```powershell
.\.venv\Scripts\python.exe -m pip install jupyter
.\.venv\Scripts\python.exe -m jupyter notebook informe/informe_taller4.ipynb
# o: .\.venv\Scripts\python.exe -m jupyter lab informe/informe_taller4.ipynb
```

En el menú: *Kernel → Restart & Run All*. El cuaderno detecta la raíz del proyecto
automáticamente, así que funciona tanto si se abre desde la raíz como desde
`informe/`. Requiere entre 1 y 2 minutos por el ajuste de hiperparámetros.

### Glosario

`informe/glosario_taller4.ipynb` es un cuaderno de consulta con **114 definiciones**
en 10 secciones: fundamentos de ML (CEV1), datos y preparación, modelos, validación
y reproducibilidad (CEV2), métricas, interpretación, herramientas, ética e impacto
(CEV3) y variables del dataset. Incluye una celda ejecutada que aplica los términos
a las cifras reales del proyecto. Se abre igual que el informe:

```powershell
.\.venv\Scripts\python.exe -m jupyter notebook informe/glosario_taller4.ipynb
```

## Configuración

Semilla `42`; división 80/20 estratificada; validación `StratifiedKFold(5, shuffle=True,
random_state=42)`; selección por F1 de validación cruzada; evaluación final única en prueba.
Versiones exactas en `requirements.txt` y en `resultados/00_configuracion.csv`.

## Resultados principales (clase positiva = riesgo)

| Modelo | Recall | Precisión | F1 | ROC-AUC | Accuracy |
|---|---:|---:|---:|---:|---:|
| Regresión logística (baseline) | 0.8077 | 0.8077 | 0.8077 | 0.9623 | 0.8734 |
| Árbol de decisión | 0.9231 | 0.7742 | 0.8421 | 0.9525 | 0.8861 |
| Random Forest (principal) | 0.8846 | 0.8519 | 0.8679 | 0.9681 | 0.9114 |

Todas las cifras salen de `resultados/06_metricas_prueba.csv`.
