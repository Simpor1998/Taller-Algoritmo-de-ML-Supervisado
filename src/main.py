"""Orquesta el experimento completo: datos -> modelos -> evaluación -> informe.

Ejecutar con: python src/main.py
Todas las cifras que se citan en el informe se escriben en resultados/.
"""

import platform
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import sklearn
import seaborn as sns
from sklearn.inspection import permutation_importance
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import cross_val_predict

import datos as d
import evaluacion as ev
import modelos as m

R, F = d.RUTA_RESULTADOS, d.RUTA_FIGURAS
SLUGS = {"Regresión logística": "logistica", "Árbol de decisión": "arbol", "Random Forest": "random_forest"}


def tabla_configuracion(crudo, X_train, X_test, y_train) -> pd.DataFrame:
    """Documenta fuente, versiones, semilla y partición (CEV2)."""
    pares = [
        ("fuente", "UCI Student Performance / data/student-mat.csv"),
        ("filas_originales", len(crudo)),
        ("filas_entrenamiento", len(X_train)),
        ("filas_prueba", len(X_test)),
        ("clase_positiva", "riesgo de reprobación (G3 < 10)"),
        ("semilla", d.SEED),
        ("division", "80/20 estratificada"),
        ("validacion", "StratifiedKFold(5, shuffle=True, random_state=42)"),
        ("criterio_seleccion", "F1 CV; métrica principal de evaluación: recall"),
        ("python", platform.python_version()),
        ("numpy", np.__version__),
        ("pandas", pd.__version__),
        ("scikit_learn", sklearn.__version__),
        ("matplotlib", matplotlib.__version__),
        ("seaborn", sns.__version__),
        ("proporcion_riesgo_entrenamiento", round(float(y_train.mean()), 4)),
    ]
    return pd.DataFrame(pares, columns=["elemento", "valor"])


def explorar(crudo, limpio) -> None:
    """Guarda inspección, descriptivas, objetivo y figuras exploratorias."""
    tablas = d.inspeccionar_datos(crudo)
    for nombre, tabla in tablas.items():
        ev.guardar_tabla(tabla, R / f"01_{nombre}.csv")
    limpieza = pd.DataFrame({
        "filas_originales": [len(crudo)], "filas_limpas": [len(limpio)],
        "duplicados": [int(crudo.duplicated().sum())],
        "notas_fuera_de_rango_o_nulas": [len(crudo) - len(limpio)],
    })
    ev.guardar_tabla(limpieza, R / "02_limpieza.csv")
    ev.graficar_distribucion_objetivo(tablas["distribucion_objetivo"], F / "figura01_distribucion_objetivo.png")
    ev.graficar_correlaciones(crudo, F / "figura02_correlaciones.png")
    ev.graficar_notas_por_clase(crudo, F / "figura03_notas_por_clase.png")


def resumen_cv(ajustados: dict):
    """Extrae mejores hiperparámetros y todas las métricas de validación."""
    hiper, metricas = [], []
    for nombre, buscador in ajustados.items():
        fila = {"modelo": nombre}
        for clave, valor in buscador.best_params_.items():
            fila[clave.replace("clasificador__", "")] = valor
        hiper.append(fila)
        registro = {"modelo": nombre}
        for clave in m.SCORING:
            registro[f"cv_{clave}_media"] = buscador.cv_results_[f"mean_test_{clave}"][buscador.best_index_]
            registro[f"cv_{clave}_desv"] = buscador.cv_results_[f"std_test_{clave}"][buscador.best_index_]
        metricas.append(registro)
    return pd.DataFrame(hiper), pd.DataFrame(metricas)


def evaluar_prueba(ajustados: dict, X_test, y_test):
    """Evalúa UNA SOLA VEZ en prueba y guarda matrices, reportes y curvas."""
    filas, probabilidades = [], {}
    for nombre, buscador in ajustados.items():
        modelo = buscador.best_estimator_
        prediccion = modelo.predict(X_test)
        probabilidad = modelo.predict_proba(X_test)[:, 1]
        probabilidades[nombre] = probabilidad
        filas.append({"modelo": nombre, **ev.metricas_binarias(y_test, prediccion, probabilidad)})
        slug = SLUGS[nombre]
        matriz = confusion_matrix(y_test, prediccion, labels=[0, 1])
        matriz_df = pd.DataFrame(matriz, index=ev.ETIQUETAS, columns=ev.ETIQUETAS)
        ev.guardar_tabla(matriz_df.reset_index(names="real"), R / f"07_matriz_{slug}.csv")
        reporte = classification_report(y_test, prediccion, target_names=ev.ETIQUETAS,
                                        output_dict=True, zero_division=0)
        ev.guardar_tabla(pd.DataFrame(reporte).T.reset_index(names="clase"), R / f"07_reporte_{slug}.csv")
        ev.graficar_matriz_confusion(matriz, nombre, F / f"figura04_cm_{slug}.png")
    ev.graficar_curvas(y_test, probabilidades, F / "figura05_curvas_roc_pr.png")
    return pd.DataFrame(filas), probabilidades


def interpretar(ajustados: dict, X_test, y_test):
    """Importancia por permutación para los tres modelos y por impureza para árboles."""
    series = {}
    entrada = list(X_test.columns)  # La permutación actúa sobre las variables originales.
    for nombre, buscador in ajustados.items():
        modelo = buscador.best_estimator_
        nombres = modelo.named_steps["preprocesamiento"].get_feature_names_out()
        perm = permutation_importance(modelo, X_test, y_test, scoring="f1",
                                      n_repeats=10, random_state=d.SEED, n_jobs=-1)
        serie = pd.Series(perm.importances_mean, index=entrada).sort_values(ascending=False)
        series[nombre] = serie
        ev.guardar_tabla(serie.rename("importancia_media").rename_axis("variable").reset_index(),
                         R / f"09_permutacion_{SLUGS[nombre]}.csv")
        clf = modelo.named_steps["clasificador"]
        if hasattr(clf, "feature_importances_"):
            impureza = pd.Series(clf.feature_importances_, index=nombres).sort_values(ascending=False)
            ev.guardar_tabla(impureza.rename("importancia_impureza").rename_axis("variable").reset_index(),
                             R / f"09_impureza_{SLUGS[nombre]}.csv")
    slug_rf = SLUGS["Random Forest"]
    ev.graficar_importancias(series["Random Forest"].head(15), "Figura 6. Permutación — Random Forest",
                             F / "figura06_importancia_permutacion.png")
    impureza = pd.read_csv(R / f"09_impureza_{slug_rf}.csv").set_index("variable")["importancia_impureza"]
    ev.graficar_importancias(impureza.head(15), "Figura 7. Impureza — Random Forest",
                             F / "figura07_importancia_impureza.png")
    return series


def analizar_errores(modelo, X_test, y_test, X_train, y_train, cv) -> None:
    """Perfil de falsos negativos/positivos y umbrales calculados sin tocar prueba."""
    prediccion = modelo.predict(X_test)
    probabilidad = modelo.predict_proba(X_test)[:, 1]
    detalle = X_test.copy()
    detalle["real"] = y_test.to_numpy()
    detalle["predicho"] = prediccion
    detalle["prob_riesgo"] = probabilidad.round(4)
    detalle["error"] = np.select(
        [(detalle["real"] == 1) & (detalle["predicho"] == 0),
         (detalle["real"] == 0) & (detalle["predicho"] == 1)],
        ["falso_negativo", "falso_positivo"], default="correcto",
    )
    ev.guardar_tabla(detalle.reset_index(drop=True), R / "10_errores_random_forest.csv")
    columnas = ["G1", "G2", "failures", "absences", "studytime", "prob_riesgo"]
    perfiles = detalle.groupby("error")[columnas].mean().round(3).reset_index()
    ev.guardar_tabla(perfiles, R / "10_perfiles_errores.csv")

    oof = cross_val_predict(modelo, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
    filas = []
    for umbral in [0.2, 0.3, 0.4, 0.5, 0.6]:
        filas.append({"umbral": umbral,
                      **ev.metricas_binarias(y_train, (oof >= umbral).astype(int), oof)})
    ev.guardar_tabla(pd.DataFrame(filas), R / "11_umbrales_entrenamiento.csv")


def main() -> None:
    """Ejecuta el taller completo y imprime un resumen verificable."""
    R.mkdir(parents=True, exist_ok=True)
    F.mkdir(parents=True, exist_ok=True)
    crudo = d.cargar_datos()
    limpio = d.limpiar_datos(crudo)
    X, aprobado, riesgo = d.crear_objetivo(limpio)
    X_train, X_test, y_train, y_test = d.dividir_datos(X, riesgo)
    columnas = d.obtener_columnas(X_train)
    cv = m.crear_validador()

    ev.guardar_tabla(tabla_configuracion(crudo, X_train, X_test, y_train), R / "00_configuracion.csv")
    explorar(crudo, limpio)
    ev.guardar_tabla(pd.DataFrame({
        "conjunto": ["entrenamiento", "prueba"], "filas": [len(X_train), len(X_test)],
        "proporcion_riesgo": [round(float(y_train.mean()), 4), round(float(y_test.mean()), 4)],
    }), R / "03_particion.csv")
    ev.guardar_tabla(pd.DataFrame({
        "tipo": ["numéricas", "binarias", "nominales"],
        "columnas": [", ".join(c) for c in columnas],
    }), R / "03_columnas.csv")

    ajustados = m.ajustar_modelos(X_train, y_train, columnas, cv)
    hiper, metricas_cv = resumen_cv(ajustados)
    ev.guardar_tabla(hiper, R / "04_hiperparametros.csv")
    ev.guardar_tabla(metricas_cv, R / "05_metricas_cv.csv")

    metricas_prueba, probabilidades = evaluar_prueba(ajustados, X_test, y_test)
    ev.guardar_tabla(metricas_prueba, R / "06_metricas_prueba.csv")
    comparacion = metricas_cv[["modelo", "cv_f1_media", "cv_recall_media"]].merge(
        metricas_prueba[["modelo", "f1", "recall"]], on="modelo")
    comparacion["delta_f1"] = (comparacion["f1"] - comparacion["cv_f1_media"]).round(4)
    comparacion["delta_recall"] = (comparacion["recall"] - comparacion["cv_recall_media"]).round(4)
    ev.guardar_tabla(comparacion.round(4), R / "08_cv_vs_prueba.csv")

    interpretar(ajustados, X_test, y_test)
    analizar_errores(ajustados["Random Forest"].best_estimator_, X_test, y_test, X_train, y_train, cv)
    joblib.dump(ajustados["Random Forest"].best_estimator_, R / "modelo_random_forest.joblib")

    print("\n===== RESUMEN DE EJECUCIÓN (taller 4) =====")
    print(f"Filas: originales={len(crudo)} limpias={len(limpio)} train={len(X_train)} test={len(X_test)}")
    print(f"Riesgo en prueba: {y_test.mean():.4f} | aprobados en muestra limpia: {aprobado.mean():.4f}")
    print("\nMejores hiperparámetros:\n" + hiper.to_string(index=False))
    print("\nValidación cruzada:\n" + metricas_cv.round(4).to_string(index=False))
    print("\nPrueba (clase positiva = riesgo):\n" + metricas_prueba.round(4).to_string(index=False))
    print("\nCV vs prueba:\n" + comparacion.to_string(index=False))
    print(f"\nArtifactos: {len(list(R.glob('*')))} archivos en resultados/, {len(list(F.glob('*')))} figuras.")
    print("OK: ejecución completa sin uso de prueba en ajuste.")


if __name__ == "__main__":
    main()
