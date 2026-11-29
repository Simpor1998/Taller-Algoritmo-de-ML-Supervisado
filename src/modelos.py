"""Pipelines, espacios de búsqueda y ajuste por validación cruzada."""

import math

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from datos import SEED

NOMBRES = ("Regresión logística", "Árbol de decisión", "Random Forest")
ALIAS = {
    "logistica": NOMBRES[0], "Regresion logistica": NOMBRES[0],
    "arbol": NOMBRES[1], "arbol_decision": NOMBRES[1],
    "random_forest": NOMBRES[2], "Random Forest": NOMBRES[2],
}
SCORING = {
    "f1": "f1", "recall": "recall", "precision": "precision",
    "roc_auc": "roc_auc", "accuracy": "accuracy",
}


def estimadores_base() -> dict:
    """Devuelve los tres clasificadores con semilla fija."""
    return {
        NOMBRES[0]: LogisticRegression(max_iter=2000, random_state=SEED),
        NOMBRES[1]: DecisionTreeClassifier(random_state=SEED),
        NOMBRES[2]: RandomForestClassifier(random_state=SEED, n_jobs=1),
    }


def espacios_busqueda() -> dict:
    """Define la malla de hiperparámetros sugerida por el taller.

    Se incluye class_weight para hacer explícito el compromiso entre recall y
    precisión: 'balanced' penaliza más los falsos negativos de la clase riesgo.
    """
    return {
        NOMBRES[0]: {
            "clasificador__C": [0.1, 1.0, 10.0],
            "clasificador__class_weight": [None, "balanced"],
        },
        NOMBRES[1]: {
            "clasificador__max_depth": [None, 3, 5, 10],
            "clasificador__min_samples_leaf": [1, 2, 4],
            "clasificador__class_weight": [None, "balanced"],
        },
        NOMBRES[2]: {
            "clasificador__n_estimators": [100, 200, 300],
            "clasificador__max_depth": [None, 5, 10, 20],
            "clasificador__min_samples_leaf": [1, 2, 4],
            "clasificador__max_features": ["sqrt", "log2"],
            "clasificador__class_weight": [None, "balanced"],
        },
    }


def construir_pipeline(nombre: str, numericas, binarias, nominales) -> Pipeline:
    """Compone ColumnTransformer + clasificador en un único Pipeline.

    Solo la regresión logística escala: los árboles particionan por umbrales y
    el escalado no cambia sus divisiones. Todo el preprocesamiento se ajusta
    dentro de cada pliegue de validación, nunca con el conjunto de prueba.
    """
    nombre = ALIAS.get(nombre, nombre)
    numerico = StandardScaler() if nombre == NOMBRES[0] else "passthrough"
    preprocesador = ColumnTransformer(
        transformers=[
            ("num", numerico, list(numericas)),
            ("bin", "passthrough", list(binarias)),
            ("cat", OneHotEncoder(handle_unknown="ignore"), list(nominales)),
        ]
    )
    return Pipeline(steps=[
        ("preprocesamiento", preprocesador),
        ("clasificador", estimadores_base()[nombre]),
    ])


def crear_validador() -> StratifiedKFold:
    """Cinco pliegues estratificados y barajados con la semilla global."""
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def ajustar_modelos(X_train, y_train, columnas, cv=None):
    """Selecciona hiperparámetros solo con entrenamiento y validación cruzada.

    Se refita por F1 para evitar el clasificador trivial que acierta todo el
    recall marcando como 'riesgo' a todos los estudiantes. El recall se reporta
    igualmente y es la métrica principal de la evaluación final.
    """
    cv = cv or crear_validador()
    ajustados = {}
    for nombre, espacio in espacios_busqueda().items():
        combinaciones = math.prod(len(v) for v in espacio.values())
        buscador = (
            RandomizedSearchCV(
                construir_pipeline(nombre, *columnas), espacio, n_iter=24,
                scoring=SCORING, refit="f1", cv=cv, random_state=SEED, n_jobs=-1,
            )
            if combinaciones > 40 else
            GridSearchCV(
                construir_pipeline(nombre, *columnas), espacio,
                scoring=SCORING, refit="f1", cv=cv, n_jobs=-1,
            )
        )
        buscador.fit(X_train, y_train)
        ajustados[nombre] = buscador
    return ajustados
