"""Carga, limpieza, objetivo y partición del conjunto de datos student-mat.

Regla central: G3 solo se usa para construir la etiqueta; nunca entra a X.
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42  # Semilla global: hace repetibles la partición y todos los modelos
RAIZ = Path(__file__).resolve().parents[1]
RUTA_DATOS = RAIZ / "data" / "student-mat.csv"
RUTA_RESULTADOS = RAIZ / "resultados"
RUTA_FIGURAS = RAIZ / "figuras"

BINARIAS_SI_NO = (
    "schoolsup", "famsup", "paid", "activities", "nursery",
    "higher", "internet", "romantic",
)
NOMINALES = (
    "school", "address", "famsize", "Pstatus", "Mjob", "Fjob",
    "reason", "guardian",
)
NOTAS = ("G1", "G2", "G3")


def cargar_datos(ruta: Path = RUTA_DATOS) -> pd.DataFrame:
    """Lee el CSV de la UCI; el separador es ';' y no la coma habitual.

    Parámetros
    ----------
    ruta : Path
        Ruta al archivo student-mat.csv.

    Retorna
    -------
    pd.DataFrame
        Datos crudos, sin ninguna transformación.
    """
    return pd.read_csv(ruta, sep=";")


def limpiar_datos(df: pd.DataFrame) -> pd.DataFrame:
    """Convierte notas a numérico, descarta registros inválidos y codifica sí/no.

    Se eliminan filas con notas fuera de [0, 20] porque imputarlas equivaldría
    a inventar información académica; se eliminan duplicados para que un mismo
    estudiante no pueda caer a la vez en entrenamiento y en prueba.
    """
    limpio = df.copy()
    for columna in NOTAS:
        limpio[columna] = pd.to_numeric(limpio[columna], errors="coerce")

    notas = limpio[list(NOTAS)]
    validas = notas.notna().all(axis=1) & notas.ge(0).all(axis=1) & notas.le(20).all(axis=1)
    limpio = limpio.loc[validas].drop_duplicates().reset_index(drop=True)

    # La codificación 0/1 es determinista y conserva el orden yes/no del original.
    for columna in BINARIAS_SI_NO:
        if columna in limpio.columns:
            limpio[columna] = (
                limpio[columna].astype(str).str.strip().str.lower().map({"yes": 1, "no": 0})
            )
    if "sex" in limpio.columns:
        limpio["sex"] = limpio["sex"].astype(str).str.strip().str.upper().map({"M": 1, "F": 0})
    for columna in NOMINALES:
        if columna in limpio.columns:
            limpio[columna] = limpio[columna].astype(str).str.strip()
    return limpio


def crear_objetivo(df: pd.DataFrame):
    """Construye 'aprobado' (1 si G3 >= 10) y su complemento 'riesgo'.

    El modelado usa 'riesgo' como clase positiva para que recall, precisión y
    F1 se refieran directamente a la detección de reprobación.
    """
    aprobado = (df["G3"] >= 10).astype(int)
    riesgo = 1 - aprobado
    predictores = df.drop(columns=["G3", "aprobado", "riesgo_reprobacion"], errors="ignore")
    return predictores, aprobado, riesgo


def preparar_datos(df: pd.DataFrame):
    """Encadena limpieza y creación del objetivo; devuelve X, aprobado y riesgo."""
    limpio = limpiar_datos(df)
    X, aprobado, riesgo = crear_objetivo(limpio)
    return X, aprobado, riesgo


def dividir_datos(X: pd.DataFrame, y: pd.Series, test_size: float = 0.2):
    """Divide 80/20 con stratify para preservar la proporción de clases.

    La división ocurre antes de ajustar cualquier preprocesamiento o modelo.
    """
    return train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=SEED
    )


def obtener_columnas(X: pd.DataFrame):
    """Clasifica los predictores en numéricas, binarias y nominales."""
    binarias = [c for c in X.columns if c in BINARIAS_SI_NO or c == "sex"]
    nominales = [
        c for c in X.columns
        if c not in binarias and not pd.api.types.is_numeric_dtype(X[c])
    ]
    numericas = [c for c in X.columns if c not in binarias and c not in nominales]
    return numericas, binarias, nominales


def inspeccionar_datos(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Genera tablas de inspección, descriptivas, objetivo y correlaciones."""
    tipos = pd.DataFrame({
        "columna": df.columns, "tipo": df.dtypes.astype(str).values,
        "nulos": df.isna().sum().values, "unicos": df.nunique().values,
    })
    numericas = df.select_dtypes(include="number")
    objetivo = (df["G3"] >= 10).astype(int)
    return {
        "dimensiones": pd.DataFrame({"filas": [len(df)], "columnas": [df.shape[1]]}),
        "tipos_nulos": tipos,
        "duplicados": pd.DataFrame({"filas_duplicadas": [int(df.duplicated().sum())]}),
        "descriptivas": numericas.describe().T.round(3).reset_index(names="variable"),
        "distribucion_objetivo": pd.DataFrame({
            "clase": ["Aprueba (G3>=10)", "Reprueba (G3<10)"],
            "cantidad": [int((objetivo == 1).sum()), int((objetivo == 0).sum())],
            "proporcion": [round(float(objetivo.mean()), 4), round(float(1 - objetivo.mean()), 4)],
        }),
        "correlaciones": numericas.corr().round(3).reset_index(names="variable"),
        "rangos_notas": pd.DataFrame({
            "variable": list(NOTAS),
            "min": [df[c].min() for c in NOTAS],
            "max": [df[c].max() for c in NOTAS],
            "rango_valido": [bool(df[c].between(0, 20).all()) for c in NOTAS],
        }),
    }
