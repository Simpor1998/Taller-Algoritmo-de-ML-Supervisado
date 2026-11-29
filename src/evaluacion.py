"""Métricas, tablas y figuras; cada cifra del informe sale de aquí."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Permite generar PNG sin ventana gráfica (servidor/CI).
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score, average_precision_score, confusion_matrix,
    f1_score, precision_recall_curve, precision_score, recall_score,
    roc_auc_score, roc_curve,
)

sns.set_theme(style="whitegrid", context="notebook")
ETIQUETAS = ["Aprueba", "Reprueba"]  # índice 0 = aprobado; 1 = riesgo


def metricas_binarias(y_true, y_pred, y_prob) -> dict:
    """Calcula métricas con la clase positiva = riesgo de reprobación."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob),
    }


def guardar_tabla(df: pd.DataFrame, ruta: Path) -> None:
    """Escribe CSV con BOM para que Excel en español muestre tildes bien."""
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(ruta, index=False, float_format="%.6f", encoding="utf-8-sig")


def _nueva_figura(tamano=(8, 5)):
    """Crea figuras de forma uniforme para no acumular memoria."""
    fig, ax = plt.subplots(figsize=tamano)
    return fig, ax


def _guardar_figura(fig, ruta: Path) -> None:
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def graficar_distribucion_objetivo(conteos: pd.DataFrame, ruta: Path) -> None:
    """Figura 1: balance de clases de la variable objetivo."""
    fig, ax = _nueva_figura((7, 4))
    sns.barplot(data=conteos, x="clase", y="cantidad", hue="clase",
                palette="Blues_d", legend=False, ax=ax)
    for barra, valor in zip(ax.patches, conteos["cantidad"]):
        ax.text(barra.get_x() + barra.get_width() / 2, valor + 2, str(valor), ha="center")
    ax.set(title="Figura 1. Distribución de aprobados y reprobados",
           xlabel="Clase", ylabel="Estudiantes")
    _guardar_figura(fig, ruta)


def graficar_correlaciones(df: pd.DataFrame, ruta: Path) -> None:
    """Figura 2: correlaciones de variables numéricas (G3 solo para EDA)."""
    fig, ax = _nueva_figura((10, 8))
    matriz = df.select_dtypes(include="number").corr()
    sns.heatmap(matriz, cmap="coolwarm", vmin=-1, vmax=1, annot=True,
                fmt=".2f", annot_kws={"size": 7}, ax=ax)
    ax.set_title("Figura 2. Matriz de correlación (variables numéricas)")
    _guardar_figura(fig, ruta)


def graficar_notas_por_clase(df: pd.DataFrame, ruta: Path) -> None:
    """Figura 3: notas previas según resultado final."""
    fig, ax = _nueva_figura((8, 5))
    largo = df[["G1", "G2", "G3"]].melt(var_name="periodo", value_name="nota")
    largo["resultado"] = df["G3"].ge(10).map({True: "Aprueba", False: "Reprueba"}).tolist() * 3
    sns.boxplot(data=largo, x="periodo", y="nota", hue="resultado", ax=ax)
    ax.set(title="Figura 3. Notas por periodo y resultado final", ylabel="Calificación (0-20)")
    _guardar_figura(fig, ruta)


def graficar_matriz_confusion(cm, nombre: str, ruta: Path) -> None:
    """Figura: matriz de confusión con la clase riesgo como positiva."""
    fig, ax = _nueva_figura((5.5, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=ETIQUETAS, yticklabels=ETIQUETAS, ax=ax)
    ax.set(title=f"Matriz de confusión — {nombre}", xlabel="Predicho", ylabel="Real")
    _guardar_figura(fig, ruta)


def graficar_curvas(y_true, probabilidades: dict, ruta: Path) -> None:
    """Figura: curvas ROC y precisión-recall de los tres modelos."""
    fig, ejes = plt.subplots(1, 2, figsize=(12, 5))
    for nombre, prob in probabilidades.items():
        fpr, tpr, _ = roc_curve(y_true, prob)
        precision, recall, _ = precision_recall_curve(y_true, prob)
        ejes[0].plot(fpr, tpr, label=nombre)
        ejes[1].plot(recall, precision, label=nombre)
    ejes[0].plot([0, 1], [0, 1], "k--", lw=1)
    ejes[0].set(xlabel="Tasa de falsos positivos", ylabel="Tasa de verdaderos positivos",
                title="Curva ROC")
    base = float(pd.Series(y_true).mean())
    ejes[1].axhline(base, color="k", ls="--", lw=1, label=f"Base ({base:.2f})")
    ejes[1].set(xlabel="Recall (riesgo)", ylabel="Precisión (riesgo)",
                title="Curva precisión-recall")
    for eje in ejes:
        eje.legend(fontsize=8)
    fig.suptitle("Figura 5. Comparación de curvas de los tres modelos")
    _guardar_figura(fig, ruta)


def graficar_importancias(series: pd.Series, titulo: str, ruta: Path) -> None:
    """Figura de importancias ordenadas de mayor a menor."""
    fig, ax = _nueva_figura((8, 6))
    orden = series.sort_values()
    orden.plot(kind="barh", ax=ax, color="#2b6cb0")
    ax.set(title=titulo, xlabel="Importancia")
    _guardar_figura(fig, ruta)
