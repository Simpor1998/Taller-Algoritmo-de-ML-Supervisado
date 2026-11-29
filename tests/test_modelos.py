"""Pruebas de los pipelines y de la prevención de fuga de información."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import datos  # noqa: E402
import modelos  # noqa: E402


class TestPipelines(unittest.TestCase):
    """Verifica escalado selectivo y codificación ajustada solo con entrenamiento."""

    def test_solo_logistica_escala_las_numericas(self):
        columnas = ([], [], ["studytime"])
        X = pd.DataFrame({"studytime": [1, 2, 3, 4]})
        y = pd.Series([1, 0, 0, 0])
        pipe_lr = modelos.construir_pipeline("logistica", *columnas).fit(X, y)
        pipe_rf = modelos.construir_pipeline("random_forest", *columnas).fit(X, y)
        pre_lr = pipe_lr.named_steps["preprocesamiento"]
        pre_rf = pipe_rf.named_steps["preprocesamiento"]
        self.assertIsInstance(pre_lr.named_transformers_["num"], __import__("sklearn").preprocessing.StandardScaler)
        self.assertEqual(pre_rf.named_transformers_["num"], "passthrough")

    def test_categoria_nueva_en_prueba_no_genera_error(self):
        X = pd.DataFrame({"Mjob": ["teacher", "health", "services", "teacher"], "G1": [8, 9, 10, 11]})
        y = pd.Series([1, 0, 0, 0])
        pipe = modelos.construir_pipeline("random_forest", ["G1"], [], ["Mjob"])
        pipe.fit(X.iloc[:3], y.iloc[:3])
        X.iloc[3, X.columns.get_loc("Mjob")] = "categoria_nunca_vista"
        self.assertEqual(pipe.predict(X.iloc[3:]).shape, (1,))
        encoder = pipe.named_steps["preprocesamiento"].named_transformers_["cat"]
        self.assertNotIn("categoria_nunca_vista", encoder.categories_[0])

    def test_semilla_fija_hace_reproducible_el_modelo(self):
        X = pd.DataFrame({"G1": np.arange(20), "G2": np.arange(20)})
        y = pd.Series([0, 1] * 10)
        p1 = modelos.construir_pipeline("random_forest", ["G1", "G2"], [], []).fit(X, y).predict(X)
        p2 = modelos.construir_pipeline("random_forest", ["G1", "G2"], [], []).fit(X, y).predict(X)
        self.assertTrue(np.array_equal(p1, p2))


if __name__ == "__main__":
    unittest.main()
