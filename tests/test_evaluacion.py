"""Pruebas de cálculo de métricas con valores conocidos de manual."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import evaluacion  # noqa: E402


class TestMetricas(unittest.TestCase):
    """Comprueba que la clase positiva sea la de riesgo de reprobación."""

    def test_metricas_binarias_coinciden_con_calculo_manual(self):
        y = [0, 0, 1, 1]
        pred = [0, 1, 1, 1]
        prob = [0.1, 0.6, 0.7, 0.9]
        m = evaluacion.metricas_binarias(y, pred, prob)
        self.assertAlmostEqual(m["accuracy"], 0.75)
        self.assertAlmostEqual(m["precision"], 2 / 3)
        self.assertAlmostEqual(m["recall"], 1.0)
        self.assertAlmostEqual(m["f1"], 0.8)
        self.assertAlmostEqual(m["roc_auc"], 1.0)


if __name__ == "__main__":
    unittest.main()
