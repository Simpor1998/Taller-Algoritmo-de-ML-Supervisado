"""Pruebas de las reglas de preparación de datos del taller."""

import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import datos  # noqa: E402


class TestPreparacionDatos(unittest.TestCase):
    """Verifica objetivo, limpieza, partición y codificación."""

    def test_crear_objetivo_excluye_g3_y_invierte_riesgo(self):
        df = pd.DataFrame({"G1": [5, 10, 0, 20], "G2": [5, 10, 0, 20], "G3": [9, 10, 0, 20]})
        X, aprobado, riesgo = datos.crear_objetivo(df)
        self.assertNotIn("G3", X.columns)
        self.assertEqual(aprobado.tolist(), [0, 1, 0, 1])
        self.assertEqual(riesgo.tolist(), [1, 0, 1, 0])

    def test_limpiar_datos_convierte_binarias_y_descarta_invalidos(self):
        fila = {"sex": "F", "higher": "yes", "internet": "no", "G1": 8, "G2": 9, "G3": 10, "school": "GP"}
        df = pd.DataFrame([fila, fila, {**fila, "G2": 25, "G3": 4}])
        limpio = datos.limpiar_datos(df)
        self.assertEqual(len(limpio), 1)
        self.assertEqual(limpio["higher"].iloc[0], 1)
        self.assertEqual(limpio["internet"].iloc[0], 0)
        self.assertEqual(limpio["sex"].iloc[0], 0)

    def test_dividir_datos_es_estratificado_y_sin_solape(self):
        X, _, y = datos.preparar_datos(datos.cargar_datos())
        Xtr, Xte, ytr, yte = datos.dividir_datos(X, y)
        self.assertEqual((len(Xtr), len(Xte)), (316, 79))
        self.assertTrue(set(Xtr.index).isdisjoint(Xte.index))
        self.assertAlmostEqual(ytr.mean(), yte.mean(), delta=0.02)


if __name__ == "__main__":
    unittest.main()
