"""Verifica que el glosario del taller exista como notebook y sea completo."""

import json
import unittest
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
GLOSARIO = RAIZ / "informe" / "glosario_taller4.ipynb"

TERMINOS = (
    "Aprendizaje supervisado", "Clasificación", "Sobreajuste",
    "Fuga de datos", "Validación cruzada", "Línea base",
    "Matriz de confusión", "Recall", "Precisión", "F1", "ROC-AUC",
    "Random Forest", "Regresión logística", "Árbol de decisión",
    "OneHotEncoder", "StandardScaler", "Pipeline", "CEV1", "CEV2", "CEV3",
    "Ley 1581 de 2012", "G3", "importancia por permutación",
)


class TestGlosario(unittest.TestCase):
    """Comprueba estructura, cobertura y portabilidad del glosario."""

    @classmethod
    def setUpClass(cls):
        cls.texto = GLOSARIO.read_text(encoding="utf-8")
        cls.cuaderno = json.loads(cls.texto)
        cls.markdown = "\n".join(
            "".join(celda.get("source", []))
            for celda in cls.cuaderno["cells"]
            if celda["cell_type"] == "markdown"
        )

    def test_existe_y_es_notebook_valido(self):
        self.assertTrue(GLOSARIO.exists(), "Falta informe/glosario_taller4.ipynb")
        self.assertEqual(self.cuaderno["nbformat"], 4)
        self.assertGreaterEqual(self.cuaderno["nbformat_minor"], 5)

    def test_tiene_al_menos_8_secciones(self):
        secciones = [
            linea for linea in self.markdown.splitlines()
            if linea.startswith("## ")
        ]
        self.assertGreaterEqual(len(secciones), 8)

    def test_incluye_los_terminos_clave(self):
        for termino in TERMINOS:
            self.assertIn(termino, self.markdown, f"Falta el término: {termino}")

    def test_incluye_definiciones_suficientes(self):
        self.assertGreaterEqual(self.markdown.count("- **"), 55)

    def test_sin_rutas_absolutas(self):
        self.assertNotIn("E:\\", self.texto)
        self.assertNotIn("C:\\", self.texto)


if __name__ == "__main__":
    unittest.main()
