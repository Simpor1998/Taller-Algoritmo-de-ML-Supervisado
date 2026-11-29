"""Verifica que el informe .ipynb muestre imports, ejecución y figuras reales.

El notebook es la versión ejecutable del informe: debe contener celdas de código
con comentarios, llamadas a las funciones del proyecto y las figuras incrustadas.
"""

import json
import unittest
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
NOTEBOOK = RAIZ / "informe" / "informe_taller4.ipynb"

# Fragmentos que deben aparecer en el código del notebook.
FRAGMENTOS = (
    "import datos as d",
    "import modelos as m",
    "import evaluacion as ev",
    "crear_objetivo",
    "dividir_datos",
    "construir_pipeline",
    "ajustar_modelos",
    "evaluar_prueba",
    "display(Image",
    "inspect.getsource",
)


class TestNotebook(unittest.TestCase):
    """Comprueba estructura, contenido y portabilidad del cuaderno."""

    @classmethod
    def setUpClass(cls):
        cls.texto = NOTEBOOK.read_text(encoding="utf-8")
        cls.cuaderno = json.loads(cls.texto)
        cls.codigo = "\n".join(
            "".join(celda.get("source", []))
            for celda in cls.cuaderno["cells"]
            if celda["cell_type"] == "code"
        )

    def test_notebook_existe_y_es_json_valido(self):
        self.assertTrue(NOTEBOOK.exists(), "Falta informe/informe_taller4.ipynb")
        self.assertEqual(self.cuaderno["nbformat"], 4)
        self.assertGreaterEqual(self.cuaderno["nbformat_minor"], 5)

    def test_tiene_al_menos_15_celdas(self):
        self.assertGreaterEqual(len(self.cuaderno["cells"]), 15)

    def test_muestra_imports_y_llamadas_reales(self):
        for fragmento in FRAGMENTOS:
            self.assertIn(fragmento, self.codigo, f"Falta en el código: {fragmento}")

    def test_incluye_comentarios_en_espanol(self):
        self.assertGreaterEqual(self.codigo.count("#"), 20)
        self.assertIn("G3", self.codigo)

    def test_referencia_las_9_figuras(self):
        figuras = (
            "figura01_distribucion_objetivo.png", "figura02_correlaciones.png",
            "figura03_notas_por_clase.png", "figura04_cm_arbol.png",
            "figura04_cm_logistica.png", "figura04_cm_random_forest.png",
            "figura05_curvas_roc_pr.png", "figura06_importancia_permutacion.png",
            "figura07_importancia_impureza.png",
        )
        for nombre in figuras:
            self.assertIn(nombre, self.codigo, f"Falta la figura {nombre}")
            self.assertTrue((RAIZ / "figuras" / nombre).exists(), f"No existe {nombre}")

    def test_contiene_el_informe_completo(self):
        """El notebook es el entregable: debe incluir todas las secciones del .md."""
        markdown = "\n".join(
            "".join(celda.get("source", []))
            for celda in self.cuaderno["cells"]
            if celda["cell_type"] == "markdown"
        )
        informe = (RAIZ / "informe" / "informe_taller4.md").read_text(encoding="utf-8")
        titulos = [
            linea.strip() for linea in informe.splitlines()
            if linea.startswith("## ")
        ]
        self.assertGreaterEqual(len(titulos), 13)
        for titulo in titulos:
            self.assertIn(titulo, markdown, f"Falta la sección: {titulo}")
        for frase in (
            "395 registros", "Ley 1581 de 2012", "Breiman, L. (2001)",
            "0,8846", "CEV3", "Anexo B. Instrucciones para reproducir",
        ):
            self.assertIn(frase, markdown, f"Falta el contenido: {frase}")

    def test_sin_rutas_absolutas(self):
        self.assertNotIn("E:\\", self.texto)
        self.assertNotIn("C:\\", self.texto)


if __name__ == "__main__":
    unittest.main()
