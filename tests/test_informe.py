"""Verifica que el informe no invente cifras y referencie artefactos reales."""

import re
import unittest
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
INFORME = RAIZ / "informe" / "informe_taller4.md"
RES = RAIZ / "resultados"


class TestInforme(unittest.TestCase):
    """Comprueba consistencia entre texto, tablas y figuras."""

    def test_secciones_obligatorias_presentes(self):
        texto = INFORME.read_text(encoding="utf-8")
        for titulo in [
            "## Resumen ejecutivo", "## 1. Planteamiento del problema",
            "## 2. Selección del algoritmo", "## 3. Metodología",
            "## 4. Resultados", "## 5. Interpretación de resultados",
            "## 6. Limitaciones", "## 7. Posibles mejoras", "## 8. Conclusiones",
            "## 9. Consideraciones de importancia y ética", "## Referencias",
            "## Anexo A. Código fuente comentado",
            "## Anexo B. Instrucciones para reproducir el experimento",
        ]:
            self.assertIn(titulo, texto)

    def test_cifras_de_prueba_coinciden_con_csv(self):
        texto = INFORME.read_text(encoding="utf-8")
        filas = pd.read_csv(RES / "06_metricas_prueba.csv").set_index("modelo")
        for modelo, fila in filas.iterrows():
            for metrica in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
                esperado = f"{fila[metrica]:.4f}".replace(".", ",")
                self.assertIn(esperado, texto, f"Falta {modelo}/{metrica}={esperado}")

    def test_figuras_referenciadas_existen(self):
        texto = INFORME.read_text(encoding="utf-8")
        rutas = re.findall(r"\.\./(figuras/[\w]+\.png)", texto)
        self.assertGreaterEqual(len(rutas), 7)
        for ruta in set(rutas):
            self.assertTrue((RAIZ / ruta).exists(), f"Falta {ruta}")

    def test_resumen_entre_120_y_180_palabras(self):
        texto = INFORME.read_text(encoding="utf-8")
        resumen = texto.split("## Resumen ejecutivo", 1)[1].split("## 1.", 1)[0]
        cantidad = len(resumen.split())
        self.assertTrue(120 <= cantidad <= 180, f"Resumen tiene {cantidad} palabras")

    def test_g3_no_aparece_en_los_predictores(self):
        columnas = pd.read_csv(RES / "03_columnas.csv")["columnas"].str.cat(sep=",")
        self.assertNotIn("G3", columnas.split(", "))


if __name__ == "__main__":
    unittest.main()
