import unittest
from io import BytesIO
from zipfile import ZipFile
from pathlib import Path
import pandas as pd
from src.entrada import leer, validar, puntuar, origen, mensual, ITEMS
from src.exportar import paquete


class Pruebas(unittest.TestCase):
    def setUp(self):
        self.d, _ = leer(Path("data/simulated/datos_simulados.csv").read_bytes(), False)

    def test_sisco(self):
        x = pd.DataFrame([[n]*21 for n in range(6)], columns=ITEMS)
        z = puntuar(x)
        self.assertEqual(z.puntaje.tolist(), [0,20,40,60,80,100])
        self.assertEqual(z.nivel.tolist(), ["Leve"]*3 + ["Moderado"] + ["Severo"]*2)
        self.assertEqual(puntuar(x).nivel.iloc[2], "Leve")

    def test_limites(self):
        filas = []
        for total in [50, 51, 63, 64]:
            filas.append([max(0, min(5, total-5*i)) for i in range(21)])
        z = puntuar(pd.DataFrame(filas, columns=ITEMS))
        self.assertEqual(z.nivel.tolist(), ["Leve", "Moderado", "Moderado", "Severo"])

    def test_fuente(self):
        self.assertEqual(origen(self.d), "Procedencia sin verificar")
        self.d["id_respuesta"] = "SIM29-01"
        self.assertEqual(origen(self.d), "Simulación")
        self.d.loc[0, "id_respuesta"] = "externo"
        self.assertRaises(ValueError, origen, self.d)

    def test_invalidos(self):
        for c, v in [("sisco_01", 6), ("sisco_21", 0.5), ("edad", None),
                     ("mes_evaluacion", "Julio"), ("fecha_respuesta", "2024-11-01")]:
            with self.subTest(columna=c):
                self.assertRaises(ValueError, validar, self.d.assign(**{c:v}))
        self.assertRaises(ValueError, validar, self.d.drop(columns="sisco_01"))
        self.assertRaises(ValueError, validar, pd.concat([self.d,self.d]))

    def test_descarga(self):
        x, _ = validar(self.d)
        t = mensual(puntuar(x))
        self.assertEqual(t.Registros.sum(), len(x))
        datos = paquete({"meses":t}, {"origen":"Simulación","baremo":"Normativo"})
        with ZipFile(BytesIO(datos)) as z:
            self.assertIsNone(z.testzip())
            self.assertIn("procedencia.json", z.namelist())
            self.assertNotIn(b"fecha_respuesta", z.read("meses.csv"))
            self.assertEqual(len(z.read("meses.csv").splitlines()), 3)
