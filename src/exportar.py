from io import BytesIO
import json
from zipfile import ZipFile, ZIP_DEFLATED


def paquete(tablas, ficha):
    salida = BytesIO()
    with ZipFile(salida, "w", ZIP_DEFLATED) as z:
        z.writestr("procedencia.json", json.dumps(ficha, ensure_ascii=False, indent=2))
        for nombre, t in tablas.items():
            t = t.copy()
            t.insert(0, "origen", ficha["origen"])
            t.insert(1, "baremo", ficha["baremo"])
            z.writestr(nombre + ".csv", t.to_csv(sep=";", decimal=",").encode("utf-8-sig"))
    return salida.getvalue()
