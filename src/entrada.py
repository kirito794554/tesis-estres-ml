"""Carga local. La estructura del libro no certifica su procedencia."""
from io import BytesIO
import pandas as pd
from .preprocesamiento import RANGOS_VALIDOS, COLUMNAS_SISCO as ITEMS

NIVELES = ["Leve", "Moderado", "Severo"]
MESES = ["Noviembre", "Diciembre"]
BAREMO = "Normativo"
CORTES = (48, 60)


def candidatas(blob):
    listas = []
    with pd.ExcelFile(BytesIO(blob), engine="openpyxl") as libro:
        for nombre in libro.sheet_names:
            muestra = libro.parse(nombre, nrows=1)
            cols = {str(c).strip().lower() for c in muestra}
            if not muestra.empty and set(ITEMS + ["mes_evaluacion"]).issubset(cols):
                listas.append(nombre)
    if not listas:
        raise ValueError("No hay hojas con registros, mes_evaluacion y los 21 ítems sisco_01 a sisco_21.")
    return listas


def leer(blob, excel=True, seleccion=None):
    if excel:
        with pd.ExcelFile(BytesIO(blob), engine="openpyxl") as libro:
            hoja = seleccion
            if hoja is None:
                opciones = candidatas(blob)
                if len(opciones) != 1:
                    raise ValueError("Hay varias hojas compatibles. Selecciona una.")
                hoja = opciones[0]
            d = libro.parse(hoja)
    else:
        hoja = "CSV"
        d = pd.read_csv(BytesIO(blob), sep=None, engine="python", encoding="utf-8-sig")
    d.columns = d.columns.str.strip().str.lower()
    if d.empty or d.columns.has_duplicates or d.columns.str.contains(r"\.\d+$").any():
        raise ValueError("Archivo vacío o encabezados repetidos.")
    return d, hoja


def validar(d):
    area = "area_conocimiento" if "area_conocimiento" in d else "carrera"
    cats = [area, "trabaja"]
    campos = ["mes_evaluacion", *RANGOS_VALIDOS, *cats, *ITEMS]
    faltan = sorted(set(campos) - set(d))
    if faltan:
        raise ValueError("Faltan columnas: " + ", ".join(faltan))
    x = d.copy()
    errores = {}

    def revisar(nombre, mask):
        if mask.any():
            errores[nombre] = int(mask.sum())

    for col, (a, b) in {**RANGOS_VALIDOS, **dict.fromkeys(ITEMS, (0, 5))}.items():
        v = pd.to_numeric(x[col], errors="coerce")
        mal = ~v.between(a, b)
        if col in ITEMS + ["edad", "ciclo", "carga_academica", "preocupacion_economica", "apoyo_familiar"]:
            mal |= v.mod(1).ne(0)
        revisar(col, mal)
        x[col] = v
    for c in cats + ["mes_evaluacion"]:
        x[c] = x[c].fillna("").astype(str).str.strip()
    revisar(area, x[area].eq(""))
    x.trabaja = x.trabaja.str.capitalize().replace("Si", "Sí")
    revisar("trabaja", ~x.trabaja.isin(["Sí", "No"]))
    revisar("coherencia laboral", x.trabaja.eq("No") != x.horas_trabajo.eq(0))
    x.mes_evaluacion = x.mes_evaluacion.str.capitalize()
    revisar("mes", ~x.mes_evaluacion.isin(MESES))
    if "fecha_respuesta" in x:
        f = pd.to_datetime(x.fecha_respuesta, errors="coerce", format="mixed")
        revisar("fecha, año o mes", (f.dt.year != 2026) | (f.dt.month.map({11: MESES[0], 12: MESES[1]}) != x.mes_evaluacion))
    if "id_respuesta" in x:
        ids = x.id_respuesta.fillna("").astype(str).str.strip()
        revisar("ID vacío o repetido", ids.eq("") | ids.duplicated(keep=False))
    revisar("filas idénticas", x.duplicated(keep=False))
    if errores:
        raise ValueError("Revisa antes de analizar (filas afectadas): " + "; ".join(f"{k}: {v}" for k, v in errores.items()))
    return x[campos].copy(), cats


def origen(d):
    marcas = pd.Series(False, index=d.index)
    for c in ["id_respuesta", "origen_registro", "origen del registro", "id simulado"]:
        if c in d:
            marcas |= d[c].astype(str).str.contains(r"^\s*sim|sint[ée]tic|simulad", case=False, na=False)
    if marcas.all():
        return "Simulación"
    if marcas.any():
        raise ValueError("Mezcla de registros marcados como simulados y otros. Separa las fuentes.")
    return "Procedencia sin verificar"


def puntuar(x):
    a, b = CORTES
    z = x.copy()
    for i, nombre in enumerate(["Estresores", "Síntomas", "Afrontamiento"]):
        z[nombre] = x[ITEMS[i*7:i*7+7]].mean(axis=1) * 20
    z["puntaje"] = x[ITEMS].mean(axis=1) * 20
    z["nivel"] = pd.cut(z.puntaje.round(), [-1, a, b, 100], labels=NIVELES).astype(str)
    return z


def mensual(z):
    g = z.groupby("mes_evaluacion")
    tabla = g.puntaje.agg(["size", "mean", "median", "std"])
    tabla.columns = ["Registros", "Media", "Mediana", "DE"]
    conteos = pd.crosstab(z.mes_evaluacion, z.nivel).reindex(columns=NIVELES, fill_value=0)
    return tabla.join(conteos.div(tabla.Registros, axis=0).mul(100).add_suffix(" %")).reindex(MESES).dropna(subset=["Registros"])
