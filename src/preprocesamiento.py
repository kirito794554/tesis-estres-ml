from pathlib import Path

import pandas as pd


RUTA_ENTRADA = Path(
    "data/simulated/datos_simulados.csv"
)

RUTA_SALIDA = Path(
    "data/processed/datos_simulados_procesados.csv"
)


COLUMNAS_PREDICTORAS = [
    "edad",
    "carrera",
    "ciclo",
    "cantidad_cursos",
    "horas_estudio",
    "horas_sueno",
    "trabaja",
    "horas_trabajo",
    "carga_academica",
    "preocupacion_economica",
    "apoyo_familiar",
]

COLUMNAS_ESTRESORES = [
    f"sisco_{numero:02d}"
    for numero in range(1, 8)
]

COLUMNAS_SINTOMAS = [
    f"sisco_{numero:02d}"
    for numero in range(8, 15)
]

COLUMNAS_AFRONTAMIENTO = [
    f"sisco_{numero:02d}"
    for numero in range(15, 22)
]

COLUMNAS_SISCO = (
    COLUMNAS_ESTRESORES
    + COLUMNAS_SINTOMAS
    + COLUMNAS_AFRONTAMIENTO
)

COLUMNAS_OBLIGATORIAS = (
    [
        "fecha_respuesta",
        "mes_evaluacion",
    ]
    + COLUMNAS_PREDICTORAS
    + COLUMNAS_SISCO
)


RANGOS_VALIDOS = {
    "edad": (18, 70),
    "ciclo": (1, 10),
    "cantidad_cursos": (1, 12),
    "horas_estudio": (0, 80),
    "horas_sueno": (0, 15),
    "horas_trabajo": (0, 84),
    "carga_academica": (1, 5),
    "preocupacion_economica": (1, 5),
    "apoyo_familiar": (1, 5),
}


def validar_estructura(datos):
    """
    Comprueba que la base contenga todas las columnas requeridas.
    """

    columnas_faltantes = [
        columna
        for columna in COLUMNAS_OBLIGATORIAS
        if columna not in datos.columns
    ]

    if columnas_faltantes:
        mensaje = (
            "Faltan columnas obligatorias: "
            + ", ".join(columnas_faltantes)
        )

        raise ValueError(mensaje)


def convertir_columnas_numericas(datos):
    """
    Convierte las variables numéricas al tipo correspondiente.
    """

    columnas_numericas = [
        columna
        for columna in RANGOS_VALIDOS
    ] + COLUMNAS_SISCO

    for columna in columnas_numericas:
        datos[columna] = pd.to_numeric(
            datos[columna],
            errors="coerce",
        )

    return datos


def validar_rangos(datos):
    """
    Cuenta valores faltantes o fuera de los rangos definidos.
    """

    errores = {}

    rangos_completos = RANGOS_VALIDOS.copy()

    for columna in COLUMNAS_SISCO:
        rangos_completos[columna] = (0, 5)

    for columna, limites in rangos_completos.items():
        minimo, maximo = limites

        valores_invalidos = (
            datos[columna].isna()
            | (datos[columna] < minimo)
            | (datos[columna] > maximo)
        )

        cantidad_invalidos = int(
            valores_invalidos.sum()
        )

        if cantidad_invalidos > 0:
            errores[columna] = cantidad_invalidos

    return errores


def calcular_objetivo_simulado(datos):
    """
    Crea un índice y niveles ficticios para probar el sistema.

    Esta función no representa todavía el método oficial
    de puntuación del Inventario SISCO SV-21.
    """

    datos["estresores_simulado"] = (
        datos[COLUMNAS_ESTRESORES].sum(axis=1)
    )

    datos["sintomas_simulado"] = (
        datos[COLUMNAS_SINTOMAS].sum(axis=1)
    )

    afrontamiento_invertido = (
        5 - datos[COLUMNAS_AFRONTAMIENTO]
    )

    datos["afrontamiento_invertido_simulado"] = (
        afrontamiento_invertido.sum(axis=1)
    )

    datos["indice_estres_simulado"] = (
        datos["estresores_simulado"]
        + datos["sintomas_simulado"]
        + datos["afrontamiento_invertido_simulado"]
    )

    datos["nivel_estres_simulado"] = pd.qcut(
        datos["indice_estres_simulado"].rank(
            method="first"
        ),
        q=3,
        labels=[
            "Bajo",
            "Moderado",
            "Alto",
        ],
    ).astype(str)

    return datos


def procesar_datos():
    """
    Ejecuta el flujo completo de preprocesamiento.
    """

    if not RUTA_ENTRADA.exists():
        raise FileNotFoundError(
            f"No existe el archivo: {RUTA_ENTRADA}"
        )

    datos = pd.read_csv(RUTA_ENTRADA)

    datos["fecha_respuesta"] = pd.to_datetime(
        datos["fecha_respuesta"],
        errors="coerce",
    )

    if datos["fecha_respuesta"].isna().any():
        raise ValueError(
            "Existen fechas inválidas en fecha_respuesta."
        )

    meses_desde_fecha = datos[
        "fecha_respuesta"
    ].dt.month.map(
        {11: "Noviembre", 12: "Diciembre"}
    )

    if meses_desde_fecha.isna().any():
        raise ValueError(
            "La comparación actual requiere respuestas "
            "de noviembre o diciembre."
        )

    datos["mes_evaluacion"] = meses_desde_fecha

    total_original = len(datos)
    duplicados = int(datos.duplicated().sum())

    validar_estructura(datos)

    datos = convertir_columnas_numericas(datos)

    errores_rango = validar_rangos(datos)

    if errores_rango:
        detalle = ", ".join(
            f"{columna}: {cantidad}"
            for columna, cantidad in errores_rango.items()
        )

        raise ValueError(
            f"Se encontraron valores inválidos: {detalle}"
        )

    datos = datos.drop_duplicates().copy()

    datos = calcular_objetivo_simulado(datos)

    datos["fecha_respuesta"] = datos[
        "fecha_respuesta"
    ].dt.strftime("%Y-%m-%d")

    RUTA_SALIDA.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    datos.to_csv(
        RUTA_SALIDA,
        index=False,
        encoding="utf-8-sig",
    )

    print("Preprocesamiento completado.")
    print(f"Registros originales: {total_original}")
    print(f"Duplicados eliminados: {duplicados}")
    print(f"Registros procesados: {len(datos)}")
    print(f"Archivo generado: {RUTA_SALIDA}")

    print("\nDistribución simulada:")

    print(
        datos["nivel_estres_simulado"]
        .value_counts()
    )


if __name__ == "__main__":
    procesar_datos()
