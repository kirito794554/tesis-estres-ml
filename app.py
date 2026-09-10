from pathlib import Path

import pandas as pd
import streamlit as st


st.set_page_config(
    page_title="Análisis de estrés académico",
    page_icon="📊",
    layout="wide",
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

COLUMNAS_SISCO = [
    f"sisco_{numero:02d}"
    for numero in range(1, 22)
]

COLUMNAS_OBLIGATORIAS = (
    COLUMNAS_PREDICTORAS + COLUMNAS_SISCO
)

RUTA_SIMULADA = Path(
    "data/simulated/datos_simulados.csv"
)


def leer_archivo(archivo):
    """Lee una base de datos en formato CSV o Excel."""

    if archivo.name.lower().endswith(".csv"):
        return pd.read_csv(archivo)

    return pd.read_excel(archivo)


def validar_columnas(datos):
    """Identifica las columnas obligatorias ausentes."""

    columnas_faltantes = [
        columna
        for columna in COLUMNAS_OBLIGATORIAS
        if columna not in datos.columns
    ]

    return columnas_faltantes


st.title("Análisis de estrés académico")

st.write(
    "Sistema para procesar datos de encuestas, entrenar modelos "
    "de Machine Learning e identificar factores asociados al "
    "estrés académico."
)

st.warning(
    "Esta herramienta tiene fines académicos y no constituye "
    "un diagnóstico psicológico."
)


st.sidebar.header("Fuente de datos")

fuente = st.sidebar.radio(
    "Seleccione la base que desea analizar:",
    [
        "Base simulada",
        "Cargar archivo",
    ],
)


datos = None
nombre_archivo = None


if fuente == "Base simulada":
    nombre_archivo = RUTA_SIMULADA.name

    if RUTA_SIMULADA.exists():
        datos = pd.read_csv(RUTA_SIMULADA)
    else:
        st.info(
            "Todavía no se ha creado la base simulada. "
            "La generaremos en el siguiente paso."
        )

else:
    archivo = st.sidebar.file_uploader(
        "Seleccione un archivo CSV o Excel",
        type=["csv", "xlsx"],
    )

    if archivo is not None:
        nombre_archivo = archivo.name

        try:
            datos = leer_archivo(archivo)
        except Exception as error:
            st.error(
                f"No se pudo leer el archivo: {error}"
            )


if datos is not None:
    st.success(
        f"Archivo cargado correctamente: {nombre_archivo}"
    )

    total_filas, total_columnas = datos.shape
    total_faltantes = int(datos.isna().sum().sum())
    total_duplicados = int(datos.duplicated().sum())

    columna_1, columna_2, columna_3 = st.columns(3)

    columna_1.metric(
        "Registros",
        total_filas,
    )

    columna_2.metric(
        "Columnas",
        total_columnas,
    )

    columna_3.metric(
        "Datos faltantes",
        total_faltantes,
    )

    st.subheader("Vista previa")

    st.dataframe(
        datos.head(10),
        use_container_width=True,
    )

    columnas_faltantes = validar_columnas(datos)

    st.subheader("Validación de estructura")

    if columnas_faltantes:
        st.error(
            "La base no contiene todas las columnas obligatorias."
        )

        st.write("Columnas faltantes:")

        for columna in columnas_faltantes:
            st.write(f"- `{columna}`")

    else:
        st.success(
            "La base contiene todas las columnas obligatorias."
        )

    st.subheader("Calidad inicial de los datos")

    st.write(
        f"Filas duplicadas: **{total_duplicados}**"
    )

    st.write(
        f"Celdas con datos faltantes: **{total_faltantes}**"
    )