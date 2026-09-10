from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


st.set_page_config(
    page_title="Análisis de estrés académico",
    page_icon="📊",
    layout="wide",
)


RUTA_SIMULADA = Path(
    "data/simulated/datos_simulados.csv"
)

RUTA_PROCESADA = Path(
    "data/processed/datos_simulados_procesados.csv"
)

RUTA_RESULTADOS = Path(
    "data/processed/resultados_modelos_simulados.csv"
)

RUTA_REPORTE = Path(
    "data/processed/reporte_clasificacion_simulado.csv"
)

RUTA_MATRIZ = Path(
    "data/processed/matriz_confusion_simulada.png"
)

RUTA_IMPORTANCIA = Path(
    "data/processed/importancia_variables_simulada.csv"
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


def leer_archivo(archivo):
    """
    Lee una base de datos en formato CSV o Excel.
    """

    if archivo.name.lower().endswith(".csv"):
        return pd.read_csv(archivo)

    return pd.read_excel(archivo)


def validar_columnas(datos):
    """
    Devuelve las columnas obligatorias ausentes.
    """

    return [
        columna
        for columna in COLUMNAS_OBLIGATORIAS
        if columna not in datos.columns
    ]


def mostrar_base(datos, nombre_archivo):
    """
    Muestra la información y validación de la base.
    """

    total_filas, total_columnas = datos.shape
    total_faltantes = int(
        datos.isna().sum().sum()
    )
    total_duplicados = int(
        datos.duplicated().sum()
    )

    st.success(
        f"Archivo cargado: {nombre_archivo}"
    )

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
        width="stretch",
    )

    st.subheader("Validación de estructura")

    columnas_faltantes = validar_columnas(datos)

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

    st.subheader("Calidad inicial")

    columna_1, columna_2 = st.columns(2)

    columna_1.metric(
        "Filas duplicadas",
        total_duplicados,
    )

    columna_2.metric(
        "Celdas faltantes",
        total_faltantes,
    )


def mostrar_distribucion():
    """
    Muestra la distribución simulada de los niveles.
    """

    if not RUTA_PROCESADA.exists():
        st.info(
            "Ejecuta primero: "
            "python src/preprocesamiento.py"
        )
        return

    datos_procesados = pd.read_csv(
        RUTA_PROCESADA
    )

    distribucion = (
        datos_procesados[
            "nivel_estres_simulado"
        ]
        .value_counts()
        .reindex(
            ["Bajo", "Moderado", "Alto"]
        )
        .fillna(0)
        .reset_index()
    )

    distribucion.columns = [
        "Nivel",
        "Cantidad",
    ]

    st.subheader(
        "Distribución de niveles simulados"
    )

    grafico = px.bar(
        distribucion,
        x="Nivel",
        y="Cantidad",
        color="Nivel",
        color_discrete_map={
            "Bajo": "#2ecc71",
            "Moderado": "#f1c40f",
            "Alto": "#e74c3c",
        },
        text="Cantidad",
    )

    grafico.update_layout(
        showlegend=False,
        xaxis_title="Nivel de estrés simulado",
        yaxis_title="Cantidad de registros",
    )

    st.plotly_chart(
        grafico,
        width="stretch",
    )

    st.warning(
        "Los niveles mostrados son ficticios y se utilizan "
        "únicamente para probar el sistema."
    )


def mostrar_modelos():
    """
    Muestra la comparación de algoritmos.
    """

    if not RUTA_RESULTADOS.exists():
        st.info(
            "Ejecuta primero: "
            "python src/entrenamiento.py"
        )
        return

    resultados = pd.read_csv(
        RUTA_RESULTADOS
    )

    st.subheader("Comparación de modelos")

    tabla = resultados.copy()

    tabla["exactitud_balanceada"] = (
        tabla["exactitud_balanceada"] * 100
    ).round(2)

    tabla["f1_macro"] = (
        tabla["f1_macro"] * 100
    ).round(2)

    tabla.columns = [
        "Modelo",
        "Exactitud balanceada (%)",
        "F1 macro (%)",
    ]

    st.dataframe(
        tabla,
        width="stretch",
        hide_index=True,
    )

    resultados_grafico = tabla.melt(
        id_vars="Modelo",
        var_name="Métrica",
        value_name="Porcentaje",
    )

    grafico = px.bar(
        resultados_grafico,
        x="Modelo",
        y="Porcentaje",
        color="Métrica",
        barmode="group",
        text_auto=".2f",
    )

    grafico.update_layout(
        yaxis_title="Resultado (%)",
        xaxis_title="Algoritmo",
    )

    st.plotly_chart(
        grafico,
        width="stretch",
    )

    mejor_modelo = tabla.iloc[0]

    st.success(
        "Mejor modelo según F1 macro: "
        f"{mejor_modelo['Modelo']} "
        f"({mejor_modelo['F1 macro (%)']} %)"
    )


def mostrar_evaluacion():
    """
    Muestra el reporte y la matriz de confusión.
    """

    if not RUTA_REPORTE.exists():
        st.info(
            "Ejecuta primero: "
            "python src/evaluacion.py"
        )
        return

    reporte = pd.read_csv(
        RUTA_REPORTE,
        index_col=0,
    )

    st.subheader(
        "Reporte de clasificación"
    )

    filas_niveles = [
        nivel
        for nivel in [
            "Bajo",
            "Moderado",
            "Alto",
        ]
        if nivel in reporte.index
    ]

    reporte_niveles = reporte.loc[
        filas_niveles,
        [
            "precision",
            "recall",
            "f1-score",
            "support",
        ],
    ].copy()

    reporte_niveles[
        [
            "precision",
            "recall",
            "f1-score",
        ]
    ] = (
        reporte_niveles[
            [
                "precision",
                "recall",
                "f1-score",
            ]
        ]
        * 100
    ).round(2)

    reporte_niveles.columns = [
        "Precisión (%)",
        "Recall (%)",
        "F1 (%)",
        "Casos",
    ]

    st.dataframe(
        reporte_niveles,
        width="stretch",
    )

    st.subheader("Matriz de confusión")

    if RUTA_MATRIZ.exists():
        st.image(
            str(RUTA_MATRIZ),
            caption=(
                "Matriz de confusión con datos simulados"
            ),
        )
    else:
        st.info(
            "No se encontró la imagen de la matriz."
        )

    st.warning(
        "Las métricas corresponden a datos simulados "
        "y no representan resultados oficiales."
    )


def mostrar_factores_relevantes():
    """
    Muestra la importancia por permutación.
    """

    if not RUTA_IMPORTANCIA.exists():
        st.info(
            "Ejecuta primero: "
            "python src/interpretabilidad.py"
        )
        return

    importancia = pd.read_csv(
        RUTA_IMPORTANCIA
    )

    nombres_variables = {
        "edad": "Edad",
        "carrera": "Carrera",
        "ciclo": "Ciclo académico",
        "cantidad_cursos": "Cantidad de cursos",
        "horas_estudio": "Horas de estudio",
        "horas_sueno": "Horas de sueño",
        "trabaja": "Situación laboral",
        "horas_trabajo": "Horas de trabajo",
        "carga_academica": "Carga académica",
        "preocupacion_economica": (
            "Preocupación económica"
        ),
        "apoyo_familiar": "Apoyo familiar",
    }

    importancia["factor"] = (
        importancia["variable"]
        .map(nombres_variables)
        .fillna(importancia["variable"])
    )

    importancia["importancia_porcentual"] = (
        importancia["importancia_media"] * 100
    ).round(2)

    st.subheader(
        "Importancia de los factores"
    )

    tabla = importancia[
        [
            "factor",
            "importancia_porcentual",
        ]
    ].copy()

    tabla.columns = [
        "Factor",
        "Disminución del F1 macro (%)",
    ]

    st.dataframe(
        tabla,
        width="stretch",
        hide_index=True,
    )

    grafico = px.bar(
        importancia,
        x="importancia_porcentual",
        y="factor",
        orientation="h",
        color="importancia_porcentual",
        color_continuous_scale="Blues",
        text="importancia_porcentual",
    )

    grafico.update_layout(
        xaxis_title=(
            "Disminución del F1 macro (%)"
        ),
        yaxis_title="Factor",
        coloraxis_showscale=False,
    )

    grafico.update_yaxes(
        categoryorder="total ascending"
    )

    st.plotly_chart(
        grafico,
        width="stretch",
    )

    st.info(
        "Una importancia mayor indica que el modelo "
        "depende más de esa variable para realizar "
        "sus predicciones."
    )

    st.warning(
        "Los factores mostrados corresponden a datos "
        "simulados y no representan conclusiones "
        "oficiales de la investigación."
    )


st.title("Análisis de estrés académico")

st.write(
    "Sistema para procesar datos de encuestas, "
    "entrenar modelos de Machine Learning e identificar "
    "factores asociados al estrés académico."
)

st.warning(
    "Esta herramienta tiene fines académicos y no "
    "constituye un diagnóstico psicológico."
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
    if RUTA_SIMULADA.exists():
        datos = pd.read_csv(
            RUTA_SIMULADA
        )

        nombre_archivo = (
            RUTA_SIMULADA.name
        )
    else:
        st.error(
            "No se encontró la base simulada."
        )

else:
    archivo = st.sidebar.file_uploader(
        "Seleccione un archivo CSV o Excel",
        type=[
            "csv",
            "xlsx",
        ],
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
    (
        pestaña_1,
        pestaña_2,
        pestaña_3,
        pestaña_4,
        pestaña_5,
    ) = st.tabs(
        [
            "Base de datos",
            "Distribución",
            "Modelos",
            "Evaluación",
            "Factores relevantes",
        ]
    )

    with pestaña_1:
        mostrar_base(
            datos,
            nombre_archivo,
        )

    with pestaña_2:
        if fuente == "Base simulada":
            mostrar_distribucion()
        else:
            st.info(
                "La base cargada todavía no "
                "ha sido procesada."
            )

    with pestaña_3:
        if fuente == "Base simulada":
            mostrar_modelos()
        else:
            st.info(
                "Primero se debe validar y procesar "
                "la base cargada."
            )

    with pestaña_4:
        if fuente == "Base simulada":
            mostrar_evaluacion()
        else:
            st.info(
                "La evaluación estará disponible "
                "después del entrenamiento."
            )

    with pestaña_5:
        if fuente == "Base simulada":
            mostrar_factores_relevantes()
        else:
            st.info(
                "Los factores relevantes estarán "
                "disponibles después de entrenar "
                "el modelo."
            )