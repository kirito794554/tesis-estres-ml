"""Versión histórica, exclusivamente para la demostración simulada original."""
from pathlib import Path
import json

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

RUTA_COMPARACION_MENSUAL = Path(
    "data/processed/comparacion_mensual_resumen.csv"
)

RUTA_RESULTADO_MENSUAL = Path(
    "data/processed/comparacion_mensual_resultado.json"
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
    ["fecha_respuesta"]
    + COLUMNAS_PREDICTORAS
    + COLUMNAS_SISCO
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

    if total_filas > 0:
        datos_vista = datos.copy()

        # La fecha se conserva internamente para el procesamiento,
        # pero en el dashboard solo se presenta el mes de evaluación.
        datos_vista = datos_vista.drop(
            columns=["fecha_respuesta"],
            errors="ignore",
        )

        if "mes_evaluacion" in datos_vista.columns:
            orden_meses = pd.CategoricalDtype(
                categories=["Noviembre", "Diciembre"],
                ordered=True,
            )
            datos_vista["mes_evaluacion"] = (
                datos_vista["mes_evaluacion"]
                .astype(orden_meses)
            )
            datos_vista = (
                datos_vista
                .sort_values("mes_evaluacion")
                .reset_index(drop=True)
            )

        cantidad_registros = st.number_input(
            "Cantidad de registros que desea visualizar",
            min_value=1,
            max_value=total_filas,
            value=min(10, total_filas),
            step=1,
            help=(
                "Escriba una cantidad entre 1 y "
                f"{total_filas}. Por defecto se muestran 10."
            ),
        )

        st.caption(
            f"Mostrando {cantidad_registros} de "
            f"{total_filas} registros."
        )

        st.dataframe(
            datos_vista.head(int(cantidad_registros)),
            width="stretch",
        )
    else:
        st.info("La base de datos no contiene registros.")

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

    if "roc_auc_macro" in tabla.columns:
        tabla["roc_auc_macro"] = (
            tabla["roc_auc_macro"] * 100
        ).round(2)

    nombres_columnas = {
        "modelo": "Modelo",
        "exactitud_balanceada": "Exactitud balanceada (%)",
        "f1_macro": "F1 macro (%)",
        "roc_auc_macro": "ROC-AUC macro (%)",
    }

    tabla = tabla.rename(columns=nombres_columnas)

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


def mostrar_comparacion_mensual():
    """Muestra noviembre y diciembre, incluso con diferencias pequeñas."""

    if (
        not RUTA_COMPARACION_MENSUAL.exists()
        or not RUTA_RESULTADO_MENSUAL.exists()
    ):
        st.info(
            "Ejecuta primero: "
            "python src/comparacion_mensual.py"
        )
        return

    resumen = pd.read_csv(
        RUTA_COMPARACION_MENSUAL
    )

    resultado = json.loads(
        RUTA_RESULTADO_MENSUAL.read_text(
            encoding="utf-8"
        )
    )

    resumen_indice = resumen.set_index(
        "mes_evaluacion"
    )

    promedio_noviembre = float(
        resumen_indice.loc[
            "Noviembre", "puntaje_promedio"
        ]
    )

    promedio_diciembre = float(
        resumen_indice.loc[
            "Diciembre", "puntaje_promedio"
        ]
    )

    diferencia = float(
        resultado[
            "diferencia_promedios_dic_menos_nov"
        ]
    )

    diferencia_porcentual = (
        diferencia / promedio_noviembre * 100
        if promedio_noviembre != 0
        else 0.0
    )

    st.subheader(
        "Comparación noviembre vs. diciembre"
    )

    columna_1, columna_2, columna_3 = st.columns(3)

    columna_1.metric(
        "Promedio noviembre",
        f"{promedio_noviembre:.2f}",
    )

    columna_2.metric(
        "Promedio diciembre",
        f"{promedio_diciembre:.2f}",
    )

    columna_3.metric(
        "Diferencia diciembre - noviembre",
        f"{diferencia:+.2f}",
        delta=f"{diferencia_porcentual:+.2f} %",
    )

    st.caption(
        "La diferencia se muestra siempre, aunque "
        "sea pequeña o no resulte estadísticamente "
        "significativa."
    )

    tabla = resumen.copy()
    tabla.columns = [
        "Mes",
        "Registros",
        "Promedio",
        "Mediana",
        "Desviación estándar",
        "Bajo (%)",
        "Moderado (%)",
        "Alto (%)",
    ]

    st.dataframe(
        tabla.round(2),
        width="stretch",
        hide_index=True,
    )

    niveles = resumen.melt(
        id_vars="mes_evaluacion",
        value_vars=[
            "porcentaje_bajo",
            "porcentaje_moderado",
            "porcentaje_alto",
        ],
        var_name="nivel",
        value_name="porcentaje",
    )

    niveles["nivel"] = niveles["nivel"].map(
        {
            "porcentaje_bajo": "Bajo",
            "porcentaje_moderado": "Moderado",
            "porcentaje_alto": "Alto",
        }
    )

    grafico = px.bar(
        niveles,
        x="mes_evaluacion",
        y="porcentaje",
        color="nivel",
        barmode="group",
        text_auto=".2f",
        color_discrete_map={
            "Bajo": "#2ecc71",
            "Moderado": "#f1c40f",
            "Alto": "#e74c3c",
        },
    )

    grafico.update_layout(
        xaxis_title="Mes",
        yaxis_title="Estudiantes (%)",
        legend_title="Nivel de estrés",
    )

    st.plotly_chart(
        grafico,
        width="stretch",
    )

    if resultado[
        "diferencia_significativa_005"
    ]:
        st.success(resultado["conclusion"])
    else:
        st.warning(resultado["conclusion"])

    st.write(
        f"**Prueba:** {resultado['prueba']} · "
        f"**p:** {resultado['p_valor']:.4f} · "
        f"**Efecto:** {resultado['tamano_efecto']:.4f} "
        f"({resultado['magnitud_efecto']})."
    )

    st.warning(
        "Los resultados actuales son simulados y "
        "no constituyen un diagnóstico psicológico."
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
        pestaña_6,
    ) = st.tabs(
        [
            "Base de datos",
            "Distribución",
            "Modelos",
            "Evaluación",
            "Factores relevantes",
            "Comparación mensual",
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

    with pestaña_6:
        if fuente == "Base simulada":
            mostrar_comparacion_mensual()
        else:
            st.info(
                "La comparación mensual estará "
                "disponible después de procesar "
                "la base cargada."
            )
