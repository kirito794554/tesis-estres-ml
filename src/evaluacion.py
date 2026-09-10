from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split


SEMILLA = 42

RUTA_DATOS = Path(
    "data/processed/datos_simulados_procesados.csv"
)

RUTA_MODELO = Path(
    "models/modelo_simulado.joblib"
)

RUTA_REPORTE = Path(
    "data/processed/reporte_clasificacion_simulado.csv"
)

RUTA_MATRIZ_CSV = Path(
    "data/processed/matriz_confusion_simulada.csv"
)

RUTA_MATRIZ_IMAGEN = Path(
    "data/processed/matriz_confusion_simulada.png"
)


VARIABLES_NUMERICAS = [
    "edad",
    "ciclo",
    "cantidad_cursos",
    "horas_estudio",
    "horas_sueno",
    "horas_trabajo",
    "carga_academica",
    "preocupacion_economica",
    "apoyo_familiar",
]

VARIABLES_CATEGORICAS = [
    "carrera",
    "trabaja",
]

VARIABLE_OBJETIVO = "nivel_estres_simulado"

ORDEN_CLASES = [
    "Bajo",
    "Moderado",
    "Alto",
]


def cargar_recursos():
    """
    Carga la base procesada y el modelo entrenado.
    """

    if not RUTA_DATOS.exists():
        raise FileNotFoundError(
            "No existe la base procesada. "
            "Ejecuta primero: "
            "python src/preprocesamiento.py"
        )

    if not RUTA_MODELO.exists():
        raise FileNotFoundError(
            "No existe el modelo entrenado. "
            "Ejecuta primero: "
            "python src/entrenamiento.py"
        )

    datos = pd.read_csv(RUTA_DATOS)
    modelo = joblib.load(RUTA_MODELO)

    return datos, modelo


def obtener_datos_prueba(datos):
    """
    Reconstruye la misma partición utilizada
    durante el entrenamiento.
    """

    variables_entrada = (
        VARIABLES_NUMERICAS
        + VARIABLES_CATEGORICAS
    )

    X = datos[variables_entrada]
    y = datos[VARIABLE_OBJETIVO]

    _, X_prueba, _, y_prueba = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=SEMILLA,
        stratify=y,
    )

    return X_prueba, y_prueba


def guardar_matriz_confusion(
    y_real,
    y_predicho,
):
    """
    Genera la matriz de confusión en CSV e imagen.
    """

    matriz = confusion_matrix(
        y_real,
        y_predicho,
        labels=ORDEN_CLASES,
    )

    matriz_dataframe = pd.DataFrame(
        matriz,
        index=[
            f"Real: {clase}"
            for clase in ORDEN_CLASES
        ],
        columns=[
            f"Predicho: {clase}"
            for clase in ORDEN_CLASES
        ],
    )

    matriz_dataframe.to_csv(
        RUTA_MATRIZ_CSV,
        encoding="utf-8-sig",
    )

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        matriz_dataframe,
        annot=True,
        fmt="d",
        cmap="Blues",
    )

    plt.title(
        "Matriz de confusión - Datos simulados"
    )

    plt.xlabel("Nivel predicho")
    plt.ylabel("Nivel real")
    plt.tight_layout()

    plt.savefig(
        RUTA_MATRIZ_IMAGEN,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    return matriz_dataframe


def evaluar_modelo():
    """
    Calcula las métricas detalladas del modelo.
    """

    datos, modelo = cargar_recursos()

    X_prueba, y_prueba = obtener_datos_prueba(
        datos
    )

    predicciones = modelo.predict(
        X_prueba
    )

    probabilidades = modelo.predict_proba(
        X_prueba
    )

    exactitud_balanceada = (
        balanced_accuracy_score(
            y_prueba,
            predicciones,
        )
    )

    f1_macro = f1_score(
        y_prueba,
        predicciones,
        average="macro",
    )

    roc_auc_macro = roc_auc_score(
        y_prueba,
        probabilidades,
        multi_class="ovr",
        average="macro",
        labels=modelo.classes_,
    )

    reporte = classification_report(
        y_prueba,
        predicciones,
        labels=ORDEN_CLASES,
        output_dict=True,
        zero_division=0,
    )

    reporte_dataframe = pd.DataFrame(
        reporte
    ).transpose()

    reporte_dataframe.to_csv(
        RUTA_REPORTE,
        encoding="utf-8-sig",
    )

    matriz_dataframe = guardar_matriz_confusion(
        y_prueba,
        predicciones,
    )

    print("Evaluación completada.")

    print(
        "Exactitud balanceada: "
        f"{exactitud_balanceada:.4f}"
    )

    print(
        f"F1 macro: {f1_macro:.4f}"
    )

    print(
        f"ROC-AUC macro: {roc_auc_macro:.4f}"
    )

    print("\nReporte de clasificación:")

    print(
        reporte_dataframe.round(4).to_string()
    )

    print("\nMatriz de confusión:")

    print(
        matriz_dataframe.to_string()
    )

    print("\nArchivos generados:")

    print(RUTA_REPORTE)
    print(RUTA_MATRIZ_CSV)
    print(RUTA_MATRIZ_IMAGEN)


if __name__ == "__main__":
    evaluar_modelo()