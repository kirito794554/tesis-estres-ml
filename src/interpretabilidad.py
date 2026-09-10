from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split


SEMILLA = 42

RUTA_DATOS = Path(
    "data/processed/datos_simulados_procesados.csv"
)

RUTA_MODELO = Path(
    "models/modelo_simulado.joblib"
)

RUTA_RESULTADOS = Path(
    "data/processed/importancia_variables_simulada.csv"
)

RUTA_IMAGEN = Path(
    "data/processed/importancia_variables_simulada.png"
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


def cargar_recursos():
    """
    Carga la base procesada y el mejor modelo.
    """

    if not RUTA_DATOS.exists():
        raise FileNotFoundError(
            "No existe la base procesada. "
            "Ejecuta primero preprocesamiento.py"
        )

    if not RUTA_MODELO.exists():
        raise FileNotFoundError(
            "No existe el modelo. "
            "Ejecuta primero entrenamiento.py"
        )

    datos = pd.read_csv(RUTA_DATOS)
    modelo = joblib.load(RUTA_MODELO)

    return datos, modelo


def obtener_datos_prueba(datos):
    """
    Reconstruye la misma partición de prueba.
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


def calcular_importancia():
    """
    Calcula la importancia por permutación
    de las variables predictoras.
    """

    datos, modelo = cargar_recursos()

    X_prueba, y_prueba = obtener_datos_prueba(
        datos
    )

    resultado = permutation_importance(
        modelo,
        X_prueba,
        y_prueba,
        scoring="f1_macro",
        n_repeats=20,
        random_state=SEMILLA,
        n_jobs=-1,
    )

    importancia = pd.DataFrame(
        {
            "variable": X_prueba.columns,
            "importancia_media": (
                resultado.importances_mean
            ),
            "desviacion_estandar": (
                resultado.importances_std
            ),
        }
    )

    importancia = importancia.sort_values(
        by="importancia_media",
        ascending=False,
    )

    importancia.to_csv(
        RUTA_RESULTADOS,
        index=False,
        encoding="utf-8-sig",
    )

    plt.figure(figsize=(10, 7))

    sns.barplot(
        data=importancia,
        x="importancia_media",
        y="variable",
        color="#3498db",
    )

    plt.title(
        "Importancia por permutación - Datos simulados"
    )

    plt.xlabel(
        "Disminución promedio del F1 macro"
    )

    plt.ylabel("Variable")
    plt.tight_layout()

    plt.savefig(
        RUTA_IMAGEN,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print(
        "Importancia por permutación calculada."
    )

    print("\nResultados:")

    print(
        importancia.round(4).to_string(
            index=False
        )
    )

    print("\nArchivos generados:")

    print(RUTA_RESULTADOS)
    print(RUTA_IMAGEN)


if __name__ == "__main__":
    calcular_importancia()