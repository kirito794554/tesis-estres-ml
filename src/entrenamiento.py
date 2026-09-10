from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
)
from sklearn.tree import DecisionTreeClassifier


SEMILLA = 42

RUTA_DATOS = Path(
    "data/processed/datos_simulados_procesados.csv"
)

RUTA_RESULTADOS = Path(
    "data/processed/resultados_modelos_simulados.csv"
)

RUTA_MODELO = Path(
    "models/modelo_simulado.joblib"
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


def crear_preprocesamiento():
    """
    Construye las transformaciones para variables
    numéricas y categóricas.
    """

    transformacion_numerica = Pipeline(
        steps=[
            (
                "imputar",
                SimpleImputer(strategy="median"),
            ),
            (
                "escalar",
                StandardScaler(),
            ),
        ]
    )

    transformacion_categorica = Pipeline(
        steps=[
            (
                "imputar",
                SimpleImputer(
                    strategy="most_frequent"
                ),
            ),
            (
                "codificar",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    preprocesamiento = ColumnTransformer(
        transformers=[
            (
                "numericas",
                transformacion_numerica,
                VARIABLES_NUMERICAS,
            ),
            (
                "categoricas",
                transformacion_categorica,
                VARIABLES_CATEGORICAS,
            ),
        ]
    )

    return preprocesamiento


def crear_modelos():
    """
    Define los algoritmos que serán comparados.
    """

    return {
        "Regresión logística": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=SEMILLA,
        ),
        "Árbol de decisión": DecisionTreeClassifier(
            max_depth=6,
            class_weight="balanced",
            random_state=SEMILLA,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=SEMILLA,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=3,
            random_state=SEMILLA,
        ),
    }


def entrenar_modelos():
    """
    Entrena los algoritmos, calcula métricas y
    guarda el modelo con mejor F1 macro.
    """

    if not RUTA_DATOS.exists():
        raise FileNotFoundError(
            "No existe la base procesada. "
            "Ejecuta primero: "
            "python src/preprocesamiento.py"
        )

    datos = pd.read_csv(RUTA_DATOS)

    variables_entrada = (
        VARIABLES_NUMERICAS
        + VARIABLES_CATEGORICAS
    )

    columnas_faltantes = [
        columna
        for columna in (
            variables_entrada
            + [VARIABLE_OBJETIVO]
        )
        if columna not in datos.columns
    ]

    if columnas_faltantes:
        raise ValueError(
            "Faltan columnas: "
            + ", ".join(columnas_faltantes)
        )

    X = datos[variables_entrada]
    y = datos[VARIABLE_OBJETIVO]

    X_entrenamiento, X_prueba, y_entrenamiento, y_prueba = (
        train_test_split(
            X,
            y,
            test_size=0.20,
            random_state=SEMILLA,
            stratify=y,
        )
    )

    modelos = crear_modelos()

    resultados = []
    mejor_modelo = None
    mejor_nombre = None
    mejor_f1 = -1

    for nombre, algoritmo in modelos.items():
        pipeline = Pipeline(
            steps=[
                (
                    "preprocesamiento",
                    crear_preprocesamiento(),
                ),
                (
                    "clasificador",
                    algoritmo,
                ),
            ]
        )

        pipeline.fit(
            X_entrenamiento,
            y_entrenamiento,
        )

        predicciones = pipeline.predict(X_prueba)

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

        resultados.append(
            {
                "modelo": nombre,
                "exactitud_balanceada": round(
                    exactitud_balanceada,
                    4,
                ),
                "f1_macro": round(
                    f1_macro,
                    4,
                ),
            }
        )

        if f1_macro > mejor_f1:
            mejor_f1 = f1_macro
            mejor_nombre = nombre
            mejor_modelo = pipeline

    tabla_resultados = pd.DataFrame(
        resultados
    ).sort_values(
        by="f1_macro",
        ascending=False,
    )

    RUTA_RESULTADOS.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    tabla_resultados.to_csv(
        RUTA_RESULTADOS,
        index=False,
        encoding="utf-8-sig",
    )

    RUTA_MODELO.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(
        mejor_modelo,
        RUTA_MODELO,
    )

    print("Entrenamiento completado.")
    print(f"Registros utilizados: {len(datos)}")
    print(
        "Registros de entrenamiento: "
        f"{len(X_entrenamiento)}"
    )
    print(
        f"Registros de prueba: {len(X_prueba)}"
    )

    print("\nResultados simulados:")

    print(
        tabla_resultados.to_string(
            index=False
        )
    )

    print(
        f"\nMejor modelo: {mejor_nombre}"
    )

    print(
        f"Mejor F1 macro: {mejor_f1:.4f}"
    )

    print(
        f"Modelo guardado en: {RUTA_MODELO}"
    )


if __name__ == "__main__":
    entrenar_modelos()