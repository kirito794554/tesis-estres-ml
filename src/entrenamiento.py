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
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
)
from sklearn.tree import DecisionTreeClassifier


SEMILLA = 42
CANTIDAD_PLIEGUES = 5

RUTA_DATOS = Path(
    "data/processed/datos_simulados_procesados.csv"
)

RUTA_RESULTADOS = Path(
    "data/processed/resultados_modelos_simulados.csv"
)

RUTA_VALIDACION = Path(
    "data/processed/validacion_cruzada_simulada.csv"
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
    Crea las transformaciones para las variables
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

    return ColumnTransformer(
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


def crear_pipeline(algoritmo):
    """
    Une el preprocesamiento y el algoritmo.
    """

    return Pipeline(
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


def entrenar_modelos():
    """
    Compara modelos mediante validación cruzada
    y guarda el mejor según F1 macro promedio.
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

    columnas_necesarias = (
        variables_entrada
        + [VARIABLE_OBJETIVO]
    )

    columnas_faltantes = [
        columna
        for columna in columnas_necesarias
        if columna not in datos.columns
    ]

    if columnas_faltantes:
        raise ValueError(
            "Faltan columnas: "
            + ", ".join(columnas_faltantes)
        )

    X = datos[variables_entrada]
    y = datos[VARIABLE_OBJETIVO]

    (
        X_desarrollo,
        X_prueba,
        y_desarrollo,
        y_prueba,
    ) = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=SEMILLA,
        stratify=y,
    )

    validacion_cruzada = StratifiedKFold(
        n_splits=CANTIDAD_PLIEGUES,
        shuffle=True,
        random_state=SEMILLA,
    )

    metricas = {
        "exactitud_balanceada": (
            "balanced_accuracy"
        ),
        "f1_macro": "f1_macro",
    }

    modelos = crear_modelos()

    resultados_detallados = []

    mejor_nombre = None
    mejor_pipeline = None
    mejor_f1_promedio = -1

    for nombre, algoritmo in modelos.items():
        pipeline = crear_pipeline(
            algoritmo
        )

        resultados_cv = cross_validate(
            pipeline,
            X_desarrollo,
            y_desarrollo,
            cv=validacion_cruzada,
            scoring=metricas,
            n_jobs=-1,
            return_train_score=False,
        )

        exactitud_promedio = (
            resultados_cv[
                "test_exactitud_balanceada"
            ].mean()
        )

        exactitud_desviacion = (
            resultados_cv[
                "test_exactitud_balanceada"
            ].std()
        )

        f1_promedio = (
            resultados_cv[
                "test_f1_macro"
            ].mean()
        )

        f1_desviacion = (
            resultados_cv[
                "test_f1_macro"
            ].std()
        )

        resultados_detallados.append(
            {
                "modelo": nombre,
                "exactitud_balanceada": round(
                    exactitud_promedio,
                    4,
                ),
                "desviacion_exactitud": round(
                    exactitud_desviacion,
                    4,
                ),
                "f1_macro": round(
                    f1_promedio,
                    4,
                ),
                "desviacion_f1": round(
                    f1_desviacion,
                    4,
                ),
            }
        )

        if f1_promedio > mejor_f1_promedio:
            mejor_f1_promedio = f1_promedio
            mejor_nombre = nombre
            mejor_pipeline = pipeline

    tabla_detallada = pd.DataFrame(
        resultados_detallados
    ).sort_values(
        by="f1_macro",
        ascending=False,
    )

    tabla_dashboard = tabla_detallada[
        [
            "modelo",
            "exactitud_balanceada",
            "f1_macro",
        ]
    ].copy()

    RUTA_RESULTADOS.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    tabla_dashboard.to_csv(
        RUTA_RESULTADOS,
        index=False,
        encoding="utf-8-sig",
    )

    tabla_detallada.to_csv(
        RUTA_VALIDACION,
        index=False,
        encoding="utf-8-sig",
    )

    mejor_pipeline.fit(
        X_desarrollo,
        y_desarrollo,
    )

    RUTA_MODELO.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(
        mejor_pipeline,
        RUTA_MODELO,
    )

    print(
        "Validación cruzada completada."
    )

    print(
        f"Registros totales: {len(datos)}"
    )

    print(
        "Registros de desarrollo: "
        f"{len(X_desarrollo)}"
    )

    print(
        "Registros reservados para prueba final: "
        f"{len(X_prueba)}"
    )

    print(
        "Pliegues de validación cruzada: "
        f"{CANTIDAD_PLIEGUES}"
    )

    print(
        "\nResultados de validación cruzada:"
    )

    print(
        tabla_detallada.to_string(
            index=False
        )
    )

    print(
        f"\nMejor modelo: {mejor_nombre}"
    )

    print(
        "Mejor F1 macro promedio: "
        f"{mejor_f1_promedio:.4f}"
    )

    print(
        f"Modelo guardado en: {RUTA_MODELO}"
    )

    print(
        "\nEl conjunto de prueba final no fue "
        "utilizado para seleccionar el modelo."
    )


if __name__ == "__main__":
    entrenar_modelos()