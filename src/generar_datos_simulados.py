from pathlib import Path

import numpy as np
import pandas as pd


SEMILLA = 42
CANTIDAD_ESTUDIANTES = 1000

RUTA_SALIDA = Path(
    "data/simulated/datos_simulados.csv"
)

rng = np.random.default_rng(SEMILLA)


# Información temporal. La base simulada contiene dos cortes
# independientes para demostrar la comparación mensual solicitada.
mes_evaluacion = rng.choice(
    ["Noviembre", "Diciembre"],
    size=CANTIDAD_ESTUDIANTES,
    p=[0.50, 0.50],
)

dias_mes = np.where(
    mes_evaluacion == "Noviembre",
    rng.integers(1, 31, CANTIDAD_ESTUDIANTES),
    rng.integers(1, 32, CANTIDAD_ESTUDIANTES),
)

fecha_respuesta = pd.to_datetime(
    [
        f"2026-{11 if mes == 'Noviembre' else 12:02d}-{dia:02d}"
        for mes, dia in zip(mes_evaluacion, dias_mes)
    ]
)

# Información académica y personal
edad = np.clip(
    np.round(rng.normal(23, 4, CANTIDAD_ESTUDIANTES)),
    18,
    45,
).astype(int)

carreras = rng.choice(
    [
        "Ingeniería de Sistemas e Informática",
        "Ingeniería Industrial",
        "Administración",
        "Psicología",
        "Derecho",
        "Otra",
    ],
    size=CANTIDAD_ESTUDIANTES,
)

ciclo = rng.integers(
    1,
    11,
    size=CANTIDAD_ESTUDIANTES,
)

cantidad_cursos = rng.integers(
    3,
    9,
    size=CANTIDAD_ESTUDIANTES,
)

horas_estudio = np.clip(
    rng.normal(14, 7, CANTIDAD_ESTUDIANTES),
    0,
    50,
).round(1)

horas_sueno = np.clip(
    rng.normal(6.8, 1.2, CANTIDAD_ESTUDIANTES),
    3,
    10,
).round(1)


# Información laboral
trabaja_numerico = rng.binomial(
    1,
    0.55,
    CANTIDAD_ESTUDIANTES,
)

trabaja = np.where(
    trabaja_numerico == 1,
    "Sí",
    "No",
)

horas_trabajo = np.where(
    trabaja_numerico == 1,
    rng.integers(8, 49, CANTIDAD_ESTUDIANTES),
    0,
)


# Factores percibidos
carga_academica = rng.integers(
    1,
    6,
    CANTIDAD_ESTUDIANTES,
)

preocupacion_economica = rng.integers(
    1,
    6,
    CANTIDAD_ESTUDIANTES,
)

apoyo_familiar = rng.integers(
    1,
    6,
    CANTIDAD_ESTUDIANTES,
)


# Nivel latente utilizado solo para simular patrones
estres_latente = (
    2.5
    + 0.45 * (carga_academica - 3)
    + 0.30 * (preocupacion_economica - 3)
    + 0.025 * horas_trabajo
    + 0.10 * (cantidad_cursos - 5)
    - 0.35 * (horas_sueno - 7)
    - 0.25 * (apoyo_familiar - 3)
    # Efecto mensual únicamente para probar la comparación.
    + 0.45 * (mes_evaluacion == "Diciembre")
    + rng.normal(0, 0.8, CANTIDAD_ESTUDIANTES)
)

estres_latente = np.clip(
    estres_latente,
    0,
    5,
)


# Construcción de la base
datos = pd.DataFrame(
    {
        "fecha_respuesta": fecha_respuesta.strftime("%Y-%m-%d"),
        "mes_evaluacion": mes_evaluacion,
        "edad": edad,
        "carrera": carreras,
        "ciclo": ciclo,
        "cantidad_cursos": cantidad_cursos,
        "horas_estudio": horas_estudio,
        "horas_sueno": horas_sueno,
        "trabaja": trabaja,
        "horas_trabajo": horas_trabajo,
        "carga_academica": carga_academica,
        "preocupacion_economica": preocupacion_economica,
        "apoyo_familiar": apoyo_familiar,
    }
)


# Ítems simulados de estresores y síntomas
for numero in range(1, 15):
    respuestas = np.round(
        estres_latente
        + rng.normal(
            0,
            0.9,
            CANTIDAD_ESTUDIANTES,
        )
    )

    datos[f"sisco_{numero:02d}"] = np.clip(
        respuestas,
        0,
        5,
    ).astype(int)


# Ítems simulados de afrontamiento
for numero in range(15, 22):
    respuestas = np.round(
        5
        - estres_latente
        + rng.normal(
            0,
            0.9,
            CANTIDAD_ESTUDIANTES,
        )
    )

    datos[f"sisco_{numero:02d}"] = np.clip(
        respuestas,
        0,
        5,
    ).astype(int)


# Crear la carpeta si no existe
RUTA_SALIDA.parent.mkdir(
    parents=True,
    exist_ok=True,
)

datos.to_csv(
    RUTA_SALIDA,
    index=False,
    encoding="utf-8-sig",
)

print("Base simulada creada correctamente.")
print(f"Registros: {len(datos)}")
print(f"Columnas: {len(datos.columns)}")
print(f"Ubicación: {RUTA_SALIDA}")
