"""Ejecuta el flujo reproducible completo del prototipo."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


RAIZ = Path(__file__).resolve().parents[1]
PASOS = [
    "generar_datos_simulados.py",
    "preprocesamiento.py",
    "entrenamiento.py",
    "evaluacion.py",
    "interpretabilidad.py",
    "comparacion_mensual.py",
]


def ejecutar() -> None:
    for paso in PASOS:
        ruta = RAIZ / "src" / paso
        print(f"\n{'=' * 70}\nEjecutando: {paso}\n{'=' * 70}")
        subprocess.run(
            [sys.executable, str(ruta)],
            cwd=RAIZ,
            check=True,
        )

    print("\nPipeline completado correctamente.")
    print("Inicia el dashboard con: streamlit run app.py")


if __name__ == "__main__":
    ejecutar()
