"""Comparación de estrés académico entre noviembre y diciembre.

El módulo separa la comparación descriptiva/inferencial de la evaluación
predictiva. Esto evita concluir que un mes tuvo más estrés solo porque un
modelo obtuvo una métrica de clasificación diferente.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from scipy.stats import chi2_contingency, mannwhitneyu


RUTA_DATOS = Path("data/processed/datos_simulados_procesados.csv")
RUTA_RESUMEN = Path("data/processed/comparacion_mensual_resumen.csv")
RUTA_DISTRIBUCION = Path("data/processed/comparacion_mensual_niveles.csv")
RUTA_RESULTADO = Path("data/processed/comparacion_mensual_resultado.json")
RUTA_GRAFICO = Path("data/processed/comparacion_mensual.png")

MESES = ["Noviembre", "Diciembre"]
NIVELES = ["Bajo", "Moderado", "Alto"]
PUNTAJE = "indice_estres_simulado"
NIVEL = "nivel_estres_simulado"


def _magnitud_efecto(valor: float) -> str:
    absoluto = abs(valor)
    if absoluto < 0.10:
        return "despreciable"
    if absoluto < 0.30:
        return "pequeño"
    if absoluto < 0.50:
        return "moderado"
    return "grande"


def _comparar_puntajes(datos: pd.DataFrame) -> dict:
    noviembre = datos[datos["mes_evaluacion"] == "Noviembre"]
    diciembre = datos[datos["mes_evaluacion"] == "Diciembre"]

    x = noviembre[PUNTAJE].dropna().to_numpy()
    y = diciembre[PUNTAJE].dropna().to_numpy()
    prueba = mannwhitneyu(x, y, alternative="two-sided", method="auto")
    # Positivo indica que diciembre tiende a presentar puntajes mayores.
    efecto = 1.0 - (2.0 * float(prueba.statistic) / (len(x) * len(y)))
    return {
        "diseno": "independiente",
        "prueba": "Mann-Whitney U",
        "n_comparado": int(len(x) + len(y)),
        "estadistico": float(prueba.statistic),
        "p_valor": float(prueba.pvalue),
        "tamano_efecto": efecto,
    }


def comparar_meses() -> dict:
    if not RUTA_DATOS.exists():
        raise FileNotFoundError(
            "No existe la base procesada. Ejecuta primero "
            "python src/preprocesamiento.py"
        )

    datos = pd.read_csv(RUTA_DATOS)
    requeridas = {"mes_evaluacion", PUNTAJE, NIVEL}
    faltantes = sorted(requeridas - set(datos.columns))
    if faltantes:
        raise ValueError("Faltan columnas: " + ", ".join(faltantes))

    datos = datos[datos["mes_evaluacion"].isin(MESES)].copy()
    presentes = set(datos["mes_evaluacion"].dropna())
    if presentes != set(MESES):
        raise ValueError("Se requieren registros de noviembre y diciembre.")

    resumen = (
        datos.groupby("mes_evaluacion", observed=True)
        .agg(
            registros=(PUNTAJE, "size"),
            puntaje_promedio=(PUNTAJE, "mean"),
            puntaje_mediano=(PUNTAJE, "median"),
            desviacion_estandar=(PUNTAJE, "std"),
        )
        .reindex(MESES)
        .reset_index()
    )

    conteos = pd.crosstab(datos["mes_evaluacion"], datos[NIVEL]).reindex(
        index=MESES, columns=NIVELES, fill_value=0
    )
    porcentajes = conteos.div(conteos.sum(axis=1), axis=0) * 100
    for nivel in NIVELES:
        resumen[f"porcentaje_{nivel.lower()}"] = porcentajes[nivel].to_numpy()

    prueba_puntajes = _comparar_puntajes(datos)
    chi2 = chi2_contingency(conteos.to_numpy())

    promedios = resumen.set_index("mes_evaluacion")["puntaje_promedio"]
    mes_mayor = str(promedios.idxmax())
    diferencia = float(promedios["Diciembre"] - promedios["Noviembre"])
    significativo = prueba_puntajes["p_valor"] < 0.05

    if significativo:
        conclusion = (
            f"{mes_mayor} presentó el mayor nivel de estrés académico. "
            f"La diferencia diciembre - noviembre fue de {diferencia:.2f} puntos "
            f"y resultó estadísticamente significativa "
            f"({prueba_puntajes['prueba']}, p={prueba_puntajes['p_valor']:.4f})."
        )
    else:
        conclusion = (
            f"{mes_mayor} presentó el promedio más alto, con una diferencia "
            f"diciembre - noviembre de {diferencia:.2f} puntos; sin embargo, "
            f"la diferencia no fue estadísticamente significativa "
            f"({prueba_puntajes['prueba']}, p={prueba_puntajes['p_valor']:.4f})."
        )

    resultado = {
        **prueba_puntajes,
        "magnitud_efecto": _magnitud_efecto(prueba_puntajes["tamano_efecto"]),
        "chi2_niveles": float(chi2.statistic),
        "p_valor_chi2": float(chi2.pvalue),
        "mes_mayor_estres": mes_mayor,
        "diferencia_promedios_dic_menos_nov": diferencia,
        "diferencia_significativa_005": significativo,
        "conclusion": conclusion,
        "advertencia": "Resultados simulados; no constituyen un diagnóstico psicológico.",
    }

    RUTA_RESUMEN.parent.mkdir(parents=True, exist_ok=True)
    resumen.round(4).to_csv(RUTA_RESUMEN, index=False, encoding="utf-8-sig")
    distribucion = conteos.reset_index().melt(
        id_vars="mes_evaluacion", var_name="nivel_estres", value_name="cantidad"
    )
    distribucion.to_csv(RUTA_DISTRIBUCION, index=False, encoding="utf-8-sig")
    RUTA_RESULTADO.write_text(
        json.dumps(resultado, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    plt.figure(figsize=(9, 5))
    sns.barplot(
        data=datos,
        x="mes_evaluacion",
        y=PUNTAJE,
        order=MESES,
        errorbar=("ci", 95),
    )
    plt.title("Puntaje de estrés por mes (media e IC 95 %)")
    plt.xlabel("Mes de evaluación")
    plt.ylabel("Índice de estrés simulado")
    plt.tight_layout()
    plt.savefig(RUTA_GRAFICO, dpi=250, bbox_inches="tight")
    plt.close()

    print(resumen.round(2).to_string(index=False))
    print("\n" + conclusion)
    print(
        f"Tamaño del efecto: {resultado['tamano_efecto']:.4f} "
        f"({resultado['magnitud_efecto']})"
    )
    print(f"Chi-cuadrado por nivel: p={resultado['p_valor_chi2']:.4f}")
    return resultado


if __name__ == "__main__":
    comparar_meses()
