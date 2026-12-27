# Archivo histórico del flujo simulado anterior. Para la versión actual consulta README.md.

Prototipo académico para identificar factores asociados al estrés y comparar
los resultados de estudiantes diferentes encuestados en noviembre y diciembre.

El proyecto utiliza DSRM como metodología general para diseñar y evaluar el
artefacto, y CRISP-DM como proceso técnico para comprender el problema y los
datos, preparar la base, modelar, evaluar y presentar los resultados. No se
utiliza SEMMA porque sus actividades se superponen con CRISP-DM.

## Estructura

    tesis_estres_ml/
    ├── app.py
    ├── requirements-min.txt
    ├── data/
    │   ├── simulated/       # Datos ficticios para pruebas
    │   └── processed/       # Resultados generados
    ├── models/              # Mejor pipeline entrenado
    └── src/
        ├── generar_datos_simulados.py
        ├── preprocesamiento.py
        ├── entrenamiento.py
        ├── evaluacion.py
        ├── interpretabilidad.py
        ├── comparacion_mensual.py
        └── ejecutar_pipeline.py

## Modelos comparados

- Regresión logística
- Árbol de decisión
- Random Forest
- XGBoost
- SVM con kernel RBF
- Extra Trees
- CatBoost
- Stacking Ensemble

La selección utiliza validación cruzada estratificada de cinco pliegues y
prioriza F1 macro. También se reportan exactitud balanceada y ROC-AUC macro.

## Comparación mensual

Noviembre y diciembre contienen estudiantes diferentes. El sistema:

1. muestra promedio, mediana, desviación y cantidad por mes;
2. muestra siempre la diferencia numérica diciembre menos noviembre;
3. compara Bajo, Moderado y Alto;
4. aplica Mann-Whitney U para los puntajes independientes;
5. aplica chi-cuadrado a la distribución de niveles;
6. informa tamaño y magnitud del efecto;
7. genera una conclusión automática sin ocultar diferencias pequeñas.

En la pestaña **Base de datos**, el usuario puede escribir cuántos registros
desea visualizar. El valor inicial es 10. La tabla oculta la fecha exacta,
muestra únicamente `mes_evaluacion` y ordena primero noviembre y luego diciembre.

Los datos incluidos son simulados. La puntuación oficial deberá sustituir a
`calcular_objetivo_simulado` cuando se confirme el método autorizado del
Inventario SISCO SV-21.

## Ejecución en PowerShell

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    pip install -r requirements-min.txt
    python src\ejecutar_pipeline.py
    streamlit run app.py

El formulario real debe aportar `fecha_respuesta`, las variables predictoras
y los 21 ítems SISCO. No se necesita nombre, DNI, correo ni código de estudiante.
