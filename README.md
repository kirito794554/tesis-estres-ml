# Estrés académico · Laboratorio v4

Copia de trabajo basada en el ZIP de GitHub 34406234803853bf444c411bbf63ad1eda86b285. Investigación con DSRM para diseñar y evaluar el artefacto y CRISP-DM para el análisis. No constituye diagnóstico ni valida por sí sola la procedencia de una encuesta.

## Windows
Extrae todo en una carpeta nueva. Se recomienda Python 3.12 de 64 bits en PATH. Doble clic en INICIAR.bat. La primera vez instala paquetes desde Internet. Mantén abierta la consola. Alternativa en PowerShell desde la carpeta de app.py:

    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements-min.txt
    .\.venv\Scripts\python.exe -m streamlit run app.py --server.address localhost

Abre http://localhost:8501 si no se abre solo. Para detener usa Ctrl+C. Para las pruebas: .\.venv\Scripts\python.exe -m unittest -v

## Operación y trazabilidad
1. Cargar archivo → Excel .xlsx o CSV UTF-8 codificado. Selecciona la hoja con datos del modelo. Si hay varias, debes elegir una. Para el libro de pruebas, datos_modelo_ son los 1.000 casos simulados y datos_modelo_corregido corresponde a otra base. No se mezclan. Base simulada abre el CSV de demostración de GitHub, distinto del Excel.
2. Revisa el origen antes de analizar. Las marcas SIM en id_respuesta y los campos de procedencia permiten detectar simulaciones declaradas, no autenticar personas. Sin marca: sin verificar. Una mezcla marcada se bloquea. No se cruzan automáticamente las hojas de Forms y MODELO. Antes de usar datos de campo, audita consentimiento, participación previa, pregunta filtro, elegibilidad, duplicados y trazabilidad desde la exportación original. Elimina del análisis las pruebas y registros sin consentimiento, preservando el original bajo acceso restringido.
3. El baremo normativo es fijo. Entrenar los 8 modelos → Evaluación → descargar matrices PNG (casos y porcentajes por fila) del modelo seleccionado. Factores → Calcular SHAP. Exportar genera CSV y una ficha JSON con procedencia y cortes. Al cambiar de archivo u hoja se descartan resultados anteriores. Con menos de siete casos en algún nivel solo se habilita el análisis descriptivo.
4. Meses: diferencia de medias en puntos. Solo si son grupos independientes se habilita la U bilateral con efecto biserial 2U/(n1 n2)−1. No se infiere evolución individual.

## Arquitectura
- app.py: interfaz Streamlit y estado de sesión. src/entrada.py: validación, baremo normativo y agregados. Requiere mes_evaluacion, edad, ciclo, cantidad_cursos, horas_estudio, horas_sueno, horas_trabajo, carga_academica, preocupacion_economica, apoyo_familiar, trabaja, area_conocimiento (o carrera) y sisco_01 a sisco_21. Si hay fecha, debe concordar con noviembre/diciembre de 2026. Se admiten puntos medios de intervalos en horas y cursos. Los límites técnicos se heredan de src/preprocesamiento.py; no sustituyen criterios de inclusión.
- src/analisis.py reutiliza las fábricas de src/entrenamiento.py. Solo nueve predictores numéricos, área o carrera y trabaja. No usa fecha, mes, ID, nivel general ni ítems definitorios como predictores. División estratificada 80/20, semilla 42, transformaciones dentro de cada pliegue, cinco pliegues en desarrollo. Selección por F1 macro medio. Se exigen siete registros por clase como mínimo técnico, no garantía de precisión estadística. Importancia por permutación en prueba y SHAP aproximado sobre probabilidades (hasta 24 casos de fondo de desarrollo y 20 de prueba, cinco ciclos). Evita reajustar usando resultados de prueba.
- src/exportar.py: tablas agregadas, huella del archivo y parámetros. Los scripts históricos ejecutar_pipeline.py, demo_anterior.py y DEMO_HISTORICA.md corresponden SOLO a la demo previa con índice ficticio y terciles. No son necesarios para este panel ni calculan su baremo.

## Puntuación
Barraza Macías (2018), ficha técnica, pp. 33–34, [manual ECORFAN](https://www.ecorfan.org/libros/Inventario_SISCO_SV-21/Inventario_sist%C3%A9mico_cognoscitivista_para_el_estudio_del_estr%C3%A9s.pdf). Tres bloques de siete ítems, 0–5, media × 20, sin invertir afrontamiento. Normativo: 0–48, 49–60, 61–100. La aplicación exige los 21 ítems completos y redondea el porcentaje al entero más cercano para clasificar: son decisiones operativas del proyecto, no exigencias adicionales del manual. No se imputan respuestas al instrumento. Documenta y justifica el baremo con tu asesor.
