from pathlib import Path
from hashlib import sha256
import pandas as pd
import streamlit as st
from src.entrada import leer, validar, origen, puntuar, mensual, NIVELES, CORTES, BAREMO, candidatas
from src.graficos import barras, normalizar, imagen
from src.exportar import paquete

st.set_page_config(page_title="Estrés académico | Laboratorio", layout="wide")
st.title("Análisis de estrés académico")
st.caption("Versión 4 · Clasificación normativa fija")
st.caption("Laboratorio de clasificación · SISCO SV-21 · Noviembre y diciembre de 2026")
s = st.sidebar
fuente = s.radio("Fuente de datos", ["Cargar archivo", "Base simulada"])
if fuente == "Cargar archivo":
    f = s.file_uploader("Excel con MODELO o CSV procesado", type=["xlsx", "csv"])
    if f is None:
        st.session_state.clear()
        st.info("Carga tu Excel en el panel lateral o elige la base simulada para practicar.")
        st.stop()
    blob, excel = f.getvalue(), f.name.lower().endswith(".xlsx")
else:
    blob = Path("data/simulated/datos_simulados.csv").read_bytes()
    excel = False
baremo = BAREMO
a, b = CORTES
firma = sha256(blob).hexdigest()
seleccion = None
if excel:
    try:
        opciones = candidatas(blob)
    except Exception as err:
        st.error(f"No se pudo abrir el Excel: {err}")
        st.stop()
    seleccion = s.selectbox("Hoja para analizar", opciones, key="hoja_"+firma,
                            index=0 if len(opciones)==1 else None, placeholder="Selecciona una hoja")
    if seleccion is None:
        st.session_state.pop("run", None)
        st.info("Selecciona la hoja en el panel izquierdo. No se combinan hojas ni se cargan pestañas vacías.")
        st.stop()
clave = (fuente, firma, seleccion, excel)
estado = st.session_state
if estado.get("clave") != clave:
    estado.pop("run", None)
    estado.clave = clave
try:
    d, hoja = leer(blob, excel, seleccion)
    etiqueta = origen(d) if fuente == "Cargar archivo" else "Simulación"
    x, cats = validar(d)
except Exception as error:
    st.error(f"No se procesó la base. {error}")
    st.stop()

st.warning(f"{etiqueta} · Uso técnico. No acredita consentimiento, participantes únicos ni resultados de campo. No es diagnóstico.")
st.caption(f"Fuente: {hoja}  ·  Huella SHA-256: {firma[:16]}…  ·  Baremo {baremo.lower()}")
z = puntuar(x)
dist = z.nivel.value_counts().reindex(NIVELES, fill_value=0).to_frame("Registros")
dist["Porcentaje"] = dist.Registros * 100 / len(z)
mes = mensual(z)
dim = ["Estresores", "Síntomas", "Afrontamiento"]
tablas = {"distribucion": dist, "meses": mes, "dimensiones": z.groupby("mes_evaluacion")[dim].mean().reindex(mes.index)}
cols = st.columns(4)
for col, titulo, n in zip(cols, ["Registros", "Noviembre", "Diciembre", "Ítems completos por fila"],
                          [len(x), sum(x.mes_evaluacion=="Noviembre"), sum(x.mes_evaluacion=="Diciembre"), 21]):
    col.metric(titulo, int(n))
if dist.Porcentaje.max() >= 80:
    st.warning(f"Clase mayoritaria: {dist.Porcentaje.idxmax()} ({dist.Porcentaje.max():.1f} %). Revisa F1 macro y sensibilidad por nivel.")
insuficiente = dist.Registros.min() < 7
if insuficiente:
    s.info("Solo descriptivos: se necesitan al menos 7 registros por nivel para entrenar.")
if s.button("Entrenar los 8 modelos", type="primary", disabled=insuficiente):
    estado.pop("run", None)
    barra = st.progress(0)
    try:
        from src.analisis import ajustar
        estado.run = ajustar(z, cats, lambda i, nombre: barra.progress(i/9, text=nombre))
    except Exception as e:
        st.error(f"Entrenamiento interrumpido: {e}")
    finally:
        barra.empty()

base, distrib, modelos, prueba, factores, meses, descarga = st.tabs([
    "Base de datos", "Distribución", "Modelos", "Evaluación", "Factores", "Comparación mensual", "Exportar"])
with base:
    st.subheader("Vista previa")
    n = st.number_input("Cantidad de registros", 1, len(z), min(10, len(z)), step=1)
    st.dataframe(z.head(n), hide_index=True)
    st.success("Sin filas idénticas ni fallos en los campos obligatorios revisados.")
    st.caption("Se ocultan fechas, identificadores y campos ajenos al análisis. No se deduce la identidad de las personas.")
with distrib:
    st.subheader("Niveles según el baremo " + baremo.lower())
    st.dataframe(dist)
    st.plotly_chart(barras(dist), use_container_width=True)
    st.write("Puntaje = media de los 21 ítems × 20. Cada dimensión comprende siete ítems de 0 a 5, sin inversión. Solo se redondea para clasificar.")
    st.dataframe(tablas["dimensiones"].round(2))
with meses:
    st.subheader("Comparación descriptiva · escala de 0 a 100")
    st.dataframe(mes.round(2))
    if len(mes) == 2:
        st.metric("Diciembre menos noviembre", f"{mes.Media.iloc[1]-mes.Media.iloc[0]:+.2f} puntos")
        st.plotly_chart(barras(dist, mes), use_container_width=True)
        if st.checkbox("Confirmo que los grupos son independientes para esta prueba"):
            from scipy.stats import mannwhitneyu
            nov, dic = [z.loc[z.mes_evaluacion == m, "puntaje"] for m in mes.index]
            u, p = mannwhitneyu(dic, nov, alternative="two-sided")
            tablas["contraste"] = pd.DataFrame([{"U diciembre": u, "p bilateral": p, "efecto biserial": 2*u/(len(dic)*len(nov))-1}])
            st.dataframe(tablas["contraste"])
            st.caption("Mann–Whitney compara distribuciones, no directamente las medias. Un efecto positivo favorece puntajes mayores en diciembre.")
    else:
        st.info("Se necesitan ambos meses para comparar.")

if "run" not in estado:
    for panel in [modelos, prueba, factores]:
        panel.info("Entrenamiento no disponible: faltan registros por nivel." if insuficiente else "Pulsa «Entrenar los 8 modelos» en el panel lateral. No se usan resultados de otras bases.")
else:
    resultados, args = estado.run
    with modelos:
        st.subheader("Validación cruzada estratificada · 5 pliegues")
        st.write("Selección por F1 macro medio en el 80 % de desarrollo. Métricas en escala 0–1.")
        st.dataframe(resultados["validacion"].round(4), hide_index=True)
        st.bar_chart(resultados["validacion"].set_index("modelo")[["f1_macro","balanced_accuracy","roc_auc_ovr"]], stack=False)
    with prueba:
        st.subheader("Prueba reservada · 20 %")
        st.dataframe(resultados["prueba"].round(4), hide_index=True)
        if resultados["prueba"].f1_macro.iloc[0] <= resultados["prueba"].f1_macro.iloc[1]:
            st.warning("El modelo no supera la referencia mayoritaria en F1 macro.")
        st.dataframe(resultados["clasificacion"].round(4))
        st.write("Matriz de confusión · filas observadas, columnas predichas")
        m = resultados["matriz"]
        nombre = resultados["prueba"].iloc[0].modelo
        resultados["matriz_porcentaje"] = normalizar(m).round(3)
        for col, tipo in zip(st.columns(2), ["absoluta", "normalizada"]):
            png = imagen(m, nombre, etiqueta, tipo == "normalizada")
            col.image(png, use_container_width=True)
            col.download_button(f"Descargar matriz {tipo} · PNG", png,
                                f"matriz_{tipo}_{firma[:8]}.png", "image/png")
        st.caption("La diagonal muestra los aciertos. A la derecha, cada fila representa el 100 % de su nivel observado.")
        st.write(" · ".join(f"{nivel}: {m.loc[nivel,nivel]} de {m.loc[nivel].sum()} aciertos" for nivel in NIVELES))
        with st.expander("Ver matrices numéricas"):
            st.dataframe(m)
            st.dataframe(resultados["matriz_porcentaje"])
    with factores:
        st.subheader("Importancia por permutación · 10 repeticiones")
        st.dataframe(resultados["permutacion"])
        st.caption("La importancia describe el modelo y no demuestra causalidad.")
        if st.button("Calcular SHAP"):
            from src.analisis import explicar
            try:
                with st.spinner("Calculando contribuciones…"):
                    resultados["shap"] = explicar(*args)
            except Exception as e:
                st.error(f"No se pudo calcular SHAP: {e}")
        if "shap" in resultados:
            st.write("SHAP absoluto medio por clase · hasta 20 casos de prueba, escala de probabilidad")
            st.dataframe(resultados["shap"])
            st.bar_chart(resultados["shap"].Media)
    tablas.update(resultados)
with descarga:
    ficha = dict(origen=etiqueta, sha256=firma, hoja=hoja, baremo=baremo, cortes=[a,b],
                 registros=len(z), semilla=42, items="21 completos, media × 20; redondeo al entero",
                 flujo="Laboratorio v4", entrenado="run" in estado, tablas=list(tablas))
    if "run" in estado:
        ficha.update(predictores=list(args[1].columns), desarrollo=len(args[1]), prueba=len(args[2]),
                     seleccion="F1 macro, CV estratificada 5 pliegues", seleccionado=tablas["validacion"].iloc[0].modelo)
    st.json(ficha)
    st.download_button("Descargar tablas agregadas y ficha", paquete(tablas, ficha),
                       f"laboratorio_{firma[:10]}_{baremo}.zip", "application/zip")
