import streamlit as st

st.set_page_config(
    page_title="Estrés académico",
    page_icon="📊",
    layout="centered",
)

st.title("Modelo de estrés académico")

st.write(
    "Prototipo para identificar factores asociados al estrés "
    "académico en estudiantes universitarios."
)

st.warning(
    "Esta herramienta tiene fines académicos y no constituye "
    "un diagnóstico psicológico."
)