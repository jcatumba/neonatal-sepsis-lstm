"""Demonstración local de modelos de mortalidad con casos sintéticos."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.mortality_demo import DEMO_DIR, HIGH_COVERAGE_DIR, MARKERS, load_models, predict


st.set_page_config(page_title="Demostración de modelos", layout="wide")
st.title("Mortalidad hospitalaria neonatal: demostración")
st.warning(
    "Herramienta académica. No sustituye el criterio médico ni debe usarse para "
    "decisiones clínicas reales. No ingreses datos de pacientes reales."
)
st.write(
    "Explora cómo dos modelos de investigación analizan mediciones de las primeras "
    "24 horas de hospitalización para estudiar la mortalidad hospitalaria."
)


@st.cache_resource
def resources():
    return load_models()


try:
    models, thresholds = resources()
    original = np.asarray(json.loads((DEMO_DIR / "cases.json").read_text())["cases"], dtype=float)
    high = np.asarray(json.loads((HIGH_COVERAGE_DIR / "cases.json").read_text())["cases"], dtype=float)
    if original.shape != (2, 10, 5) or high.shape != (3, 10, 5):
        raise ValueError("Formato inválido de casos sintéticos.")
    cases = np.concatenate((high, original))
    if np.isinf(cases).any():
        raise ValueError("Formato inválido de casos sintéticos.")
except (FileNotFoundError, KeyError, ValueError, json.JSONDecodeError) as exc:
    st.error(f"No se pudo cargar la demostración local: {exc}")
    st.info("Verifica los modelos y genera los casos originales y de alta cobertura según el README.")
    st.stop()

case_names = (
    "Caso 1: alta cobertura", "Caso 2: alta cobertura", "Caso 3: alta cobertura",
    "Caso A: secuencia generada", "Caso B: más datos faltantes",
)
if "edited_cases" not in st.session_state:
    st.session_state["edited_cases"] = cases.copy()

st.subheader("1. Selecciona y edita un caso ficticio")
case = st.radio("Cargar caso", case_names, horizontal=True)
case_index = case_names.index(case)
if case_index < 3:
    st.info(
        "Este caso tiene una cobertura artificialmente alta para facilitar la demostración. "
        "Es poco representativa de los datos de entrenamiento; el realismo clínico no está validado."
    )
else:
    st.caption("El caso B es una variante del caso A con mediciones eliminadas.")

restore, clear = st.columns(2)
if restore.button("Restablecer caso"):
    st.session_state["edited_cases"][case_index] = cases[case_index].copy()
    st.session_state.pop("editor_focus", None)
    st.session_state.pop("comparison_case", None)
if clear.button("Limpiar mediciones"):
    st.session_state["edited_cases"][case_index] = np.full((10, 5), np.nan)
    st.session_state.pop("editor_focus", None)
    st.session_state.pop("comparison_case", None)

values = st.session_state["edited_cases"][case_index]
intervals = [f"{i * 2.4:.1f}–{(i + 1) * 2.4:.1f}" for i in range(10)]
interval = st.selectbox("Intervalo en horas desde el ingreso", intervals)
step = intervals.index(interval)
focus = (case_index, step)
if st.session_state.get("editor_focus") != focus:
    for j in range(len(MARKERS)):
        st.session_state[f"measurement_{j}"] = (
            float(values[step, j]) if np.isfinite(values[step, j]) else None
        )
    st.session_state["editor_focus"] = focus

st.caption("Edita solo valores ficticios. Deja un campo vacío si no hay medición.")
before = values.copy()
columns = st.columns(len(MARKERS))
for j, (column, marker) in enumerate(zip(columns, MARKERS)):
    with column:
        measurement = st.number_input(
            marker, min_value=0.0, max_value=14.0 if marker == "pH" else None,
            step=0.01, format="%.4f", key=f"measurement_{j}",
        )
    values[step, j] = np.nan if measurement is None else measurement
if not np.array_equal(before, values, equal_nan=True):
    st.session_state.pop("comparison_case", None)
st.caption(
    "Las unidades corresponden a las usadas por los modelos. Los límites de entrada son "
    "comprobaciones básicas, no rangos clínicos neonatales."
)

table = pd.DataFrame(values, columns=MARKERS)
table.index = intervals
table.index.name = "Horas desde el ingreso"
count = int(np.isfinite(values).sum())
st.write(f"**{count} de 50 mediciones disponibles.**")
st.caption(
    "Un campo vacío representa información no disponible, no un valor de cero. "
    "Cada intervalo abarca 2,4 horas y no indica la hora exacta de la medición."
)

if st.button("Comparar resultados", type="primary"):
    if not np.isfinite(values[:, :3]).any():
        st.session_state.pop("comparison_results", None)
        st.session_state.pop("comparison_case", None)
        st.error("No se pudo calcular: agrega al menos una medición ficticia de lactato, "
                 "bilirrubina total o creatinina.")
    else:
        try:
            st.session_state["comparison_results"] = predict(values, models, thresholds)
            st.session_state["comparison_case"] = case
        except ValueError as exc:
            st.session_state.pop("comparison_results", None)
            st.session_state.pop("comparison_case", None)
            st.error(f"No se pudo calcular la predicción: {exc}")

if st.session_state.get("comparison_case") == case:
    results = st.session_state["comparison_results"]
    st.subheader("2. Comparación de resultados")
    st.write(
        "Cada modelo compara su resultado con su propio punto de referencia, "
        "definido durante la investigación para estudiar la mortalidad durante "
        "la misma hospitalización."
    )
    for column, (key, title) in zip(st.columns(2), (("grud", "Modelo 1 (GRU-D)"),
                                                    ("lstm_pretrained", "Modelo 2 (LSTM)"))):
        item = results[key]
        with column:
            st.markdown(f"### {title}")
            if item["above"]:
                st.write("**Clasificación experimental: señal positiva para mortalidad hospitalaria**")
                st.write("El resultado es igual o superior a su punto de referencia.")
            else:
                st.write("**Clasificación experimental: señal no positiva para mortalidad hospitalaria**")
                st.write("El resultado es inferior a su punto de referencia.")
            with st.expander("Ver detalles del modelo"):
                st.write(f"Puntuación interna (logit): {item['score']:.4f}")
                st.write(f"Punto de referencia del modelo: {item['threshold']:.4f}")
    st.warning(
        "La clasificación es solo una demostración con un caso ficticio sin desenlace conocido. "
        "Una señal positiva no significa que ocurrirá una muerte; una señal no positiva "
        "tampoco la descarta. No es un pronóstico clínico ni una probabilidad."
    )
    st.caption(
        "Los puntos de referencia se eligieron durante el desarrollo y su aplicación a estos "
        "modelos tiene incertidumbre. Sus puntuaciones no se pueden comparar directamente."
    )
    if results["grud"]["above"] == results["lstm_pretrained"]["above"]:
        st.write("Ambos resultados están del mismo lado de sus respectivos puntos de referencia.")
    else:
        st.write("Los resultados están en lados distintos de sus respectivos puntos de referencia.")
    st.caption("Esta coincidencia o diferencia no indica un nivel de riesgo clínico.")

st.subheader("3. Revisa las mediciones")
available = table.rename_axis(columns="Medición").stack().rename("Valor").reset_index()
st.dataframe(available, hide_index=True, use_container_width=True)

marker = st.selectbox("Medición que deseas visualizar", MARKERS)
chart = pd.DataFrame({"Intervalo": np.arange(1, 11),
                      marker: values[:, MARKERS.index(marker)]}).dropna()
if chart.empty:
    st.info("Este caso no tiene mediciones disponibles para la variable seleccionada.")
else:
    st.scatter_chart(chart, x="Intervalo", y=marker)
    st.caption("Cada punto es una medición disponible; los intervalos vacíos no se completan.")

with st.expander("Ver todos los intervalos, incluidos los datos no disponibles"):
    st.dataframe(table, use_container_width=True)
    st.caption("Las celdas vacías indican mediciones no disponibles.")

with st.expander("Cómo se generaron los casos y limitaciones"):
    st.write("Los cinco casos son ficticios y no tienen un desenlace conocido. Se generaron "
             "a partir de datos de desarrollo; la cobertura de los tres primeros se forzó.")
    st.write("La comprobación de similitud y distancia es exploratoria: no garantiza realismo "
             "clínico ni privacidad formal.")
    st.write("El test histórico fue inspeccionado previamente. La disponibilidad de resultados "
             "de laboratorio al momento de predicción no está verificada.")
    st.write("Las mediciones mostradas no explican por sí solas el resultado de cada modelo; "
             "no se ha validado una explicación individual de la predicción.")
