"""Dashboard interactivo — Proyecto Integrador de Ciencia de Datos (Fase 4).

Priorización de llamadas para la venta de depósitos a término (Bank Marketing, UCI).
Autor: Daniel Esteban Suárez Poveda — Maestría en IA, Universidad de La Salle.

Módulos (guía del proyecto, sección 3.4):
  1. Filtros dinámicos (barra lateral): periodo, categorías y variables numéricas.
  2. Tarjetas KPI ejecutivas.
  3. Predicción en vivo con el modelo supervisado (XGBoost) y su explicación SHAP.
  4. Segmentación: mapa PCA 2D/3D de los clústeres de K-Means y sus perfiles promedio.

Ejecutar en local:  streamlit run dashboard/app.py
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
import xgboost as xgb

BASE = Path(__file__).resolve().parent
RAIZ = BASE.parent
sys.path.insert(0, str(RAIZ / "src"))
from preparacion import VARIABLES, VARS_CLUSTER, MESES_ES, crear_variables, variable_original  # noqa: E402

AZUL, AMBAR, GRIS, ROJO, VERDE = "#1F497D", "#F2A900", "#9AA5B1", "#C0392B", "#2E7D5B"
COLOR_SEG = {"S1": GRIS, "S2": AZUL, "S3": AMBAR}
NOMBRES_VAR = {
    "euribor3m": "Euribor 3M", "cons_conf_idx": "Confianza del consumidor", "cons_price_idx": "Índice de precios",
    "contact": "Canal", "contactado_antes": "Contactado antes", "month": "Mes", "poutcome": "Resultado campaña previa",
    "campaign_log": "Contactos en la campaña", "age": "Edad", "job": "Ocupación", "education": "Educación",
    "grupo_edad": "Grupo de edad", "default": "Mora", "marital": "Estado civil", "previous": "Contactos previos",
}
ETIQ = {
    "contact": {"cellular": "Celular", "telephone": "Teléfono fijo"},
    "poutcome": {"nonexistent": "Sin campaña previa", "failure": "Fracaso previo", "success": "Éxito previo"},
    "conjunto": {"entrenamiento": "Entrenamiento", "validacion": "Validación", "prueba": "Prueba"},
}

pio.templates["salle"] = go.layout.Template(layout=dict(separators=",.", font=dict(family="sans-serif")))
pio.templates.default = "plotly_white+salle"                     # coma decimal y punto de miles en todos los gráficos

st.set_page_config(page_title="Priorización de llamadas · Depósitos a término", page_icon="📞", layout="wide")
st.markdown(f"""<style>
div[data-testid="stMetric"] {{background:#F7F9FC; border-left:5px solid {AZUL}; border-radius:6px; padding:10px 14px;}}
div[data-testid="stMetricValue"] {{color:{AZUL};}}
.nota {{color:#5F6B7A; font-size:0.85rem;}}
</style>""", unsafe_allow_html=True)


# ----------------------------------------------------------------------------- carga
@st.cache_data
def cargar_datos():
    d = pd.read_csv(RAIZ / "data" / "processed" / "bank_dashboard.csv.gz", parse_dates=["periodo"])
    d["mes_etiqueta"] = d["periodo"].dt.strftime("%Y-%m")
    return d


@st.cache_resource
def cargar_modelos():
    m = BASE / "modelos"
    return (joblib.load(m / "clasificador_xgboost.joblib"), joblib.load(m / "regresor_duracion_xgboost.joblib"),
            joblib.load(m / "segmentacion_kmeans.joblib"), json.loads((m / "metricas.json").read_text(encoding="utf-8")))


datos = cargar_datos()
clasificador, regresor, seg, met = cargar_modelos()
UMBRAL = met["umbral"]

# ----------------------------------------------------------------------------- 1. filtros dinámicos
st.sidebar.title("Filtros")
periodos = sorted(datos["mes_etiqueta"].unique())
desde, hasta = st.sidebar.select_slider("Periodo de la campaña", options=periodos, value=(periodos[0], periodos[-1]))
conjuntos = st.sidebar.multiselect("Conjunto de datos", list(ETIQ["conjunto"]), default=list(ETIQ["conjunto"]),
                                   format_func=ETIQ["conjunto"].get,
                                   help="Las métricas de desempeño del modelo solo son honestas en el conjunto de prueba.")
segmentos = st.sidebar.multiselect("Segmento (clúster)", list(met["segmentacion"]["nombres"]), default=list(met["segmentacion"]["nombres"]),
                                   format_func=lambda s: f"{s} · {met['segmentacion']['nombres'][s]}")
canales = st.sidebar.multiselect("Canal", list(ETIQ["contact"]), default=list(ETIQ["contact"]), format_func=ETIQ["contact"].get)
previos = st.sidebar.multiselect("Resultado de la campaña previa", list(ETIQ["poutcome"]), default=list(ETIQ["poutcome"]),
                                 format_func=ETIQ["poutcome"].get)
ocupaciones = st.sidebar.multiselect("Ocupación", sorted(datos["job"].unique()), default=[],
                                     placeholder="Todas las ocupaciones")
edad = st.sidebar.slider("Edad (años)", int(datos["age"].min()), int(datos["age"].max()),
                         (int(datos["age"].min()), int(datos["age"].max())))
euribor = st.sidebar.slider("Euribor a 3 meses (%)", float(datos["euribor3m"].min()), float(datos["euribor3m"].max()),
                            (float(datos["euribor3m"].min()), float(datos["euribor3m"].max())), step=0.05)
contactos = st.sidebar.slider("Contactos en la campaña", 1, int(datos["campaign"].max()), (1, int(datos["campaign"].max())))

f = datos[(datos["mes_etiqueta"] >= desde) & (datos["mes_etiqueta"] <= hasta)
          & datos["conjunto"].isin(conjuntos) & datos["segmento"].isin(segmentos)
          & datos["contact"].isin(canales) & datos["poutcome"].isin(previos)
          & datos["age"].between(*edad) & datos["euribor3m"].between(euribor[0] - 1e-9, euribor[1] + 1e-9)
          & datos["campaign"].between(*contactos)]
if ocupaciones:
    f = f[f["job"].isin(ocupaciones)]
st.sidebar.markdown(f"**{len(f):,}** de {len(datos):,} contactos seleccionados".replace(",", "."))
st.sidebar.markdown('<p class="nota">Fuente: Moro, Rita y Cortez (2014), UCI Machine Learning Repository, CC BY 4.0.</p>',
                    unsafe_allow_html=True)

# ----------------------------------------------------------------------------- encabezado
st.title("📞 Priorización de llamadas para la venta de depósitos a término")
st.caption("Proyecto Integrador de Ciencia de Datos · Maestría en Inteligencia Artificial · Universidad de La Salle · "
           "Daniel Esteban Suárez Poveda")

if f.empty:
    st.warning("Ningún contacto cumple los filtros. Amplía la selección en la barra lateral.")
    st.stop()


def fmt(x, dec=1, pct=False):
    s = f"{x:,.{dec}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return s + (" %" if pct else "")


tab_res, tab_pred, tab_seg, tab_mod, tab_datos = st.tabs(
    ["📊 Resumen ejecutivo", "🎯 Predicción en vivo", "🧩 Segmentación", "📈 Desempeño del modelo", "🗂️ Datos"])

# ----------------------------------------------------------------------------- 2. KPI y resumen
with tab_res:
    tasa = 100 * f["suscribe"].mean()
    top = f.nlargest(max(1, int(round(0.2 * len(f)))), "prob_suscripcion")
    captadas = 100 * top["suscribe"].sum() / max(1, f["suscribe"].sum())
    c = st.columns(5)
    c[0].metric("Contactos", fmt(len(f), 0))
    dif = tasa - 100 * datos["suscribe"].mean()
    c[1].metric("Tasa de suscripción", fmt(tasa, 1, True),
                delta=(("+" if dif > 0 else "") + fmt(dif, 1) + " pp frente al total") if abs(dif) >= 0.05 else None)
    c[2].metric("Suscripciones", fmt(f["suscribe"].sum(), 0))
    c[3].metric("Captadas llamando al 20 % mejor puntuado", fmt(captadas, 1, True),
                help="Porcentaje de las suscripciones de la selección que se conseguirían llamando solo al 20 % de "
                     "clientes con mayor probabilidad según el modelo.")
    c[4].metric("Duración media de la llamada", f"{fmt(f['duration'].mean() / 60, 1)} min")
    p = met["clasificacion"]["XGBoost"]
    c = st.columns(5)
    c[0].metric("PR-AUC del modelo (prueba)", fmt(p["PR-AUC"], 3), delta=f"+{fmt(p['PR-AUC'] - met['clasificacion']['Regresión logística']['PR-AUC'], 3)} vs. base")
    c[1].metric("ROC-AUC (prueba)", fmt(p["ROC-AUC"], 3))
    c[2].metric("Lift del primer decil", f"{fmt(p['Lift decil 1'], 1)} ×")
    c[3].metric("Recall con el umbral operativo", fmt(100 * p["Recall"], 1, True))
    c[4].metric("Precisión con el umbral operativo", fmt(100 * p["Precisión"], 1, True))
    st.markdown('<p class="nota">Fila superior: calculada sobre los contactos filtrados. Fila inferior: desempeño del '
                'modelo XGBoost en el conjunto de prueba (8 236 contactos nunca vistos al entrenar).</p>', unsafe_allow_html=True)

    col1, col2 = st.columns([3, 2])
    serie = f.groupby("periodo").agg(tasa=("suscribe", "mean"), euribor=("euribor3m", "mean"), n=("suscribe", "size")).reset_index()
    fig = go.Figure()
    fig.add_bar(x=serie["periodo"], y=100 * serie["tasa"], name="Tasa de suscripción (%)", marker_color=AZUL,
                customdata=serie["n"], hovertemplate="%{x|%b %Y}<br>Tasa: %{y:.1f} %<br>Contactos: %{customdata}<extra></extra>")
    fig.add_scatter(x=serie["periodo"], y=serie["euribor"], name="Euribor 3M (%)", yaxis="y2", mode="lines+markers",
                    line=dict(color=AMBAR, width=3))
    fig.update_layout(title="Tasa de suscripción y Euribor por mes", height=380, legend=dict(orientation="h", y=-0.2),
                      yaxis=dict(title="Tasa de suscripción (%)"), yaxis2=dict(title="Euribor (%)", overlaying="y", side="right"),
                      margin=dict(t=50, b=10))
    col1.plotly_chart(fig, width="stretch")

    orden = np.sort(f["prob_suscripcion"].to_numpy())[::-1]
    y_ord = f.sort_values("prob_suscripcion", ascending=False)["suscribe"].to_numpy()
    x = np.arange(1, len(y_ord) + 1) / len(y_ord) * 100
    capt = np.cumsum(y_ord) / max(1, y_ord.sum()) * 100
    paso = max(1, len(x) // 400)
    fig = go.Figure()
    fig.add_scatter(x=x[::paso], y=capt[::paso], name="Con el modelo", line=dict(color=AZUL, width=3))
    fig.add_scatter(x=[0, 100], y=[0, 100], name="Al azar", line=dict(color=GRIS, dash="dash"))
    fig.update_layout(title="Curva de ganancia: % de suscripciones captadas", height=380, xaxis_title="% de clientes llamados",
                      yaxis_title="% de suscripciones captadas", legend=dict(orientation="h", y=-0.2), margin=dict(t=50, b=10))
    col2.plotly_chart(fig, width="stretch")

    col1, col2, col3 = st.columns(3)
    for col, var, titulo in [(col1, "poutcome", "Por resultado de la campaña previa"), (col2, "contact", "Por canal"),
                             (col3, "segmento", "Por segmento")]:
        g = f.groupby(var)["suscribe"].agg(["mean", "size"]).reset_index()
        g["etiqueta"] = g[var].map(ETIQ.get(var, {})).fillna(g[var])
        fig = px.bar(g, x="etiqueta", y=100 * g["mean"], text=(100 * g["mean"]).round(1), custom_data=["size"],
                     color_discrete_sequence=[AZUL])
        fig.update_traces(hovertemplate="%{x}<br>Tasa: %{y:.1f} %<br>Contactos: %{customdata[0]}<extra></extra>",
                          texttemplate="%{text} %")
        fig.update_layout(title=titulo, height=300, xaxis_title=None, yaxis_title="Tasa de suscripción (%)", margin=dict(t=50, b=10))
        col.plotly_chart(fig, width="stretch")

# ----------------------------------------------------------------------------- 3. predicción en vivo
with tab_pred:
    st.subheader("Simulador: ¿vale la pena llamar a este cliente?")
    st.markdown("Ingresa los datos que el banco conoce **antes** de llamar. El modelo XGBoost estima la probabilidad de "
                "suscripción, la duración esperada de la llamada y el segmento del cliente.")
    macro = (datos.groupby("mes_etiqueta")[["euribor3m", "cons_price_idx", "cons_conf_idx", "month"]].first())
    with st.form("prediccion"):
        a, b, c3 = st.columns(3)
        with a:
            st.markdown("**Cliente**")
            in_age = st.number_input("Edad", 18, 98, 45)
            in_job = st.selectbox("Ocupación", sorted(datos["job"].unique()), index=sorted(datos["job"].unique()).index("retired"))
            in_marital = st.selectbox("Estado civil", ["married", "single", "divorced", "unknown"])
            in_edu = st.selectbox("Educación", sorted(datos["education"].unique()),
                                  index=sorted(datos["education"].unique()).index("university.degree"))
            in_default = st.selectbox("¿Crédito en mora?", ["no", "unknown", "yes"])
        with b:
            st.markdown("**Contacto e historial**")
            in_contact = st.radio("Canal", ["cellular", "telephone"], format_func=ETIQ["contact"].get, horizontal=True)
            in_campaign = st.number_input("Contactos en esta campaña (incluida esta llamada)", 1, 60, 1)
            in_poutcome = st.selectbox("Resultado de la campaña previa", list(ETIQ["poutcome"]), index=2,
                                       format_func=ETIQ["poutcome"].get)
            in_previous = st.number_input("Contactos en campañas previas", 0, 10, 1 if in_poutcome != "nonexistent" else 0)
            in_contactado = st.checkbox("Fue contactado en una campaña anterior (pdays ≠ 999)", value=True)
        with c3:
            st.markdown("**Momento económico**")
            escenario = st.selectbox("Tomar los indicadores de un mes real", ["(ingresar a mano)"] + list(macro.index[::-1]),
                                     index=1)
            base = macro.loc[escenario] if escenario != "(ingresar a mano)" else macro.iloc[-1]
            in_eur = st.number_input("Euribor a 3 meses (%)", 0.5, 5.5, float(base["euribor3m"]), step=0.05, format="%.3f")
            in_cpi = st.number_input("Índice de precios al consumidor", 92.0, 95.0, float(base["cons_price_idx"]), step=0.05, format="%.3f")
            in_cci = st.number_input("Índice de confianza del consumidor", -55.0, -25.0, float(base["cons_conf_idx"]), step=0.1)
            in_month = st.selectbox("Mes de la llamada", list(MESES_ES), index=list(MESES_ES).index(base["month"]),
                                    format_func=MESES_ES.get)
        umbral = st.slider("Umbral de decisión (probabilidad mínima para llamar)", 0.05, 0.80, float(round(UMBRAL, 3)), 0.01,
                           help=f"El valor por defecto ({UMBRAL:.3f}) maximiza el F1 en validación. Bajarlo capta más "
                                "suscripciones a cambio de más llamadas sin resultado.")
        enviar = st.form_submit_button("Calcular predicción", type="primary", width="stretch")

    cliente = pd.DataFrame([{
        "age": in_age, "job": in_job, "marital": in_marital, "education": in_edu, "default": in_default,
        "contact": in_contact, "month": in_month, "campaign": in_campaign, "previous": in_previous,
        "pdays": 6 if in_contactado else 999, "poutcome": in_poutcome,
        "euribor3m": in_eur, "cons_price_idx": in_cpi, "cons_conf_idx": in_cci,
    }])
    cliente = crear_variables(cliente)
    prob = float(clasificador.predict_proba(cliente[VARIABLES])[:, 1][0])
    dur = float(np.exp(regresor.predict(cliente[VARIABLES])[0]) * met["regresion"]["duan"] - 1)
    z = seg["escalador"].transform(cliente[VARS_CLUSTER])
    s_cli = seg["nombre_por_cluster"][int(seg["kmeans"].predict(z)[0])]
    percentil = 100 * (datos.loc[datos["conjunto"] == "prueba", "prob_suscripcion"] < prob).mean()

    r1, r2, r3 = st.columns([1.2, 1, 1])
    gauge = go.Figure(go.Indicator(
        mode="gauge+number", value=100 * prob, number={"suffix": " %", "valueformat": ".1f"},
        title={"text": "Probabilidad de suscripción"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": AZUL},
               "steps": [{"range": [0, 100 * umbral], "color": "#EEF1F5"}, {"range": [100 * umbral, 100], "color": "#FFF4D6"}],
               "threshold": {"line": {"color": ROJO, "width": 4}, "value": 100 * umbral}}))
    gauge.update_layout(height=260, margin=dict(t=60, b=10, l=30, r=30))
    r1.plotly_chart(gauge, width="stretch")
    with r2:
        if prob >= umbral:
            st.success(f"**Llamar.** La probabilidad ({fmt(100 * prob, 1, True)}) supera el umbral ({fmt(100 * umbral, 1, True)}).")
        else:
            st.error(f"**No priorizar.** La probabilidad ({fmt(100 * prob, 1, True)}) está por debajo del umbral ({fmt(100 * umbral, 1, True)}).")
        st.metric("Percentil frente a clientes de prueba", fmt(percentil, 0, True),
                  help="Porcentaje de clientes del conjunto de prueba con una probabilidad menor que la de este cliente.")
        st.metric("Frente al promedio del banco (11,3 %)", ("+" if prob >= 0.1127 else "") + fmt(100 * prob - 11.27, 1) + " pp")
    with r3:
        st.metric("Duración esperada de la llamada", f"{fmt(dur / 60, 1)} min", help="XGBoost Regressor con corrección de Duan.")
        st.metric("Segmento asignado", s_cli)
        st.caption(f"**{met['segmentacion']['nombres'][s_cli]}**. Tasa histórica del segmento: {fmt(met['segmentacion']['perfiles'][s_cli]['tasa_suscripcion'], 1, True)}")

    # Explicación SHAP de esta predicción (XGBoost calcula los valores de Shapley exactos con pred_contribs)
    prep, modelo = clasificador.named_steps["prep"], clasificador.named_steps["modelo"]
    contrib = modelo.get_booster().predict(xgb.DMatrix(prep.transform(cliente[VARIABLES])), pred_contribs=True)[0]
    nombres = prep.get_feature_names_out()
    aporte = pd.Series(contrib[:-1], index=[variable_original(n) for n in nombres]).groupby(level=0).sum()
    aporte = aporte[aporte.abs() > 1e-4].sort_values(key=abs).tail(10)
    fig = go.Figure(go.Bar(x=aporte.values, y=[NOMBRES_VAR.get(v, v) for v in aporte.index], orientation="h",
                           marker_color=[VERDE if v > 0 else ROJO for v in aporte.values],
                           hovertemplate="%{y}: %{x:+.3f} log-odds<extra></extra>"))
    fig.update_layout(title="¿Por qué? Aporte de cada variable a esta predicción (valores SHAP)", height=380,
                      xaxis_title="← reduce la probabilidad · aumenta la probabilidad →", margin=dict(t=50, b=10))
    st.plotly_chart(fig, width="stretch")
    st.markdown('<p class="nota">Valores SHAP en escala de log-odds respecto al cliente promedio. Verde: empuja hacia "suscribe"; '
                'rojo: empuja hacia "no suscribe". Son asociaciones aprendidas por el modelo, no relaciones causales.</p>',
                unsafe_allow_html=True)

# ----------------------------------------------------------------------------- 4. segmentación
with tab_seg:
    st.subheader("Segmentación de contactos (K-Means, K = 3)")
    s = met["segmentacion"]
    k = st.columns(4)
    k[0].metric("Número de segmentos", s["k"])
    k[1].metric("Coeficiente de silueta", fmt(s["silueta"], 3))
    k[2].metric("Concordancia con jerárquico (ARI)", fmt(s["ari_jerarquico"], 3))
    k[3].metric("Varianza explicada por 2 componentes", fmt(100 * sum(s["pca_varianza"][:2]), 0, True))
    vista = st.radio("Vista del espacio PCA", ["2D", "3D"], horizontal=True)
    m = f.sample(min(len(f), 6000), random_state=42)
    m = m.assign(Segmento=m["segmento"] + " · " + m["segmento"].map(s["nombres"]),
                 Suscribió=np.where(m["suscribe"] == 1, "Sí", "No"))
    mapa = {f"{k_} · {v}": COLOR_SEG[k_] for k_, v in s["nombres"].items()}
    datos_hover = {"age": True, "euribor3m": ":.2f", "campaign": True, "previous": True, "Suscribió": True,
                   "pc1": False, "pc2": False, "pc3": False}
    if vista == "2D":
        fig = px.scatter(m, x="pc1", y="pc2", color="Segmento", color_discrete_map=mapa, opacity=0.55, hover_data=datos_hover,
                         labels={"pc1": f"CP1 ({100 * s['pca_varianza'][0]:.0f} %): momento económico",
                                 "pc2": f"CP2 ({100 * s['pca_varianza'][1]:.0f} %): edad y confianza"})
    else:
        fig = px.scatter_3d(m, x="pc1", y="pc2", z="pc3", color="Segmento", color_discrete_map=mapa, opacity=0.6,
                            hover_data=datos_hover, labels={"pc1": "CP1", "pc2": "CP2", "pc3": "CP3"})
        fig.update_traces(marker_size=2.5)
    fig.update_layout(height=520, legend=dict(orientation="h", y=-0.12), margin=dict(t=20, b=10))
    st.plotly_chart(fig, width="stretch")
    st.caption(f"Se muestran hasta 6 000 contactos de la selección ({fmt(len(f), 0)}). Pasa el cursor sobre un punto para ver sus datos.")

    perfil = f.groupby("segmento").agg(**{
        "Contactos": ("suscribe", "size"), "Edad media": ("age", "mean"), "Contactos campaña": ("campaign", "mean"),
        "Contactos previos": ("previous", "mean"), "Euribor medio (%)": ("euribor3m", "mean"),
        "Confianza consumidor": ("cons_conf_idx", "mean"), "% celular": ("contact", lambda x: 100 * (x == "cellular").mean()),
        "% éxito previo": ("poutcome", lambda x: 100 * (x == "success").mean()),
        "Duración media (s)": ("duration", "mean"), "Tasa de suscripción (%)": ("suscribe", lambda x: 100 * x.mean())})
    perfil.index = [f"{i} · {s['nombres'][i]}" for i in perfil.index]
    st.markdown("**Perfil numérico promedio de cada segmento (contactos filtrados)**")
    st.dataframe(perfil.style.format("{:,.1f}").format({"Contactos": "{:,.0f}"}), width="stretch")
    for k_, txt in s["descripciones"].items():
        st.markdown(f"- **{k_} · {s['nombres'][k_]}:** {txt}")

# ----------------------------------------------------------------------------- desempeño
with tab_mod:
    st.subheader("Desempeño de los modelos en el conjunto de prueba")
    filas = []
    for nombre, v in met["clasificacion"].items():
        filas.append({"Modelo": nombre, **{k_: v[k_] for k_ in ["PR-AUC", "ROC-AUC", "Accuracy", "Precisión", "Recall", "F1", "Lift decil 1"]}})
    st.dataframe(pd.DataFrame(filas).set_index("Modelo").style.format("{:.3f}"), width="stretch")
    st.caption(f"Clasificación de la suscripción. Umbral operativo de XGBoost: {UMBRAL:.3f} (máximo F1 en validación). "
               "Métrica principal: PR-AUC, porque solo el 11,3 % de los contactos suscribe.")
    c1, c2 = st.columns(2)
    imp = pd.Series(met["importancia_shap"]).sort_values()
    fig = go.Figure(go.Bar(x=imp.values, y=[NOMBRES_VAR.get(v, v) for v in imp.index], orientation="h", marker_color=AZUL))
    fig.update_layout(title="Importancia global (|SHAP| medio, validación)", height=460, margin=dict(t=50, b=10))
    c1.plotly_chart(fig, width="stretch")
    r = met["regresion"]
    with c2:
        st.markdown("**Regresión de la duración de la llamada (XGBoost Regressor)**")
        rr = st.columns(3)
        rr[0].metric("R² (escala log)", fmt(r["R2_log"], 3))
        rr[1].metric("RMSE", f"{fmt(r['RMSE_s'], 0)} s")
        rr[2].metric("MAE", f"{fmt(r['MAE_s'], 0)} s")
        lotes = pd.Series(r["error_lote"])
        fig = px.bar(x=lotes.index, y=lotes.values, text=[f"{fmt(v, 1)} %" for v in lotes.values], color_discrete_sequence=[AMBAR])
        fig.update_layout(title="Error al estimar el tiempo total de un lote de llamadas", height=330, xaxis_title=None,
                          yaxis_title="Error relativo mediano (%)", margin=dict(t=50, b=10))
        st.plotly_chart(fig, width="stretch")
        st.caption("La duración de una llamada individual es difícil de anticipar, pero el tiempo total de un lote se estima bien: "
                   "eso es lo que necesita la planeación de capacidad del contact center.")

# ----------------------------------------------------------------------------- datos
with tab_datos:
    cols = ["periodo", "conjunto", "segmento", "age", "job", "marital", "education", "contact", "month", "campaign",
            "previous", "poutcome", "euribor3m", "prob_suscripcion", "duracion_estimada_s", "duration", "suscribe"]
    vista_d = f[cols].sort_values("prob_suscripcion", ascending=False)
    st.dataframe(vista_d.head(1000), width="stretch", hide_index=True,
                 column_config={"periodo": st.column_config.DateColumn("Periodo", format="YYYY-MM"),
                                "prob_suscripcion": st.column_config.ProgressColumn("Prob. suscripción", min_value=0, max_value=1, format="%.3f")})
    st.download_button("Descargar la selección (CSV)", vista_d.to_csv(index=False).encode("utf-8"),
                       "contactos_priorizados.csv", "text/csv")
    st.caption("Ordenados de mayor a menor probabilidad: es la lista de llamadas priorizada. Se muestran los primeros 1 000.")
