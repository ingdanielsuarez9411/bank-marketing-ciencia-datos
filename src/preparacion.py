"""Preparación de datos compartida por los notebooks y el dashboard.

Proyecto Integrador de Ciencia de Datos — Maestría en IA, Universidad de La Salle.
Autor: Daniel Esteban Suárez Poveda.

Reúne en un solo lugar las decisiones de la Fase 2 (variables derivadas, variables de
entrada y preprocesamiento) para que el modelo que se entrena en el notebook y el que
usa el dashboard transformen los datos exactamente igual.
"""
import io
import zipfile
import urllib.request

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEMILLA = 42
URL_UCI = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
URL_ESPEJO = "https://raw.githubusercontent.com/selva86/datasets/master/bank-additional-full.csv"

# Variables de entrada seleccionadas en la Fase 2 (información disponible ANTES de la llamada)
NUM_ESCALAR = ["age", "campaign_log", "previous", "euribor3m", "cons_price_idx", "cons_conf_idx"]
BINARIAS = ["contactado_antes"]
CAT_IMPUTAR = ["job", "marital"]
CAT_DIRECTAS = ["education", "default", "contact", "month", "poutcome", "grupo_edad"]
VARIABLES = NUM_ESCALAR + BINARIAS + CAT_IMPUTAR + CAT_DIRECTAS

# Variables del bloque de segmentación (Fase 3)
VARS_CLUSTER = ["age", "campaign_log", "previous", "euribor3m", "cons_price_idx", "cons_conf_idx"]

MESES = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
MESES_ES = dict(zip(MESES, ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"]))


def cargar_bank_marketing(ruta_local=None):
    """Lee bank-additional-full.csv: primero la copia local (si existe), luego UCI y, si falla, un espejo."""
    if ruta_local is not None:
        try:
            return pd.read_csv(ruta_local, sep=";")
        except FileNotFoundError:
            pass
    try:
        raw = urllib.request.urlopen(URL_UCI, timeout=60).read()
        externo = zipfile.ZipFile(io.BytesIO(raw))
        interno = zipfile.ZipFile(io.BytesIO(externo.read("bank-additional.zip")))
        with interno.open("bank-additional/bank-additional-full.csv") as f:
            return pd.read_csv(f, sep=";")
    except Exception:
        return pd.read_csv(URL_ESPEJO, sep=";")


def agregar_periodo(d):
    """Reconstruye el año y el mes de cada contacto.

    El archivo está en orden cronológico (mayo 2008 – noviembre 2010) pero no trae el año.
    Cada vez que el mes retrocede (por ejemplo, de diciembre a marzo) empieza un año nuevo.
    Debe aplicarse sobre el archivo original, antes de quitar duplicados o reordenar filas.
    """
    d = d.copy()
    num_mes = d["month"].map({m: i for i, m in enumerate(MESES, 1)}).to_numpy()
    anio = 2008 + np.concatenate([[0], np.cumsum(np.diff(num_mes) < 0)])
    d["anio"] = anio
    d["periodo"] = pd.to_datetime(dict(year=anio, month=num_mes, day=1))
    return d


def crear_variables(d):
    """Variables derivadas de la Fase 2 (fila por fila: no usan estadísticas del conjunto)."""
    d = d.copy()
    d["contactado_antes"] = (d["pdays"] != 999).astype(int)
    d["grupo_edad"] = pd.cut(d["age"], [0, 29, 39, 49, 59, 120],
                             labels=["<30", "30-39", "40-49", "50-59", "60+"]).astype(str)
    d["campaign_log"] = np.log1p(d["campaign"])
    return d


def preparar_datos(ruta_local=None):
    """Carga, reconstruye el periodo, quita duplicados y crea las variables derivadas."""
    df = cargar_bank_marketing(ruta_local)
    df.columns = [c.replace(".", "_") for c in df.columns]
    df = agregar_periodo(df)
    df["suscribe"] = (df["y"] == "yes").astype(int)
    # Los 12 duplicados se comparan sin las columnas reconstruidas, como en la Fase 2
    originales = [c for c in df.columns if c not in ("anio", "periodo", "suscribe")]
    df = df.loc[~df.duplicated(subset=originales)].reset_index(drop=True)
    return crear_variables(df)


def crear_preprocesador():
    """Escalado de numéricas, imputación con la moda en job/marital y One-Hot Encoding (Fase 2)."""
    onehot = dict(handle_unknown="infrequent_if_exist", min_frequency=20, sparse_output=False)
    return ColumnTransformer([
        ("num", StandardScaler(), NUM_ESCALAR),
        ("bin", "passthrough", BINARIAS),
        ("cat_imp", Pipeline([("imputar", SimpleImputer(missing_values="unknown", strategy="most_frequent")),
                              ("onehot", OneHotEncoder(**onehot))]), CAT_IMPUTAR),
        ("cat", OneHotEncoder(**onehot), CAT_DIRECTAS),
    ], verbose_feature_names_out=False)


def variable_original(nombre_columna):
    """Devuelve la variable original de una columna codificada (p. ej. 'job_admin.' → 'job')."""
    for v in sorted(VARIABLES, key=len, reverse=True):
        if nombre_columna == v or nombre_columna.startswith(v + "_"):
            return v
    return nombre_columna
