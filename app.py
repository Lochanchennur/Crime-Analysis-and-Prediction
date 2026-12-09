"""Crime Pattern Analysis and Prediction using Machine Learning - Streamlit app.

Run:  streamlit run app.py
Data: put crime_dataset_india.csv next to this file, or upload it in the sidebar,
      or click "Download from Kaggle" (needs the kagglehub package).
"""
import os
import glob
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

st.set_page_config(page_title="Crime Pattern Analysis", page_icon="🚨", layout="wide")

CAT = ["City", "Victim Gender", "Weapon Used"]
NUM = ["Victim Age", "Police Deployed", "Year", "Month", "DayOfWeek", "Hour"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


# ----------------------------------------------------------------- data ----
def read_raw(source):
    # "None" in Weapon Used is a real category, not a missing value
    return pd.read_csv(source, keep_default_na=False, na_values=["", "NA", "N/A", "-"])


@st.cache_data(show_spinner="Cleaning data...")
def clean(raw: pd.DataFrame):
    """Same preprocessing as the report: duplicates, dates, outliers, features."""
    df = raw.drop_duplicates().copy()
    df["Weapon Used"] = df["Weapon Used"].fillna("None")   # blank = no weapon
    for c in df.select_dtypes(include=["object", "string"]).columns:
        df[c] = df[c].str.strip()
    df["Date of Occurrence"] = pd.to_datetime(df["Date of Occurrence"], errors="coerce", dayfirst=False)
    for c in ["Date Reported", "Time of Occurrence", "Date Case Closed"]:
        df[c] = pd.to_datetime(df[c], errors="coerce", dayfirst=True)
    df = df.dropna(subset=["City", "Crime Description", "Crime Domain", "Date of Occurrence"])
    df["Victim Age"] = df["Victim Age"].fillna(df["Victim Age"].median())
    df = df[(df["Victim Age"] > 0) & (df["Victim Age"] <= 100)]
    z = np.abs(stats.zscore(df[["Victim Age", "Police Deployed"]]))
    df = df[(z < 3).all(axis=1)].reset_index(drop=True)

    df["Year"] = df["Date of Occurrence"].dt.year
    df["Month"] = df["Date of Occurrence"].dt.month
    df["DayOfWeek"] = df["Date of Occurrence"].dt.dayofweek
    df["Hour"] = df["Time of Occurrence"].dt.hour.fillna(0).astype(int)
    df["AgeGroup"] = pd.cut(df["Victim Age"], [0, 17, 30, 45, 60, 100],
                            labels=["<18", "18-30", "31-45", "46-60", "60+"])
    return df


# --------------------------------------------------------------- models ----
@st.cache_resource(show_spinner="Training classifiers...")
def train_classifiers(df: pd.DataFrame):
    X, y = df[CAT + NUM], df["Crime Domain"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    prep = ColumnTransformer([
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CAT),
        ("num", StandardScaler(), NUM)])
    models = {
        "Baseline (majority class)": DummyClassifier(strategy="most_frequent"),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
    }
    rows, fitted = [], {}
    for name, m in models.items():
        pipe = Pipeline([("prep", prep), ("model", m)]).fit(X_tr, y_tr)
        p = pipe.predict(X_te)
        rows.append([name, accuracy_score(y_te, p),
                     precision_score(y_te, p, average="weighted", zero_division=0),
                     recall_score(y_te, p, average="weighted", zero_division=0),
                     f1_score(y_te, p, average="weighted", zero_division=0)])
        fitted[name] = (pipe, p)
    res = pd.DataFrame(rows, columns=["Model", "Accuracy", "Precision", "Recall", "F1"])
    labels = sorted(y.unique())
    cm = confusion_matrix(y_te, fitted["Random Forest"][1], labels=labels)
    rf = fitted["Random Forest"][0]
    imp = pd.Series(rf.named_steps["model"].feature_importances_, index=CAT + NUM).sort_values()
    return rf, res, cm, labels, imp


@st.cache_resource(show_spinner="Training forecaster...")
def train_forecaster(df: pd.DataFrame):
    ts = df.groupby(["Year", "Month"]).size().reset_index(name="Crimes")
    ts["Period"] = pd.to_datetime(ts[["Year", "Month"]].assign(day=1))
    for k in (1, 2, 3):
        ts[f"lag{k}"] = ts["Crimes"].shift(k)
    sup = ts.dropna().reset_index(drop=True)
    feats = ["lag1", "lag2", "lag3", "Month"]
    split = len(sup) - 12
    tr, te = sup.iloc[:split], sup.iloc[split:]
    reg = RandomForestRegressor(n_estimators=300, random_state=42).fit(tr[feats], tr["Crimes"])
    pred = reg.predict(te[feats])

    def m(a, p):
        mse = mean_squared_error(a, p)
        return dict(MAE=mean_absolute_error(a, p), MSE=mse, RMSE=np.sqrt(mse), R2=r2_score(a, p))
    metrics = pd.DataFrame({"Naive (last month)": m(te["Crimes"], te["lag1"]),
                            "Random Forest": m(te["Crimes"], pred)}).T
    full = RandomForestRegressor(n_estimators=300, random_state=42).fit(sup[feats], sup["Crimes"])
    return ts, te.assign(Predicted=pred), metrics, full


# -------------------------------------------------------------- sidebar ----
st.sidebar.title("🚨 Crime Analysis")
st.sidebar.caption("Crime Pattern Analysis and Prediction using Machine Learning")

raw = None
local = glob.glob("crime_dataset_india.csv")
upload = st.sidebar.file_uploader("Upload crime_dataset_india.csv", type="csv")
if upload is not None:
    raw = read_raw(upload)
elif local:
    raw = read_raw(local[0])
elif st.sidebar.button("Download from Kaggle"):
    try:
        import kagglehub
        path = kagglehub.dataset_download("sudhanvahg/indian-crimes-dataset")
        raw = read_raw(glob.glob(os.path.join(path, "*.csv"))[0])
    except Exception as e:  # noqa: BLE001
        st.sidebar.error(f"Download failed: {e}")

st.title("Crime Pattern Analysis and Prediction using Machine Learning")
if raw is None:
    st.info("Upload the dataset in the sidebar (or place `crime_dataset_india.csv` next to `app.py`) to begin.")
    st.stop()

df = clean(raw)

st.sidebar.divider()
st.sidebar.subheader("Filters")
cities = st.sidebar.multiselect("City", sorted(df["City"].unique()))
years = st.sidebar.multiselect("Year", sorted(df["Year"].unique()))
domains = st.sidebar.multiselect("Crime domain", sorted(df["Crime Domain"].unique()))
f = df
if cities:
    f = f[f["City"].isin(cities)]
if years:
    f = f[f["Year"].isin(years)]
if domains:
    f = f[f["Crime Domain"].isin(domains)]

tab_over, tab_pat, tab_cls, tab_fc, tab_note = st.tabs(
    ["📊 Overview", "🔎 Crime Patterns", "🤖 Predict Crime Domain", "📈 Forecast", "ℹ️ Findings"])

# ------------------------------------------------------------- overview ----
with tab_over:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Records (after cleaning)", f"{len(f):,}", help=f"Raw file: {len(raw):,} rows")
    c2.metric("Cities", f["City"].nunique())
    c3.metric("Most common domain", f["Crime Domain"].mode().iat[0] if len(f) else "-")
    closed = (f["Case Closed"] == "Yes").mean() * 100 if len(f) else 0
    c4.metric("Cases closed", f"{closed:.1f}%")
    st.subheader("Data preview")
    st.dataframe(f.head(100))
    with st.expander("Cleaning steps applied"):
        st.markdown(
            "- Removed duplicates and trimmed text\n- Converted date columns to datetime\n"
            "- Kept blank *Date Case Closed* (open cases); dropped rows missing core fields\n"
            "- Removed invalid ages and outliers (Z-score |z| ≥ 3)\n"
            "- Engineered Year, Month, DayOfWeek, Hour, AgeGroup")

# ------------------------------------------------------------- patterns ----
with tab_pat:
    if f.empty:
        st.warning("No data for the selected filters.")
    else:
        a, b = st.columns(2)
        top = f["City"].value_counts().head(10).reset_index()
        top.columns = ["City", "Crimes"]
        a.plotly_chart(px.bar(top.iloc[::-1], x="Crimes", y="City", orientation="h",
                              title="Top 10 cities by reported crimes",
                              color="Crimes", color_continuous_scale="Reds"))
        dom = f["Crime Domain"].value_counts().reset_index()
        dom.columns = ["Domain", "Crimes"]
        b.plotly_chart(px.pie(dom, names="Domain", values="Crimes", title="Crime domain share", hole=0.35))

        mo = f.groupby(["Year", "Month"]).size().reset_index(name="Crimes")
        mo["Period"] = pd.to_datetime(mo[["Year", "Month"]].assign(day=1))
        st.plotly_chart(px.line(mo, x="Period", y="Crimes", markers=True, title="Monthly crime trend"))

        c, d = st.columns(2)
        heat = f.pivot_table(index="DayOfWeek", columns="Hour", values="City", aggfunc="count").reindex(range(7))
        heat.index = DAYS
        c.plotly_chart(px.imshow(heat, color_continuous_scale="YlOrRd", aspect="auto",
                                 title="Day of week vs hour", labels=dict(x="Hour", y="", color="Crimes")))
        wp = f["Weapon Used"].value_counts().reset_index()
        wp.columns = ["Weapon", "Crimes"]
        d.plotly_chart(px.bar(wp, x="Weapon", y="Crimes", title="Weapon used"))

        ct = pd.crosstab(f["City"], f["Crime Domain"], normalize="index") * 100
        st.plotly_chart(px.imshow(ct.round(0), text_auto=True, color_continuous_scale="Blues", aspect="auto",
                                  title="City vs crime domain (% of each city's crimes)", height=650))

# ------------------------------------------------------- classification ----
with tab_cls:
    rf, res, cm, labels, imp = train_classifiers(df)
    st.subheader("Try a prediction")
    st.caption("Random Forest trained on city, victim, weapon, police deployed and time features.")
    r1 = st.columns(3)
    city = r1[0].selectbox("City", sorted(df["City"].unique()))
    gender = r1[1].selectbox("Victim gender", sorted(df["Victim Gender"].unique()))
    weapon = r1[2].selectbox("Weapon used", sorted(df["Weapon Used"].unique()))
    r2 = st.columns(3)
    age = r2[0].slider("Victim age", 1, 100, 35)
    police = r2[1].slider("Police deployed", int(df["Police Deployed"].min()), int(df["Police Deployed"].max()),
                          int(df["Police Deployed"].median()))
    year = r2[2].selectbox("Year", sorted(df["Year"].unique()), index=len(df["Year"].unique()) - 1)
    r3 = st.columns(3)
    month = r3[0].selectbox("Month", range(1, 13), format_func=lambda m: MONTHS[m - 1])
    dow = r3[1].selectbox("Day of week", range(7), format_func=lambda d: DAYS[d])
    hour = r3[2].slider("Hour", 0, 23, 12)
    if st.button("Predict crime domain", type="primary"):
        row = pd.DataFrame([[city, gender, weapon, age, police, year, month, dow, hour]], columns=CAT + NUM)
        proba = pd.Series(rf.predict_proba(row)[0], index=rf.classes_).sort_values(ascending=False)
        st.success(f"Predicted crime domain: **{proba.index[0]}** ({proba.iloc[0] * 100:.1f}% probability)")
        st.plotly_chart(px.bar(proba.reset_index().rename(columns={"index": "Domain", 0: "Probability"}),
                               x="Probability", y="Domain", orientation="h", range_x=[0, 1]))

    st.divider()
    st.subheader("Model evaluation (20% hold-out)")
    st.dataframe(res.set_index("Model").round(4))
    st.caption("A model is only useful if it beats the majority-class baseline.")
    a, b = st.columns(2)
    a.plotly_chart(px.imshow(cm, x=labels, y=labels, text_auto=True, color_continuous_scale="Blues",
                             labels=dict(x="Predicted", y="Actual"), title="Random Forest confusion matrix"))
    b.plotly_chart(px.bar(imp.reset_index().rename(columns={"index": "Feature", 0: "Importance"}),
                          x="Importance", y="Feature", orientation="h", title="Feature importance"))

# ------------------------------------------------------------- forecast ----
with tab_fc:
    ts, test, metrics, full = train_forecaster(df)
    st.subheader("Monthly crime forecast")
    horizon = st.slider("Months to forecast ahead", 1, 12, 6)
    hist = list(ts["Crimes"].tail(3))
    last = ts["Period"].iloc[-1]
    fut = []
    for i in range(1, horizon + 1):
        per = last + pd.DateOffset(months=i)
        x = pd.DataFrame([[hist[-1], hist[-2], hist[-3], per.month]], columns=["lag1", "lag2", "lag3", "Month"])
        val = float(full.predict(x)[0])
        fut.append((per, val))
        hist.append(val)
    fut = pd.DataFrame(fut, columns=["Period", "Forecast"])
    fig = go.Figure()
    fig.add_scatter(x=ts["Period"], y=ts["Crimes"], name="Actual", mode="lines+markers")
    fig.add_scatter(x=fut["Period"], y=fut["Forecast"], name="Forecast", mode="lines+markers",
                    line=dict(dash="dash", color="#C8102E"))
    fig.update_layout(title="Actual vs forecast monthly crimes", yaxis_title="Crimes")
    st.plotly_chart(fig)

    st.subheader("Back-test on the last 12 months")
    st.dataframe(metrics.round(3))
    fig2 = go.Figure()
    fig2.add_scatter(x=test["Period"], y=test["Crimes"], name="Actual", mode="lines+markers")
    fig2.add_scatter(x=test["Period"], y=test["Predicted"], name="Predicted", mode="lines+markers")
    fig2.update_layout(title="Test period: actual vs predicted")
    st.plotly_chart(fig2)
    st.caption("Note: monthly counts in this dataset track the number of days in each month, "
               "so a high R² mostly reflects month length rather than a genuine trend.")

# ---------------------------------------------------------------- notes ----
with tab_note:
    st.subheader("Key findings")
    st.markdown(
        "- Delhi, Mumbai and Bangalore report the most crimes.\n"
        "- *Other Crime* and *Violent Crime* make up most cases; weapons are used about equally.\n"
        "- Crimes are spread evenly over hours and weekdays - no clear peak time.\n"
        "- Classifiers do not beat the majority-class baseline, so the features carry little signal.\n"
        "- The dataset looks uniformly generated; richer real-world data is needed for stronger models.")
    st.caption("Dataset: Kaggle - Crime Dataset India (sudhanvahg/indian-crimes-dataset)")
