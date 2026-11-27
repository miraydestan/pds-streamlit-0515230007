# -*- coding: utf-8 -*-
"""
Streamlit app: Predicting EV charging occupancy class (LOW / MEDIUM / HIGH) 3 hours ahead
Dataset: UrbanEV (Shenzhen) - https://github.com/IntelligentSystemsLab/UrbanEV
Author: Miray Destan Yiğit

References for code patterns (see README):
- Streamlit docs (st.tabs, st.sidebar, st.columns, st.form, st.cache_data / st.cache_resource): https://docs.streamlit.io
- scikit-learn docs (Pipeline, ColumnTransformer, OneHotEncoder, RandomForestClassifier): https://scikit-learn.org
- seaborn docs (boxplot, scatterplot, heatmap): https://seaborn.pydata.org
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# Page config & constants
st.set_page_config(page_title="EV Charging Occupancy Classifier", layout="wide")

DATA_PATH = Path(__file__).parent / "data" / "ev_model_data.csv"
RANDOM_STATE = 42
HORIZON = 3
CLASS_LABELS = ["LOW", "MEDIUM", "HIGH"]
CLASS_COLORS = {"LOW": "#4C9F70", "MEDIUM": "#F2A541", "HIGH": "#D1495B"}

CAT_FEATURES = ["hour", "day_of_week"]
NUM_FEATURES = [
    "is_weekend", "occupancy_rate", "lag_1", "lag_2", "lag_day",
    "total_charge_piles", "station_count", "area", "perimeter",
]
FEATURES = CAT_FEATURES + NUM_FEATURES          
CONT_FEATURES = [
    "occupancy_rate", "lag_1", "lag_2", "lag_day", "total_charge_piles",
    "station_count", "area", "perimeter",
]
OCC_HISTORY = ["occupancy_rate", "lag_1", "lag_2", "lag_day"]
ZONE_FEATURES = ["total_charge_piles", "station_count", "area", "perimeter"]
DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def show(fig):
    """Display a matplotlib figure and close it (prevents memory growth)."""
    st.pyplot(fig)
    plt.close(fig)


# Data loading, split and model training (cached)

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH, parse_dates=["target_time"])


@st.cache_data
def prepare_split(df):
    """Time-based 80/20 split. Class boundaries come from the TRAINING set only."""
    unique_times = np.sort(df["target_time"].unique())
    split_time = unique_times[int(len(unique_times) * 0.80)]

    train = df[df["target_time"] < split_time].copy()
    test = df[df["target_time"] >= split_time].copy()

    q1 = train["target_occupancy"].quantile(0.25)
    q3 = train["target_occupancy"].quantile(0.75)
    bins = [-np.inf, q1, q3, np.inf]

    train["occupancy_class"] = pd.cut(train["target_occupancy"], bins=bins, labels=CLASS_LABELS)
    test["occupancy_class"] = pd.cut(test["target_occupancy"], bins=bins, labels=CLASS_LABELS)
    return train, test, float(q1), float(q3), split_time


def build_pipeline(cat_cols=None, num_cols=None):
    cat_cols = CAT_FEATURES if cat_cols is None else cat_cols
    num_cols = NUM_FEATURES if num_cols is None else num_cols

    transformers = []
    if cat_cols:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols))
    if num_cols:
        transformers.append(("num", "passthrough", num_cols))

    preprocessor = ColumnTransformer(transformers=transformers)

    return Pipeline([
        ("prep", preprocessor),
        ("clf", RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )),
    ])


def original_name(name):
    """Group one-hot columns (cat__hour_5) back to the original feature."""
    name = name.split("__", 1)[1]
    for c in CAT_FEATURES:
        if name.startswith(c + "_"):
            return c
    return name


@st.cache_resource
def train_model():
    df = load_data()
    train, test, q1, q3, split_time = prepare_split(df)
    bins = [-np.inf, q1, q3, np.inf]

    X_train, y_train = train[FEATURES], train["occupancy_class"].astype(str)
    X_test, y_test = test[FEATURES], test["occupancy_class"].astype(str)

    pipe = build_pipeline()
    pipe.fit(X_train, y_train)          
    y_pred = pipe.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    train_acc = pipe.score(X_train, y_train)

    # Persistence baseline: "current occupancy class = class in HORIZON hours"
    base_pred = pd.cut(X_test["occupancy_rate"], bins=bins, labels=CLASS_LABELS).astype(str)
    base_acc = accuracy_score(y_test, base_pred)
    base_train_pred = pd.cut(X_train["occupancy_rate"], bins=bins, labels=CLASS_LABELS).astype(str)
    base_train_acc = accuracy_score(y_train, base_train_pred)

    # Feature importance (model fitted on the training set, grouped by original feature)
    names = pipe.named_steps["prep"].get_feature_names_out()
    imp = pd.DataFrame({"feature": names, "importance": pipe.named_steps["clf"].feature_importances_})
    imp["original_feature"] = imp["feature"].map(original_name)
    imp = (imp.groupby("original_feature")["importance"].sum()
              .sort_values(ascending=False).reset_index())

    report = pd.DataFrame(
        classification_report(y_test, y_pred, labels=CLASS_LABELS, output_dict=True)
    ).T
    cm = confusion_matrix(y_test, y_pred, labels=CLASS_LABELS)

    return {
        "pipe": pipe, "acc": acc, "err": 1 - acc, "train_acc": train_acc,
        "base_acc": base_acc, "base_train_acc": base_train_acc,
        "importance": imp, "report": report, "cm": cm,
        "q1": q1, "q3": q3, "split_time": split_time,
        "n_train": len(train), "n_test": len(test),
    }


# Load everything (with a friendly error if the data file is missing)
try:
    data = load_data()
except FileNotFoundError:
    st.error(f"Data file not found: `{DATA_PATH}`. Run `prepare_data.py` first "
             "and commit the resulting CSV to the repository.")
    st.stop()

if "TAZID" not in data.columns:
    st.error("The data file has no `TAZID` column. Re-run `prepare_data.py` and commit the new CSV.")
    st.stop()

train_df, test_df, Q1, Q3, SPLIT_TIME = prepare_split(data)
with st.spinner("Training the model..."):
    M = train_model()

TEST_START = pd.to_datetime(SPLIT_TIME)
TEST_END = test_df["target_time"].max()

# Sample used for plotting (keeps the app fast)
plot_sample = train_df.sample(n=min(5000, len(train_df)), random_state=RANDOM_STATE)

# Sidebar: model reliability always visible
with st.sidebar:
    st.header("Model Performance")
    st.caption(f"Random Forest, {HORIZON}-hour-ahead prediction, evaluated on the held-out "
               "TEST set (latest 20% of time).")
    st.metric("Accuracy", f"{M['acc'] * 100:.2f}%")
    st.metric("Error rate (1 − accuracy)", f"{M['err'] * 100:.2f}%")
    st.metric("Baseline accuracy (persistence)", f"{M['base_acc'] * 100:.2f}%",
              delta=f"{(M['acc'] - M['base_acc']) * 100:+.2f} pp vs. baseline")
    st.caption(
        f"Training rows: {M['n_train']:,}  \nTest rows: {M['n_test']:,}  \n"
        f"Class boundaries (from training set): LOW ≤ {Q1:.1f}% < MEDIUM ≤ {Q3:.1f}% < HIGH"
    )

st.title("Predicting EV Charging Station Occupancy 🔌")
st.caption("Programming for Data Science – Term Project  |  Miray Destan Yiğit – Student No: 0515230007")

tabs = st.tabs([
    "1 · Data Overview", "2 · Visualization", "3 · Pre-processing",
    "4 · Feature Importance", "5 · Model", "6 · Prediction",
])

# TAB 1 - DATA OVERVIEW
with tabs[0]:
    st.header("Data Overview")

    st.subheader("Why does this topic matter?")
    st.write(
        "Electric vehicles are a key part of reducing transport emissions, but charging infrastructure "
        "is unevenly used: some city zones are almost empty while others are fully occupied at peak times. "
        f"Predicting how busy a zone will be **{HORIZON} hours from now** gives drivers enough time to choose "
        "where to charge, helps **operators** balance load and plan maintenance, and helps **city planners** "
        "decide where new chargers are needed."
    )

    st.subheader("Dataset")
    st.markdown(
        "- **Name:** UrbanEV – urban electric vehicle charging dataset (Shenzhen, China), "
        "Sept 2022 – Feb 2023\n"
        "- **Source:** [github.com/IntelligentSystemsLab/UrbanEV]"
        "(https://github.com/IntelligentSystemsLab/UrbanEV)\n"
        "- **Original files used:** hourly charging occupancy per traffic analysis zone (TAZ) "
        "and station information (number of charging piles, zone area and perimeter).\n"
        f"- **Each row represents:** one traffic zone at one hour (its current state and recent history) "
        f"together with the occupancy of the same zone **{HORIZON} hours later**.\n"
        f"- **Target variable:** `occupancy_class` – occupancy rate {HORIZON} hours ahead, "
        "grouped into **LOW / MEDIUM / HIGH** (quartile-based).\n"
        "- **Predictive variables:** hour and day of week of the predicted hour, weekend flag, "
        "current occupancy rate, occupancy 1 and 2 hours ago (`lag_1`, `lag_2`), occupancy at the predicted "
        "hour on the previous day (`lag_day`), total charging piles, number of stations, zone area and perimeter.\n"
        "- **Not a predictor:** `TAZID` (zone identifier) is kept only to identify the zone in the preview "
        "and in Tab 6; it is not used by the model."
    )
    with st.expander("Variable descriptions"):
        st.markdown(
            "| Variable | Type | Meaning |\n|---|---|---|\n"
            f"| hour | categorical | Hour of day being predicted (0-23), i.e. current hour + {HORIZON} |\n"
            "| day_of_week | categorical | Day of the predicted hour (0 = Monday) |\n"
            "| is_weekend | binary | 1 if the predicted hour is on Saturday/Sunday (partly redundant with day_of_week) |\n"
            "| occupancy_rate | numeric | Current share of busy piles in the zone (%) |\n"
            "| lag_1 | numeric | Occupancy rate 1 hour before the current hour (%) |\n"
            "| lag_2 | numeric | Occupancy rate 2 hours before the current hour (%) |\n"
            "| lag_day | numeric | Occupancy rate at the predicted hour on the previous day (%) |\n"
            "| total_charge_piles | numeric | Total charging piles in the zone |\n"
            "| station_count | numeric | Number of stations in the zone |\n"
            "| area | numeric | Zone area (m²) |\n"
            "| perimeter | numeric | Zone perimeter (m) |\n"
            "| TAZID | identifier | Traffic analysis zone id (not used as a predictor) |\n"
            f"| **occupancy_class** | **target** | LOW / MEDIUM / HIGH occupancy {HORIZON} hours ahead |"
        )
    st.info(
        "**Note on sampling:** to keep the app light, a random subset of 50 of the 275 traffic zones was used "
        "(fixed random seed). Hourly records with time gaps were removed so that lag features and the "
        "target always refer to the correct hours."
    )

    all_df = pd.concat([train_df, test_df])
    st.subheader("Data preview (20 random rows)")
    st.dataframe(
        all_df[["TAZID"] + FEATURES + ["target_occupancy", "occupancy_class"]].sample(20, random_state=RANDOM_STATE),
        width="stretch", hide_index=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{all_df.shape[0]:,}")
    c2.metric("Columns in file", f"{all_df.shape[1]}")
    c3.metric("Predictors", f"{len(FEATURES)}")
    c4.metric("Traffic zones", f"{all_df['TAZID'].nunique()}")

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Data types")
        st.dataframe(all_df[FEATURES + ["occupancy_class"]].dtypes.astype(str)
                     .rename("dtype").to_frame(), width="stretch")
    with col_b:
        st.subheader("Summary statistics")
        st.dataframe(all_df[CONT_FEATURES].describe().T, width="stretch")

    st.subheader("Class distribution of the target")
    all_counts = all_df["occupancy_class"].value_counts().reindex(CLASS_LABELS)
    tr_counts = train_df["occupancy_class"].value_counts().reindex(CLASS_LABELS)
    te_counts = test_df["occupancy_class"].value_counts().reindex(CLASS_LABELS)

    col_c, col_d = st.columns([1, 1])
    with col_c:
        fig, ax = plt.subplots(figsize=(5, 3.5))
        ax.bar(all_counts.index.astype(str), all_counts.values,
               color=[CLASS_COLORS[c] for c in all_counts.index])
        ax.set_title("Class distribution (all rows)")
        ax.set_xlabel("Occupancy class")
        ax.set_ylabel("Number of rows")
        show(fig)
    with col_d:
        dist = pd.DataFrame({
            "all (count)": all_counts,
            "all (%)": (all_counts / all_counts.sum() * 100).round(2),
            "train (%)": (tr_counts / tr_counts.sum() * 100).round(2),
            "test (%)": (te_counts / te_counts.sum() * 100).round(2),
        })
        st.dataframe(dist, width="stretch")
        st.write(
            "Classes are defined with the 25th and 75th percentiles of the **training** set, so the training "
            "set is close to 25 % / 50 % / 25 %. The test set uses the same boundaries, so its distribution "
            "can differ a little (see the table). MEDIUM is the largest class by design."
        )

# TAB 2 - DATA VISUALIZATION
with tabs[1]:
    st.header("Data Visualization")
    st.caption("Histogram, box plot and scatter plot use a random sample of up to 5,000 rows of the "
               "training set (for speed). Choose the variables with the select boxes.")

    # ---- Histogram ----
    st.subheader("Histogram")
    col1, col2 = st.columns([2, 1])
    with col2:
        h_var = st.selectbox("Numeric variable", CONT_FEATURES, key="hist_var")
    with col1:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(plot_sample[h_var], bins=40, edgecolor="black")
        ax.set_title(f"Distribution of {h_var}")
        ax.set_xlabel(h_var)
        ax.set_ylabel("Frequency")
        show(fig)
    with col2:
        s = plot_sample[h_var]
        skew = s.skew()
        shape = ("clearly right-skewed (a few zones/hours have much larger values than typical)"
                 if skew > 0.5 else
                 "clearly left-skewed" if skew < -0.5 else "roughly symmetric")
        st.write(
            f"The histogram shows how **{h_var}** is distributed. Mean = {s.mean():.2f}, "
            f"median = {s.median():.2f}, skewness = {skew:.2f}: the distribution is {shape}."
        )
        st.write(
            "For the classification this tells us what a 'typical' zone-hour looks like and where the "
            "extreme values are. Random Forest splits on thresholds, so skewed variables need no "
            "transformation. Variables that take only a few distinct values (e.g. `station_count`) "
            "describe the zone rather than the hour."
        )

    st.divider()

    # ---- Box plot ----
    st.subheader("Box plot by target class")
    col1, col2 = st.columns([2, 1])
    with col2:
        b_var = st.selectbox("Numeric variable", CONT_FEATURES, index=0, key="box_var")
    with col1:
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.boxplot(data=plot_sample, x="occupancy_class", y=b_var, hue="occupancy_class",
                    order=CLASS_LABELS, hue_order=CLASS_LABELS, palette=CLASS_COLORS,
                    legend=False, ax=ax)
        ax.set_title(f"{b_var} by occupancy class ({HORIZON} hours ahead)")
        ax.set_xlabel(f"Occupancy class ({HORIZON} hours ahead)")
        ax.set_ylabel(b_var)
        show(fig)
    with col2:
        med = plot_sample.groupby("occupancy_class", observed=True)[b_var].median().reindex(CLASS_LABELS)
        spread = plot_sample[b_var].std()
        gap_hl = med["HIGH"] - med["LOW"]
        strength = ("clearly separates" if spread > 0 and abs(gap_hl) > 0.5 * spread else
                    "only weakly separates")
        st.write(
            f"The box plot compares **{b_var}** across the three classes. Medians: "
            f"LOW = {med['LOW']:.2f}, MEDIUM = {med['MEDIUM']:.2f}, HIGH = {med['HIGH']:.2f}."
        )
        st.write(
            f"The median difference between HIGH and LOW is {gap_hl:.2f} "
            f"(overall std = {spread:.2f}), so this variable {strength} the extreme classes on its own. "
            "Points beyond the whiskers are outliers (unusually busy zones or hours). "
            "Variables with well-separated boxes should be useful for the classifier."
        )

    st.divider()

    # ---- Scatter plot ----
    st.subheader("Scatter plot")
    col1, col2 = st.columns([2, 1])
    with col2:
        x_var = st.selectbox("X variable", CONT_FEATURES, index=0, key="sc_x")
        y_var = st.selectbox("Y variable", CONT_FEATURES, index=3, key="sc_y")
    with col1:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        sns.scatterplot(data=plot_sample, x=x_var, y=y_var, hue="occupancy_class",
                        hue_order=CLASS_LABELS, palette=CLASS_COLORS, alpha=0.5, s=18, ax=ax)
        ax.set_title(f"{y_var} vs. {x_var} (coloured by class {HORIZON} hours ahead)")
        ax.set_xlabel(x_var)
        ax.set_ylabel(y_var)
        show(fig)
    with col2:
        corr = plot_sample[[x_var, y_var]].corr().iloc[0, 1]
        st.write(
            f"Each point is one zone-hour, coloured by the class {HORIZON} hours later. "
            f"The Pearson correlation between {x_var} and {y_var} is {corr:.2f}."
        )
        st.write(
            "If points of the same colour form separate regions, the two variables together separate the "
            "classes well. Where colours are mixed, these two variables alone cannot decide the class and "
            "the model needs other information (e.g. time of day). Note that with occupancy variables the "
            "points lie on discrete values because occupancy is a ratio of busy piles to total piles."
        )

    st.divider()

    # ---- Line chart: daily rhythm ----
    st.subheader("Average occupancy by hour of day (weekday vs. weekend)")
    col1, col2 = st.columns([2, 1])
    hourly = (train_df.groupby(["hour", "is_weekend"])["target_occupancy"].mean()
              .unstack("is_weekend").rename(columns={0: "Weekday", 1: "Weekend"}))
    with col1:
        fig, ax = plt.subplots(figsize=(7, 4))
        for name in hourly.columns:
            ax.plot(hourly.index, hourly[name], marker="o", label=name)
        ax.set_xticks(range(0, 24, 2))
        ax.set_title("Average occupancy by hour of day (training set)")
        ax.set_xlabel("Hour of day")
        ax.set_ylabel("Average occupancy rate (%)")
        ax.grid(True, alpha=0.3)
        ax.legend()
        show(fig)
    with col2:
        overall = train_df.groupby("hour")["target_occupancy"].mean()
        peak_h, low_h = int(overall.idxmax()), int(overall.idxmin())
        st.write(
            f"Averaged over all zones, occupancy is highest around **{peak_h:02d}:00** "
            f"({overall.max():.1f}%) and lowest around **{low_h:02d}:00** ({overall.min():.1f}%)."
        )
        st.write(
            "This daily rhythm is why the hour of day and the occupancy of the same hour on the previous "
            "day (`lag_day`) are included as predictors. It also shows that LOW and HIGH classes are "
            "linked to the time of day."
        )

# TAB 3 - PRE-PROCESSING
with tabs[2]:
    st.header("Data Pre-processing")
    st.warning(
        "**Data leakage:** anything that learns from the data (class boundaries, encoder categories, scalers) "
        "is computed on the **training set only** and then applied unchanged to the test set and to the "
        "user's input. The demonstrations below are for explanation; the model in Tab 5 uses a "
        "scikit-learn `Pipeline`."
    )

    # ---- 0. Missing values ----
    st.subheader("0 · Missing values")
    n_missing = int(data[FEATURES + ["target_occupancy"]].isnull().sum().sum())
    if n_missing == 0:
        st.success("No missing values in the modelling dataset.")
    else:
        st.write(f"Missing values: {n_missing}")
    st.write(
        "The raw occupancy file has no missing values (the dataset authors already filled gaps by forward/backward "
        "filling and replaced outliers before publishing it). Rows whose lag features or target could not be built "
        "(first hours of each zone, or time gaps in the records) were removed when creating the modelling "
        "dataset. We removed them instead of imputing, because filling a past occupancy value would invent "
        "information."
    )

    st.divider()

    # ---- 1. Correlation ----
    st.subheader("1 · Correlation analysis")
    num_for_corr = NUM_FEATURES + ["target_occupancy"]
    corr_mat = train_df[num_for_corr].corr()
    col1, col2 = st.columns([3, 2])
    with col1:
        fig, ax = plt.subplots(figsize=(9, 7))
        sns.heatmap(corr_mat, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
        ax.set_title("Correlation heatmap (training set)")
        show(fig)
    with col2:
        pairs = (corr_mat.where(np.triu(np.ones(corr_mat.shape), k=1).astype(bool))
                 .stack().rename("corr").reset_index())
        pairs.columns = ["var_1", "var_2", "corr"]
        pairs = pairs.reindex(pairs["corr"].abs().sort_values(ascending=False).index).head(6)
        st.write("**Most strongly related pairs:**")
        st.dataframe(pairs.round(3), width="stretch", hide_index=True)
        r_cur = corr_mat.loc["occupancy_rate", "target_occupancy"]
        r_day = corr_mat.loc["lag_day", "target_occupancy"]
        r_area = corr_mat.loc["area", "target_occupancy"]
        st.write(
            f"The current occupancy correlates with the target at r = {r_cur:.2f} and the same hour on the "
            f"previous day at r = {r_day:.2f}, so recent and daily-pattern information is useful. Static zone "
            f"properties are weaker (e.g. `area`: r = {r_area:.2f}). The occupancy variables are also strongly "
            "related to each other (they are neighbouring hours of the same series), and zone-size variables "
            "(`total_charge_piles`, `station_count`, `area`, `perimeter`) are partly redundant. Random Forest "
            "is not harmed by correlated predictors, so all of them are kept."
        )

    st.divider()

    # ---- 2. Discretization ----
    st.subheader("2 · Discretization of the target (quantile binning)")
    st.write(
        f"The continuous occupancy rate {HORIZON} hours ahead was converted into three classes using the "
        f"25th and 75th percentiles **of the training set**: LOW ≤ {Q1:.2f}%, MEDIUM ≤ {Q3:.2f}%, HIGH above. "
        "The same edges are applied to the test set."
    )
    before_after = train_df[["target_occupancy", "occupancy_class"]].head(8).rename(
        columns={"target_occupancy": f"BEFORE: occupancy {HORIZON} h ahead (%)",
                 "occupancy_class": "AFTER: class"})
    col1, col2 = st.columns(2)
    with col1:
        st.dataframe(before_after.round(2), width="stretch", hide_index=True)
    with col2:
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.hist(train_df["target_occupancy"], bins=40, edgecolor="black")
        ax.axvline(Q1, color="red", linestyle="--", label=f"Q1 = {Q1:.1f}")
        ax.axvline(Q3, color="green", linestyle="--", label=f"Q3 = {Q3:.1f}")
        ax.set_title("Class boundaries on the target distribution")
        ax.set_xlabel(f"Occupancy rate {HORIZON} hours ahead (%)")
        ax.set_ylabel("Frequency")
        ax.legend()
        show(fig)
    st.write(
        "**Why quartiles?** The 'high' class is relative to typical occupancy in this dataset, not an absolute "
        "definition of congestion. This gives reasonably balanced classes. A consequence is that the class "
        "boundaries cut a continuous quantity, so observations close to a boundary are easy to misclassify."
    )

    st.divider()

    # ---- 3. Encoding ----
    st.subheader("3 · Encoding of categorical variables (One-Hot)")
    st.write(
        "`hour` (24 values) and `day_of_week` (7 values) are categories, not quantities: hour 23 is not "
        "'larger' than hour 1 in a meaningful way. They are one-hot encoded inside the Pipeline "
        "(`OneHotEncoder(handle_unknown='ignore')`), fitted on the training set only."
    )
    demo = train_df[["hour", "day_of_week"]].head(5).reset_index(drop=True)
    enc = OneHotEncoder(handle_unknown="ignore").fit(train_df[["hour", "day_of_week"]])  # demo only
    demo_enc = pd.DataFrame(enc.transform(demo).toarray(),
                            columns=enc.get_feature_names_out()).astype(int)
    col1, col2 = st.columns([1, 3])
    with col1:
        st.write("**Before**")
        st.dataframe(demo, width="stretch", hide_index=True)
    with col2:
        st.write(f"**After** ({demo_enc.shape[1]} binary columns, first rows)")
        st.dataframe(demo_enc, width="stretch", hide_index=True)

    st.divider()

    # ---- 4. Scale check ----
    st.subheader("4 · Scale check and normalization decision")
    rng_df = train_df[CONT_FEATURES].agg(["min", "max", "mean", "std"]).T
    st.dataframe(rng_df.round(2), width="stretch")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.boxplot([train_df[c] for c in CONT_FEATURES], tick_labels=CONT_FEATURES,
               orientation="horizontal")
    ax.set_xscale("symlog")
    ax.set_title("Value ranges of numeric variables (symlog axis)")
    ax.set_xlabel("Value")
    show(fig)
    st.success(
        "**Decision: no normalization / standardization.** The ranges differ strongly (percentages between 0–100 "
        "versus area in the millions), which would matter for a distance-based model such as kNN. "
        "However, we use **Random Forest**, which splits on thresholds of single variables and is not affected by "
        "feature scale. Skipping scaling also keeps the user's input easy to interpret in Tab 6."
    )

# TAB 4 - FEATURE IMPORTANCE
with tabs[3]:
    st.header("Feature Importance & Selection")
    st.write(
        "Two techniques are used, both based on the **training set only**: "
        "(1) **Random Forest feature importance** (impurity-based, from the model trained in Tab 5, one-hot "
        "columns summed back to the original variable) and (2) the **absolute correlation** of each numeric "
        f"predictor with the continuous occupancy {HORIZON} hours ahead. Random Forest importance works for "
        "both numeric and categorical predictors, while correlation is only defined for numeric ones."
    )

    imp = M["importance"].copy()
    imp["importance"] = imp["importance"].round(4)
    corr_t = (train_df[NUM_FEATURES + ["target_occupancy"]].corr()["target_occupancy"]
              .drop("target_occupancy").abs().sort_values(ascending=False))
    corr_df = corr_t.round(4).rename("abs_correlation").reset_index().rename(columns={"index": "feature"})

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Random Forest importance")
        st.dataframe(imp, width="stretch", hide_index=True)
        fig, ax = plt.subplots(figsize=(6, 4.5))
        ax.barh(imp["original_feature"][::-1], imp["importance"][::-1])
        ax.set_title("Random Forest feature importance")
        ax.set_xlabel("Importance")
        show(fig)
    with col2:
        st.subheader("|Correlation| with target")
        st.dataframe(corr_df, width="stretch", hide_index=True)
        fig, ax = plt.subplots(figsize=(6, 4.5))
        ax.barh(corr_df["feature"][::-1], corr_df["abs_correlation"][::-1], color="#F2A541")
        ax.set_title(f"Absolute correlation with occupancy {HORIZON} h ahead")
        ax.set_xlabel("|Pearson r|")
        show(fig)

    top3 = ", ".join(f"`{f}`" for f in imp["original_feature"].head(3))
    bottom = ", ".join(f"`{f}`" for f in imp["original_feature"].tail(2))
    share_hist = imp.loc[imp["original_feature"].isin(OCC_HISTORY), "importance"].sum()
    share_cal = imp.loc[imp["original_feature"].isin(CAT_FEATURES + ["is_weekend"]), "importance"].sum()
    share_zone = imp.loc[imp["original_feature"].isin(ZONE_FEATURES), "importance"].sum()
    rf_top_num = [f for f in imp["original_feature"] if f in NUM_FEATURES][0]
    corr_top = corr_df["feature"].iloc[0]
    agree = "agree" if rf_top_num == corr_top else "differ slightly"

    if share_hist >= max(share_cal, share_zone):
        group_txt = (
            "This makes sense: occupancy changes gradually, so the current state and the recent past of a "
            "zone are the best clues, and the value at the same hour on the previous day captures the daily "
            "rhythm. "
        )
        if share_cal < share_zone:
            group_txt += ("Calendar variables get a smaller share than the zone-size variables in this ranking "
                          "because the lagged occupancy already contains most of the time-of-day information "
                          "(note that `hour` is one-hot encoded, so its importance is spread over 24 columns "
                          "before being summed). ")
        else:
            group_txt += ("Calendar variables add a smaller but real share, because the lagged occupancy "
                          "already contains much of the time-of-day information. ")
    else:
        group_txt = ("Interestingly, the occupancy-history variables do not have the largest share here, "
                     "so the calendar or zone variables carry more of the decision than expected. ")

    st.subheader("Interpretation")
    st.write(
        f"The most important variables for predicting the class {HORIZON} hours ahead are {top3}; the least "
        f"important are {bottom}. Together, the four occupancy-history variables (current, 1 h ago, 2 h ago, "
        f"same hour yesterday) account for {share_hist * 100:.0f}% of the total importance, the calendar "
        f"variables (hour, day, weekend) for {share_cal * 100:.0f}% and the four zone-size variables for "
        f"{share_zone * 100:.0f}%. "
        + group_txt +
        "This can be compared with the box plots and scatter plot in Tab 2, where the occupancy variables "
        "can be checked for differences between the classes. "
        f"Both techniques {agree} on the top numeric variable (Random Forest: `{rf_top_num}`, "
        f"correlation: `{corr_top}`). Differences are expected because correlation only captures linear "
        "relationships, whereas Random Forest also captures non-linear effects and interactions "
        "(its impurity-based importance can also favour variables with many distinct values, such as the "
        "zone-size variables, which take one value per zone)."
    )

    st.subheader("Optional: feature selection with the top-k variables")
    k = st.slider("Number of top variables (k)", min_value=2, max_value=len(imp), value=min(5, len(imp)))
    if st.button("Train with top-k variables"):
        top_feats = imp["original_feature"].head(k).tolist()
        cat_k = [c for c in CAT_FEATURES if c in top_feats]
        num_k = [c for c in NUM_FEATURES if c in top_feats]
        pipe_k = build_pipeline(cat_k, num_k)
        pipe_k.fit(train_df[top_feats], train_df["occupancy_class"].astype(str))
        acc_k = accuracy_score(test_df["occupancy_class"].astype(str), pipe_k.predict(test_df[top_feats]))
        c1, c2 = st.columns(2)
        c1.metric(f"Accuracy with top-{k} variables", f"{acc_k * 100:.2f}%")
        c2.metric("Accuracy with all variables", f"{M['acc'] * 100:.2f}%",
                  delta=f"{(acc_k - M['acc']) * 100:+.2f} pp")
        st.caption(f"Variables used: {', '.join(top_feats)}. The ranking comes from the training set; "
                   "the test set is used only for this comparison.")

# TAB 5 - CLASSIFICATION MODEL
with tabs[4]:
    st.header("Classification Model")

    st.subheader("Train / test split")
    st.write(
        f"The data is split **by time**, not randomly: the earliest 80 % of hours are used for training "
        f"({M['n_train']:,} rows) and the latest 20 % for testing ({M['n_test']:,} rows; "
        f"test period {TEST_START.strftime('%Y-%m-%d')} to {TEST_END.strftime('%Y-%m-%d')}). "
        "A random split would let the model see hours right before and after test hours, which is unrealistic "
        "because in real use we only know the past. Time-based splitting therefore gives an honest estimate."
    )

    st.subheader("Why Random Forest?")
    st.write(
        "Random Forest combines many decision trees, handles numeric and one-hot encoded variables, captures "
        "non-linear effects (e.g. peak hours) and interactions, is robust to outliers and different scales "
        "(see scale check in Tab 3), and gives feature importances. Settings: 100 trees, max depth 10, "
        "`random_state=42`. These settings were fixed in advance and not tuned on the test set."
    )

    st.subheader("Leakage-free pipeline")
    st.code(
        """preprocessor = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), ["hour", "day_of_week"]),
    ("num", "passthrough", numeric_features),
])
model = Pipeline([
    ("prep", preprocessor),
    ("clf", RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)),
])
model.fit(X_train, y_train)      # encoder and forest learn from training data only
y_pred = model.predict(X_test)   # test data is transformed with training information""",
        language="python",
    )

    st.subheader("Results on the test set")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{M['acc'] * 100:.2f}%")
    c2.metric("Error rate", f"{M['err'] * 100:.2f}%")
    c3.metric("Train accuracy", f"{M['train_acc'] * 100:.2f}%")
    c4.metric("Persistence baseline", f"{M['base_acc'] * 100:.2f}%")

    col1, col2 = st.columns(2)
    with col1:
        st.write("**Confusion matrix** (rows = true, columns = predicted)")
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(M["cm"], annot=True, fmt="d", cmap="Blues",
                    xticklabels=CLASS_LABELS, yticklabels=CLASS_LABELS, ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title("Confusion matrix (test set)")
        show(fig)
    with col2:
        st.write("**Classification report**")
        st.dataframe(M["report"].round(3), width="stretch")

    cm = M["cm"]
    n_err = int(cm.sum() - np.trace(cm))
    far_err = int(cm[0, 2] + cm[2, 0])
    neighbour_share = (1 - far_err / n_err) * 100 if n_err else 100.0
    better = M["acc"] - M["base_acc"]

    if better >= 0:
        base_txt = (f"The persistence baseline, which just assumes that the zone stays in its current class "
                    f"for {HORIZON} hours, reaches {M['base_acc'] * 100:.2f}%, so the model is "
                    f"{better * 100:.2f} percentage points better than this trivial rule. ")
        if better < 0.03:
            base_txt += ("This is a modest gain: most of the predictive power comes from the current "
                         "occupancy, and the recent history and daily pattern add a small improvement. ")
    else:
        base_txt = (f"The persistence baseline reaches {M['base_acc'] * 100:.2f}%, which is "
                    f"{abs(better) * 100:.2f} percentage points better than the model. "
                    "The simple rule is therefore at least as good as the Random Forest here. ")

    if M["train_acc"] > M["acc"]:
        gap_txt = (f"Training accuracy ({M['train_acc'] * 100:.2f}%) is higher than test accuracy "
                   f"({M['acc'] * 100:.2f}%) by {(M['train_acc'] - M['acc']) * 100:.2f} points, which is "
                   "normal for a Random Forest. ")
    else:
        gap_txt = (f"Training accuracy ({M['train_acc'] * 100:.2f}%) is lower than test accuracy "
                   f"({M['acc'] * 100:.2f}%). ")
        if M["base_train_acc"] < M["base_acc"]:
            gap_txt += (f"This is not a sign of leakage: the baseline, which uses no training at all, shows the "
                        f"same pattern ({M['base_train_acc'] * 100:.2f}% on training vs. "
                        f"{M['base_acc'] * 100:.2f}% on test), so the test period is simply easier to predict. ")

    st.write(
        f"**Honest interpretation.** The model reaches {M['acc'] * 100:.2f}% accuracy "
        f"(error {M['err'] * 100:.2f}%). " + base_txt + gap_txt +
        f"{neighbour_share:.1f}% of the errors are between neighbouring classes "
        "(LOW↔MEDIUM, MEDIUM↔HIGH), because the class boundaries cut a continuous quantity."
    )
    st.caption(
        "Limitations: (1) the model is evaluated on the same 50 zones it was trained on (future hours), so its "
        "performance for completely new zones was not tested. (2) The test period "
        f"({TEST_START.strftime('%d %b %Y')} – {TEST_END.strftime('%d %b %Y')}) starts right after Chinese New "
        "Year (22 Jan 2023), when charging behaviour may differ from the autumn months used for training; "
        "this can make the test period easier or harder than a typical period. (3) Only about five months of "
        "data are available, so seasonal effects over a full year cannot be learned."
    )

# TAB 6 - PREDICTION
with tabs[5]:
    st.header("Make a Prediction")
    st.write(f"Choose a traffic zone and enter its current state to predict its occupancy class **{HORIZON} hours "
             "from now**.")

    zone_info = data.groupby("TAZID").agg(
        total_charge_piles=("total_charge_piles", "first"),
        station_count=("station_count", "first"),
        area=("area", "first"),
        perimeter=("perimeter", "first"),
        median_occ=("occupancy_rate", "median"),
    )

    st.markdown("**Zone** (its properties are filled in automatically from the dataset)")
    zone_id = st.selectbox(
        "Traffic zone (TAZ id)", list(zone_info.index),
        format_func=lambda z: f"TAZ {z}  ({int(zone_info.loc[z, 'total_charge_piles'])} piles)",
    )
    z = zone_info.loc[zone_id]
    zc1, zc2, zc3, zc4 = st.columns(4)
    zc1.metric("Charging piles", f"{int(z['total_charge_piles'])}")
    zc2.metric("Stations", f"{int(z['station_count'])}")
    zc3.metric("Area (m²)", f"{z['area']:,.0f}")
    zc4.metric("Perimeter (m)", f"{z['perimeter']:,.0f}")

    default_occ = float(np.clip(round(z["median_occ"]), 0, 100))

    with st.form("predict_form"):
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"**When (the hour to predict = now + {HORIZON} h)**")
            hour = st.selectbox("Hour of day to predict", list(range(24)), index=18,
                                format_func=lambda h: f"{h:02d}:00")
            day = st.selectbox("Day of week of that hour", list(range(7)), index=2,
                               format_func=lambda d: DAY_NAMES[d])
        with c2:
            st.markdown("**Occupancy of the zone** (defaults: this zone's median occupancy)")
            occ = st.slider("Current occupancy rate (%)", 0.0, 100.0, default_occ, 1.0)
            lag1 = st.slider("Occupancy 1 hour ago (%)", 0.0, 100.0, default_occ, 1.0)
            lag2 = st.slider("Occupancy 2 hours ago (%)", 0.0, 100.0, default_occ, 1.0)
            lagd = st.slider("Occupancy at the predicted hour on the previous day (%)",
                             0.0, 100.0, default_occ, 1.0)
        submitted = st.form_submit_button(f"Predict occupancy class {HORIZON} hours ahead")

    if submitted:
        user_input = pd.DataFrame([{
            "hour": hour,
            "day_of_week": day,
            "is_weekend": int(day >= 5),
            "occupancy_rate": occ,
            "lag_1": lag1,
            "lag_2": lag2,
            "lag_day": lagd,
            "total_charge_piles": z["total_charge_piles"],
            "station_count": z["station_count"],
            "area": z["area"],
            "perimeter": z["perimeter"],
        }])[FEATURES]

        # Same Pipeline -> same pre-processing as for the training data
        pipe = M["pipe"]
        pred = pipe.predict(user_input)[0]
        proba = pipe.predict_proba(user_input)[0]
        proba_s = pd.Series(proba, index=pipe.named_steps["clf"].classes_).reindex(CLASS_LABELS)

        res_col, prob_col = st.columns([1, 1])
        with res_col:
            color = CLASS_COLORS[pred]
            st.markdown(
                f"<div style='padding:24px;border-radius:12px;background:{color}22;"
                f"border:2px solid {color};text-align:center'>"
                f"<div style='font-size:16px'>Predicted occupancy in {HORIZON} hours</div>"
                f"<div style='font-size:42px;font-weight:700;color:{color}'>{pred}</div></div>",
                unsafe_allow_html=True,
            )
            meaning = {
                "LOW": f"≤ {Q1:.1f}% of piles busy (quieter than typical).",
                "MEDIUM": f"between {Q1:.1f}% and {Q3:.1f}% of piles busy (typical).",
                "HIGH": f"> {Q3:.1f}% of piles busy (busier than typical).",
            }[pred]
            st.caption(f"Class meaning: {meaning}")
        with prob_col:
            fig, ax = plt.subplots(figsize=(5, 3))
            ax.bar(proba_s.index, proba_s.values, color=[CLASS_COLORS[c] for c in proba_s.index])
            ax.set_ylim(0, 1)
            ax.set_title("Class probabilities")
            ax.set_ylabel("Probability")
            show(fig)

        st.info(
            f"**Reliability:** on unseen test data this model has an accuracy of **{M['acc'] * 100:.2f}%** "
            f"(error rate **{M['err'] * 100:.2f}%**). Predictions close to a class boundary are less certain."
        )
    else:
        st.info(f"Model accuracy on the test set: **{M['acc'] * 100:.2f}%**  |  "
                f"error rate: **{M['err'] * 100:.2f}%**")

st.divider()
st.caption(
    "Data: UrbanEV, Intelligent Systems Lab – https://github.com/IntelligentSystemsLab/UrbanEV  |  "
    "Built with Streamlit and scikit-learn."
)