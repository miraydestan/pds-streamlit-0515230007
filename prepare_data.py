# -*- coding: utf-8 -*-
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# AYARLAR
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OCCUPANCY_FILE = DATA_DIR / "occupancy.csv"
INF_FILE = DATA_DIR / "inf.csv"
OUTPUT_FILE = DATA_DIR / "ev_model_data.csv"
N_ZONES = 50
RANDOM_STATE = 42
CLASS_LABELS = ["LOW", "MEDIUM", "HIGH"]
HORIZON = 3          
SHOW_PLOTS = True   

DATA_DIR.mkdir(exist_ok=True)


def finish_plot():
    if SHOW_PLOTS:
        plt.show()
    else:
        plt.close()


# 1. VERIYI OKUMA VE ILK INCELEME
df = pd.read_csv(OCCUPANCY_FILE)
df["time"] = pd.to_datetime(df["time"])

print("OCCUPANCY BOYUTU:", df.shape)
print("EKSIK DEGER:", df.isnull().sum().sum())
print("TEKRARLANAN ZAMAN KAYDI:", df["time"].duplicated().sum())
print("TARIH ARALIGI:", df["time"].min(), "->", df["time"].max())

df = df.drop_duplicates(subset="time").sort_values("time").reset_index(drop=True)

inf = pd.read_csv(INF_FILE)
print("\nINF BOYUTU:", inf.shape)
print("INF SUTUNLARI:", inf.columns.tolist())

# 2. BOLGESEL KAPASITE TABLOSU
zone_capacity = (
    inf.groupby("TAZID")
    .agg(
        total_charge_piles=("charge_count", "sum"),
        station_count=("station_id", "nunique"),
        area=("area", "first"),
        perimeter=("perimeter", "first"),
    )
    .reset_index()
)

occupancy_zones = set(df.columns.drop("time").astype(int))
capacity_zones = set(zone_capacity["TAZID"].astype(int))
common_zones = sorted(occupancy_zones & capacity_zones)

print("\nOccupancy bolge sayisi:", len(occupancy_zones))
print("Kapasite bolge sayisi :", len(capacity_zones))
print("Ortak bolge sayisi    :", len(common_zones))

zero_cap = zone_capacity.loc[zone_capacity["total_charge_piles"] <= 0, "TAZID"].tolist()
common_zones = [z for z in common_zones if z not in zero_cap]
print("Kapasitesi 0 olan cikarilan bolge sayisi:", len(zero_cap))

if N_ZONES is not None and N_ZONES < len(common_zones):
    rng = np.random.default_rng(RANDOM_STATE)
    common_zones = sorted(rng.choice(common_zones, size=N_ZONES, replace=False).tolist())
print("Kullanilan bolge sayisi:", len(common_zones))

# 3. WIDE -> LONG DONUSUMU VE BIRLESTIRME
keep_cols = ["time"] + [str(z) for z in common_zones]
df = df[[c for c in df.columns if c in keep_cols]]

occupancy_long = df.melt(id_vars=["time"], var_name="TAZID", value_name="busy_piles")
occupancy_long["TAZID"] = occupancy_long["TAZID"].astype(int)

ev_data = occupancy_long.merge(
    zone_capacity, on="TAZID", how="inner", validate="many_to_one"
)

ev_data["occupancy_rate"] = ev_data["busy_piles"] / ev_data["total_charge_piles"] * 100

over_100 = (ev_data["occupancy_rate"] > 100).sum()
print("\n%100'den yuksek doluluk gozlemi:", over_100,
      f"({over_100 / len(ev_data) * 100:.3f}%) -> 100'e kirpiliyor")
ev_data["occupancy_rate"] = ev_data["occupancy_rate"].clip(lower=0, upper=100)
ev_data["occupancy_rate"] = ev_data["occupancy_rate"].round(4)

print("\nDOLULUK ORANI ISTATISTIKLERI:")
print(ev_data["occupancy_rate"].describe())

# 4. KESIFSEL GORSELLER
plt.figure(figsize=(10, 5))
plt.hist(ev_data["occupancy_rate"], bins=40, edgecolor="black")
plt.title("EV Charging Occupancy Rate Distribution")
plt.xlabel("Occupancy Rate (%)")
plt.ylabel("Frequency")
plt.tight_layout()
finish_plot()

ev_data["hour_of_day"] = ev_data["time"].dt.hour
hourly_occupancy = ev_data.groupby("hour_of_day")["occupancy_rate"].mean()
plt.figure(figsize=(10, 5))
plt.plot(hourly_occupancy.index, hourly_occupancy.values, marker="o")
plt.title("Average EV Charging Occupancy by Hour")
plt.xlabel("Hour of Day")
plt.ylabel("Average Occupancy Rate (%)")
plt.xticks(range(0, 24))
plt.grid(True)
plt.tight_layout()
finish_plot()

plt.figure(figsize=(12, 6))
sns.boxplot(data=ev_data, x="hour_of_day", y="occupancy_rate")
plt.title("EV Charging Occupancy Distribution by Hour")
plt.xlabel("Hour of Day")
plt.ylabel("Occupancy Rate (%)")
plt.tight_layout()
finish_plot()

# 5. OZELLIK VE HEDEF OLUSTURMA
ev_data = ev_data.sort_values(["TAZID", "time"]).reset_index(drop=True)
g = ev_data.groupby("TAZID")

ev_data["target_occupancy"] = g["occupancy_rate"].shift(-HORIZON)
ev_data["target_src_time"] = g["time"].shift(-HORIZON)

# Gecikmeli ozellikler (hepsi t ani veya oncesi -> gelecek bilgisi yok)
#   lag_1   : 1 saat once
#   lag_2   : 2 saat once
#   lag_day : hedef saatin bir gun oncesi = (t+H) - 24 = t - (24-H)
DAY_SHIFT = 24 - HORIZON
ev_data["lag_1"] = g["occupancy_rate"].shift(1)
ev_data["lag_1_time"] = g["time"].shift(1)
ev_data["lag_2"] = g["occupancy_rate"].shift(2)
ev_data["lag_2_time"] = g["time"].shift(2)
ev_data["lag_day"] = g["occupancy_rate"].shift(DAY_SHIFT)
ev_data["lag_day_time"] = g["time"].shift(DAY_SHIFT)

# Zaman dogrulamalari 
H = lambda n: pd.Timedelta(hours=n)
ev_data["valid_rows"] = (
    (ev_data["target_src_time"] - ev_data["time"] == H(HORIZON))
    & (ev_data["time"] - ev_data["lag_1_time"] == H(1))
    & (ev_data["time"] - ev_data["lag_2_time"] == H(2))
    & (ev_data["time"] - ev_data["lag_day_time"] == H(DAY_SHIFT))
)
print("\nGecerli (zaman bosluksuz) satir sayisi:", ev_data["valid_rows"].sum(),
      "/", len(ev_data))

# Tahmin edilen saatin takvim ozellikleri
ev_data["target_time"] = ev_data["time"] + H(HORIZON)
ev_data["hour"] = ev_data["target_time"].dt.hour
ev_data["day_of_week"] = ev_data["target_time"].dt.dayofweek
ev_data["is_weekend"] = (ev_data["day_of_week"] >= 5).astype(int)

cat_features = ["hour", "day_of_week"]
num_features = [
    "is_weekend",
    "occupancy_rate",
    "lag_1",
    "lag_2",
    "lag_day",
    "total_charge_piles",
    "station_count",
    "area",
    "perimeter",
]
feature_columns = cat_features + num_features

model_data = (
    ev_data.loc[
        ev_data["valid_rows"],
        feature_columns + ["target_occupancy", "target_time", "TAZID"],
    ]
    .dropna()
    .copy()
)
assert "TAZID" not in feature_columns

print("\nMODEL VERI SETI BOYUTU:", model_data.shape)
print(model_data.head(10).to_string(index=False))

# 6. ZAMANA DAYALI EGITIM / TEST AYRIMI
unique_times = np.sort(model_data["target_time"].unique())
split_time = unique_times[int(len(unique_times) * 0.80)]

train_data = model_data[model_data["target_time"] < split_time].copy()
test_data = model_data[model_data["target_time"] >= split_time].copy()

print("\nEGITIM:", train_data.shape, train_data["target_time"].min(), "->",
      train_data["target_time"].max())
print("TEST  :", test_data.shape, test_data["target_time"].min(), "->",
      test_data["target_time"].max())
assert train_data["target_time"].max() < test_data["target_time"].min()

# 7. SINIF SINIRLARI
q1 = train_data["target_occupancy"].quantile(0.25)
q3 = train_data["target_occupancy"].quantile(0.75)
print(f"\nSINIF SINIRLARI -> LOW <= {q1:.2f} < MEDIUM <= {q3:.2f} < HIGH")

bins = [-np.inf, q1, q3, np.inf]
train_data["occupancy_class"] = pd.cut(train_data["target_occupancy"], bins=bins, labels=CLASS_LABELS)
test_data["occupancy_class"] = pd.cut(test_data["target_occupancy"], bins=bins, labels=CLASS_LABELS)

print("\nEgitim sinif yuzdeleri:")
print(train_data["occupancy_class"].value_counts(normalize=True) * 100)
print("\nTest sinif yuzdeleri:")
print(test_data["occupancy_class"].value_counts(normalize=True) * 100)

X_train, y_train = train_data[feature_columns], train_data["occupancy_class"]
X_test, y_test = test_data[feature_columns], test_data["occupancy_class"]

# Hazir modelleme veri setini kaydet 
export = model_data.copy()
export["occupancy_class"] = pd.cut(export["target_occupancy"], bins=bins, labels=CLASS_LABELS)
export.to_csv(OUTPUT_FILE, index=False)
size_mb = OUTPUT_FILE.stat().st_size / 1024 / 1024
print(f"\nKaydedildi: {OUTPUT_FILE} {export.shape} ({size_mb:.1f} MB)")

# 8. KORELASYON
plt.figure(figsize=(10, 8))
sns.heatmap(
    train_data[num_features + ["target_occupancy"]].corr(),
    annot=True, fmt=".2f", cmap="coolwarm", center=0,
)
plt.title("Correlation Heatmap (training set)")
plt.tight_layout()
finish_plot()

# 9. BASELINE: PERSISTENCE
baseline_pred = pd.cut(X_test["occupancy_rate"], bins=bins, labels=CLASS_LABELS)
baseline_acc = accuracy_score(y_test, baseline_pred)
baseline_train_pred = pd.cut(X_train["occupancy_rate"], bins=bins, labels=CLASS_LABELS)
baseline_train_acc = accuracy_score(y_train, baseline_train_pred)
print("\nPERSISTENCE BASELINE (test)  :", round(baseline_acc, 4))
print("PERSISTENCE BASELINE (train) :", round(baseline_train_acc, 4))

# 10. ANA MODEL: RANDOM FOREST PIPELINE (leakage-free)
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features),
        ("num", "passthrough", num_features), 
    ]
)

rf_pipeline = Pipeline([
    ("prep", preprocessor),
    ("clf", RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )),
])

rf_pipeline.fit(X_train, y_train)
rf_pred = rf_pipeline.predict(X_test)

rf_train_acc = rf_pipeline.score(X_train, y_train)
rf_test_acc = accuracy_score(y_test, rf_pred)

print("\n===== RANDOM FOREST (ANA MODEL) =====")
print("Train accuracy:", round(rf_train_acc, 4))
print("Test accuracy :", round(rf_test_acc, 4))
print("Test error    :", round(1 - rf_test_acc, 4))
print("Train-test farki:", round(rf_train_acc - rf_test_acc, 4))
print("Baseline'a gore kazanc:", round(rf_test_acc - baseline_acc, 4))
print("\nClassification Report:")
print(classification_report(y_test, rf_pred, labels=CLASS_LABELS))
print("Confusion Matrix (satir=gercek, sutun=tahmin):")
print(confusion_matrix(y_test, rf_pred, labels=CLASS_LABELS))

# 11. KARSILASTIRMA ICIN: DECISION TREE
dt_pipeline = Pipeline([
    ("prep", preprocessor),
    ("clf", DecisionTreeClassifier(max_depth=10, random_state=RANDOM_STATE)),
])
dt_pipeline.fit(X_train, y_train)
dt_test_acc = accuracy_score(y_test, dt_pipeline.predict(X_test))
print("\nDecision Tree test accuracy (karsilastirma):", round(dt_test_acc, 4))

# 12. OZELLIK ONEMI
feature_names = rf_pipeline.named_steps["prep"].get_feature_names_out()
importances = rf_pipeline.named_steps["clf"].feature_importances_
imp_df = pd.DataFrame({"feature": feature_names, "importance": importances})


def original_name(name):
    """One-hot sutunlarini (cat__hour_5 gibi) orijinal ozellige topla."""
    name = name.split("__", 1)[1]
    for c in cat_features:
        if name.startswith(c + "_"):
            return c
    return name


imp_df["original_feature"] = imp_df["feature"].map(original_name)
imp_grouped = (
    imp_df.groupby("original_feature")["importance"]
    .sum()
    .sort_values(ascending=False)
    .reset_index()
)

print("\nOZELLIK ONEMLERI (orijinal ozellik bazinda):")
print(imp_grouped.to_string(index=False))

plt.figure(figsize=(9, 5))
plt.barh(imp_grouped["original_feature"][::-1], imp_grouped["importance"][::-1])
plt.title("Random Forest Feature Importance")
plt.xlabel("Importance")
plt.tight_layout()
finish_plot()

print("\nBitti. Sonraki adim: streamlit run app.py")