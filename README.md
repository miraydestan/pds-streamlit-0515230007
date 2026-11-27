# Predicting EV Charging Station Occupancy (3 Hours Ahead)

**Course:** Programming for Data Science – Term Project
**Name:** Miray Destan Yiğit
**Student number:** 0515230007

**Live app:** https://YOUR-APP-NAME.streamlit.app  <!-- TODO: replace with your deployed link -->
**GitHub repository:** https://github.com/miraydestan/pds-streamlit-0515230007.git

---

## 1. Project summary

This Streamlit app walks through a complete classification workflow: data overview, visualization, pre-processing,
feature importance, model training and an interactive prediction page.

**Problem.** Electric vehicle (EV) charging infrastructure is used unevenly: some city zones are almost empty
while others are fully occupied at peak times. The app predicts whether the occupancy of a charging zone
**3 hours from now** will be **LOW**, **MEDIUM** or **HIGH**. This can help drivers choose where to charge,
operators balance load and plan maintenance, and city planners decide where new chargers are needed.

**Model.** Random Forest classifier inside a scikit-learn `Pipeline` (one-hot encoding + forest), with a
time-based train/test split and no data leakage.

## 2. Dataset

- **Name:** UrbanEV – urban electric vehicle charging dataset (Shenzhen, China), September 2022 – February 2023
- **Source / owner:** Intelligent Systems Lab – https://github.com/IntelligentSystemsLab/UrbanEV
- **Original files used:** hourly charging occupancy per traffic analysis zone (TAZ) (`occupancy.csv`) and station
  information (`inf.csv`: number of charging piles, zone area, perimeter).
- **Subset:** 50 randomly chosen traffic zones out of 275 (fixed random seed 42) to keep the app fast.
- **Each row represents:** one traffic zone at one hour (its current state and recent history), together with the
  occupancy of the same zone 3 hours later.
- **Target variable:** `occupancy_class` – occupancy rate 3 hours ahead, grouped into LOW / MEDIUM / HIGH using the
  25th and 75th percentiles of the **training set** (LOW ≤ 14.46 % < MEDIUM ≤ 33.33 % < HIGH).
- **Predictive variables (11):** `hour`, `day_of_week` (of the predicted hour), `is_weekend`, `occupancy_rate`
  (current), `lag_1`, `lag_2`, `lag_day` (same hour on the previous day), `total_charge_piles`, `station_count`,
  `area`, `perimeter`.
- **Not a predictor:** `TAZID` is kept only to identify the zone in the app.
- **Size of the modelling dataset:** 216,000 rows (172,800 training / 43,200 test).
- **Licence:** CC0 1.0 Universal (public domain dedication), see https://github.com/IntelligentSystemsLab/UrbanEV/blob/main/LICENSE
- **Note on the raw data:** the dataset authors already cleaned the data (missing values filled by forward/backward
  filling, IQR outliers replaced by adjacent valid values, low-activity zones removed). Occupancy is the percentage of
  busy (unavailable) charging piles in a zone; `area` is in m² and `perimeter` in m.

## 3. App structure

| Tab | Content |
|---|---|
| 1 · Data Overview | Topic relevance, dataset description and source, data preview, shape, data types, `describe()`, class distribution (all / train / test) |
| 2 · Visualization | Histogram, box plot by class, scatter plot (variables selectable) and an hourly line chart, each with an explanation |
| 3 · Pre-processing | Missing values, correlation heatmap, quantile discretization of the target, one-hot encoding (before/after), scale check and normalization decision |
| 4 · Feature Importance | Random Forest importance and absolute correlation (training set only), sorted tables, bar charts, interpretation, optional top-k feature selection |
| 5 · Model | Time-based split, why Random Forest, leakage-free pipeline, accuracy, error rate, confusion matrix, honest interpretation and limitations |
| 6 · Prediction | Choose a traffic zone, enter the current occupancy and the target hour, get the predicted class and class probabilities |

Accuracy and error rate are always visible in the sidebar and next to the prediction.

## 4. Results (held-out test set)

| Metric | Value |
|---|---|
| Accuracy | 88.06 % |
| Error rate (1 − accuracy) | 11.94 % |
| Persistence baseline accuracy ("class stays the same") | 86.46 % |
| Training accuracy | 83.63 % |

The model is only about 1.6 percentage points better than the simple persistence baseline, so most of the
predictive power comes from the current occupancy. Test accuracy is higher than training accuracy; the baseline shows
the same pattern, so this is not a sign of leakage but of an easier test period.

**Limitations**
- The test period (24 Jan – 28 Feb 2023) starts right after Chinese New Year (22 Jan 2023), when charging behaviour
  may differ from the training months.
- The model is tested on the same 50 zones it was trained on (future hours), so performance on completely new zones
  was not evaluated.
- Only about five months of data are available, so full-year seasonal effects cannot be learned.

## 5. Data leakage prevention

- The split is **by time** (earliest 80 % of hours for training, latest 20 % for testing).
- Class boundaries (quartiles) are computed on the training set only and applied unchanged to the test set.
- The one-hot encoder and the Random Forest are fitted inside a `Pipeline` on the training set only.
- Lag features only use information from the current hour or earlier; rows with time gaps are removed.
- No scaling is used (Random Forest does not need it); this decision is explained in Tab 3.
- `TAZID` and the target are never used as predictors.

## 6. Repository contents

```
app.py                 Streamlit application
prepare_data.py        Builds data/ev_model_data.csv from the raw files and tests the model in the console
requirements.txt       Python packages
data/
  ev_model_data.csv    Modelling dataset used by the app
  occupancy.csv        Raw hourly occupancy (UrbanEV)
  inf.csv              Raw station information (UrbanEV)
README.md
```

## 7. How to run locally

```bash
# 1. clone the repository
git clone https://github.com/YOUR-USERNAME/pds-streamlit-0515230007.git
cd pds-streamlit-0515230007

# 2. install the packages (Python 3.11 or newer)
pip install -r requirements.txt

# 3. (optional) rebuild the modelling dataset from the raw files
python prepare_data.py

# 4. start the app
python -m streamlit run app.py
```

The app opens at http://localhost:8502.

## 8. References

- Li, H., Qu, H., Tan, X., You, L., Zhu, R., & Fan, W. (2025). UrbanEV: An Open Benchmark Dataset for Urban Electric
  Vehicle Charging Demand Prediction. *Scientific Data*, 12, 523. https://doi.org/10.1038/s41597-025-04874-4
- UrbanEV dataset (CC0 1.0), Intelligent Systems Lab: https://github.com/IntelligentSystemsLab/UrbanEV
- Streamlit documentation: https://docs.streamlit.io
- scikit-learn documentation (Pipeline, ColumnTransformer, OneHotEncoder, RandomForestClassifier): https://scikit-learn.org
- pandas documentation: https://pandas.pydata.org/docs
- seaborn documentation: https://seaborn.pydata.org
- Matplotlib documentation: https://matplotlib.org

## 9. AI Use Statement

I used ChatGPT (OpenAI) and Claude (Anthropic) as supporting tools during this project.

- What I did myself: I selected the topic and dataset,
  defined the classification problem, reviewed the project
  requirements, and ran and evaluated the application.

- Where AI helped: I used AI tools to understand Python
  and Streamlit functions, debug errors, review code,
  improve the application structure, and refine the
  explanations and documentation.

- How I checked the output: I ran the data preparation
  script and Streamlit application locally, compared
  model results with console outputs, checked the
  preprocessing pipeline for data leakage, and reviewed
  the code to understand the implemented methods.

All reported model results are based on actual
experiments. The test data and results were not
manipulated.