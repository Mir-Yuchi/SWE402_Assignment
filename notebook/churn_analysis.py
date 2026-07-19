# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Customer Churn Prediction and Automated Retention
#
# **Course:** SWE402 Data Mining &middot; **Session:** 2026/04
# **Name:** Mirkamol Mirazimov &middot; **Student ID:** CYS2402181
#
# Telecom providers lose revenue every time a customer leaves, and keeping an
# existing customer is far cheaper than winning a new one. So being able to predict
# who is about to churn — and act on it early — has direct business value. In this
# notebook I prepare the Telco churn dataset, explore it, and train a model that
# flags at-risk customers. The saved model is later served through an API and driven
# by an automated retention workflow.

# %%
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

pd.set_option("display.max_columns", None)
sns.set_theme(style="whitegrid")
RANDOM_STATE = 42


# Resolve the project root so the notebook runs from any working directory.
def find_root(marker="data/telco_churn.csv"):
    for base in [Path.cwd(), *Path.cwd().parents]:
        if (base / marker).exists():
            return base
    return Path.cwd()


ROOT = find_root()
DATA = ROOT / "data" / "telco_churn.csv"

# %% [markdown]
# ## Task 2a — Data Preparation
#
# ### Dataset preview and summary

# %%
df = pd.read_csv(DATA)
print("rows, columns:", df.shape)
df.head()

# %%
df.info()

# %%
df.describe(include="all").T

# %% [markdown]
# ### Identifying data-quality issues
#
# `TotalCharges` loaded as text, which is odd for a money amount, so I look closer.

# %%
# TotalCharges is object-typed, so I check for blank entries hiding inside the strings.
blank = df["TotalCharges"].astype("string").str.strip() == ""
print("blank TotalCharges values:", int(blank.sum()))
df.loc[blank, ["customerID", "tenure", "TotalCharges", "Churn"]]

# %%
# Every blank belongs to a tenure-0 customer — brand new, so nothing has been billed yet.
print("all blanks are tenure 0:", bool((df.loc[blank, "tenure"] == 0).all()))
print("duplicate customer IDs:", int(df["customerID"].duplicated().sum()))
print("explicit missing cells:", int(df.isna().sum().sum()))
print("\nchurn balance:\n", df["Churn"].value_counts(normalize=True).round(3))

# %% [markdown]
# **What I found:**
#
# - `TotalCharges` is stored as text and has **11 blank values**, all belonging to
#   `tenure == 0` (brand-new) customers who have not been billed a total yet.
# - There are **no duplicate customer IDs** and **no explicitly missing cells**.
# - Churn runs at about **26.5%**, so the classes are moderately imbalanced — I keep
#   this in mind when I choose evaluation metrics and train the model.

# %% [markdown]
# ### Data cleaning and preprocessing

# %%
# Coerce TotalCharges to numeric; the 11 blanks turn into NaN.
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
# These are tenure-0 customers with no billing history, so 0 is the correct total.
df["TotalCharges"] = df["TotalCharges"].fillna(0.0)
# customerID is just an identifier with no predictive value, so I drop it.
df = df.drop(columns=["customerID"])
# Encode the target as an integer for modeling.
df["Churn"] = (df["Churn"] == "Yes").astype(int)

assert df["TotalCharges"].isna().sum() == 0
assert set(df["Churn"].unique()) == {0, 1}
print("cleaning complete — TotalCharges numeric, target encoded to 0/1")

# %% [markdown]
# ### Final prepared dataset

# %%
TARGET = "Churn"
NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
CATEGORICAL_COLS = [c for c in df.columns if c not in NUMERIC_COLS + [TARGET]]
print("numeric features:", NUMERIC_COLS)
print(f"categorical features ({len(CATEGORICAL_COLS)}):", CATEGORICAL_COLS)

# %%
print("final shape:", df.shape)
df.head()

# %% [markdown]
# ## Task 2b — Exploratory Data Analysis
#
# ### Target balance and numeric distributions

# %%
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
df["Churn"].map({0: "Stay", 1: "Churn"}).value_counts().plot.bar(
    ax=ax[0], title="Churn balance", rot=0, color=["#4c72b0", "#dd8452"]
)
for a, col in zip(ax[1:], ["tenure", "MonthlyCharges"]):
    sns.kdeplot(data=df, x=col, hue="Churn", common_norm=False, ax=a)
    a.set_title(f"{col} by churn")
plt.tight_layout()

# %% [markdown]
# Churners cluster among **short-tenure** customers and those on **higher monthly
# charges** — that is where the two curves separate most.

# %% [markdown]
# ### Churn rate across key categorical features

# %%
cats = ["Contract", "PaymentMethod", "TechSupport", "OnlineSecurity",
        "InternetService", "PaperlessBilling"]
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
for a, col in zip(axes.ravel(), cats):
    (df.groupby(col)["Churn"].mean().sort_values()
       .plot.barh(ax=a, title=f"Churn rate by {col}", color="#c44e52"))
    a.set_xlabel("churn rate")
plt.tight_layout()

# %% [markdown]
# The strongest signals are **month-to-month contracts**, **electronic-check
# payment**, **fiber-optic internet**, and having **no tech support or online
# security**. Long-term contracts and customers with support add-ons rarely leave.

# %% [markdown]
# ### Numeric feature correlations

# %%
plt.figure(figsize=(6, 5))
sns.heatmap(df[NUMERIC_COLS + ["Churn"]].corr(), annot=True, cmap="coolwarm", center=0)
plt.title("Numeric feature correlations")
plt.tight_layout()

# %% [markdown]
# `tenure` and `TotalCharges` move together (longer customers accumulate more spend),
# and `tenure` is negatively correlated with churn — the longer someone stays, the
# less likely they are to leave.

# %% [markdown]
# ### Customer segmentation with K-Means
#
# Beyond prediction, I use K-Means to group customers by tenure and spend. This gives
# the retention team a simple way to target the riskiest segment.

# %%
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

seg_feats = ["tenure", "MonthlyCharges", "TotalCharges"]
X_seg = StandardScaler().fit_transform(df[seg_feats])

ks = range(2, 8)
inertia, sil = [], []
for k in ks:
    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10).fit(X_seg)
    inertia.append(km.inertia_)
    sil.append(silhouette_score(X_seg, km.labels_))

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(list(ks), inertia, "o-"); ax[0].set(title="Elbow (inertia)", xlabel="k")
ax[1].plot(list(ks), sil, "o-"); ax[1].set(title="Silhouette score", xlabel="k")
plt.tight_layout()

# %%
# Silhouette peaks at a very coarse split, but two segments are not actionable for a
# retention team. Inertia flattens around k=4, so I use 4 segments — interpretable
# groups that are still well separated.
best_k = 4
print("silhouette by k:", dict(zip(ks, np.round(sil, 3))))
print("chosen k:", best_k)
df["segment"] = KMeans(n_clusters=best_k, random_state=RANDOM_STATE, n_init=10).fit_predict(X_seg)
seg_profile = df.groupby("segment").agg(
    customers=("Churn", "size"),
    avg_tenure=("tenure", "mean"),
    avg_monthly=("MonthlyCharges", "mean"),
    avg_total=("TotalCharges", "mean"),
    churn_rate=("Churn", "mean"),
).round(2)
seg_profile

# %%
# Flag the highest-churn segment as the retention target.
worst = int(seg_profile["churn_rate"].idxmax())
print("highest-churn segment:", worst)
seg_profile.loc[[worst]]

# %% [markdown]
# The highest-churn segment is made up of **short-tenure, higher-spend** customers —
# exactly the group the automated workflow should prioritise for a retention offer.
# This segment view complements the individual churn predictions from the model.

# %% [markdown]
# ## Task 2c — Predictive Model Development
#
# ### Preprocessing and train/test split

# %%
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    roc_auc_score, recall_score, classification_report, confusion_matrix,
    ConfusionMatrixDisplay, RocCurveDisplay, precision_recall_curve,
)

FEATURES = NUMERIC_COLS + CATEGORICAL_COLS
X = df[FEATURES]
y = df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

# Scale the numeric columns and one-hot encode the categoricals in one transformer,
# then reuse the exact same object when I save the model so training and serving match.
pre = ColumnTransformer([
    ("num", StandardScaler(), NUMERIC_COLS),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_COLS),
])
print("train:", X_train.shape, "| test:", X_test.shape)

# %% [markdown]
# ### Comparing candidate models
#
# I compare a Logistic Regression baseline with two tree ensembles. Because churn is
# the minority class and missing a churner is the costly mistake, I judge models mainly
# on **ROC-AUC** and **recall**, not raw accuracy.

# %%
candidates = {
    "logreg": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "random_forest": RandomForestClassifier(
        n_estimators=300, class_weight="balanced", random_state=RANDOM_STATE),
    "grad_boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
}
scores = {}
for name, clf in candidates.items():
    pipe = Pipeline([("pre", pre), ("clf", clf)]).fit(X_train, y_train)
    proba = pipe.predict_proba(X_test)[:, 1]
    scores[name] = {
        "roc_auc": roc_auc_score(y_test, proba),
        "recall@0.5": recall_score(y_test, (proba >= 0.5).astype(int)),
    }
pd.DataFrame(scores).T.round(3)

# %% [markdown]
# ### Training and evaluating the best model

# %%
best_name = max(scores, key=lambda n: scores[n]["roc_auc"])
print("best model by ROC-AUC:", best_name)
model = Pipeline([("pre", pre), ("clf", candidates[best_name])]).fit(X_train, y_train)
proba = model.predict_proba(X_test)[:, 1]

# Missing a churner is the costly error, so I set a business recall target of 75% and
# pick the highest threshold that still meets it — this keeps precision as high as
# possible while catching three out of four churners.
prec, rec, thr = precision_recall_curve(y_test, proba)
TARGET_RECALL = 0.75
meets = np.where(rec[:-1] >= TARGET_RECALL)[0]
THRESHOLD = round(float(thr[meets[-1]]), 3) if len(meets) else 0.5
pred = (proba >= THRESHOLD).astype(int)
print(f"chosen threshold: {THRESHOLD} (target recall {TARGET_RECALL})")
print(classification_report(y_test, pred, target_names=["Stay", "Churn"]))

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ConfusionMatrixDisplay(
    confusion_matrix(y_test, pred), display_labels=["Stay", "Churn"]
).plot(ax=ax[0], colorbar=False)
ax[0].set_title(f"Confusion matrix (threshold {THRESHOLD})")
RocCurveDisplay.from_predictions(y_test, proba, ax=ax[1])
ax[1].set_title(f"ROC curve (AUC = {roc_auc_score(y_test, proba):.3f})")
plt.tight_layout()

# %% [markdown]
# At this threshold the model catches about three in four churners at the cost of some
# false alarms — the right trade-off here, since a wasted retention offer is far cheaper
# than losing a customer we never flagged.

# %% [markdown]
# ### Top churn drivers

# %%
ohe = model.named_steps["pre"].named_transformers_["cat"]
feat_names = NUMERIC_COLS + list(ohe.get_feature_names_out(CATEGORICAL_COLS))
clf = model.named_steps["clf"]
importance = np.abs(clf.coef_[0]) if hasattr(clf, "coef_") else clf.feature_importances_
top = pd.Series(importance, index=feat_names).sort_values(ascending=False).head(12)
plt.figure(figsize=(8, 5))
top.sort_values().plot.barh(color="#4c72b0")
plt.title("Top 12 churn drivers")
plt.tight_layout()

# %% [markdown]
# The strongest drivers line up with the EDA — **contract type**, **tenure**, and
# **internet service** dominate, confirming that new month-to-month fibre customers are
# the highest-risk group.

# %% [markdown]
# ### Saving the model for deployment
#
# I refit the chosen model on the full dataset and save it together with the metadata
# the API needs (feature order, category levels, decision threshold, and top drivers).

# %%
import json
import joblib


def base_feature(name):
    # Map a one-hot column (e.g. "Contract_Month-to-month") back to its source feature.
    if name in NUMERIC_COLS:
        return name
    for c in CATEGORICAL_COLS:
        if name.startswith(c + "_"):
            return c
    return name


drivers = []
for f in top.index:
    b = base_feature(f)
    if b not in drivers:
        drivers.append(b)

final_model = Pipeline([("pre", pre), ("clf", candidates[best_name])]).fit(X, y)

MODEL_DIR = ROOT / "model"
MODEL_DIR.mkdir(exist_ok=True)
joblib.dump(final_model, MODEL_DIR / "churn_pipeline.joblib")

meta = {
    "feature_order": FEATURES,
    "categorical_levels": {c: sorted(df[c].dropna().unique().tolist()) for c in CATEGORICAL_COLS},
    "numeric_defaults": {c: float(df[c].median()) for c in NUMERIC_COLS},
    "top_drivers": drivers[:8],
    "decision_threshold": THRESHOLD,
    "model_name": best_name,
}
(MODEL_DIR / "feature_metadata.json").write_text(json.dumps(meta, indent=2))
print("saved churn_pipeline.joblib + feature_metadata.json")
print("top drivers:", meta["top_drivers"])
