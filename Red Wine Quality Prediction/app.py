"""
🍷 Red Wine Quality Predictor — Streamlit Web App

Interactive web interface for predicting wine quality.
All graphs and numbers update live when slider values change.

Run:  streamlit run app.py
"""

import os
import numpy as np
import pandas as pd
import streamlit as st
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# ── Page Config ──────────────────────────────────────────────────────
st.set_page_config(
    page_title="🍷 Wine Quality Predictor",
    page_icon="🍷",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Paths ────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(__file__) or "."
MODELS_DIR = os.path.join(BASE_DIR, "saved_models")
DATA_PATH = os.path.join(BASE_DIR, "wine.csv")

# ── Load Models ──────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    classifier = joblib.load(os.path.join(MODELS_DIR, "best_classifier.joblib"))
    regressor = joblib.load(os.path.join(MODELS_DIR, "best_regressor.joblib"))
    scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.joblib"))
    features = joblib.load(os.path.join(MODELS_DIR, "feature_names.joblib"))
    return classifier, regressor, scaler, features

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

try:
    classifier, regressor, scaler, feature_names = load_models()
    wine_df = load_data()
    models_loaded = True
except FileNotFoundError:
    models_loaded = False

# ── Custom CSS ───────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem; font-weight: 700;
        background: linear-gradient(135deg, #8B0000 0%, #C41E3A 100%);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        text-align: center; padding: 0.5rem 0;
    }
    .sub-header { text-align: center; color: #666; font-size: 1.1rem; margin-bottom: 2rem; }
    .quality-badge-good {
        background: linear-gradient(135deg, #2E8B57, #3CB371); color: white;
        padding: 0.5rem 2rem; border-radius: 25px; font-size: 1.3rem;
        font-weight: 700; display: inline-block;
    }
    .quality-badge-bad {
        background: linear-gradient(135deg, #8B0000, #C41E3A); color: white;
        padding: 0.5rem 2rem; border-radius: 25px; font-size: 1.3rem;
        font-weight: 700; display: inline-block;
    }
    div[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
    }
    div[data-testid="stSidebar"] * { color: #e0e0e0 !important; }
</style>
""", unsafe_allow_html=True)

# ── Header ───────────────────────────────────────────────────────────
st.markdown('<h1 class="main-header">🍷 Red Wine Quality Predictor</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Move any slider to see ALL graphs and numbers update instantly</p>', unsafe_allow_html=True)

if not models_loaded:
    st.error("⚠️ Models not found! Run `python wine_quality_analysis.py` first.")
    st.stop()

# ── Sidebar — Feature Inputs ────────────────────────────────────────
st.sidebar.markdown("## 🧪 Wine Properties")
st.sidebar.markdown("Adjust sliders — all charts update live:")
st.sidebar.markdown("---")

original_features = [
    "fixed acidity", "volatile acidity", "citric acid", "residual sugar",
    "chlorides", "free sulfur dioxide", "total sulfur dioxide", "density",
    "pH", "sulphates", "alcohol",
]

inputs = {}
for feat in original_features:
    col = wine_df[feat]
    min_val, max_val, mean_val = float(col.min()), float(col.max()), float(col.mean())
    range_val = max_val - min_val
    step = 0.001 if range_val < 1 else (0.01 if range_val < 10 else 0.5)
    fmt = "%.3f" if step < 0.01 else ("%.2f" if step < 1 else "%.1f")
    inputs[feat] = st.sidebar.slider(feat.title(), min_val, max_val, mean_val, step, format=fmt)

# Engineered features
inputs["acidity_ratio"] = inputs["fixed acidity"] / (inputs["volatile acidity"] + 1e-6)
inputs["sulfur_ratio"] = inputs["free sulfur dioxide"] / (inputs["total sulfur dioxide"] + 1e-6)
inputs["alcohol_sulphates"] = inputs["alcohol"] * inputs["sulphates"]
inputs["acid_balance"] = inputs["citric acid"] - inputs["volatile acidity"]

# ── Prediction ───────────────────────────────────────────────────────
input_df = pd.DataFrame([inputs])[feature_names]
cls_pred = classifier.predict(input_df)[0]
cls_proba = classifier.predict_proba(input_df)[0]
reg_pred = regressor.predict(input_df)[0]
score = round(float(reg_pred), 2)

# ═══════════════════════════════════════════════════════════════════
# SECTION 1: PREDICTION RESULTS (3 columns)
# ═══════════════════════════════════════════════════════════════════
col1, col2, col3 = st.columns([1.2, 1, 1])

with col1:
    st.markdown("### 🏷️ Classification")
    label = "Premium Quality" if cls_pred == 1 else "Standard Quality"
    badge = "quality-badge-good" if cls_pred == 1 else "quality-badge-bad"
    st.markdown(f'<div class="{badge}">{label}</div>', unsafe_allow_html=True)
    st.markdown("")
    st.metric("Confidence", f"{max(cls_proba)*100:.1f}%")
    st.progress(float(cls_proba[1]), text=f"Good: {cls_proba[1]*100:.1f}%")
    st.progress(float(cls_proba[0]), text=f"Bad: {cls_proba[0]*100:.1f}%")

with col2:
    st.markdown("### 📈 Quality Score")
    st.markdown(f"<h1 style='text-align:center; color:#8B0000; font-size:3.5rem;'>{score}</h1>",
                unsafe_allow_html=True)
    st.caption("Continuous 0–10 scale")

    # Quality tier
    if score >= 7:
        tier, tier_color = "🟢 High (7-8)", "#2E8B57"
    elif score >= 5:
        tier, tier_color = "🟡 Medium (5-6)", "#DAA520"
    else:
        tier, tier_color = "🔴 Low (3-4)", "#C41E3A"
    st.markdown(f"<p style='text-align:center; font-size:1.2rem; color:{tier_color}; "
                f"font-weight:700;'>{tier}</p>", unsafe_allow_html=True)

with col3:
    st.markdown("### 📊 Score Gauge")
    fig, ax = plt.subplots(figsize=(4, 3.5))
    bars = range(3, 9)
    colors_gauge = ['#C41E3A' if i <= reg_pred else '#E8E8E8' for i in bars]
    ax.barh(list(bars), [1]*len(list(bars)), color=colors_gauge, height=0.6, edgecolor="white")
    ax.set_yticks(list(bars))
    ax.axhline(y=reg_pred, color="#8B0000", linewidth=2.5, linestyle="--",
               label=f"Predicted: {score}")
    ax.set_xlim(0, 1); ax.set_xticks([])
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title("Quality Scale", fontweight="bold")
    for s in ['top', 'right', 'bottom']:
        ax.spines[s].set_visible(False)
    st.pyplot(fig, use_container_width=True)
    plt.close()

st.markdown("---")

# ═══════════════════════════════════════════════════════════════════
# SECTION 2: RADAR CHART — Your Wine vs Good/Bad Averages
# ═══════════════════════════════════════════════════════════════════
st.markdown("### 🕸️ Radar Chart — Your Wine vs Good / Bad Wine Averages")

good_wines = wine_df[wine_df["quality"] >= 7][original_features]
bad_wines = wine_df[wine_df["quality"] < 7][original_features]

# Normalize to 0-1 for radar
mins = wine_df[original_features].min()
maxs = wine_df[original_features].max()
ranges = maxs - mins
ranges = ranges.replace(0, 1)

user_norm = [(inputs[f] - mins[f]) / ranges[f] for f in original_features]
good_norm = [(good_wines[f].mean() - mins[f]) / ranges[f] for f in original_features]
bad_norm = [(bad_wines[f].mean() - mins[f]) / ranges[f] for f in original_features]

# Close the radar polygon
labels = [f.replace(" ", "\n").title() for f in original_features]
angles = np.linspace(0, 2 * np.pi, len(original_features), endpoint=False).tolist()
user_norm += user_norm[:1]
good_norm += good_norm[:1]
bad_norm += bad_norm[:1]
angles += angles[:1]

fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
ax.fill(angles, good_norm, alpha=0.1, color="#2E8B57")
ax.plot(angles, good_norm, "o-", color="#2E8B57", linewidth=2, markersize=4,
        label="Good wines avg (≥7)")
ax.fill(angles, bad_norm, alpha=0.1, color="#C41E3A")
ax.plot(angles, bad_norm, "o-", color="#C41E3A", linewidth=2, markersize=4,
        label="Bad wines avg (<7)")
ax.plot(angles, user_norm, "o-", color="#DAA520", linewidth=3, markersize=7,
        label="⭐ Your Wine", zorder=5)
ax.fill(angles, user_norm, alpha=0.15, color="#DAA520")

ax.set_xticks(angles[:-1])
ax.set_xticklabels(labels, size=8)
ax.set_title("Feature Comparison Radar", fontweight="bold", fontsize=13, pad=20)
ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=9)
st.pyplot(fig, use_container_width=True)
plt.close()

st.markdown("---")

# ═══════════════════════════════════════════════════════════════════
# SECTION 3: WHERE DOES YOUR WINE FALL? (Distribution histograms)
# ═══════════════════════════════════════════════════════════════════
st.markdown("### 📊 Where Does Your Wine Fall? — Feature Distributions")
st.caption("Red dashed line = your wine's value against all wines in the dataset")

fig, axes = plt.subplots(3, 4, figsize=(18, 10))
axes_flat = axes.flatten()

for idx, feat in enumerate(original_features):
    ax = axes_flat[idx]
    ax.hist(wine_df[feat], bins=30, color="#C41E3A", alpha=0.5, edgecolor="white",
            linewidth=0.5, density=True, label="All Wines")
    wine_df[feat].plot.kde(ax=ax, color="#8B0000", linewidth=2)
    # Your wine's value — vertical line
    ax.axvline(x=inputs[feat], color="#DAA520", linewidth=2.5, linestyle="--",
               label=f"Yours: {inputs[feat]:.2f}")
    ax.set_title(feat.title(), fontsize=10, fontweight="bold")
    ax.set_ylabel("")
    ax.legend(fontsize=7, loc="upper right")
    ax.tick_params(labelsize=8)

axes_flat[-1].set_visible(False)
fig.suptitle("Your Wine Position in Dataset Distributions",
             fontsize=14, fontweight="bold", y=1.01)
plt.tight_layout()
st.pyplot(fig, use_container_width=True)
plt.close()

st.markdown("---")

# ═══════════════════════════════════════════════════════════════════
# SECTION 4: SHAP EXPLANATION
# ═══════════════════════════════════════════════════════════════════
st.markdown("### 🔬 SHAP Explanation — Why This Prediction?")
st.caption("Shows how each feature pushes the prediction toward Good (→) or Bad (←)")

try:
    import shap
    explainer = shap.TreeExplainer(classifier)
    shap_values_raw = explainer.shap_values(input_df)

    # Handle SHAP version differences
    if isinstance(shap_values_raw, list):
        sv = shap_values_raw[1]
    elif isinstance(shap_values_raw, np.ndarray) and shap_values_raw.ndim == 3:
        sv = shap_values_raw[:, :, 1]
    else:
        sv = shap_values_raw

    shap_series = pd.Series(sv[0], index=feature_names).sort_values(key=abs, ascending=True)

    fig, ax = plt.subplots(figsize=(10, 7))
    colors = ['#2E8B57' if v > 0 else '#C41E3A' for v in shap_series.values]
    shap_series.plot(kind="barh", ax=ax, color=colors, edgecolor="white")
    ax.set_title("Feature Contributions to Prediction", fontweight="bold", fontsize=13)
    ax.set_xlabel("SHAP Value (→ Good | ← Bad)")
    ax.axvline(x=0, color="black", linewidth=0.8)

    # Add value labels
    for i, (val, name) in enumerate(zip(shap_series.values, shap_series.index)):
        ax.text(val + (0.002 if val >= 0 else -0.002), i, f"{val:.3f}",
                va="center", ha="left" if val >= 0 else "right", fontsize=8)

    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close()

    # Top 3 influencing features
    top3 = shap_series.abs().nlargest(3)
    cols = st.columns(3)
    for c, (feat, _) in zip(cols, top3.items()):
        val = shap_series[feat]
        direction = "🟢 → Good" if val > 0 else "🔴 → Bad"
        c.metric(feat.title(), f"{val:+.4f}", direction)

except Exception as e:
    st.warning(f"SHAP unavailable: {e}")

st.markdown("---")

# ═══════════════════════════════════════════════════════════════════
# SECTION 5: FEATURE COMPARISON TABLE
# ═══════════════════════════════════════════════════════════════════
st.markdown("### 📋 Your Wine vs Dataset")

compare_df = pd.DataFrame({
    "Feature": original_features,
    "Your Wine": [inputs[f] for f in original_features],
    "Dataset Mean": [wine_df[f].mean() for f in original_features],
    "Good Wine Avg": [good_wines[f].mean() for f in original_features],
    "Bad Wine Avg": [bad_wines[f].mean() for f in original_features],
    "Percentile": [
        f"{(wine_df[f] < inputs[f]).mean() * 100:.0f}th"
        for f in original_features
    ],
}).set_index("Feature")

st.dataframe(compare_df.round(4).style.format({
    "Your Wine": "{:.4f}", "Dataset Mean": "{:.4f}",
    "Good Wine Avg": "{:.4f}", "Bad Wine Avg": "{:.4f}",
}), use_container_width=True)

# ── Footer ───────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #888; font-size: 0.85rem;">
    🍷 Red Wine Quality Predictor | RF + SMOTE + SHAP |
    Dataset: UCI Wine Quality (1,599 samples) |
    All graphs update live when sliders change
</div>
""", unsafe_allow_html=True)
