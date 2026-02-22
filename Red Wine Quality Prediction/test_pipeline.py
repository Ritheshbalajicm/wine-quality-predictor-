"""
Unit Tests for the Wine Quality Analysis Pipeline.

Run:  pytest test_pipeline.py -v
"""

import os
import pytest
import numpy as np
import pandas as pd
import joblib

BASE_DIR = os.path.dirname(__file__) or "."
DATA_PATH = os.path.join(BASE_DIR, "wine.csv")
MODELS_DIR = os.path.join(BASE_DIR, "saved_models")


# ── Data Tests ───────────────────────────────────────────────────────

class TestDataLoading:
    """Tests for data loading and integrity."""

    def test_csv_exists(self):
        assert os.path.exists(DATA_PATH), f"Dataset not found at {DATA_PATH}"

    def test_data_shape(self):
        df = pd.read_csv(DATA_PATH)
        assert df.shape[0] == 1599, f"Expected 1599 rows, got {df.shape[0]}"
        assert df.shape[1] == 12, f"Expected 12 columns, got {df.shape[1]}"

    def test_no_missing_values(self):
        df = pd.read_csv(DATA_PATH)
        assert df.isnull().sum().sum() == 0, "Dataset contains missing values"

    def test_quality_range(self):
        df = pd.read_csv(DATA_PATH)
        assert df["quality"].min() >= 0, "Quality score below 0"
        assert df["quality"].max() <= 10, "Quality score above 10"

    def test_column_names(self):
        df = pd.read_csv(DATA_PATH)
        expected = [
            "fixed acidity", "volatile acidity", "citric acid", "residual sugar",
            "chlorides", "free sulfur dioxide", "total sulfur dioxide", "density",
            "pH", "sulphates", "alcohol", "quality",
        ]
        assert list(df.columns) == expected, f"Unexpected columns: {list(df.columns)}"


# ── Feature Engineering Tests ────────────────────────────────────────

class TestFeatureEngineering:
    """Tests for engineered features."""

    @pytest.fixture
    def wine_data(self):
        return pd.read_csv(DATA_PATH)

    def test_acidity_ratio(self, wine_data):
        result = wine_data["fixed acidity"] / (wine_data["volatile acidity"] + 1e-6)
        assert not result.isnull().any(), "acidity_ratio contains NaN"
        assert (result > 0).all(), "acidity_ratio should be positive"

    def test_sulfur_ratio(self, wine_data):
        result = wine_data["free sulfur dioxide"] / (wine_data["total sulfur dioxide"] + 1e-6)
        assert not result.isnull().any(), "sulfur_ratio contains NaN"
        assert (result >= 0).all(), "sulfur_ratio should be non-negative"
        assert (result <= 1.01).all(), "sulfur_ratio should be ≤ 1"

    def test_alcohol_sulphates(self, wine_data):
        result = wine_data["alcohol"] * wine_data["sulphates"]
        assert not result.isnull().any(), "alcohol_sulphates contains NaN"
        assert (result > 0).all(), "alcohol_sulphates should be positive"

    def test_acid_balance(self, wine_data):
        result = wine_data["citric acid"] - wine_data["volatile acidity"]
        assert not result.isnull().any(), "acid_balance contains NaN"


# ── Outlier Capping Tests ────────────────────────────────────────────

class TestOutlierCapping:
    """Tests for IQR-based outlier capping."""

    def test_iqr_capping(self):
        data = pd.DataFrame({"x": [1, 2, 3, 4, 5, 100]})
        q1 = data["x"].quantile(0.25)
        q3 = data["x"].quantile(0.75)
        iqr = q3 - q1
        upper = q3 + 1.5 * iqr
        capped = data["x"].clip(q1 - 1.5 * iqr, upper)
        assert capped.max() <= upper, "Outlier not capped correctly"

    def test_no_nan_after_capping(self):
        df = pd.read_csv(DATA_PATH)
        for col in df.select_dtypes(include=[np.number]).columns:
            q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
            iqr = q3 - q1
            capped = df[col].clip(q1 - 1.5 * iqr, q3 + 1.5 * iqr)
            assert not capped.isnull().any(), f"NaN after capping {col}"


# ── Model Tests ──────────────────────────────────────────────────────

class TestSavedModels:
    """Tests for saved model loading and inference."""

    @pytest.fixture
    def sample_input(self):
        df = pd.read_csv(DATA_PATH)
        X = df.drop("quality", axis=1)
        # Add engineered features
        X["acidity_ratio"] = X["fixed acidity"] / (X["volatile acidity"] + 1e-6)
        X["sulfur_ratio"] = X["free sulfur dioxide"] / (X["total sulfur dioxide"] + 1e-6)
        X["alcohol_sulphates"] = X["alcohol"] * X["sulphates"]
        X["acid_balance"] = X["citric acid"] - X["volatile acidity"]
        return X.iloc[:5]

    def test_models_directory_exists(self):
        assert os.path.exists(MODELS_DIR), (
            f"Models directory not found. Run wine_quality_analysis.py first."
        )

    def test_classifier_exists(self):
        path = os.path.join(MODELS_DIR, "best_classifier.joblib")
        assert os.path.exists(path), "best_classifier.joblib not found"

    def test_regressor_exists(self):
        path = os.path.join(MODELS_DIR, "best_regressor.joblib")
        assert os.path.exists(path), "best_regressor.joblib not found"

    def test_scaler_exists(self):
        path = os.path.join(MODELS_DIR, "scaler.joblib")
        assert os.path.exists(path), "scaler.joblib not found"

    def test_feature_names_exists(self):
        path = os.path.join(MODELS_DIR, "feature_names.joblib")
        assert os.path.exists(path), "feature_names.joblib not found"

    def test_classifier_predicts(self, sample_input):
        model = joblib.load(os.path.join(MODELS_DIR, "best_classifier.joblib"))
        features = joblib.load(os.path.join(MODELS_DIR, "feature_names.joblib"))
        preds = model.predict(sample_input[features])
        assert len(preds) == 5, f"Expected 5 predictions, got {len(preds)}"
        assert set(preds).issubset({0, 1}), f"Unexpected labels: {set(preds)}"

    def test_regressor_predicts(self, sample_input):
        model = joblib.load(os.path.join(MODELS_DIR, "best_regressor.joblib"))
        features = joblib.load(os.path.join(MODELS_DIR, "feature_names.joblib"))
        preds = model.predict(sample_input[features])
        assert len(preds) == 5
        assert all(0 <= p <= 10 for p in preds), f"Predictions out of range: {preds}"

    def test_scaler_transforms(self, sample_input):
        scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.joblib"))
        features = joblib.load(os.path.join(MODELS_DIR, "feature_names.joblib"))
        scaled = scaler.transform(sample_input[features])
        assert scaled.shape == (5, len(features))
        # Scaled data should have roughly zero mean (not exact due to small sample)
        assert not np.isnan(scaled).any(), "Scaled data contains NaN"

    def test_prediction_pipeline(self, sample_input):
        """End-to-end: load → scale → predict."""
        clf = joblib.load(os.path.join(MODELS_DIR, "best_classifier.joblib"))
        reg = joblib.load(os.path.join(MODELS_DIR, "best_regressor.joblib"))
        features = joblib.load(os.path.join(MODELS_DIR, "feature_names.joblib"))

        X = sample_input[features]
        cls_preds = clf.predict(X)
        reg_preds = reg.predict(X)

        assert cls_preds.shape == (5,)
        assert reg_preds.shape == (5,)


# ── Output Tests ─────────────────────────────────────────────────────

class TestOutputs:
    """Tests for generated output files."""

    def test_outputs_directory_exists(self):
        output_dir = os.path.join(BASE_DIR, "outputs")
        assert os.path.exists(output_dir), "outputs/ directory not found"

    def test_minimum_plots_generated(self):
        output_dir = os.path.join(BASE_DIR, "outputs")
        if not os.path.exists(output_dir):
            pytest.skip("outputs/ not found — run analysis first")
        pngs = [f for f in os.listdir(output_dir) if f.endswith(".png")]
        assert len(pngs) >= 12, f"Expected ≥12 plots, found {len(pngs)}"

    def test_key_plots_exist(self):
        output_dir = os.path.join(BASE_DIR, "outputs")
        if not os.path.exists(output_dir):
            pytest.skip("outputs/ not found")
        expected = [
            "01_quality_distribution.png",
            "03_correlation_heatmap.png",
            "10_roc_curves.png",
            "11_model_comparison_chart.png",
        ]
        for fname in expected:
            assert os.path.exists(os.path.join(output_dir, fname)), f"Missing: {fname}"
