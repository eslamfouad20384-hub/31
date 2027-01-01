
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
)


# ==========================================
# CONFIGURATION
# ==========================================

TARGET_DEFAULT = "EGX30"

EXTERNAL_YIELD_COLUMNS = [
    "US 10Y Yield",
]

CORRELATION_WINDOWS = [20, 60, 120]


# ==========================================
# DATA NORMALIZATION
# ==========================================

def normalize_prices(prices):

    if prices is None:
        raise ValueError("جدول الأسعار غير موجود.")

    if not isinstance(prices, pd.DataFrame):
        raise ValueError("بيانات الأسعار يجب أن تكون DataFrame.")

    if prices.empty:
        raise ValueError("جدول الأسعار فارغ.")

    prices = prices.copy()

    prices.index = pd.to_datetime(
        prices.index,
        errors="coerce"
    )

    if prices.index.tz is not None:
        prices.index = prices.index.tz_localize(None)

    prices = prices[
        ~prices.index.isna()
    ]

    prices.index = prices.index.normalize()

    prices = prices[
        ~prices.index.duplicated(keep="last")
    ]

    prices = prices.sort_index()

    for col in prices.columns:

        prices[col] = pd.to_numeric(
            prices[col],
            errors="coerce"
        )

    prices = prices.replace(
        [np.inf, -np.inf],
        np.nan
    )

    return prices


# ==========================================
# EXTERNAL MARKET CHANGES
# ==========================================

def calculate_external_changes(prices):

    changes = pd.DataFrame(
        index=prices.index
    )

    for col in prices.columns:

        if col in EXTERNAL_YIELD_COLUMNS:

            # US 10Y: absolute yield change
            # وليس نسبة مئوية
            changes[col] = prices[col].diff()

        else:

            # Other markets: percentage return
            changes[col] = prices[col].pct_change(
                fill_method=None
            )

    changes = changes.replace(
        [np.inf, -np.inf],
        np.nan
    )

    return changes


# ==========================================
# ALIGN EXTERNAL DATA WITH EGX SESSIONS
# ==========================================

def align_external_features(
    prices,
    egx_index,
    target_name="EGX30"
):

    external_columns = [
        col for col in prices.columns
        if col != target_name
    ]

    if not external_columns:
        return pd.DataFrame(index=egx_index)

    external_prices = prices[external_columns].copy()

    # Calculate changes on original market dates first
    external_changes = calculate_external_changes(
        external_prices
    )

    # Align each external market to EGX dates.
    # Forward fill uses the last available observation,
    # never a future observation.
    aligned = external_changes.reindex(
        egx_index,
        method="ffill"
    )

    # Conservative timing:
    # Use the previous EGX session's available
    # external-market change.
    aligned = aligned.shift(1)

    aligned = aligned.replace(
        [np.inf, -np.inf],
        np.nan
    )

    return aligned


# ==========================================
# PREPARE FEATURES
# ==========================================

def prepare_features(prices, target_name="EGX30"):

    prices = normalize_prices(prices)

    if target_name not in prices.columns:

        raise ValueError(
            f"عمود {target_name} غير موجود. "
            f"الأعمدة المتاحة: {list(prices.columns)}"
        )

    # Keep valid EGX sessions
    prices = prices.dropna(
        subset=[target_name]
    )

    prices = prices[
        prices[target_name] > 0
    ]

    if len(prices) < 30:

        raise ValueError(
            f"بيانات EGX30 غير كافية: "
            f"{len(prices)} صف فقط."
        )

    # --------------------------------------
    # EGX FEATURES
    # --------------------------------------

    egx_returns = prices[target_name].pct_change(
        fill_method=None
    )

    features = pd.DataFrame(
        index=prices.index
    )

    features["EGX_Return_1D"] = egx_returns

    features["EGX_Return_5D"] = (
        prices[target_name].pct_change(
            periods=5,
            fill_method=None
        )
    )

    features["EGX_Volatility_20D"] = (
        egx_returns.rolling(
            window=20,
            min_periods=20
        ).std()
    )

    # --------------------------------------
    # EXTERNAL MARKET FEATURES
    # --------------------------------------

    external_features = align_external_features(
        prices,
        prices.index,
        target_name
    )

    for col in external_features.columns:

        features[col] = external_features[col]

    # --------------------------------------
    # TARGET: NEXT EGX SESSION
    # --------------------------------------

    next_return = egx_returns.shift(-1)

    target = pd.Series(
        np.where(
            next_return.notna(),
            (next_return > 0).astype(float),
            np.nan
        ),
        index=prices.index,
        name="Target"
    )

    dataset = features.copy()

    dataset["Target"] = target

    # --------------------------------------
    # CLEAN FEATURES
    # --------------------------------------

    dataset = dataset.replace(
        [np.inf, -np.inf],
        np.nan
    )

    egx_feature_columns = [
        "EGX_Return_1D",
        "EGX_Return_5D",
        "EGX_Volatility_20D",
    ]

    # EGX technical features must be available
    dataset = dataset.dropna(
        subset=egx_feature_columns,
        how="any"
    )

    # Remove external features that are completely empty
    feature_columns = [
        col for col in dataset.columns
        if col != "Target"
    ]

    empty_columns = [
        col for col in feature_columns
        if dataset[col].notna().sum() == 0
    ]

    if empty_columns:
        dataset = dataset.drop(
            columns=empty_columns
        )

    if dataset.empty:
        raise ValueError(
            "لم يتم إنشاء بيانات صالحة للنموذج."
        )

    return dataset


# ==========================================
# MODEL
# ==========================================

def build_model():

    return Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="median"
            )
        ),

        (
            "scaler",
            StandardScaler()
        ),

        (
            "classifier",
            LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=42
            )
        ),
    ])


# ==========================================
# FEATURE SELECTION FOR TRAINING
# ==========================================

def get_usable_features(train, dataset):

    feature_columns = [
        col for col in dataset.columns
        if col != "Target"
    ]

    # Remove columns that are completely missing
    # in the current training window.
    usable = [
        col for col in feature_columns
        if train[col].notna().any()
    ]

    if not usable:
        raise ValueError(
            "لا توجد مؤشرات صالحة للتدريب."
        )

    return usable


# ==========================================
# WALK FORWARD TEST
# ==========================================

def walk_forward_test(dataset, min_train=120):

    if dataset is None or dataset.empty:
        return pd.DataFrame(), {}

    data = dataset.copy().sort_index()

    if "Target" not in data.columns:
        raise ValueError(
            "عمود Target غير موجود."
        )

    if min_train < 30:
        raise ValueError(
            "عدد جلسات التدريب يجب ألا يقل عن 30."
        )

    predictions = []
    actual = []
    probabilities = []
    dates = []

    # Each test row is predicted using only
    # previous EGX sessions and known labels.
    for i in range(int(min_train), len(data)):

        current_target = data["Target"].iloc[i]

        # Do not test unknown future outcomes
        if pd.isna(current_target):
            continue

        train = data.iloc[:i].dropna(
            subset=["Target"]
        )

        if len(train) < int(min_train):
            continue

        y_train = train["Target"].astype(int)

        if y_train.nunique() < 2:
            continue

        try:

            feature_cols = get_usable_features(
                train,
                data
            )

            X_train = train[feature_cols]

            X_test = data[feature_cols].iloc[[i]]

            y_test = int(current_target)

            model = build_model()

            model.fit(
                X_train,
                y_train
            )

            probability = float(
                model.predict_proba(X_test)[0, 1]
            )

            prediction = int(
                probability >= 0.5
            )

            predictions.append(prediction)

            actual.append(y_test)

            probabilities.append(probability)

            dates.append(data.index[i])

        except Exception:
            # Skip an invalid test window rather than
            # stopping the complete historical test.
            continue

    if not actual:
        return pd.DataFrame(), {}

    results = pd.DataFrame({

        "Date": dates,

        "Actual": actual,

        "Prediction": predictions,

        "Probability_Up": probabilities,

    })

    metrics = {

        "Accuracy": accuracy_score(
            actual,
            predictions
        ),

        "Balanced Accuracy": balanced_accuracy_score(
            actual,
            predictions
        ),

        "Brier Score": brier_score_loss(
            actual,
            probabilities
        ),

        "Samples": len(actual),

    }

    return results, metrics


# ==========================================
# LATEST SIGNAL
# ==========================================

def latest_signal(dataset, min_train=120):

    if dataset is None or dataset.empty:
        return None

    data = dataset.copy().sort_index()

    if "Target" not in data.columns:
        return None

    if len(data) < 2:
        return None

    # Last available EGX session is the prediction row
    latest = data.iloc[[-1]]

    # Only previous rows with known outcomes enter training
    train = data.iloc[:-1].dropna(
        subset=["Target"]
    )

    if len(train) < int(min_train):
        return None

    y_train = train["Target"].astype(int)

    if y_train.nunique() < 2:
        return None

    try:

        feature_cols = get_usable_features(
            train,
            data
        )

        X_train = train[feature_cols]

        X_latest = latest[feature_cols]

        model = build_model()

        model.fit(
            X_train,
            y_train
        )

        probability = float(
            model.predict_proba(X_latest)[0, 1]
        )

    except Exception:
        return None

    if probability >= 0.55:
        signal = "إيجابي"

    elif probability <= 0.45:
        signal = "سلبي"

    else:
        signal = "محايد"

    return {

        "probability_up": probability,

        "probability_down": 1.0 - probability,

        "signal": signal,

    }


# ==========================================
# CORRELATIONS
# ==========================================

def calculate_correlations(
    prices,
    target_name="EGX30"
):

    prices = normalize_prices(prices)

    if target_name not in prices.columns:
        return pd.DataFrame()

    egx = prices[target_name].dropna()

    if len(egx) < 2:
        return pd.DataFrame()

    egx_returns = egx.pct_change(
        fill_method=None
    )

    external_columns = [
        col for col in prices.columns
        if col != target_name
    ]

    if not external_columns:
        return pd.DataFrame()

    external_prices = prices[external_columns]

    external_changes = calculate_external_changes(
        external_prices
    )

    # Align external changes with EGX sessions
    aligned_external = external_changes.reindex(
        egx.index,
        method="ffill"
    )

    # Conservative one-EGX-session lag
    aligned_external = aligned_external.shift(1)

    output = {}

    for window in CORRELATION_WINDOWS:

        correlations = {}

        for col in aligned_external.columns:

            pair = pd.concat(
                [
                    egx_returns.rename("EGX"),
                    aligned_external[col].rename("External")
                ],
                axis=1
            ).dropna()

            if len(pair) < window:

                correlations[col] = np.nan

            else:

                correlations[col] = (
                    pair["EGX"]
                    .tail(window)
                    .corr(
                        pair["External"].tail(window)
                    )
                )

        output[window] = pd.Series(
            correlations
        )

    result = pd.DataFrame(output)

    result = result.replace(
        [np.inf, -np.inf],
        np.nan
    )

    return result
