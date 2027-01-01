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
        raise ValueError(
            "بيانات الأسعار يجب أن تكون DataFrame."
        )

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

    external_prices = prices[
        external_columns
    ].copy()

    # Align prices to EGX sessions first.
    # Forward fill only uses the latest available observation.
    aligned_prices = external_prices.reindex(
        egx_index,
        method="ffill"
    )

    changes = pd.DataFrame(
        index=egx_index
    )

    for col in aligned_prices.columns:

        if col in EXTERNAL_YIELD_COLUMNS:

            changes[col] = aligned_prices[col].diff()

        else:

            changes[col] = aligned_prices[col].pct_change(
                fill_method=None
            )

    # Conservative one-EGX-session lag
    changes = changes.shift(1)

    changes = changes.replace(
        [np.inf, -np.inf],
        np.nan
    )

    return changes


# ==========================================
# PREPARE FEATURES
# ==========================================

def prepare_features(
    prices,
    target_name="EGX30"
):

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
    # EXTERNAL FEATURES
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
# FEATURE SELECTION
# ==========================================

def get_usable_features(
    train,
    dataset
):

    feature_columns = [
        col for col in dataset.columns
        if col != "Target"
    ]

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

def walk_forward_test(
    dataset,
    min_train=120
):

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

    for i in range(int(min_train), len(data)):

        current_target = data["Target"].iloc[i]

        # Do not test unknown outcomes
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

            X_test = data[
                feature_cols
            ].iloc[[i]]

            y_test = int(current_target)

            model = build_model()

            model.fit(
                X_train,
                y_train
            )

            probability = float(
                model.predict_proba(
                    X_test
                )[0, 1]
            )

            prediction = int(
                probability >= 0.5
            )

            predictions.append(prediction)
            actual.append(y_test)
            probabilities.append(probability)
            dates.append(data.index[i])

        except Exception:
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

def latest_signal(
    dataset,
    min_train=120
):

    if dataset is None or dataset.empty:
        return None

    data = dataset.copy().sort_index()

    if "Target" not in data.columns:
        return None

    if len(data) < 2:
        return None

    # Last row is prediction row
    latest = data.iloc[[-1]]

    # Previous rows with known outcomes only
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
            model.predict_proba(
                X_latest
            )[0, 1]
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
    target_name="EGX30",
    return_samples=False
):
    """
    حساب ارتباط Pearson بين عوائد EGX30 وتغيرات الأسواق الخارجية.

    الوضع الافتراضي:
        يرجع DataFrame الارتباطات فقط، للتوافق مع الاستدعاءات القديمة.

    عند return_samples=True:
        يرجع:
        (correlations, sample_counts)

    sample_counts يحتوي على عدد أزواج المشاهدات الفعلية
    المستخدمة في حساب كل ارتباط.
    """

    prices = normalize_prices(prices)

    if target_name not in prices.columns:

        empty = pd.DataFrame()

        if return_samples:
            return empty, empty.copy()

        return empty

    prices = prices.dropna(
        subset=[target_name]
    )

    if len(prices) < 30:

        empty = pd.DataFrame()

        if return_samples:
            return empty, empty.copy()

        return empty

    egx = prices[target_name]

    egx_returns = egx.pct_change(
        fill_method=None
    )

    external_features = align_external_features(
        prices,
        egx.index,
        target_name
    )

    if external_features.empty:

        empty = pd.DataFrame()

        if return_samples:
            return empty, empty.copy()

        return empty

    correlations = {}
    sample_counts = {}

    for window in CORRELATION_WINDOWS:

        correlations[window] = {}
        sample_counts[window] = {}

        for col in external_features.columns:

            pair = pd.concat(
                [
                    egx_returns.rename("EGX"),

                    external_features[col].rename(
                        "External"
                    )
                ],
                axis=1
            )

            # Use the latest requested number of EGX sessions
            pair = pair.tail(window).dropna()

            count = len(pair)

            sample_counts[window][col] = count

            minimum = max(
                10,
                int(np.ceil(window * 0.60))
            )

            if count < minimum:

                correlations[window][col] = np.nan
                continue

            if (
                pair["EGX"].nunique() < 2
                or pair["External"].nunique() < 2
            ):

                correlations[window][col] = np.nan
                continue

            value = pair["EGX"].corr(
                pair["External"],
                method="pearson"
            )

            correlations[window][col] = value

    correlation_result = pd.DataFrame(
        correlations
    )

    correlation_result = correlation_result.replace(
        [np.inf, -np.inf],
        np.nan
    )

    sample_result = pd.DataFrame(
        sample_counts
    )

    sample_result = sample_result.fillna(0).astype(int)

    # Keep backward compatibility with old callers.
    correlation_result.attrs["sample_counts"] = sample_result

    if return_samples:

        return correlation_result, sample_result

    return correlation_result
