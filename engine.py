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


def prepare_features(prices, target_name="EGX30"):
    if target_name not in prices.columns:
        raise ValueError("بيانات EGX30 غير موجودة.")

    prices = prices.copy().sort_index()
    returns = prices.pct_change(fill_method=None)

    features = pd.DataFrame(index=prices.index)

    for col in prices.columns:
        if col == target_name:
            continue

        # التغير اليومي للمؤشرات الخارجية
        features[col] = returns[col]

        # تغير العائد الأمريكي: فرق نقاط مئوية وليس عائداً نسبياً
        if col == "US 10Y Yield":
            features[col] = prices[col].diff()

    # ميزات EGX التاريخية
    features["EGX_Return_1D"] = returns[target_name]
    features["EGX_Return_5D"] = prices[target_name].pct_change(5)
    features["EGX_Volatility_20D"] = (
        returns[target_name].rolling(20).std()
    )

    # الهدف: اتجاه جلسة EGX التالية
    target = (returns[target_name].shift(-1) > 0).astype(int)

    # لا نستخدم بيانات اليوم العالمي نفسه:
    # نأخذ آخر قيمة خارجية تاريخها أقدم من تاريخ جلسة EGX.
    aligned = pd.DataFrame(index=prices.index)

    for col in features.columns:
        if col.startswith("EGX_"):
            aligned[col] = features[col]
        else:
            source = features[col].dropna()

            if source.empty:
                aligned[col] = np.nan
                continue

            aligned[col] = source.reindex(
                prices.index,
                method="ffill",
                tolerance=pd.Timedelta(days=7),
            )

    dataset = aligned.copy()
    dataset["Target"] = target

    return dataset.dropna(subset=["Target"])


def walk_forward_test(dataset, min_train=120):
    data = dataset.copy()

    feature_cols = [
        col for col in data.columns if col != "Target"
    ]

    X = data[feature_cols]
    y = data["Target"].astype(int)

    predictions = []
    actual = []
    probabilities = []
    dates = []

    for i in range(min_train, len(data)):
        X_train = X.iloc[:i]
        y_train = y.iloc[:i]

        X_test = X.iloc[[i]]
        y_test = y.iloc[i]

        if y_train.nunique() < 2:
            continue

        model = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
            )),
        ])

        model.fit(X_train, y_train)

        probability = model.predict_proba(X_test)[0, 1]
        prediction = int(probability >= 0.5)

        predictions.append(prediction)
        actual.append(int(y_test))
        probabilities.append(probability)
        dates.append(data.index[i])

    if not actual:
        return pd.DataFrame(), {}

    results = pd.DataFrame({
        "Date": dates,
        "Actual": actual,
        "Prediction": predictions,
        "Probability_Up": probabilities,
    })

    metrics = {
        "Accuracy": accuracy_score(actual, predictions),
        "Balanced Accuracy": balanced_accuracy_score(
            actual, predictions
        ),
        "Brier Score": brier_score_loss(
            actual, probabilities
        ),
        "Samples": len(actual),
    }

    return results, metrics


def calculate_correlations(prices, target_name="EGX30"):
    returns = prices.pct_change(fill_method=None)

    external = returns.drop(
        columns=[target_name], errors="ignore"
    )

    egx = returns[target_name]

    output = {}

    for window in [20, 60, 120]:
        output[window] = external.rolling(window).corr(egx).iloc[-1]

    return pd.DataFrame(output)


def latest_signal(dataset, min_train=120):
    feature_cols = [
        col for col in dataset.columns if col != "Target"
    ]

    if len(dataset) <= min_train:
        return None

    X = dataset[feature_cols]
    y = dataset["Target"].astype(int)

    if y.iloc[:-1].nunique() < 2:
        return None

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
        )),
    ])

    # آخر صف لا يدخل التدريب لأنه يمثل أحدث جلسة متاحة
    model.fit(X.iloc[:-1], y.iloc[:-1])

    probability = model.predict_proba(X.iloc[[-1]])[0, 1]

    return {
        "probability_up": float(probability),
        "probability_down": float(1 - probability),
        "signal": "إيجابي" if probability >= 0.55
                  else "سلبي" if probability <= 0.45
                  else "محايد",
    }
