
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
    prices = prices.copy().sort_index()
    prices = prices.apply(pd.to_numeric, errors="coerce")
    prices = prices.replace([np.inf, -np.inf], np.nan)

    if target_name not in prices.columns:
        raise ValueError(
            f"عمود {target_name} غير موجود. الأعمدة المتاحة: "
            f"{list(prices.columns)}"
        )

    prices = prices.dropna(subset=[target_name])

    if len(prices) < 30:
        raise ValueError(
            f"بيانات EGX30 غير كافية: {len(prices)} صف فقط."
        )

    returns = prices.pct_change(fill_method=None)
    features = pd.DataFrame(index=prices.index)

    # ميزات EGX: بيانات الجلسة الحالية متاحة بعد إغلاقها
    features["EGX_Return_1D"] = returns[target_name]
    features["EGX_Return_5D"] = prices[target_name].pct_change(5)
    features["EGX_Volatility_20D"] = (
        returns[target_name].rolling(20).std()
    )

    # بيانات الأسواق الخارجية: نستخدم آخر جلسة سابقة فقط
    for col in prices.columns:
        if col == target_name:
            continue

        if col == "US 10Y Yield":
            external_change = prices[col].diff()
        else:
            external_change = returns[col]

        # إزاحة جلسة EGX واحدة لمنع استخدام بيانات نفس التاريخ
        features[col] = external_change.shift(1)

    # اتجاه جلسة EGX التالية
    next_return = returns[target_name].shift(-1)

    target = pd.Series(
        np.where(
            next_return.notna(),
            (next_return > 0).astype(float),
            np.nan,
        ),
        index=prices.index,
        name="Target",
    )

    dataset = features.copy()
    dataset["Target"] = target

    # لا نحذف آخر صف؛ نحتاجه للتوقع القادم
    dataset = dataset.replace([np.inf, -np.inf], np.nan)
    dataset = dataset.dropna(
        subset=[c for c in features.columns if c.startswith("EGX_")],
        how="any",
    )

    return dataset


def build_model():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42,
        )),
    ])


def walk_forward_test(dataset, min_train=120):
    data = dataset.copy()

    feature_cols = [
        col for col in data.columns if col != "Target"
    ]

    predictions = []
    actual = []
    probabilities = []
    dates = []

    for i in range(min_train, len(data)):
        # لا نختبر صفاً لا نعرف نتيجته بعد
        if pd.isna(data["Target"].iloc[i]):
            continue

        train = data.iloc[:i].dropna(subset=["Target"])

        if len(train) < min_train:
            continue

        X_train = train[feature_cols]
        y_train = train["Target"].astype(int)

        if y_train.nunique() < 2:
            continue

        X_test = data[feature_cols].iloc[[i]]
        y_test = int(data["Target"].iloc[i])

        model = build_model()
        model.fit(X_train, y_train)

        probability = model.predict_proba(X_test)[0, 1]
        prediction = int(probability >= 0.5)

        predictions.append(prediction)
        actual.append(y_test)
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


def latest_signal(dataset, min_train=120):
    data = dataset.copy()

    feature_cols = [
        col for col in data.columns if col != "Target"
    ]

    # آخر صف هو صف التوقع، ولا يدخل ضمن التدريب
    latest = data.iloc[[-1]]
    train = data.iloc[:-1].dropna(subset=["Target"])

    if len(train) < min_train:
        return None

    X_train = train[feature_cols]
    y_train = train["Target"].astype(int)

    if y_train.nunique() < 2:
        return None

    model = build_model()
    model.fit(X_train, y_train)

    probability = model.predict_proba(
        latest[feature_cols]
    )[0, 1]

    if probability >= 0.55:
        signal = "إيجابي"
    elif probability <= 0.45:
        signal = "سلبي"
    else:
        signal = "محايد"

    return {
        "probability_up": float(probability),
        "probability_down": float(1 - probability),
        "signal": signal,
    }


def calculate_correlations(prices, target_name="EGX30"):
    returns = prices.pct_change(fill_method=None)

    if target_name not in returns.columns:
        return pd.DataFrame()

    external = returns.drop(
        columns=[target_name],
        errors="ignore",
    )

    egx = returns[target_name]
    output = {}

    for window in [20, 60, 120]:
        output[window] = external.rolling(
            window,
            min_periods=window,
        ).corr(egx).iloc[-1]

    return pd.DataFrame(output)
