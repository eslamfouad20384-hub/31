
import pandas as pd
import yfinance as yf
import time


# ==========================================
# GLOBAL MARKET SYMBOLS
# ==========================================

# EGX30 is intentionally excluded.
# EGX30 is loaded separately from Investing.com CSV.

SYMBOLS = {
    "S&P 500": "^GSPC",
    "Nasdaq 100 Futures": "NQ=F",
    "VIX": "^VIX",
    "DXY": "DX-Y.NYB",
    "Brent Oil": "BZ=F",
    "Gold": "GC=F",
    "USD/EGP": "EGP=X",
    "Bitcoin": "BTC-USD",
    "Ethereum": "ETH-USD",
    "US 10Y Yield": "^TNX",
}


# ==========================================
# DATA CLEANING
# ==========================================

def clean_series(data, name):

    if data is None or data.empty:
        raise ValueError(
            f"{name}: Yahoo Finance أعاد بيانات فارغة."
        )

    if "Close" not in data.columns:
        raise ValueError(
            f"{name}: عمود Close غير موجود."
        )

    close = pd.to_numeric(
        data["Close"],
        errors="coerce"
    )

    close = close.replace(
        [float("inf"), float("-inf")],
        float("nan")
    )

    close = close.dropna()

    if close.empty:
        raise ValueError(
            f"{name}: لا توجد أسعار إغلاق صالحة."
        )

    # Normalize dates
    close.index = pd.to_datetime(
        close.index,
        errors="coerce"
    )

    # Remove timezone if present
    if close.index.tz is not None:
        close.index = close.index.tz_localize(None)

    # Keep date only
    close.index = close.index.normalize()

    # Remove invalid dates
    close = close[
        ~close.index.isna()
    ]

    # Remove duplicate dates
    close = close[
        ~close.index.duplicated(keep="last")
    ]

    close = close.sort_index()

    # Validate positive prices
    close = close[close > 0]

    if len(close) < 2:
        raise ValueError(
            f"{name}: أقل من صفين صالحين."
        )

    close.name = name

    return close


# ==========================================
# DOWNLOAD ONE SYMBOL
# ==========================================

def download_one(symbol, period="5y"):

    last_error = None

    for attempt in range(3):

        try:

            ticker = yf.Ticker(symbol)

            data = ticker.history(
                period=period,
                interval="1d",
                auto_adjust=False,
                actions=False,
                timeout=30,
            )

            if data is None or data.empty:

                last_error = (
                    f"{symbol}: لا توجد بيانات من Yahoo Finance."
                )

            else:

                close = clean_series(
                    data,
                    symbol
                )

                return close

        except Exception as e:

            last_error = str(e)

        if attempt < 2:
            time.sleep(2)

    raise RuntimeError(
        last_error or "فشل تحميل البيانات."
    )


# ==========================================
# DOWNLOAD ALL GLOBAL MARKETS
# ==========================================

def download_market_data(period="5y"):

    frames = {}
    errors = {}

    for name, symbol in SYMBOLS.items():

        try:

            series = download_one(
                symbol,
                period
            )

            series.name = name

            frames[name] = series

        except Exception as e:

            errors[name] = str(e)

    # No successful downloads
    if not frames:

        return pd.DataFrame(), errors

    # Combine all available series
    prices = pd.concat(
        list(frames.values()),
        axis=1,
        join="outer"
    )

    prices = prices.sort_index()

    # Normalize final index
    prices.index = pd.to_datetime(
        prices.index,
        errors="coerce"
    )

    if prices.index.tz is not None:

        prices.index = (
            prices.index.tz_localize(None)
        )

    prices.index = prices.index.normalize()

    prices = prices[
        ~prices.index.isna()
    ]

    prices = prices[
        ~prices.index.duplicated(keep="last")
    ]

    # Numeric validation
    for col in prices.columns:

        prices[col] = pd.to_numeric(
            prices[col],
            errors="coerce"
        )

    prices = prices.replace(
        [float("inf"), float("-inf")],
        float("nan")
    )

    prices = prices.sort_index()

    # Remove completely empty rows
    prices = prices.dropna(
        how="all"
    )

    return prices, errors


# ==========================================
# DATA SOURCE REPORT
# ==========================================

def get_data_report(prices, errors=None):

    if prices is None or prices.empty:
        return pd.DataFrame()

    report = pd.DataFrame(index=prices.columns)

    report["Valid Rows"] = (
        prices.notna().sum()
    )

    report["Coverage %"] = (
        prices.notna().mean() * 100
    ).round(2)

    report["First Date"] = [
        prices[col].first_valid_index()
        for col in prices.columns
    ]

    report["Last Date"] = [
        prices[col].last_valid_index()
        for col in prices.columns
    ]

    report["Missing Rows"] = (
        len(prices) - prices.notna().sum()
    )

    report["Status"] = "OK"

    if errors:

        for name in errors:

            if name not in report.index:

                report.loc[name] = {
                    "Valid Rows": 0,
                    "Coverage %": 0,
                    "First Date": None,
                    "Last Date": None,
                    "Missing Rows": len(prices),
                    "Status": "DOWNLOAD FAILED",
                }

    return report
