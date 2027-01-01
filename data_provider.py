
import pandas as pd
import yfinance as yf
import time

SYMBOLS = {
    "EGX30": "^CASE30",
    "S&P 500": "^GSPC",
    "Nasdaq 100 Futures": "NQ=F",
    "VIX": "^VIX",
    "DXY": "DX-Y.NYB",
    "Brent Oil": "BZ=F",
    "Gold": "GC=F",
    "USD/EGP": "EGP=X",
    "Saudi Tadawul": "^TASI.SR",
    "Bitcoin": "BTC-USD",
    "Ethereum": "ETH-USD",
    "US 10Y Yield": "^TNX",
}


def download_one(symbol, period):
    last_error = None

    for attempt in range(3):
        try:
            data = yf.Ticker(symbol).history(
                period=period,
                interval="1d",
                auto_adjust=False,
                actions=False,
                timeout=30,
            )

            if data is not None and not data.empty:
                close = data["Close"].copy()
                close = pd.to_numeric(close, errors="coerce")
                close = close.dropna()

                if len(close) > 1:
                    return close

            last_error = "المصدر أعاد بيانات فارغة أو صفاً واحداً"

        except Exception as e:
            last_error = str(e)

        time.sleep(1)

    raise RuntimeError(last_error)


def download_market_data(period="5y"):
    frames = {}
    errors = {}

    for name, symbol in SYMBOLS.items():
        try:
            series = download_one(symbol, period)
            frames[name] = series.rename(name)

        except Exception as e:
            errors[name] = str(e)

    if not frames:
        return pd.DataFrame(), errors

    prices = pd.concat(
        frames.values(),
        axis=1,
    ).sort_index()

    return prices, errors
