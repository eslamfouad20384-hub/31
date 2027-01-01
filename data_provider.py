
import pandas as pd
import yfinance as yf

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


def download_market_data(period="5y"):
    frames = {}
    errors = {}

    for name, symbol in SYMBOLS.items():
        try:
            data = yf.download(
                symbol,
                period=period,
                interval="1d",
                auto_adjust=True,
                progress=False,
                threads=False,
                multi_level_index=False,
                timeout=20,
            )

            if data is None or data.empty:
                errors[name] = f"لا توجد بيانات للرمز {symbol}"
                continue

            if isinstance(data.columns, pd.MultiIndex):
                close = data["Close"].iloc[:, 0]
            else:
                if "Close" not in data.columns:
                    errors[name] = "عمود Close غير موجود"
                    continue
                close = data["Close"]

            close = pd.to_numeric(close, errors="coerce")
            close = close.dropna()

            if close.empty:
                errors[name] = "كل الأسعار فارغة"
                continue

            frames[name] = close.rename(name)

        except Exception as e:
            errors[name] = str(e)

    if not frames:
        return pd.DataFrame(), errors

    prices = pd.concat(
        frames.values(),
        axis=1,
    ).sort_index()

    return prices, errors
