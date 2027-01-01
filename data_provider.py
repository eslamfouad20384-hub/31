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

    for name, symbol in SYMBOLS.items():
        try:
            data = yf.download(
                symbol,
                period=period,
                interval="1d",
                auto_adjust=True,
                progress=False,
                threads=False,
            )

            if data.empty:
                continue

            if isinstance(data.columns, pd.MultiIndex):
                close = data["Close"].iloc[:, 0]
            else:
                close = data["Close"]

            frames[name] = close.rename(name)

        except Exception:
            continue

    if not frames:
        return pd.DataFrame()

    return pd.concat(frames.values(), axis=1).sort_index()
