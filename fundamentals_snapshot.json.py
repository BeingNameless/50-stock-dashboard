import json
import time
import numpy as np
import yfinance as yf

SECTOR_UNIVERSE = {
    "Technology": ["AAPL", "MSFT", "NVDA", "AVGO", "ORCL", "CSCO", "ADBE", "CRM", "AMD", "QCOM"],
    "Healthcare": ["LLY", "UNH", "JNJ", "MRK", "ABBV", "TMO", "AMGN", "PFE", "ISRG", "GILD"],
    "Financials": ["JPM", "BAC", "WFC", "MS", "GS", "BRK-B", "AXP", "BLK", "C", "SCHW"],
    "Consumer Discretionary": ["AMZN", "TSLA", "HD", "NKE", "MCD", "LOW", "SBUX", "TJX", "BKNG", "CMG"],
    "Industrials/Energy": ["CAT", "GE", "UNP", "HON", "ETN", "XOM", "CVX", "COP", "SLB", "EOG"],
}

def clean_num(val):
    if val is None:
        return None
    try:
        f = float(val)
        return None if (np.isnan(f) or np.isinf(f)) else round(f, 4)
    except Exception:
        return None

snapshot = {}
for sector, tickers in SECTOR_UNIVERSE.items():
    for ticker in tickers:
        info = {}
        try:
            info = yf.Ticker(ticker).info or {}
        except Exception:
            info = {}
        snapshot[ticker] = {
            "price": clean_num(info.get("currentPrice") or info.get("regularMarketPrice")),
            "eps": clean_num(info.get("trailingEps")),
            "pe_trailing": clean_num(info.get("trailingPE")),
            "pe_forward": clean_num(info.get("forwardPE")),
            "pb": clean_num(info.get("priceToBook")),
            "ev_ebitda": clean_num(info.get("enterpriseToEbitda")),
            "beta": clean_num(info.get("beta")),
            "source": "snapshot",
        }
        time.sleep(0.25)

with open("fundamentals_snapshot.json", "w", encoding="utf-8") as f:
    json.dump(snapshot, f, indent=2)

print(f"Saved {len(snapshot)} tickers to fundamentals_snapshot.json")