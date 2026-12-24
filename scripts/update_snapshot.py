import csv
import datetime as dt
import json
import os
import re
import time
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import requests
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

SECTOR_UNIVERSE = {
    "Technology": ["AAPL", "MSFT", "NVDA", "AVGO", "ORCL", "CSCO", "ADBE", "CRM", "AMD", "QCOM"],
    "Healthcare": ["LLY", "UNH", "JNJ", "MRK", "ABBV", "TMO", "AMGN", "PFE", "ISRG", "GILD"],
    "Financials": ["JPM", "BAC", "WFC", "MS", "GS", "BRK-B", "AXP", "BLK", "C", "SCHW"],
    "Consumer Discretionary": ["AMZN", "TSLA", "HD", "NKE", "MCD", "LOW", "SBUX", "TJX", "BKNG", "CMG"],
    "Industrials/Energy": ["CAT", "GE", "UNP", "HON", "ETN", "XOM", "CVX", "COP", "SLB", "EOG"],
}

COMPANY_NAMES = {
    "AAPL": "Apple", "MSFT": "Microsoft", "NVDA": "Nvidia", "AVGO": "Broadcom", "ORCL": "Oracle",
    "CSCO": "Cisco", "ADBE": "Adobe", "CRM": "Salesforce", "AMD": "AMD", "QCOM": "Qualcomm",
    "LLY": "Eli Lilly", "UNH": "UnitedHealth", "JNJ": "Johnson & Johnson", "MRK": "Merck",
    "ABBV": "AbbVie", "TMO": "Thermo Fisher", "AMGN": "Amgen", "PFE": "Pfizer",
    "ISRG": "Intuitive Surgical", "GILD": "Gilead", "JPM": "JPMorgan", "BAC": "Bank of America",
    "WFC": "Wells Fargo", "MS": "Morgan Stanley", "GS": "Goldman Sachs", "BRK-B": "Berkshire Hathaway",
    "AXP": "American Express", "BLK": "BlackRock", "C": "Citigroup", "SCHW": "Charles Schwab",
    "AMZN": "Amazon", "TSLA": "Tesla", "HD": "Home Depot", "NKE": "Nike", "MCD": "McDonald's",
    "LOW": "Lowe's", "SBUX": "Starbucks", "TJX": "TJX", "BKNG": "Booking Holdings", "CMG": "Chipotle",
    "CAT": "Caterpillar", "GE": "GE Aerospace", "UNP": "Union Pacific", "HON": "Honeywell",
    "ETN": "Eaton", "XOM": "Exxon Mobil", "CVX": "Chevron", "COP": "ConocoPhillips",
    "SLB": "SLB", "EOG": "EOG Resources",
}

ANALYZER = SentimentIntensityAnalyzer()
ANALYZER.lexicon.update({
    "beat": 1.6, "beats": 1.6, "outperform": 1.8, "upgrade": 1.7, "upgraded": 1.7,
    "buyback": 1.4, "dividend": 1.1, "accretive": 1.5, "tailwind": 1.4, "expansion": 1.2,
    "miss": -1.8, "misses": -1.8, "downgrade": -1.9, "downgraded": -1.9, "lawsuit": -1.7,
    "probe": -1.8, "investigation": -1.8, "dilution": -1.7, "writedown": -2.0,
    "impairment": -1.9, "default": -2.6, "headwind": -1.3, "guidance": -0.2,
})

SEC_HEADERS = {
    "User-Agent": os.getenv("SEC_USER_AGENT", "BeingNameless50StockDashboard research@example.com"),
    "Accept-Encoding": "gzip, deflate",
}
RSS_HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; CFA50DashboardBot/1.0)",
}

SNAPSHOT_FILE = Path("fundamentals_snapshot.json")
HISTORY_FILE = Path("history.csv")


def load_existing() -> dict:
    if not SNAPSHOT_FILE.exists():
        return {}
    try:
        with open(SNAPSHOT_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return {}
        # Support both new {"_meta": ..., "tickers": {...}} and legacy flat dict
        return data.get("tickers", data)
    except Exception:
        return {}


def clean(v):
    if v is None:
        return None
    try:
        f = float(v)
        return None if (np.isnan(f) or np.isinf(f)) else round(f, 4)
    except Exception:
        return None


def get_ticker_cik_map() -> dict:
    r = requests.get("https://www.sec.gov/files/company_tickers.json", headers=SEC_HEADERS, timeout=25)
    r.raise_for_status()
    raw = r.json()
    mapping = {}
    for _, item in raw.items():
        t = str(item.get("ticker", "")).upper().replace(".", "-")
        cik = str(item.get("cik_str", "")).zfill(10)
        if t:
            mapping[t] = cik
    return mapping


def latest_series(facts_us_gaap: dict, tags: list[str], prefer_annual: bool = True) -> list[dict]:
    for tag in tags:
        node = facts_us_gaap.get(tag)
        if not node:
            continue
        units = node.get("units", {})
        for _, rows in units.items():
            annual = [x for x in rows if x.get("form") == "10-K" and x.get("val") is not None]
            quarterly = [x for x in rows if x.get("form") == "10-Q" and x.get("val") is not None]
            if prefer_annual and annual:
                annual.sort(key=lambda x: (x.get("end", ""), x.get("filed", "")))
                return annual
            combined = annual + quarterly
            if combined:
                combined.sort(key=lambda x: (x.get("end", ""), x.get("filed", "")))
                return combined
    return []


def latest_fact(facts_us_gaap: dict, tags: list[str], prefer_annual: bool = True):
    series = latest_series(facts_us_gaap, tags, prefer_annual=prefer_annual)
    return float(series[-1]["val"]) if series else None


def yoy_growth(facts_us_gaap: dict, tags: list[str]):
    series = latest_series(facts_us_gaap, tags, prefer_annual=True)
    if len(series) < 2:
        return None
    latest = series[-1]
    prev_candidates = [
        x for x in series[:-1]
        if x.get("form") == latest.get("form")
        and x.get("end", "") != latest.get("end", "")
        and float(x["val"]) != 0
    ]
    if not prev_candidates:
        return None
    prev_val = float(prev_candidates[-1]["val"])
    cur_val = float(latest["val"])
    return (cur_val - prev_val) / abs(prev_val)


def fetch_google_news_score(ticker: str, max_items: int = 10):
    company = COMPANY_NAMES.get(ticker, ticker)
    query = f'"{company}" OR {ticker} stock'
    url = (
        "https://news.google.com/rss/search?q="
        + urllib.parse.quote(query)
        + "&when:7d&hl=en-US&gl=US&ceid=US:en"
    )
    titles = []
    try:
        resp = requests.get(url, headers=RSS_HEADERS, timeout=15)
        if resp.status_code == 200:
            root = ET.fromstring(resp.text)
            for item in root.findall(".//item"):
                title_el = item.find("title")
                if title_el is not None and title_el.text:
                    titles.append(title_el.text.strip())
    except Exception:
        titles = []

    seen, scores, top_headlines = set(), [], []
    for title in titles:
        cleaned = re.sub(r"\s+-\s+[^-]+$", "", title).strip()
        norm = " ".join(re.sub(r"[^a-z0-9 ]+", "", cleaned.lower()).split()[:10])
        if not norm or norm in seen:
            continue
        seen.add(norm)
        s = float(ANALYZER.polarity_scores(cleaned)["compound"])
        if abs(s) < 0.15:
            s *= 0.25
        scores.append(s)
        top_headlines.append({"title": cleaned, "score": round(s, 3)})
        if len(scores) >= max_items:
            break

    n = len(scores)
    if n == 0:
        return 0.0, 0.0, 0, []
    conf = float(np.clip(n / 5.0, 0.2, 1.0))
    score = float(np.clip(np.mean(scores) * conf, -1.0, 1.0))
    top_headlines.sort(key=lambda x: abs(x["score"]), reverse=True)
    return round(score, 4), round(conf, 2), n, top_headlines[:3]


def append_history(today_str: str, tickers_data: dict):
    rows = []
    if HISTORY_FILE.exists():
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8", newline="") as f:
                rows = [r for r in csv.DictReader(f) if r.get("date") != today_str]
        except Exception:
            rows = []

    for ticker, rec in tickers_data.items():
        rows.append({
            "date": today_str,
            "ticker": ticker,
            "price": rec.get("price") if rec.get("price") is not None else "",
            "eps": rec.get("eps") if rec.get("eps") is not None else "",
            "news_score": rec.get("news_score", 0.0),
            "news_count": rec.get("news_count", 0),
        })

    # Keep last 90 days of history
    dates = sorted({r["date"] for r in rows})
    keep_dates = set(dates[-90:])
    rows = [r for r in rows if r["date"] in keep_dates]

    with open(HISTORY_FILE, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["date", "ticker", "price", "eps", "news_score", "news_count"])
        writer.writeheader()
        writer.writerows(rows)


def main():
    now_utc = dt.datetime.now(dt.timezone.utc)
    updated_utc = now_utc.strftime("%Y-%m-%d %H:%M UTC")
    today_str = now_utc.strftime("%Y-%m-%d")

    existing = load_existing()
    cik_map = get_ticker_cik_map()
    tickers_out = {}

    for sector, tickers in SECTOR_UNIVERSE.items():
        for ticker in tickers:
            prev = existing.get(ticker, {}) if isinstance(existing.get(ticker), dict) else {}
            norm = ticker.upper().replace(".", "-")
            cik = cik_map.get(norm)

            record = {
                "price": prev.get("price"),
                "eps": prev.get("eps"),
                "pe_trailing": prev.get("pe_trailing"),
                "pe_forward": prev.get("pe_forward"),
                "pb": prev.get("pb"),
                "ev_ebitda": prev.get("ev_ebitda"),
                "beta": prev.get("beta"),
                "currentRatio": prev.get("currentRatio"),
                "quickRatio": prev.get("quickRatio"),
                "debtToEquity": prev.get("debtToEquity"),
                "equityToAssets": prev.get("equityToAssets"),
                "revenueGrowth": prev.get("revenueGrowth"),
                "returnOnAssets": prev.get("returnOnAssets"),
                "operatingMargins": prev.get("operatingMargins"),
                "returnOnEquity": prev.get("returnOnEquity"),
                "profitMargins": prev.get("profitMargins"),
                "news_score": prev.get("news_score", 0.0),
                "news_conf": prev.get("news_conf", 0.0),
                "news_count": prev.get("news_count", 0),
                "top_headlines": prev.get("top_headlines", []),
                "source": "sec_edgar_10k+rss",
            }

            if cik:
                try:
                    url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
                    resp = requests.get(url, headers=SEC_HEADERS, timeout=25)
                    if resp.status_code == 200:
                        gaap = resp.json().get("facts", {}).get("us-gaap", {})
                        eps = latest_fact(gaap, ["EarningsPerShareDiluted", "EarningsPerShareBasic"], prefer_annual=True)
                        assets = latest_fact(gaap, ["Assets"], prefer_annual=True)
                        liabilities = latest_fact(gaap, ["Liabilities"], prefer_annual=True)
                        equity = latest_fact(gaap, ["StockholdersEquity"], prefer_annual=True)
                        curr_assets = latest_fact(gaap, ["AssetsCurrent"], prefer_annual=True)
                        curr_liab = latest_fact(gaap, ["LiabilitiesCurrent"], prefer_annual=True)
                        inv = latest_fact(gaap, ["InventoryNet"], prefer_annual=True)
                        rev = latest_fact(gaap, ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax"], prefer_annual=True)
                        op_inc = latest_fact(gaap, ["OperatingIncomeLoss"], prefer_annual=True)
                        net_inc = latest_fact(gaap, ["NetIncomeLoss"], prefer_annual=True)
                        rev_growth = yoy_growth(gaap, ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax"])

                        if eps is not None:
                            record["eps"] = clean(eps)
                        if curr_assets is not None and curr_liab and curr_liab > 0:
                            record["currentRatio"] = clean(curr_assets / curr_liab)
                            quick_num = curr_assets - (inv if inv is not None else 0.0)
                            record["quickRatio"] = clean(quick_num / curr_liab)
                        if liabilities is not None and equity and equity > 0:
                            record["debtToEquity"] = clean((liabilities / equity) * 100.0)
                        if equity is not None and assets and assets > 0:
                            record["equityToAssets"] = clean(equity / assets)
                        if rev_growth is not None:
                            record["revenueGrowth"] = clean(rev_growth)
                        if assets and net_inc is not None and assets > 0:
                            record["returnOnAssets"] = clean(net_inc / assets)
                        if equity and net_inc is not None and equity > 0:
                            record["returnOnEquity"] = clean(net_inc / equity)
                        if rev and op_inc is not None and rev > 0:
                            record["operatingMargins"] = clean(op_inc / rev)
                            if net_inc is not None:
                                record["profitMargins"] = clean(net_inc / rev)
                        if record["price"] and record["eps"] and record["eps"] > 0:
                            record["pe_trailing"] = clean(record["price"] / record["eps"])
                except Exception:
                    pass
                time.sleep(0.15)

            news_score, news_conf, news_n, top_headlines = fetch_google_news_score(ticker)
            if news_n > 0:
                record["news_score"] = news_score
                record["news_conf"] = news_conf
                record["news_count"] = news_n
                record["top_headlines"] = top_headlines
            time.sleep(0.20)

            tickers_out[ticker] = record

    payload = {
        "_meta": {
            "updated_utc": updated_utc,
            "ticker_count": len(tickers_out),
            "source": "SEC EDGAR (10-K preferred) + Google News RSS",
        },
        "tickers": tickers_out,
    }

    with open(SNAPSHOT_FILE, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    append_history(today_str, tickers_out)
    print(f"Updated {len(tickers_out)} tickers at {updated_utc} and wrote history.csv.")


if __name__ == "__main__":
    main()
