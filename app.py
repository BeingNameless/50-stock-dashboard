import json
import os
import re
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import seaborn as sns
import streamlit as st
import yfinance as yf
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

try:
    from fredapi import Fred
except Exception:
    Fred = None

st.set_page_config(
    page_title="50-Stock Valuation Dashboard",
    page_icon="📈",
    layout="wide",
)

sns.set_theme(style="darkgrid")

FMP_BASE = "https://financialmodelingprep.com/stable"
SNAPSHOT_PATH = Path(__file__).with_name("fundamentals_snapshot.json")
HISTORY_PATH = Path(__file__).with_name("history.csv")

RATIO_KEYS = (
    "currentRatio",
    "quickRatio",
    "debtToEquity",
    "equityToAssets",
    "revenueGrowth",
    "returnOnAssets",
    "operatingMargins",
    "returnOnEquity",
    "profitMargins",
)

# -------------------------------------------------------------
# SENTIMENT & SECTOR CONFIG
# -------------------------------------------------------------
ANALYZER = SentimentIntensityAnalyzer()
ANALYZER.lexicon.update({
    "beat": 1.6, "beats": 1.6, "outperform": 1.8, "upgrade": 1.7, "upgraded": 1.7,
    "buyback": 1.4, "dividend": 1.1, "accretive": 1.5, "tailwind": 1.4, "expansion": 1.2,
    "miss": -1.8, "misses": -1.8, "downgrade": -1.9, "downgraded": -1.9, "lawsuit": -1.7,
    "probe": -1.8, "investigation": -1.8, "dilution": -1.7, "writedown": -2.0,
    "impairment": -1.9, "default": -2.6, "headwind": -1.3, "guidance": -0.2,
})

FRED_SERIES = {
    "treasury_10y": "DGS10",
    "treasury_2y": "DGS2",
    "fed_funds": "FEDFUNDS",
    "cpi": "CPIAUCSL",
    "hy_spread": "BAMLH0A0HYM2",
    "unemployment": "UNRATE",
}

SECTOR_PROFILES = {
    "Technology": {
        "pe_anchor": 30.0, "pb_anchor": 10.0, "ev_ebitda_anchor": 22.0,
        "rate_beta": -1.25, "curve_beta": 0.15, "credit_beta": 1.10, "macro_beta": 1.05,
        "fund_weights": {"val": 0.25, "liq": 0.15, "solv": 0.10, "eff": 0.15, "prof": 0.35},
        "signal_weights": {"fund": 0.45, "macro": 0.30, "news": 0.25},
        "cap_pct": 22.0,
    },
    "Healthcare": {
        "pe_anchor": 22.0, "pb_anchor": 5.0, "ev_ebitda_anchor": 15.0,
        "rate_beta": -0.60, "curve_beta": 0.05, "credit_beta": 0.85, "macro_beta": 0.75,
        "fund_weights": {"val": 0.30, "liq": 0.15, "solv": 0.15, "eff": 0.10, "prof": 0.30},
        "signal_weights": {"fund": 0.50, "macro": 0.25, "news": 0.25},
        "cap_pct": 18.0,
    },
    "Financials": {
        "pe_anchor": 14.0, "pb_anchor": 1.6, "ev_ebitda_anchor": 12.0,
        "rate_beta": 0.75, "curve_beta": 0.85, "credit_beta": 1.45, "macro_beta": 1.10,
        "fund_weights": {"val": 0.30, "liq": 0.05, "solv": 0.25, "eff": 0.10, "prof": 0.30},
        "signal_weights": {"fund": 0.40, "macro": 0.40, "news": 0.20},
        "cap_pct": 20.0,
    },
    "Consumer Discretionary": {
        "pe_anchor": 26.0, "pb_anchor": 7.0, "ev_ebitda_anchor": 17.0,
        "rate_beta": -1.15, "curve_beta": 0.20, "credit_beta": 1.35, "macro_beta": 1.25,
        "fund_weights": {"val": 0.25, "liq": 0.15, "solv": 0.15, "eff": 0.20, "prof": 0.25},
        "signal_weights": {"fund": 0.40, "macro": 0.35, "news": 0.25},
        "cap_pct": 24.0,
    },
    "Industrials/Energy": {
        "pe_anchor": 18.0, "pb_anchor": 3.2, "ev_ebitda_anchor": 10.5,
        "rate_beta": -0.55, "curve_beta": 0.35, "credit_beta": 1.25, "macro_beta": 1.15,
        "fund_weights": {"val": 0.30, "liq": 0.15, "solv": 0.15, "eff": 0.20, "prof": 0.20},
        "signal_weights": {"fund": 0.45, "macro": 0.35, "news": 0.20},
        "cap_pct": 22.0,
    },
}

SECTOR_UNIVERSE = {
    "Technology": ["AAPL", "MSFT", "NVDA", "AVGO", "ORCL", "CSCO", "ADBE", "CRM", "AMD", "QCOM"],
    "Healthcare": ["LLY", "UNH", "JNJ", "MRK", "ABBV", "TMO", "AMGN", "PFE", "ISRG", "GILD"],
    "Financials": ["JPM", "BAC", "WFC", "MS", "GS", "BRK-B", "AXP", "BLK", "C", "SCHW"],
    "Consumer Discretionary": ["AMZN", "TSLA", "HD", "NKE", "MCD", "LOW", "SBUX", "TJX", "BKNG", "CMG"],
    "Industrials/Energy": ["CAT", "GE", "UNP", "HON", "ETN", "XOM", "CVX", "COP", "SLB", "EOG"],
}


def _safe_float(value, default=np.nan) -> float:
    if value is None:
        return float(default)
    try:
        val = float(value)
        return float(default) if (np.isnan(val) or np.isinf(val)) else val
    except (TypeError, ValueError):
        return float(default)


def _clip_sym(x: float, limit: float = 1.0) -> float:
    return float(np.clip(x, -limit, limit))


def _csv_safe_df(df: pd.DataFrame) -> pd.DataFrame:
    safe = df.copy()
    for col in safe.select_dtypes(include=["object", "string"]).columns:
        safe[col] = safe[col].apply(
            lambda v: f" {v}" if isinstance(v, str) and v.startswith(("=", "+", "-", "@")) else v
        )
    return safe


def _resolve_secret(ui_key: str, secret_name: str) -> str | None:
    if ui_key and ui_key.strip():
        return ui_key.strip()
    env_key = os.getenv(secret_name)
    if env_key and env_key.strip():
        return env_key.strip()
    try:
        val = st.secrets.get(secret_name)
        return str(val).strip() if val else None
    except Exception:
        return None


def _resolve_fred_key(ui_key: str) -> str | None:
    return _resolve_secret(ui_key, "FRED_API_KEY")


def _resolve_fmp_key(ui_key: str) -> str | None:
    return _resolve_secret(ui_key, "FMP_API_KEY")


def _fmp_get(endpoint: str, symbol: str, api_key: str) -> dict:
    fmp_symbol = symbol.replace("-", ".")
    url = f"{FMP_BASE}/{endpoint}"
    params = {"symbol": fmp_symbol, "apikey": api_key}
    try:
        resp = requests.get(url, params=params, timeout=12)
        if resp.status_code == 429:
            time.sleep(1.0)
            resp = requests.get(url, params=params, timeout=12)
        if resp.status_code != 200:
            return {}
        data = resp.json()
        if isinstance(data, list) and data:
            return data[0]
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


@st.cache_data(show_spinner=False)
def load_snapshot_bundle() -> tuple[dict, dict]:
    if not SNAPSHOT_PATH.exists():
        return {}, {}
    try:
        with open(SNAPSHOT_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return {}, {}
        if "tickers" in data and isinstance(data["tickers"], dict):
            return data.get("_meta", {}), data["tickers"]
        return {}, data
    except Exception:
        return {}, {}


@st.cache_data(show_spinner=False)
def load_history_df() -> pd.DataFrame:
    if not HISTORY_PATH.exists():
        return pd.DataFrame()
    try:
        df = pd.read_csv(HISTORY_PATH)
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
        return df.dropna(subset=["date"])
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_ticker_fundamentals(ticker: str, fmp_key: str | None, snapshot_only: bool = True) -> dict:
    _, tickers_map = load_snapshot_bundle()
    snap = tickers_map.get(ticker, {})
    record = {
        "ticker": ticker,
        "price": _safe_float(snap.get("price")),
        "eps": _safe_float(snap.get("eps")),
        "pe_trailing": _safe_float(snap.get("pe_trailing")),
        "pe_forward": _safe_float(snap.get("pe_forward")),
        "pb": _safe_float(snap.get("pb")),
        "ev_ebitda": _safe_float(snap.get("ev_ebitda")),
        "beta": _safe_float(snap.get("beta")),
        "news_score": _safe_float(snap.get("news_score"), 0.0),
        "news_conf": _safe_float(snap.get("news_conf"), 0.0),
        "news_count": int(_safe_float(snap.get("news_count"), 0.0)),
        "top_headlines": snap.get("top_headlines", []),
        "source": snap.get("source", "snapshot") if snap else "none",
    }
    for key in RATIO_KEYS:
        record[key] = _safe_float(snap.get(key))

    if snapshot_only:
        if not np.isnan(record["beta"]):
            record["beta"] = float(np.clip(record["beta"], 0.35, 2.20))
        return record

    if fmp_key:
        quote = _fmp_get("quote", ticker, fmp_key)
        ratios = _fmp_get("ratios", ticker, fmp_key)
        time.sleep(0.15)

        price = _safe_float(quote.get("price"))
        pe_trailing = _safe_float(quote.get("pe"))
        if np.isnan(pe_trailing):
            pe_trailing = _safe_float(ratios.get("priceToEarningsRatio"))
        pb = _safe_float(ratios.get("priceToBookRatio"))

        eps_val = _safe_float(quote.get("eps"))
        if np.isnan(eps_val) and not np.isnan(price) and not np.isnan(pe_trailing) and pe_trailing > 0:
            eps_val = price / pe_trailing

        if not np.isnan(price):
            record["price"] = price
        if not np.isnan(eps_val):
            record["eps"] = eps_val
        if not np.isnan(pe_trailing):
            record["pe_trailing"] = pe_trailing
        if not np.isnan(pb):
            record["pb"] = pb
        if any(not np.isnan(x) for x in (price, eps_val, pb)):
            record["source"] = "fmp"

    if any(np.isnan(record[k]) for k in ("price", "eps", "pb")):
        try:
            stock = yf.Ticker(ticker)
            info = stock.info or {}
            if np.isnan(record["price"]):
                record["price"] = _safe_float(info.get("currentPrice", info.get("regularMarketPrice")))
            if np.isnan(record["eps"]):
                record["eps"] = _safe_float(info.get("trailingEps"))
            if np.isnan(record["pb"]):
                record["pb"] = _safe_float(info.get("priceToBook"))
            if np.isnan(record["ev_ebitda"]):
                record["ev_ebitda"] = _safe_float(info.get("enterpriseToEbitda"))
            if np.isnan(record["beta"]):
                record["beta"] = _safe_float(info.get("beta"))
            if np.isnan(record["pe_trailing"]):
                record["pe_trailing"] = _safe_float(info.get("trailingPE"))
            if np.isnan(record["pe_forward"]):
                record["pe_forward"] = _safe_float(info.get("forwardPE"))
            for key in RATIO_KEYS:
                if np.isnan(record[key]):
                    record[key] = _safe_float(info.get(key))
            if record["source"] == "none" and any(not np.isnan(record[k]) for k in ("price", "eps", "pb", "ev_ebitda")):
                record["source"] = "yfinance"
        except Exception:
            pass

    if not np.isnan(record["beta"]):
        record["beta"] = float(np.clip(record["beta"], 0.35, 2.20))

    return record


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_macro_regime(api_key: str | None) -> dict:
    fallback = {
        "macro_score": 0.10, "rates_composite": 0.0, "curve_signal": 0.0,
        "credit_signal": 0.0, "rate_level_pct": 4.25, "curve_10s2s_bps": 25.0,
        "cpi_yoy_pct": 2.5, "hy_spread_pct": 3.8, "unemployment_pct": 4.2,
        "source": "fallback",
    }
    if not api_key or Fred is None:
        return fallback

    try:
        fred = Fred(api_key=api_key)

        def pull_opt(series_id: str):
            try:
                s = fred.get_series(series_id).dropna()
                return s if not s.empty else None
            except Exception:
                return None

        dgs10 = pull_opt(FRED_SERIES["treasury_10y"])
        dgs2 = pull_opt(FRED_SERIES["treasury_2y"])
        fedfunds = pull_opt(FRED_SERIES["fed_funds"])
        cpi = pull_opt(FRED_SERIES["cpi"])
        hy = pull_opt(FRED_SERIES["hy_spread"])
        unrate = pull_opt(FRED_SERIES["unemployment"])

        yield_10y = float(dgs10.iloc[-1]) if dgs10 is not None else 4.25
        yield_10y_3m = float(dgs10.iloc[-63]) if (dgs10 is not None and len(dgs10) > 63) else yield_10y
        yield_2y = float(dgs2.iloc[-1]) if dgs2 is not None else yield_10y - 0.25
        curve_slope = yield_10y - yield_2y

        fed_rate = float(fedfunds.iloc[-1]) if fedfunds is not None else 4.25
        cpi_yoy = float((cpi.iloc[-1] / cpi.iloc[-13] - 1.0) * 100.0) if (cpi is not None and len(cpi) > 13) else 2.5
        cpi_prev = float((cpi.iloc[-2] / cpi.iloc[-14] - 1.0) * 100.0) if (cpi is not None and len(cpi) > 14) else cpi_yoy

        hy_pct = float(hy.iloc[-1]) if hy is not None else 3.8
        hy_3m = float(hy.iloc[-63]) if (hy is not None and len(hy) > 63) else hy_pct

        unemp = float(unrate.iloc[-1]) if unrate is not None else 4.2
        unemp_3m = float(unrate.iloc[-4]) if (unrate is not None and len(unrate) > 4) else unemp

        rate_pressure = _clip_sym((4.25 - yield_10y) / 2.5 + 0.5 * (yield_10y_3m - yield_10y) / 1.0)
        curve_signal = _clip_sym(curve_slope / 1.0)
        fed_signal = _clip_sym((4.25 - fed_rate) / 3.5)
        rates_composite = _clip_sym(0.55 * rate_pressure + 0.25 * curve_signal + 0.20 * fed_signal)

        credit_signal = _clip_sym(0.7 * ((4.2 - hy_pct) / 3.0) + 0.3 * ((hy_3m - hy_pct) / 1.5))
        inflation_signal = _clip_sym(0.65 * ((2.5 - cpi_yoy) / 3.5) + 0.35 * ((cpi_prev - cpi_yoy) / 0.5))
        labor_signal = _clip_sym(0.6 * ((4.2 - unemp) / 2.0) + 0.4 * ((unemp_3m - unemp) / 0.8))

        macro_score = _clip_sym(
            0.25 * rate_pressure + 0.10 * curve_signal + 0.10 * fed_signal
            + 0.25 * credit_signal + 0.20 * inflation_signal + 0.10 * labor_signal
        )

        return {
            "macro_score": round(macro_score, 3),
            "rates_composite": round(rates_composite, 3),
            "curve_signal": round(curve_signal, 3),
            "credit_signal": round(credit_signal, 3),
            "rate_level_pct": round(yield_10y, 2),
            "curve_10s2s_bps": round(curve_slope * 100.0, 1),
            "cpi_yoy_pct": round(cpi_yoy, 2),
            "hy_spread_pct": round(hy_pct, 2),
            "unemployment_pct": round(unemp, 2),
            "source": "fred",
        }
    except Exception:
        return fallback


def score_news_rss(ticker_symbol: str, max_items: int = 10):
    url = f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={ticker_symbol}&region=US&lang=en-US"
    titles = []
    try:
        resp = requests.get(url, timeout=8)
        if resp.status_code == 200:
            titles = re.findall(r"<title><!\[CDATA\[(.*?)\]\]></title>|<title>(.*?)</title>", resp.text)
    except Exception:
        titles = []

    seen, scores = set(), []
    for pair in titles:
        raw = pair[0] or pair[1]
        title = re.sub(r"<[^>]+>", "", str(raw)).strip()
        if not title or "yahoo finance" in title.lower():
            continue
        norm = " ".join(re.sub(r"[^a-z0-9 ]+", "", title.lower()).split()[:10])
        if norm in seen:
            continue
        seen.add(norm)
        s = float(ANALYZER.polarity_scores(title)["compound"])
        if abs(s) < 0.15:
            s *= 0.25
        scores.append(s)
        if len(scores) >= max_items:
            break

    n = len(scores)
    if n == 0:
        return 0.0, 0.0, 0
    confidence = float(np.clip(n / 5.0, 0.2, 1.0))
    return _clip_sym(float(np.mean(scores)) * confidence), round(confidence, 2), n


def compute_company_pe_anchor(info: dict, sector: str) -> float:
    sector_pe = SECTOR_PROFILES[sector]["pe_anchor"]
    fwd_pe = _safe_float(info.get("forwardPE"))
    trl_pe = _safe_float(info.get("trailingPE"))
    valid = [x for x in (fwd_pe, trl_pe) if not np.isnan(x) and 3.0 < x < 120.0]
    if len(valid) == 2:
        anchor = 0.6 * valid[0] + 0.4 * valid[1]
    elif len(valid) == 1:
        anchor = 0.7 * valid[0] + 0.3 * sector_pe
    else:
        anchor = sector_pe
    return round(float(np.clip(anchor, 6.0, 65.0)), 1)


def compute_company_macro_beta(info: dict, sector: str) -> float:
    sector_beta = abs(SECTOR_PROFILES[sector]["macro_beta"])
    raw_beta = _safe_float(info.get("beta"), sector_beta)
    return round(float(np.clip(raw_beta, 0.35, 2.20)), 2)


def compute_fundamental_score(info: dict, sector: str, pe_anchor: float) -> dict:
    prof = SECTOR_PROFILES[sector]

    pe = _safe_float(info.get("forwardPE", info.get("trailingPE")))
    pb = _safe_float(info.get("priceToBook"))
    ev_ebitda = _safe_float(info.get("enterpriseToEbitda"))
    eps = _safe_float(info.get("trailingEps"))
    price = _safe_float(info.get("currentPrice", info.get("regularMarketPrice")), 1.0)

    val_terms = []
    if not np.isnan(pe) and pe > 0:
        val_terms.append(_clip_sym((pe_anchor - pe) / pe_anchor))
    if not np.isnan(pb) and pb > 0:
        val_terms.append(_clip_sym((prof["pb_anchor"] - pb) / (prof["pb_anchor"] * 1.5)))
    if sector != "Financials" and not np.isnan(ev_ebitda) and ev_ebitda > 0:
        val_terms.append(_clip_sym((prof["ev_ebitda_anchor"] - ev_ebitda) / prof["ev_ebitda_anchor"]))
    if not np.isnan(eps) and price > 0:
        val_terms.append(_clip_sym(((eps / price) - 0.04) / 0.06))
    val_score = float(np.mean(val_terms)) if val_terms else 0.0

    curr_ratio = _safe_float(info.get("currentRatio"))
    quick_ratio = _safe_float(info.get("quickRatio"))
    liq_terms = []
    if not np.isnan(curr_ratio):
        liq_terms.append(_clip_sym((curr_ratio - 1.2) / 1.2))
    if not np.isnan(quick_ratio):
        liq_terms.append(_clip_sym((quick_ratio - 0.9) / 1.0))
    liq_score = float(np.mean(liq_terms)) if liq_terms else (0.0 if sector == "Financials" else -0.1)

    # Financials use Equity-to-Assets capital ratio instead of D/E
    solv_score = 0.0
    if sector == "Financials":
        eq_assets = _safe_float(info.get("equityToAssets"))
        if not np.isnan(eq_assets) and eq_assets >= 0:
            solv_score = _clip_sym((eq_assets - 0.10) / 0.10)
    else:
        dte = _safe_float(info.get("debtToEquity"))
        if not np.isnan(dte) and dte >= 0:
            dte_norm = dte / 100.0 if dte > 10 else dte
            solv_score = _clip_sym((1.0 - dte_norm) / 1.0)

    rev_growth = _safe_float(info.get("revenueGrowth"), 0.0)
    roa = _safe_float(info.get("returnOnAssets"))
    op_margin = _safe_float(info.get("operatingMargins"))
    eff_terms = [_clip_sym(rev_growth * 3.0)]
    if not np.isnan(roa) and not np.isnan(op_margin) and abs(op_margin) > 0.02:
        turnover_proxy = np.clip(roa / op_margin, 0.0, 3.0)
        eff_terms.append(_clip_sym((turnover_proxy - 0.8) / 1.2))
    eff_score = float(np.mean(eff_terms))

    roe = _safe_float(info.get("returnOnEquity"))
    net_margin = _safe_float(info.get("profitMargins"))
    prof_terms = []
    if not np.isnan(roe):
        prof_terms.append(_clip_sym((roe - 0.14) / 0.20))
    if not np.isnan(roa):
        prof_terms.append(_clip_sym((roa - 0.06) / 0.10))
    if not np.isnan(op_margin):
        prof_terms.append(_clip_sym((op_margin - 0.15) / 0.20))
    if not np.isnan(net_margin):
        prof_terms.append(_clip_sym((net_margin - 0.10) / 0.20))
    prof_score = float(np.mean(prof_terms)) if prof_terms else 0.0

    fw = prof["fund_weights"]
    fund_score = _clip_sym(
        fw["val"] * val_score + fw["liq"] * liq_score + fw["solv"] * solv_score
        + fw["eff"] * eff_score + fw["prof"] * prof_score
    )

    return {
        "fund_score": round(fund_score, 3),
        "val_score": round(val_score, 3),
        "liq_score": round(liq_score, 3),
        "solv_score": round(solv_score, 3),
        "eff_score": round(eff_score, 3),
        "prof_score": round(prof_score, 3),
        "breakdown": f"{val_score:+.1f} | {liq_score:+.1f} | {solv_score:+.1f} | {eff_score:+.1f} | {prof_score:+.1f}",
        "eps": round(eps, 2) if not np.isnan(eps) else np.nan,
        "pb": round(pb, 2) if not np.isnan(pb) else np.nan,
        "ev_ebitda": round(ev_ebitda, 1) if not np.isnan(ev_ebitda) else np.nan,
    }


@st.cache_data(ttl=900, show_spinner=False)
def build_portfolio_table(
    macro: dict,
    erp: float = 0.045,
    fmp_key: str | None = None,
    snapshot_only: bool = True,
    fetch_news: bool = False,
) -> tuple[pd.DataFrame, dict]:
    rf_pct = macro.get("rate_level_pct", 4.25)
    rows = []
    details = {}

    for sector, tickers in SECTOR_UNIVERSE.items():
        prof = SECTOR_PROFILES[sector]
        for ticker in tickers:
            rec = fetch_ticker_fundamentals(ticker, fmp_key, snapshot_only=snapshot_only)

            price = rec["price"]
            if np.isnan(price):
                price = 0.0

            info_proxy = {
                "currentPrice": price,
                "trailingEps": rec["eps"],
                "priceToBook": rec["pb"],
                "enterpriseToEbitda": rec["ev_ebitda"],
                "trailingPE": rec["pe_trailing"],
                "forwardPE": rec["pe_forward"],
                "beta": rec["beta"],
            }
            for key in RATIO_KEYS:
                info_proxy[key] = rec[key]

            pe_anchor = compute_company_pe_anchor(info_proxy, sector)
            macro_beta = compute_company_macro_beta(info_proxy, sector)
            ke_pct = round((max(rf_pct, 0.5) / 100.0 + macro_beta * erp) * 100.0, 2)

            fund = compute_fundamental_score(info_proxy, sector, pe_anchor)

            if fetch_news and not snapshot_only:
                news_score, news_conf, news_n = score_news_rss(ticker)
                if news_n == 0 and rec["news_count"] > 0:
                    news_score, news_conf, news_n = rec["news_score"], rec["news_conf"], rec["news_count"]
            else:
                news_score, news_conf, news_n = rec["news_score"], rec["news_conf"], rec["news_count"]

            rates_comp = macro.get("rates_composite", 0.0)
            curve_sig = macro.get("curve_signal", 0.0)
            credit_sig = macro.get("credit_signal", 0.0)
            base_macro = macro.get("macro_score", 0.0)

            if sector == "Financials":
                sector_macro = _clip_sym(
                    (-prof["rate_beta"] * rates_comp * 0.45)
                    + (prof["curve_beta"] * curve_sig * 0.25)
                    + (prof["credit_beta"] * credit_sig * 0.30)
                )
            else:
                sector_macro = _clip_sym(
                    0.55 * base_macro
                    + 0.25 * _clip_sym(prof["rate_beta"] * rates_comp)
                    + 0.20 * _clip_sym(prof["credit_beta"] * credit_sig)
                )

            beta_ratio = np.clip(macro_beta / max(abs(prof["macro_beta"]), 0.35), 0.5, 1.8)
            sector_macro = round(_clip_sym(sector_macro * beta_ratio), 3)

            sw = prof["signal_weights"]
            composite = round(_clip_sym(
                sw["fund"] * fund["fund_score"]
                + sw["macro"] * sector_macro
                + sw["news"] * news_score
            ), 3)

            cap = prof["cap_pct"]
            implied_fv = round(price * (1.0 + composite * cap / 100.0), 2) if price > 0 else 0.0
            upside_pct = round(((implied_fv / price) - 1.0) * 100.0, 2) if price > 0 else 0.0

            details[ticker] = {
                "pillars": {
                    "Valuation": fund["val_score"],
                    "Liquidity": fund["liq_score"],
                    "Solvency": fund["solv_score"],
                    "Efficiency": fund["eff_score"],
                    "Profitability": fund["prof_score"],
                },
                "top_headlines": rec.get("top_headlines", []),
                "sector": sector,
                "upside_pct": upside_pct,
                "news_score": round(news_score, 3),
            }

            rows.append({
                "Sector": sector,
                "Ticker": ticker,
                "P/E Anchor": pe_anchor,
                "Macro Beta": macro_beta,
                "Current Price": price,
                "EPS": fund["eps"],
                "P/B": fund["pb"],
                "EV/EBITDA": fund["ev_ebitda"],
                "Fund Score": fund["fund_score"],
                "Val/Liq/Solv/Eff/Prof": fund["breakdown"],
                "Sector Macro": sector_macro,
                "News Score": round(news_score, 3),
                "News Conf.": news_conf,
                "Composite": composite,
                "Implied Fair Value": implied_fv,
                "Upside/Downside (%)": upside_pct,
                "N_News": news_n,
                "Ke (%)": ke_pct,
            })

    df_out = (
        pd.DataFrame(rows)
        .sort_values(["Sector", "Upside/Downside (%)"], ascending=[True, False])
        .reset_index(drop=True)
    )
    return df_out, details


# -------------------------------------------------------------
# CHART RENDERERS
# -------------------------------------------------------------
def render_graph_1(df: pd.DataFrame):
    sectors = df["Sector"].unique()
    fig, axes = plt.subplots(len(sectors), 1, figsize=(14, 22), dpi=100, sharex=True)
    for idx, sector in enumerate(sectors):
        sector_data = df[df["Sector"] == sector].nlargest(10, "Upside/Downside (%)")
        sns.barplot(
            ax=axes[idx], x="Upside/Downside (%)", y="Ticker",
            data=sector_data, palette="crest", hue="Ticker", legend=False
        )
        axes[idx].set_title(f"Best Stocks in {sector} Sector", fontsize=12, fontweight="bold", pad=8)
        axes[idx].set_xlabel("Expected Upside / Downside (%)", fontsize=10)
        axes[idx].set_ylabel("Ticker", fontsize=10)
        for container in axes[idx].containers:
            axes[idx].bar_label(container, fmt="%+.2f%%", padding=5, fontweight="bold", fontsize=8)
    fig.suptitle("Sector Leaders (Segmented by Sector)", fontsize=16, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    return fig


def render_graph_2(top_10: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(12, 7), dpi=100)
    sns.barplot(
        ax=ax, x="Upside/Downside (%)", y="Ticker", hue="Sector",
        data=top_10, palette="viridis", dodge=False
    )
    ax.set_title("Overall Top 10 Performers", fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel("Expected Upside / Downside (%)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Ticker", fontsize=11, fontweight="bold")
    for container in ax.containers:
        ax.bar_label(container, fmt="%+.2f%%", padding=5, fontweight="bold", fontsize=10)
    plt.tight_layout()
    return fig


def render_graph_3(top2: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(13, 8), dpi=100)
    sns.barplot(
        ax=ax, data=top2, x="Upside/Downside (%)", y="DisplayLabel",
        hue="Sector", palette="tab10", dodge=False
    )
    ax.set_title("Top 2 Per Sector Combined", fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel("Expected Upside / Downside (%)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Stock (Sector Rank)", fontsize=11, fontweight="bold")
    for container in ax.containers:
        ax.bar_label(container, fmt="%+.2f%%", padding=5, fontweight="bold", fontsize=9)
    ax.legend(title="Sector", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    return fig


def render_graph_4(drivers_top10: pd.DataFrame, drivers_top2: pd.DataFrame):
    overall_totals = [
        drivers_top10["Fund_Contrib"].sum(),
        drivers_top10["Macro_Contrib"].sum(),
        drivers_top10["News_Contrib"].sum(),
    ]
    pie_labels = ["Fundamentals", "Macro Environment", "News Sentiment"]
    pie_colors = ["#2ecc71", "#3498db", "#f39c12"]

    fig = plt.figure(figsize=(16, 9), dpi=100)
    gs = fig.add_gridspec(2, 6, width_ratios=[1.6, 1, 1, 1, 1, 1], hspace=0.45, wspace=0.3)

    ax_main = fig.add_subplot(gs[:, 0])
    if sum(overall_totals) > 0:
        ax_main.pie(
            overall_totals, labels=pie_labels, colors=pie_colors, autopct="%1.1f%%",
            startangle=140, wedgeprops={"edgecolor": "white", "linewidth": 2},
            textprops={"fontsize": 10, "fontweight": "bold"},
        )
    ax_main.set_title("Overall Top 10\nDriver Share", fontsize=13, fontweight="bold", pad=10)

    for i in range(min(10, len(drivers_top2))):
        r = i // 5
        c = (i % 5) + 1
        ax_sub = fig.add_subplot(gs[r, c])
        row = drivers_top2.iloc[i]
        vals = [row["Fund_Contrib"], row["Macro_Contrib"], row["News_Contrib"]]
        if sum(vals) > 0:
            ax_sub.pie(
                vals, colors=pie_colors, autopct="%1.0f%%", startangle=140,
                pctdistance=0.68, wedgeprops={"edgecolor": "white", "linewidth": 1},
                textprops={"fontsize": 7.5, "fontweight": "bold", "color": "black"},
            )
        ax_sub.set_title(
            f"{row['Ticker']} ({row['Upside/Downside (%)']:+.1f}%)\n{row['Sector'].split('/')[0]}",
            fontsize=9, fontweight="bold", pad=4
        )

    fig.legend(pie_labels, loc="lower center", ncol=3, frameon=True, fontsize=11, bbox_to_anchor=(0.55, 0.01))
    fig.suptitle("Upside Driver Attribution Pies", fontsize=15, fontweight="bold", y=0.97)
    plt.tight_layout(rect=[0, 0.05, 1, 0.93])
    return fig


# -------------------------------------------------------------
# UI & LAYOUT
# -------------------------------------------------------------
meta, _ = load_snapshot_bundle()
st.title("50-Stock Valuation & Macro Dashboard")
updated_label = meta.get("updated_utc", "Not yet stamped (run GitHub Action)")
st.caption(f"Snapshot updated: **{updated_label}** • Source: SEC EDGAR (10-K preferred) + Google News RSS • FRED Macro")

with st.sidebar:
    st.header("Controls")
    fred_input = st.text_input("FRED API Key (optional)", type="password")
    fmp_input = st.text_input("FMP API Key (optional)", type="password")
    snapshot_only = st.toggle(
        "Use cached/snapshot only",
        value=True,
        help="Reads daily GitHub Action snapshot (SEC EDGAR + Google News RSS) with zero live API calls.",
    )
    fetch_news = st.toggle(
        "Live RSS headlines (only when snapshot OFF)",
        value=False,
        help="When snapshot-only is OFF, optionally fetches Yahoo RSS headlines live.",
    )
    erp = st.slider("Equity Risk Premium (ERP)", min_value=0.02, max_value=0.08, value=0.045, step=0.005)
    selected_sectors = st.multiselect(
        "Filter Table Sectors",
        options=list(SECTOR_UNIVERSE.keys()),
        default=list(SECTOR_UNIVERSE.keys()),
    )
    if st.button("Refresh Live Data"):
        st.cache_data.clear()
        st.rerun()

fred_key = _resolve_fred_key(fred_input)
fmp_key = _resolve_fmp_key(fmp_input)

with st.spinner("Fetching FRED macro regime & 50-stock valuations..."):
    macro_regime = fetch_macro_regime(fred_key)
    df_final, ticker_details = build_portfolio_table(
        macro_regime,
        erp=erp,
        fmp_key=fmp_key,
        snapshot_only=snapshot_only,
        fetch_news=fetch_news,
    )

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Macro Score", f"{macro_regime['macro_score']:+.3f}", macro_regime["source"].upper())
m2.metric("10Y Yield (DGS10)", f"{macro_regime['rate_level_pct']:.2f}%")
m3.metric("10s-2s Curve", f"{macro_regime['curve_10s2s_bps']:+.1f} bps")
m4.metric("CPI YoY", f"{macro_regime['cpi_yoy_pct']:.2f}%")
m5.metric("HY Spread", f"{macro_regime['hy_spread_pct']:.2f}%")

st.subheader("Full Base Portfolio Valuation Table")
df_view = df_final[df_final["Sector"].isin(selected_sectors)] if selected_sectors else df_final
st.dataframe(
    df_view.style.background_gradient(cmap="RdYlGn", subset=["Upside/Downside (%)", "Composite"], vmin=-18, vmax=18)
    .format({
        "P/E Anchor": "{:.1f}x", "Macro Beta": "{:.2f}",
        "Current Price": "${:,.2f}", "Implied Fair Value": "${:,.2f}",
        "EPS": "${:,.2f}", "P/B": "{:.2f}x", "EV/EBITDA": "{:.1f}x",
        "Fund Score": "{:+.3f}", "Sector Macro": "{:+.3f}",
        "News Score": "{:+.3f}", "News Conf.": "{:.2f}",
        "Composite": "{:+.3f}", "Upside/Downside (%)": "{:+.2f}%",
        "Ke (%)": "{:.2f}%",
    }),
    width="stretch",
    height=520,
)

st.download_button(
    "Download Filtered Table as CSV",
    data=_csv_safe_df(df_view).to_csv(index=False).encode("utf-8"),
    file_name="50_stocks_valuation.csv",
    mime="text/csv",
)

# -------------------------------------------------------------
# SINGLE-TICKER DEEP DIVE & HISTORICAL TREND
# -------------------------------------------------------------
st.subheader("Single-Ticker Deep Dive & Score Trend")
all_tickers = sorted(df_final["Ticker"].tolist())
pick_col, search_col = st.columns([1, 1])

with pick_col:
    selected_dropdown = st.selectbox("Scroll / Select Stock", options=all_tickers)
with search_col:
    search_query = st.text_input("Search Ticker", placeholder="Type ticker e.g. NVDA, AAPL, JPM...")

inspect_ticker = selected_dropdown
if search_query and search_query.strip():
    q = search_query.strip().upper()
    exact = [t for t in all_tickers if t.upper() == q]
    matches = exact or [t for t in all_tickers if q in t.upper()]
    if matches:
        inspect_ticker = matches[0]
        if len(matches) > 1:
            st.caption(f"Showing **{inspect_ticker}** (matches: {', '.join(matches)})")
    else:
        st.caption(f"No ticker matched '{q}', showing **{inspect_ticker}**.")

det = ticker_details.get(inspect_ticker, {})

d_left, d_right = st.columns([1.2, 1])
with d_left:
    pillars = det.get("pillars", {})
    if pillars:
        p_df = pd.DataFrame({"Pillar": list(pillars.keys()), "Score": list(pillars.values())})
        fig_p, ax_p = plt.subplots(figsize=(7, 3.6), dpi=100)
        colors = ["#2ecc71" if v >= 0 else "#e74c3c" for v in p_df["Score"]]
        ax_p.barh(p_df["Pillar"], p_df["Score"], color=colors)
        ax_p.axvline(0, color="white", linewidth=1)
        ax_p.set_xlim(-1.05, 1.05)
        ax_p.set_title(f"{inspect_ticker} — 5-Pillar Breakdown ({det.get('sector', '')})", fontweight="bold")
        for i, v in enumerate(p_df["Score"]):
            ax_p.text(v + (0.03 if v >= 0 else -0.03), i, f"{v:+.2f}", va="center",
                      ha="left" if v >= 0 else "right", fontsize=9, fontweight="bold")
        plt.tight_layout()
        st.pyplot(fig_p, width="stretch")
        plt.close(fig_p)

with d_right:
    st.markdown(f"**Top Headlines ({inspect_ticker})** • News Score: `{det.get('news_score', 0.0):+.3f}`")
    headlines = det.get("top_headlines", [])
    if headlines:
        for h in headlines:
            st.markdown(f"- `{h.get('score', 0.0):+.3f}` — {h.get('title', '')}")
    else:
        st.info("Headlines will appear after the next GitHub Action run.")

    hist_df = load_history_df()
    if not hist_df.empty and "ticker" in hist_df.columns:
        t_hist = hist_df[hist_df["ticker"] == inspect_ticker].sort_values("date")
        if len(t_hist) >= 2:
            st.markdown("**Historical News Sentiment Trend**")
            st.line_chart(t_hist.set_index("date")["news_score"], height=160)
        else:
            st.caption("Trend chart activates after 2+ daily GitHub Action snapshots.")

st.subheader("Interactive Graph Dashboard")
if "active_graph" not in st.session_state:
    st.session_state.active_graph = "Sector Leaders"

graph_names = [
    "Sector Leaders",
    "Overall Top 10",
    "Top 2 Per Sector",
    "Driver Attribution Pies",
]

b_cols = st.columns(4)
for col, name in zip(b_cols, graph_names):
    btn_type = "primary" if st.session_state.active_graph == name else "secondary"
    if col.button(name, width="stretch", type=btn_type):
        st.session_state.active_graph = name

top_10_overall = df_final.nlargest(10, "Upside/Downside (%)").copy()
top2_per_sector = (
    df_final.sort_values(["Sector", "Upside/Downside (%)"], ascending=[True, False])
    .groupby("Sector", group_keys=False)
    .head(2)
    .copy()
)
top2_per_sector["SectorRank"] = top2_per_sector.groupby("Sector").cumcount() + 1
top2_per_sector["DisplayLabel"] = top2_per_sector.apply(
    lambda r: f"{r['Ticker']} (#{r['SectorRank']} {r['Sector'].split('/')[0]})", axis=1
)

def _weighted_drivers(df_sub: pd.DataFrame) -> pd.DataFrame:
    out = []
    for _, row in df_sub.iterrows():
        sw = SECTOR_PROFILES[row["Sector"]]["signal_weights"]
        out.append({
            "Fund_Contrib": abs(sw["fund"] * row["Fund Score"]),
            "Macro_Contrib": abs(sw["macro"] * row["Sector Macro"]),
            "News_Contrib": abs(sw["news"] * row["News Score"]),
        })
    return pd.concat([df_sub.reset_index(drop=True), pd.DataFrame(out)], axis=1)

drivers_top10 = _weighted_drivers(top_10_overall)
drivers_top2 = _weighted_drivers(top2_per_sector)

choice = st.session_state.active_graph
if choice == "Sector Leaders":
    fig = render_graph_1(df_final)
elif choice == "Overall Top 10":
    fig = render_graph_2(top_10_overall)
elif choice == "Top 2 Per Sector":
    fig = render_graph_3(top2_per_sector)
else:
    fig = render_graph_4(drivers_top10, drivers_top2)

st.pyplot(fig, width="stretch")
plt.close(fig)
