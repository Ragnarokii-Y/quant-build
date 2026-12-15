"""Compare the published 10 bp paths with USD S&P 500 total returns."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
MONTHS = pd.date_range("2021-01-01", "2026-08-01", freq="MS")


def extract_market(html):
    text = html.read_text(encoding="utf-8")
    if "SPTR" not in text:
        raise ValueError("Check IVV benchmark ticker")
    start = text.index('{"name":"benchmarkData","fullName":"performance.benchmarkData"')
    series, _ = json.JSONDecoder().raw_decode(text[start:])
    dates = pd.to_datetime(list(map(str, series["asOfDate"])), format="%Y%m%d")
    levels = pd.Series(series["value"], index=dates, dtype=float).sort_index()
    levels = levels.loc["2020-12-31":"2026-08-28"]
    if not levels.index.is_unique or levels.index[-1] != pd.Timestamp("2026-08-28"):
        raise ValueError("Unexpected benchmark coverage")
    levels = levels.groupby(levels.index.to_period("M")).last()
    levels.index = levels.index.to_timestamp()
    returns = levels.pct_change(fill_method=None).iloc[1:]
    if not returns.index.equals(MONTHS) or not np.isfinite(returns).all():
        raise ValueError("Incomplete market path")
    return returns.rename("SPTR")


def compare(paths):
    if not paths.index.equals(MONTHS) or not np.isfinite(paths).all().all():
        raise ValueError("Expected complete aligned returns")
    records = []
    for skip in (0, 1, 3):
        part = paths.iloc[skip:]
        wealth = (1 + part).cumprod()
        drawdown = wealth / wealth.cummax().clip(lower=1) - 1
        total = wealth.iloc[-1] - 1
        excess = part.sub(part["Cash"], axis=0)
        for name in paths:
            vol = excess[name].std()
            records.append(dict(
                start=part.index[0].strftime("%Y-%m"), months=len(part), strategy=name,
                cumulative=total[name], gap_vs_sptr=total[name] - total["SPTR"],
                cagr=wealth[name].iloc[-1] ** (12 / len(part)) - 1,
                volatility=part[name].std() * np.sqrt(12),
                sharpe=excess[name].mean() * np.sqrt(12) / vol if vol else np.nan,
                max_drawdown=drawdown[name].min(),
                months_above_sptr=int((part[name] > part["SPTR"]).sum())))
    return pd.DataFrame(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ivv-html", type=Path)
    args = parser.parse_args()
    data = pd.read_csv(ROOT / "monthly.csv", parse_dates=["date"])
    data = data.loc[data.cost_bps == 10]
    paths = data.pivot(index="date", columns="strategy", values="net_return")
    if paths.shape != (68, 4) or not data.status.eq("evaluated").all():
        raise ValueError("Check the original 10 bp backtest")
    paths["Cash"] = data.groupby("date").risk_free.first()
    market_file = ROOT / "sptr_monthly.csv"
    market = (extract_market(args.ivv_html) if args.ivv_html else
              pd.read_csv(market_file, parse_dates=["date"], index_col="date")["SPTR"])
    paths["SPTR"] = market
    result = compare(paths)
    if args.ivv_html:
        market.to_csv(market_file, index_label="date")
    result.to_csv(ROOT / "benchmark_summary.csv", index=False, float_format="%.10f")
