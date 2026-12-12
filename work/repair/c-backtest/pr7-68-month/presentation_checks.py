"""Recompute aggregate slide evidence from the repaired evaluation. No raw export."""
import argparse
from hashlib import sha256
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PRED_SHA = "68d1722210ba371a6d6e39da74c4ec465721284f44bb295297a6de673f002e5c"


def correlations(panel, predictions, fits, config):
    """Recover the annual model inputs independently, then verify every score."""
    cols = config["feature_sets"]["classic_10"]
    raw = pd.read_parquet(panel, columns=["permno", "eom", "me", "prc", "ret", "ret_exc", *cols])
    raw["date"] = (pd.to_datetime(raw.eom).dt.to_period("M") + 1).dt.to_timestamp()
    limits = config["universe_filter"]
    pool = raw.loc[(raw.me >= limits["min_me"]) & (raw.prc >= limits["min_prc"])]
    x = pool.set_index(["date", "permno"])[cols].astype(float).replace([np.inf, -np.inf], np.nan)
    pred = predictions.set_index(["date", "permno"])
    test = x.loc[pred.index]
    z = []
    for year, sample in test.groupby(test.index.get_level_values(0).year):
        past = x.loc[x.index.get_level_values(0).year < year]
        lo, hi = past.quantile(.01), past.quantile(.99)
        clipped = past.clip(lo, hi, axis=1)
        med = clipped.median().fillna(0)
        filled = clipped.fillna(med)
        current = sample.clip(lo, hi, axis=1).fillna(med)
        scaled = (current - filled.mean()) / filled.std(ddof=0).replace(0, 1)
        scaled.loc[:, past.isna().all()] = 0.
        for name in ("ridge", "huber"):
            fit = fits.loc[(fits.forecast_year == year) & (fits.model_name == name)].iloc[0]
            forecast = scaled.to_numpy() @ fit[["coef_" + c for c in cols]].to_numpy(float) + fit.intercept
            np.testing.assert_allclose(forecast, pred.loc[sample.index, "pred_" + name], atol=1e-9, rtol=1e-8)
        z.append(scaled)
    pairs = test.notna().astype(int)
    n = (pairs.T @ pairs).to_numpy()[np.triu_indices(len(cols), 1)]
    # Diagnostic only. Next-row joins never determine the investable universe.
    tails = predictions.nlargest(3, "stock_exret")
    quotes = raw.set_index(["permno", "date"])
    for item in tails.itertuples():
        nxt = quotes.loc[(item.permno, item.date + pd.offsets.MonthBegin(1)), :]
        np.testing.assert_allclose([nxt.prc / item.prc - 1, nxt.ret, nxt.ret_exc],
                                   [item.stock_return, item.stock_return, item.stock_exret], atol=1e-6)
    return dict(features=cols, raw=test.corr().round(2).values.tolist(),
                scaled=pd.concat(z).corr().round(2).values.tolist(),
                pairCounts=[int(n.min()), int(n.max())],
                tailWeight=float(tails.stock_exret.iloc[0]**2 / predictions.stock_exret.pow(2).sum()))


def attribution(out, monthly):
    holdings = pd.read_parquet(out / "holdings.parquet")
    stocks = holdings.loc[holdings.strategy == "D_Huber_Buffer"].copy()
    months = monthly[(monthly.strategy == "D_Huber_Buffer") & (monthly.cost_bps == 10)].set_index("date")
    dates = pd.date_range("2021-01-01", "2026-08-01", freq="MS")
    pd.testing.assert_index_equal(pd.DatetimeIndex(months.index), dates, check_names=False, exact=False)
    if stocks.duplicated(["date", "permno"]).any() or stocks.stock_exret.isna().any():
        raise ValueError("Unresolved or duplicate D holding.")
    if len(stocks) != 68*150 or not stocks.groupby("date").size().reindex(dates).eq(150).all():
        raise ValueError("Expected 150 holdings in each of 68 months.")
    stocks["value"] = stocks.weight * stocks.stock_exret * stocks.date.map(1 - months.locked_weight_at_open)
    contribution = stocks.groupby("permno").value.sum().sort_values(ascending=False)
    excess = months.net_excess_return
    np.testing.assert_allclose(stocks.groupby("date").value.sum().values - months.cost.values,
                               excess.values, atol=1e-11)
    table = pd.read_csv(out / "attribution_and_bootstrap.csv")
    primary = table[table.scope == "D_own_prefix"]
    top = primary[primary.section == "top_security"].sort_values("rank")
    best = primary[primary.section == "top_month"].sort_values("rank")
    if top.permno.tolist() != contribution.index[:5].tolist() or best.date.tolist() != list(excess.nlargest(3).index.strftime("%Y-%m")):
        raise ValueError("Attribution ranking disagrees with evaluate.py.")
    for series, check in ((contribution, top), (excess, best)):
        expected = series.nlargest(len(check))
        np.testing.assert_allclose(check.estimate, expected)
        np.testing.assert_allclose(check.share_of_positive, expected / series.clip(lower=0).sum())
    jan = stocks.loc[stocks.date.eq("2023-01-01"), "stock_exret"].sort_values(ascending=False)
    return dict(stockShare=top.share_of_positive.sum(), monthShare=best.share_of_positive.sum(),
                stockCount=len(contribution), positives=int((excess > 0).sum()),
                leaders=list(zip(top.ticker, top.estimate)), best=list(zip(best.date, best.estimate)),
                stock=(contribution*100).round(6).tolist(),
                period=(excess*100).round(6).tolist(),
                month=(jan*100).round(6).tolist())


def evidence(out, panel):
    if sha256((out / "predictions.parquet").read_bytes()).hexdigest() != PRED_SHA:
        raise ValueError("Use the PR #7 prediction snapshot specified in README.md.")
    for name in ("monthly.csv", "scorecard.csv"):
        pd.testing.assert_frame_equal(pd.read_csv(out / name), pd.read_csv(HERE / name),
                                      check_dtype=False, atol=1e-11, rtol=1e-11)
    cfg = json.loads((HERE.parents[2] / "code/config.json").read_text(encoding="utf-8-sig"))
    pred = pd.read_parquet(out / "predictions.parquet")
    fits = pd.read_csv(out / "model_fits.csv")
    monthly = pd.read_csv(out / "monthly.csv", parse_dates=["date"])
    ranks = pred.dropna(subset=["stock_exret"]).groupby("date")[["stock_exret", "pred_ridge", "pred_huber"]].rank(method="average")
    ic = ranks.groupby(pred.date).apply(lambda g: g.corr().iloc[0, 1:])
    ic.columns = ["ridge", "huber"]
    return dict(attr=attribution(out, monthly), corr=correlations(panel, pred, fits, cfg),
                annual=(100 * ic.groupby(ic.index.year).mean()).to_dict("list"),
                periods=(100 * ic.groupby(ic.index.year == 2026).mean()).to_dict("list"),
                example=(100 * ic.loc["2023-01-01"]).to_dict())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Repaired evaluate.py output directory")
    parser.add_argument("--panel", type=Path, required=True, help="Local course panel")
    args = parser.parse_args()
    results = evidence(args.output, args.panel)
    deck = (HERE.parents[3] / "ai_studio_code.html").read_text(encoding="utf-8-sig")
    payload = re.search(r'<script[^>]+id="chartData"[^>]*>(.*?)</script>', deck, re.S)
    if not payload:
        raise ValueError("Missing embedded chartData.")
    charts = json.loads(payload.group(1))
    for key in ("stock", "month", "period", "stockShare", "monthShare"):
        np.testing.assert_allclose(results["attr"][key], charts["attr"][key], atol=1e-10, rtol=0)
    for model in results["annual"]:
        np.testing.assert_allclose(results["annual"][model], charts["annual"][model], atol=1e-10)
    np.testing.assert_allclose(results["corr"]["scaled"], charts["factorScaled"], atol=1e-10)
    print(json.dumps(results, ensure_ascii=False, allow_nan=False, indent=2))
