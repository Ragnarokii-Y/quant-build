"""Exploratory Huber portfolio tests on the December 7 handoff."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent / "pr7-68-month"
WORK = BASE.parents[2]
ROOT = WORK / "dev_results/portfolio-study"
sys.path.insert(0, str(WORK / "code"))
sys.path.insert(0, str(BASE))
import backtest as bt
from benchmark import compare


def panel_path():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    return args.panel


def prepare(panel_path, extended=True):
    predictions = WORK / "results/predictions.parquet"
    if hashlib.sha256(predictions.read_bytes()).hexdigest() != "68d1722210ba371a6d6e39da74c4ec465721284f44bb295297a6de673f002e5c":
        raise ValueError("Expected the frozen PR7 prediction snapshot")
    pred = bt._load_predictions(predictions)
    inactive, allocations, sales, delayed = bt._load_corporate_actions(ROOT / "settlements.json", pred)
    # Eligibility-only entries retain any observed course return for the prior month.
    allocations = {key: value for key, value in allocations.items() if value is not None}
    panel = pd.read_parquet(panel_path, columns=["eom", "permno", "prc"])
    panel["eom"] = pd.to_datetime(panel.eom)
    prices = panel.set_index(["permno", "eom"]).prc
    events = json.loads(Path(__file__).with_name("events.json").read_text(encoding="utf-8"))
    for event in (events if extended else []):
        key = event["permno"]
        stop = pd.Timestamp(event["first_ineligible_month"])
        inactive[key] = stop
        month = stop - pd.offsets.MonthBegin()
        if event["positions"]:
            start = pred.loc[(pred.date == month) & (pred.permno == key), "prc"].item()
            allocations[month, key] = {None: event["positions"][0]["usd_per_old_share"] / start}
        elif "shares" in event:
            start = pred.loc[(pred.date == month) & (pred.permno == key), "prc"].item()
            successor = event["successor"]
            ratio = event["shares"] / start
            allocations[month, key] = {successor: ratio * prices[successor, stop - pd.Timedelta(days=1)],
                                       None: ratio * event["distribution"]}
    stops = pred.permno.map(inactive)
    pool = pred.loc[stops.isna() | (pred.date < stops)].copy()
    pool = pool.sort_values(["date", "pred_huber", "permno"], ascending=[True, False, True])
    return pool, allocations, sales, delayed


def choose(pool, name, size, long_share):
    if long_share < 1:
        selected = pd.concat([pool.head(75), pool.tail(75)]).copy()
        selected["weight"] = np.repeat([long_share / 75, -(1 - long_share) / 75], 75)
    else:
        selected = pool.head(size).copy()
        selected["weight"] = 1 / size
        if name == "rank":
            selected["weight"] = np.linspace(3, 1, size) / (2 * size)
        if name == "tiers":
            selected["weight"] = np.repeat([3, 2, 1], 50) / 300
    assert len(selected) == size and selected.permno.is_unique
    assert np.isclose(selected.weight.abs().sum(), 1)
    return selected.set_index("permno", drop=False)


def signal_bands(pool):
    observations = []
    for date, group in pool.groupby("date"):
        scores = group.pred_huber
        observations.append(dict(date=date, breadth=(scores > 0).mean(),
                                 gap=scores.iloc[:100].mean() - scores.iloc[100:200].mean()))
    signals = pd.DataFrame(observations).set_index("date")
    history = signals.shift().rolling(12)
    bands = (signals > history.quantile(2 / 3)).astype(int)
    bands -= (signals < history.quantile(1 / 3)).astype(int)
    return bands


def main():
    panel = panel_path()
    expanded = prepare(panel)
    frozen = prepare(panel, extended=False)
    original = pd.read_csv(BASE / "monthly.csv", parse_dates=["date"])
    original = original.loc[(original.cost_bps == 10)]
    paths = []
    holdings = []
    specs = [("top100", 100, 1), ("top150", 150, 1), ("top200", 200, 1),
             ("rank", 150, 1), ("tiers", 150, 1), ("ls50", 150, .5),
             ("ls70", 150, .7), ("ls30", 150, .3)]
    specs.extend([("dynamic_count", 150, 1), ("dynamic_ls", 150, .5),
                  ("original_buffer", 150, 1), ("fixed_buffer", 150, 1), ("dynamic_buffer", 150, 1),
                  ("ridge_direct", 150, 1), ("ridge_buffer", 150, 1),
                  ("original_ridge_direct", 150, 1), ("original_ridge_buffer", 150, 1)])
    reference = {"original_ridge_direct": "A_", "top150": "B_",
                 "original_ridge_buffer": "C_", "original_buffer": "D_"}
    bands = signal_bands(expanded[0])
    for name, size, share in specs:
        pool, allocations, sales, delayed = frozen if name.startswith("original_") else expanded
        months = []
        previous = None
        for date, group in pool.groupby("date"):
            if name in ("dynamic_count", "dynamic_buffer"):
                size = 150 - 50 * int(bands.loc[date, "gap"])
            if name == "dynamic_ls":
                share = .5 + .2 * bands.loc[date, "breadth"]
            if name.endswith("_buffer") or "ridge" in name:
                score = "pred_ridge" if "ridge" in name else "pred_huber"
                selected = bt._select_holdings(group, score, size, round(2 * size / 3),
                                               round(4 * size / 3), name.endswith("_buffer"), previous)
                previous = set(selected.index)
            else:
                selected = choose(group, name, size, share)
            rf = group.risk_free.iloc[0]
            for key in selected.index:
                if (date, key) in allocations:
                    parts = allocations[date, key]
                    if previous is not None:
                        previous.discard(key)
                        previous.update(k for k, v in parts.items() if k is not None and v > 0)
                    total = sum(parts.values()) - 1 if parts is not None else np.nan
                    selected.loc[key, ["stock_return", "stock_exret"]] = [total, total - rf]
            missing = selected.stock_return.isna() | selected.stock_exret.isna()
            if missing.any():
                raise ValueError((name, date, selected.index[missing].tolist()))
            weight = selected.weight
            summary = dict(date=date, risk_free=rf, strategy=name, missing_holdings=0,
                           standalone_gross_return=rf + weight.dot(selected.stock_exret),
                           net_exposure=weight.sum(), holding_count=len(selected))
            months.append((summary, selected))
            holdings.append(selected[["date","permno","weight","pred_huber","stock_return"]].assign(strategy=name))
        for fee in [0, 10, 25, 50]:
            for borrow in ([0, .02, .05] if share < 1 and fee == 10 else [0]):
                result = bt._account_path(months, fee, allocations, sales, delayed, borrow)
                frame = pd.DataFrame(result).assign(annual_borrow=borrow)
                np.testing.assert_allclose(frame.net_return,
                    frame.gross_return - fee / 10000 * frame.traded
                    - (1 - frame.net_exposure) / 2 * borrow / 12, atol=1e-12)
                np.testing.assert_allclose(frame.wealth, (1 + frame.net_return).cumprod())
                if name in reference and fee == 10:
                    prefix = reference[name]
                    ref = original[original.strategy.str.startswith(prefix)].sort_values("date")
                    assert frame.date.tolist() == ref.date.tolist()
                    for col in ["net_return", "traded", "wealth"]:
                        np.testing.assert_allclose(frame[col], ref[col], atol=1e-10, rtol=0)
                assert frame.status.eq("evaluated").all()
                paths.append(frame)
    monthly = pd.concat(paths, ignore_index=True)
    focus = monthly.query("cost_bps == 10 and annual_borrow == 0").copy()
    focus = focus[focus.strategy.isin(["ridge_direct", "ridge_buffer", "top150", "fixed_buffer",
                                       "original_buffer", "dynamic_count", "dynamic_buffer"])]
    focus[["date","strategy","holding_count","gross_return","traded","cost","net_return","wealth",
           "drawdown"]].to_csv(ROOT / "comparison_monthly.csv", index=False, float_format="%.12g")
    market = pd.read_csv(BASE / "sptr_monthly.csv", parse_dates=["date"], index_col="date")
    summaries = []
    for (fee, borrow), frame in monthly.groupby(["cost_bps","annual_borrow"]):
        returns = frame.pivot(index="date", columns="strategy", values="net_return")
        returns["Cash"] = frame.groupby("date").risk_free.first()
        returns["SPTR"] = market.SPTR
        stats = compare(returns)
        stats["cost_bps"] = fee
        stats["mean_traded"] = [frame.loc[(frame.strategy == row.strategy) & (frame.date >= pd.Timestamp(row.start)), "traded"].mean() for row in stats.itertuples()]
        stats["annual_borrow"] = borrow
        summaries.append(stats[stats.strategy.isin(frame.strategy)])
    results = pd.concat(summaries)
    results.to_csv(ROOT / "summary.csv", index=False)
    monthly.to_csv(ROOT / "monthly.csv", index=False)
    pd.concat(holdings, ignore_index=True).to_parquet(ROOT / "holdings.parquet", index=False)
    print(results.query("cost_bps == 10 and months == 68")[["strategy","annual_borrow","cumulative","sharpe","max_drawdown"]].round(5).to_string(index=False))


if __name__ == "__main__":
    main()
