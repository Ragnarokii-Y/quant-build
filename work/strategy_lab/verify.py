"""Verify the published aggregate results without stock-level inputs."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parent / "repair/c-backtest"


def check(folder):
    data = pd.read_csv(folder / "returns.csv", index_col="date", parse_dates=True)
    summary = pd.read_csv(folder / "summary.csv")
    core = pd.read_csv(folder / "core.csv").set_index("strategy")
    dates = pd.date_range("2021-01-01", periods=68, freq="MS")
    pd.testing.assert_index_equal(data.index, dates, check_names=False, exact=False)
    if (
        data.shape != (68, 40)
        or not np.isfinite(data).all().all()
        or (data <= -1).any().any()
    ):
        raise ValueError("Incomplete return panel or invalid wealth path")
    panel = summary.query("fee==10 and borrow==0").set_index("strategy")
    pd.testing.assert_frame_equal(core.sort_index(), panel.sort_index())
    if set(core.index) != set(data.columns):
        raise ValueError("Strategy names differ")
    paths = REFERENCE / "pr7-68-month"
    index = pd.read_csv(paths / "sptr_monthly.csv", parse_dates=["date"]).set_index(
        "date"
    )
    np.testing.assert_allclose(data.SPTR, index.loc[dates, "SPTR"], rtol=0, atol=1e-12)
    rf = (
        pd.read_csv(
            paths / "monthly.csv", parse_dates=["date"], usecols=["date", "risk_free"]
        )
        .groupby("date")
        .risk_free
    )
    if rf.nunique().max() != 1:
        raise ValueError("Risk-free rates vary within month")
    excess = data.sub(rf.first().loc[dates], axis=0)
    wealth = (1 + data).cumprod()
    metrics = {
        "cumulative": wealth.iloc[-1] - 1,
        "cagr": wealth.iloc[-1] ** (12 / 68) - 1,
        "gap": wealth.iloc[-1] - wealth.SPTR.iloc[-1],
        "mdd": (wealth / wealth.cummax().clip(lower=1) - 1).min(),
        "vol": data.std() * np.sqrt(12),
        "sharpe": excess.mean() / excess.std() * np.sqrt(12),
    }
    for col, v in metrics.items():
        np.testing.assert_allclose(
            v, core.loc[v.index, col], atol=1e-9, rtol=0, err_msg=col
        )
    ref = pd.read_csv(
        REFERENCE / "portfolio-study/comparison_monthly.csv", parse_dates=["date"]
    ).pivot(index="date", columns="strategy", values="net_return")
    shared = ref.columns.intersection(data.columns)
    if len(shared) != 6:
        raise ValueError("Expected six shared strategies")
    np.testing.assert_allclose(data[shared], ref.loc[dates, shared], atol=1e-9, rtol=0)
    ic = pd.read_csv(folder / "ic.csv", index_col=0, parse_dates=True)
    pred = pd.read_csv(folder / "prediction.csv").set_index("model")
    np.testing.assert_allclose(
        ic.loc[dates].mean(), pred.loc[ic.columns, "IC"], rtol=0, atol=1e-10
    )
    costs = pd.read_csv(folder / "fixed_weight_costs.csv")
    for row in costs[costs.fee == 10].itertuples():
        np.testing.assert_allclose(
            row.cumulative, core.loc[row.strategy, "cumulative"], atol=1e-10, rtol=0
        )
    print(
        "Verified 39 strategies + SPTR, 68 months, 408 benchmark returns and six IC series."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    check(parser.parse_args().results)
