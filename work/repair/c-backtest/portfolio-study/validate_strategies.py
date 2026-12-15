"""Run sensitivity, beta and cost checks for the frozen December 15 portfolio study."""
import numpy as np
import pandas as pd

from experiments import choose, prepare, panel_path, bt, ROOT, BASE


def apply_outcomes(selected, date, rf, allocations):
    for permno in selected.index:
        allocation = allocations.get((date, permno))
        if allocation is not None:
            total = sum(allocation.values()) - 1
            selected.loc[permno, ["stock_return", "stock_exret"]] = [total, total - rf]
    if not np.isfinite(selected[["stock_return", "stock_exret"]].to_numpy(dtype=float)).all():
        raise ValueError(f"{date}: selected security missing a resolved outcome")


def formation_beta(selected, fill_one):
    # Main case uses the observed mean within the same equal-weight leg.
    long = selected.loc[selected.weight > 0, "beta_60m"]
    short = selected.loc[selected.weight < 0, "beta_60m"]
    long_mean = long.fillna(1).mean() if fill_one else long.mean()
    short_mean = short.fillna(1).mean() if fill_one else short.mean()
    return float(long_mean), float(short_mean) if len(short) else 0.0, float(long.notna().mean()), (
        float(short.notna().mean()) if len(short) else np.nan
    )


def experiment(name, calendar, sizes, long_share, actions, beta_target=False):
    allocations, sales, delayed = actions
    months = []
    for date, group in calendar:
        selected = choose(group, name, int(sizes.loc[date]), long_share)
        rf = float(group.risk_free.iloc[0])
        long_beta, short_beta, long_coverage, short_coverage = formation_beta(
            selected, fill_one=name == "beta_matched_fill_one")
        if beta_target:
            if min(long_beta, short_beta) <= 0 or not np.isfinite(long_beta + short_beta):
                raise ValueError(f"{date}: cannot beta-match two positive leg exposures")
            long_budget = short_beta / (long_beta + short_beta)
            selected["weight"] = np.where(selected.weight > 0, long_budget / 75,
                                          -(1 - long_budget) / 75)
        weights = selected.weight
        short = weights < 0
        if any((date, permno) in sales for permno in selected.index[short]):
            raise ValueError("An in-month short exchange sale requires separate accounting")
        apply_outcomes(selected, date, rf, allocations)
        long_budget = float(weights[~short].sum())
        short_budget = -float(weights[short].sum())
        formation = long_budget * long_beta - short_budget * short_beta
        np.testing.assert_allclose(long_budget + short_budget, 1, atol=1e-12)
        if beta_target:
            np.testing.assert_allclose(formation, 0, atol=1e-12)
        summary = dict(date=date, strategy=name, risk_free=rf, missing_holdings=0,
                       standalone_gross_return=rf + weights.dot(selected.stock_exret),
                       holding_count=len(selected), net_exposure=long_budget - short_budget,
                       short_weight=short_budget, long_beta=long_beta, short_beta=short_beta,
                       long_beta_coverage=long_coverage, short_beta_coverage=short_coverage,
                       formation_beta=formation)
        months.append((summary, selected))

    results = []
    for borrow in ([0, .02, .05] if long_share < 1 else [0]):
        frame = pd.DataFrame(bt._account_path(months, 10, allocations, sales, delayed, borrow))
        if not frame.status.eq("evaluated").all() or not frame.locked_weight_at_open.eq(0).all():
            raise ValueError(f"{name}: check coverage and delayed sale accounting")
        expected_cost = frame.traded / 1000 + frame.short_weight * borrow / 12
        np.testing.assert_allclose(frame.cost, expected_cost, atol=1e-12)
        np.testing.assert_allclose(frame.wealth, (1 + frame.net_return).cumprod(), atol=1e-12)
        results.append(frame.assign(annual_borrow=borrow))
    return pd.concat(results, ignore_index=True)


def blocks(n, length, reps=2000):
    starts = np.random.default_rng(2026).integers(
        n - length + 1, size=(reps, (n + length - 1) // length))
    return (starts[:, :, None] + np.arange(length)).reshape(reps, -1)[:, :n]


def paired_mean(frame, length=6):
    values = frame.to_numpy(dtype=float)
    means = values[blocks(len(frame), length)].mean(axis=1)
    limits = np.quantile(means, [.025, .975], axis=0)
    return {f"{col}_{metric}": float(vec[i])
            for i, col in enumerate(frame.columns)
            for metric, vec in zip(("mean", "low", "high"), (values.mean(axis=0), *limits))}


def performance(returns, cash):
    nav = (1 + returns).cumprod()
    excess = returns - cash
    return dict(cumulative=nav.iloc[-1] - 1,
                sharpe=np.sqrt(12) * excess.mean() / excess.std(),
                drawdown=(nav / nav.cummax().clip(lower=1) - 1).min())


def verify_path(new, prior, strategy):
    for column in ["net_return", "traded", "wealth"]:
        np.testing.assert_allclose(new[column], prior.loc[strategy, column], atol=1e-10, rtol=0)


def dynamic_analysis(paths):
    base = paths["top150"].set_index("date").net_return
    cash = paths["top150"].set_index("date").risk_free
    rows = []
    windows = {"full": base.index, "active_2022_on": base.loc["2022":].index,
               "2022_2023": base.loc["2022":"2023"].index,
               "2024_on": base.loc["2024":].index}
    for name, result in paths.items():
        if not name.startswith("dynamic_count"):
            continue
        path = result.set_index("date")
        for period, dates in windows.items():
            this = path.loc[dates]
            bench = base.loc[dates]
            other = performance(bench, cash.loc[dates])
            diff = (this.net_return - bench).to_frame("net_difference")
            base_path = paths["top150"].set_index("date").loc[dates]
            for length in (3, 6, 12) if name == "dynamic_count_12_tercile" else (6,):
                rows.append(dict(strategy=name, period=period, months=len(dates),
                                 block_months=length, count_100=this.holding_count.eq(100).sum(),
                                 count_150=this.holding_count.eq(150).sum(),
                                 count_200=this.holding_count.eq(200).sum(),
                                 mean_extra_traded=(this.traded - base_path.traded).mean(),
                                 mean_extra_cost=(this.cost - base_path.cost).mean(),
                                 **performance(this.net_return, cash.loc[dates]),
                                 **{f"base_{key}": val for key, val in other.items()},
                                 **paired_mean(diff, length)))
    return pd.DataFrame(rows)


def slope(x, y):
    xc = x - x.mean(axis=-1, keepdims=True)
    yc = y - y.mean(axis=-1, keepdims=True)
    return (xc * yc).sum(axis=-1) / (xc ** 2).sum(axis=-1)


def beta_analysis(paths, market):
    rows = []
    for name, result in paths.items():
        for borrow, part in result.groupby("annual_borrow"):
            x = market.loc[part.date].to_numpy() - part.risk_free.to_numpy()
            y = part.net_excess_return.to_numpy()
            ix = blocks(len(part), 6)
            beta = slope(x, y)
            ci = np.quantile(slope(x[ix], y[ix]), [.025, .975])
            rows.append(dict(strategy=name, annual_borrow=borrow,
                             **performance(part.net_return, part.risk_free),
                             realized_beta=beta, beta_low=ci[0], beta_high=ci[1],
                             intercept_monthly=y.mean() - beta * x.mean(),
                             mean_formation_beta=part.formation_beta.mean(),
                             mean_abs_formation_beta=part.formation_beta.abs().mean(),
                             mean_long_beta_coverage=part.long_beta_coverage.mean(),
                             mean_short_beta_coverage=part.short_beta_coverage.mean(),
                             mean_net_exposure=part.net_exposure.mean(),
                             min_net_exposure=part.net_exposure.min(),
                             max_net_exposure=part.net_exposure.max()))
    return pd.DataFrame(rows)


def ranking_analysis(prior):
    rows = []
    for fee in (0, 10, 25, 50):
        base = prior.loc["top150"].query("cost_bps == @fee").set_index("date")
        for name in ("rank", "tiers"):
            path = prior.loc[name].query("cost_bps == @fee").set_index("date")
            delta = pd.DataFrame(dict(gross=path.gross_return - base.gross_return,
                                      cost=path.cost - base.cost,
                                      net=path.net_return - base.net_return))
            np.testing.assert_allclose(delta.net, delta.gross - delta.cost, atol=1e-12)
            rows.append(dict(strategy=name, cost_bps=fee,
                             mean_extra_traded=(path.traded - base.traded).mean(),
                             cumulative_net_gap=performance(path.net_return, path.risk_free)["cumulative"]
                             - performance(base.net_return, base.risk_free)["cumulative"],
                             **paired_mean(delta)))
    return pd.DataFrame(rows)


def main():
    pool, *actions = prepare(panel_path())
    calendar = list(pool.groupby("date", sort=True))
    dates = pd.DatetimeIndex([date for date, _ in calendar])
    assert dates.equals(pd.date_range("2021-01-01", "2026-08-01", freq="MS"))
    market = pd.read_csv(BASE / "sptr_monthly.csv", parse_dates=["date"], index_col="date").SPTR
    assert dates.equals(market.index)
    paths = {}
    beta_paths = {}
    prior = pd.read_csv(ROOT / "monthly.csv", parse_dates=["date"]).set_index("strategy")
    prior_ten = prior.query("cost_bps == 10 and annual_borrow == 0")
    fixed = pd.Series(150, index=dates)
    for name, share in [("top150", 1), ("ls50", .5), ("ls70", .7),
                        ("beta_matched", .5), ("beta_matched_fill_one", .5)]:
        matched = name.startswith("beta_matched")
        path = experiment(name, calendar, fixed, share, actions, beta_target=matched)
        beta_paths[name] = path
        if not matched:
            verify_path(path.query("annual_borrow == 0"), prior_ten, name)
    paths["top150"] = beta_paths["top150"]
    gap = pd.Series([group.pred_huber.iloc[:100].mean() - group.pred_huber.iloc[100:200].mean()
                     for _, group in calendar], index=dates)
    for lookback in (6, 12, 18, 24):
        history = gap.shift().rolling(lookback)
        for label, cut in [("tercile", 1 / 3), ("quartile", .25)]:
            high = gap > history.quantile(1 - cut)
            low = gap < history.quantile(cut)
            sizes = 150 - high.astype(int) * 50 + low.astype(int) * 50
            name = f"dynamic_count_{lookback}_{label}"
            paths[name] = experiment(name, calendar, sizes, 1, actions)
    verify_path(paths["dynamic_count_12_tercile"], prior_ten, "dynamic_count")
    holdings = pd.read_parquet(ROOT / "holdings.parquet", columns=["strategy", "date", "permno"])
    baseline = holdings.loc[holdings.strategy == "top150", ["date", "permno"]]
    for name in ("rank", "tiers"):
        sample = holdings.loc[holdings.strategy == name, ["date", "permno"]]
        pd.testing.assert_frame_equal(sample.reset_index(drop=True), baseline.reset_index(drop=True))
    contrasts = []
    for fee in (0, 10, 25, 50):
        runs = prior.query("annual_borrow == 0 and cost_bps == @fee")
        for left, right in [("dynamic_buffer", "dynamic_count"), ("fixed_buffer", "top150"),
                            ("dynamic_count", "fixed_buffer"), ("dynamic_count", "top150")]:
            a, b = [runs.loc[name].set_index("date") for name in (left, right)]
            assert a.index.equals(b.index)
            cols = ["net_return", "gross_return", "cost", "traded"]
            diff = a[cols] - b[cols]
            contrasts.append(dict(cost_bps=fee, left=left, right=right,
                                  cumulative_diff=a.wealth.iloc[-1]-b.wealth.iloc[-1],
                                  wins=int((diff.net_return > 1e-12).sum()), **paired_mean(diff)))
    tables = {"buffer_effects": pd.DataFrame(contrasts),"dynamic_sensitivity": dynamic_analysis(paths),
              "beta_comparison": beta_analysis(beta_paths, market),
              "ranking_costs": ranking_analysis(prior.query("annual_borrow == 0")),
              "validation_monthly": pd.concat([*paths.values(), *(v for k, v in beta_paths.items() if k != "top150")])}
    for name, table in tables.items():
        table.to_csv(ROOT / f"{name}.csv", index=False, float_format="%.12g")


if __name__ == "__main__":
    main()
