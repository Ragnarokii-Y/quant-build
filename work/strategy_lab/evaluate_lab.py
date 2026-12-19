from setup_lab import P, out, cache, np, pd

a = pd.read_csv(out / "monthly.csv", parse_dates=["date"])
a = pd.concat(
    [
        a,
        pd.read_csv(out / "joint_monthly.csv", parse_dates=["date"]),
        pd.read_csv(out / "second_monthly.csv", parse_dates=["date"]),
    ],
    ignore_index=True,
)
assert not a.duplicated(["strategy", "date", "fee", "borrow"]).any()
np.testing.assert_allclose(
    a.net, a.rf + a.long_ex + a.short_ex + a.other - a.cost, atol=1e-10
)
a = a[~a.strategy.str.startswith("direct_")].copy()
assert (a.groupby(["strategy", "fee", "borrow"]).size() == 68).all()
base = a.query("strategy=='top150' and fee==10").copy()
base["strategy"] = "SPTR"
base["net"] = base.sptr
base["wealth"] = (1 + base.net).cumprod()
base["dd"] = base.wealth / base.wealth.cummax().clip(lower=1) - 1
base = base[["strategy", "date", "net", "wealth", "dd", "sptr", "rf", "fee", "borrow"]]
a = pd.concat([a, base], ignore_index=True)
rng = np.random.default_rng(2026)
idx = ((rng.integers(0, 68, (5000, 12, 1)) + np.arange(6)) % 68).reshape(5000, -1)[
    :, :68
]


def interval(x):
    return np.quantile(x, [0.025, 0.975])


def cum(x):
    return np.prod(1 + x) - 1


def ratio(x):
    return x.mean() / x.std(ddof=1) * np.sqrt(12) if x.std() > 1e-12 else np.nan


def regress(y, x):
    b = ((x - x.mean()) * (y - y.mean())).sum() / ((x - x.mean()) ** 2).sum()
    X = x[idx]
    Y = y[idx]
    xm = X.mean(1)
    ym = Y.mean(1)
    bb = ((X - xm[:, None]) * (Y - ym[:, None])).sum(1) / ((X - xm[:, None]) ** 2).sum(
        1
    )
    lo, hi = interval(ym - xm * bb)
    bl, bh = interval(bb)
    return dict(
        beta=b,
        beta_low=bl,
        beta_high=bh,
        alpha=y.mean() - b * x.mean(),
        alpha_low=lo,
        alpha_high=hi,
    )


rows = []
phases = []
for (name, fee, borrow), g in a.groupby(["strategy", "fee", "borrow"]):
    r = g.net
    active = r - g.sptr
    w = g.wealth
    np.testing.assert_allclose(w, (1 + r).cumprod(), atol=1e-10)
    x = dict(
        strategy=name,
        fee=fee,
        borrow=borrow,
        cumulative=cum(r),
        gap=cum(r) - cum(g.sptr),
        cagr=w.iloc[-1] ** (12 / 68) - 1,
        mean=r.mean(),
        arithmetic=r.mean() * 12,
        vol=r.std() * np.sqrt(12),
        sharpe=ratio(r - g.rf),
        mdd=g.dd.min(),
        trough=g.date.loc[g.dd.idxmin()],
        best=r.max(),
        best_date=g.date.loc[r.idxmax()],
        worst=r.min(),
        worst_date=g.date.loc[r.idxmin()],
        wins=(active > 0).sum(),
        active=active.mean() * 12,
        te=active.std() * np.sqrt(12),
        ir=ratio(active),
        **regress((r - g.rf).values, (g.sptr - g.rf).values),
    )
    for c in [
        "traded",
        "n",
        "long_count",
        "short_count",
        "G",
        "N",
        "long_ex",
        "short_ex",
        "other",
        "cost",
        "borrow_cost",
        "beta_coverage",
        "beta_fill",
        "hit",
        "high_weight",
    ] + [c for c in g if c.endswith("_tilt")]:
        x[c] = g[c].mean()
    rows.append(x)
    if fee == 10 and borrow == 0:
        for tag, f in [
            ("from_2022", g.date.dt.year >= 2022),
            ("after_Q1", g.date >= "2021-04-01"),
            ("through_2025", g.date.dt.year <= 2025),
            ("no_last", g.date < "2026-08-01"),
        ] + [(str(y), g.date.dt.year == y) for y in range(2021, 2027)]:
            phases.append(
                dict(
                    strategy=name,
                    window=tag,
                    n=f.sum(),
                    net=cum(r[f]),
                    market=cum(g.sptr[f]),
                    diff=cum(r[f]) - cum(g.sptr[f]),
                )
            )
s = pd.DataFrame(rows).rename(columns={"n": "holdings"})
s.to_csv(out / "summary.csv", index=False)
pd.DataFrame(phases).to_csv(out / "subperiods.csv", index=False)
core = s[(s.fee == 10) & (s.borrow == 0)]
print(
    core[["strategy", "cumulative", "sharpe", "mdd", "traded", "beta"]]
    .round(4)
    .to_string(index=False)
)
core.to_csv(out / "core.csv", index=False)
main = a[(a.fee == 10) & (a.borrow == 0)]
p = main.pivot(index="date", columns="strategy", values="net")
p.to_csv(out / "returns.csv")


def paired(x, u, v):
    samples = x[idx].mean(axis=1)
    low, high = interval(samples)
    pval = ((abs(samples - x.mean()) >= abs(x.mean())).sum() + 1) / (len(samples) + 1)
    return dict(
        test=u,
        reference=v,
        monthly=x.mean(),
        low=low,
        high=high,
        p=pval,
        wins=(x > 0).sum(),
    )


tests = []
for group, ref in [
    (
        [
            "re_robust",
            "re_rank",
            "re_mix",
            "re_square",
            "re_momentum",
            "fixed_buffer",
            "dynamic_count",
            "h_risk",
            "h_cost",
            "h_signal",
        ],
        "top150",
    ),
    (["re_mix_risk", "re_mix_cost", "re_mix_signal"], "re_mix"),
    (["h_ls_beta"], "h_ls_equal"),
    (["re_mix_ls_beta"], "h_ls_beta"),
    (["scaled_count"] + [f"Q{i}" for i in range(2026, 2031)], "dynamic_count"),
    (["re_mix_signal", "top150", "dynamic_count", "h_signal", "re_momentum"], "SPTR"),
]:
    for name in group:
        tests.append(paired((p[name] - p[ref]).values, name, ref))


def adjust(data, path):
    z = pd.DataFrame(data).sort_values("p")
    z["holm_p"] = (z.p * np.arange(len(z), 0, -1)).cummax().clip(upper=1)
    z.to_csv(out / path, index=False)


adjust(tests, "paired.csv")
round_two = []
for sc in ["re_local_tree", "re_local_rank", "re_momentum"]:
    for name, refname in [
        (sc, "top150"),
        (sc + "_cost", sc),
        (sc + "_cost", "SPTR"),
        (sc + "_ls_beta", "h_ls_beta"),
    ]:
        round_two.append(paired((p[name] - p[refname]).values, name, refname))
adjust(round_two, "second_tests.csv")
adjust(
    [
        paired((p[k] - p[ref]).values, k, ref)
        for k in ["joint_mom", "joint_adaptive"]
        for ref in ["re_momentum_cost", "SPTR", "dynamic_count"]
    ],
    "joint_tests.csv",
)
ic = pd.read_csv(out / "ic.csv")
adjust(
    [
        paired((ic[k] - ic.h).values, k, "h")
        for k in ["ridge", "square", "robust", "rank", "mix"]
    ],
    "ic_tests.csv",
)
cov = pd.read_csv(out / "coverage.csv")
cov["unavailable"] = cov.missing.gt(0)
cov.groupby("model").agg(
    missing=("missing", "sum"),
    months_lost=("unavailable", "sum"),
    core_ic=("core_ic", "mean"),
    overlap=("overlap_h150", "mean"),
    evaluable_gross=("direct_gross", "mean"),
).to_csv(out / "coverage_summary.csv")
h = pd.read_parquet(cache / "holdings.parquet")
h = pd.concat(
    [
        h,
        pd.read_parquet(cache / "joint_holdings.parquet"),
        pd.read_parquet(cache / "second_holdings.parquet"),
    ],
    ignore_index=True,
)
h = h[~h.strategy.str.startswith("direct_")]
by = h.groupby(["strategy", "permno"]).contribution.sum().reset_index()
z = by.groupby("strategy").apply(
    lambda t: pd.Series(
        dict(
            top5=t.contribution.nlargest(5).sum(),
            positive=t.contribution.clip(lower=0).sum(),
            names=len(t),
        )
    )
)
z["share"] = z.top5 / z.positive
z.to_csv(out / "concentration.csv")
ref = pd.read_csv(P / "summary.csv")
check = s.merge(
    ref,
    left_on=["strategy", "fee", "borrow"],
    right_on=["strategy", "cost_bps", "annual_borrow"],
    suffixes=("", "_ref"),
)
check = check[check.months == 68]
assert len(check) >= 24
np.testing.assert_allclose(check.cumulative, check.cumulative_ref, atol=1e-9)
np.testing.assert_allclose(check.sharpe, check.sharpe_ref, atol=1e-9)
print("verified paths", len(check), "complete strategies", len(core) - 1)
