"""Audit local results against the source ledger and export aggregate-only paper inputs."""

from setup_lab import P, raw, out, cache, np, pd, ex, bt, os, json
from scipy.optimize import brentq

os.environ["MPLCONFIGDIR"] = str(cache / "mpl")
import matplotlib as mpl

mpl.use("Agg")
mpl.rcParams["svg.hashsalt"] = "strategy-lab"
from matplotlib import pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import PercentFormatter

dest = out / "figures"
dest.mkdir(parents=True, exist_ok=True)
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#aabbc8",
    }
)
core = pd.read_csv(out / "core.csv").set_index("strategy")
r = pd.read_csv(out / "returns.csv", index_col=0, parse_dates=True)
assert r.shape == (68, 40) and r.notna().all().all()
valid = pd.read_csv(out / "validation.csv")
err = valid.max_deviation.max()
assert err < 1e-9
h = pd.concat(
    [
        pd.read_parquet(cache / (k + "holdings.parquet"))
        for k in ("", "second_", "joint_")
    ],
    ignore_index=True,
)
monthly = pd.concat(
    [
        pd.read_csv(out / (k + "monthly.csv"), parse_dates=["date"])
        for k in ("", "second_", "joint_")
    ],
    ignore_index=True,
)
a = monthly[
    (monthly.fee == 10)
    & (monthly.borrow == 0)
    & ~monthly.strategy.str.startswith("direct_")
].copy()
h = h[~h.strategy.str.startswith("direct_")].copy()
assert a.n.between(100, 200).all() and len(a) == 68 * 39
assert (
    not h.duplicated(["strategy", "date", "permno"]).any()
    and not h.stock_return.isna().any()
)
assert (
    h.groupby(["strategy", "date"]).size()
    == a.set_index(["strategy", "date"]).n.sort_index()
).all()
assert np.allclose(a.G, 1, atol=1e-9)
assert a.query("strategy=='joint_adaptive'").high_weight.max() < 0.010001
assert np.allclose(a.net, a.gross - a.traded * 0.001)
assert np.allclose(a.net, a.rf + a.long_ex + a.short_ex + a.other - a.cost)
_, alloc, sales, delays = ex.prepare(raw)
audit = {}
costs = []
for name in [
    "top150",
    "dynamic_count",
    "re_local_rank",
    "re_momentum",
    "re_momentum_cost",
    "joint_adaptive",
    "re_momentum_ls_beta",
    "h_ls_beta",
    "Q2026",
]:
    paths = a[a.strategy.eq(name)].set_index("date")
    batches = []
    for d, sel in h[h.strategy == name].groupby("date"):
        rf = paths.at[d, "rf"]
        sel = sel.set_index("permno")
        batches.append(
            (
                dict(
                    date=d,
                    risk_free=rf,
                    strategy=name,
                    missing_holdings=0,
                    standalone_gross_return=rf + sel.weight @ sel.stock_exret,
                ),
                sel,
            )
        )

    def replay(fee, annual=0):
        return pd.DataFrame(
            bt._account_path(batches, fee, alloc, sales, delays, annual)
        )

    ref = replay(10)
    for src, tgt in [("traded", "traded"), ("net_return", "net"), ("wealth", "wealth")]:
        np.testing.assert_allclose(ref[src], paths[tgt], atol=1e-10, rtol=0)
    audit[name] = float(np.max(np.abs(ref.wealth.values - paths.wealth.values)))
    if name.endswith("ls_beta"):
        for charge in [0.02, 0.05]:
            np.testing.assert_allclose(
                replay(10, charge).wealth,
                monthly[
                    (monthly.strategy == name)
                    & (monthly.fee == 10)
                    & (monthly.borrow == charge)
                ].wealth,
                atol=1e-10,
                rtol=0,
            )
    if name in ("re_momentum_cost", "joint_adaptive"):
        target = core.loc["SPTR", "cumulative"]
        f = lambda b: replay(b).wealth.iat[-1] - 1 - target
        for fee in [0, 5, 10, 25, 50]:
            costs.append(dict(strategy=name, fee=fee, cumulative=f(fee) + target))
        if f(0) > 0:
            b = brentq(f, 0, 10, xtol=0.0001)
            costs.append(dict(strategy=name, fee=b, cumulative=target))
pd.DataFrame(costs).to_csv(out / "fixed_weight_costs.csv", index=False)
z = pd.read_csv(P / "beta_comparison.csv")
for charge in [0, 0.02, 0.05]:
    ref = z[(z.strategy == "beta_matched") & (z.annual_borrow == charge)].iloc[0]
    path = monthly.query("strategy=='h_ls_beta' and fee==10 and borrow==@charge")
    assert abs(path.wealth.iat[-1] - 1 - ref.cumulative) < 1e-9
print("ledger checks passed", max(audit.values()), flush=True)
a.rename(columns={"n": "holdings"}).to_csv(out / "primary_monthly.csv", index=False)
ls = h[h.strategy.str.endswith(("_ls_beta", "_ls_equal", "_ls_fill"))].copy()
beta = pd.read_parquet(
    cache / "universe.parquet", columns=["date", "permno", "beta_60m"]
)
ls = ls.merge(beta, on=["date", "permno"], validate="m:1")
ls["side"] = np.where(ls.weight > 0, "long", "short")
ls["beta_known"] = ls.beta_60m.notna()
ls.groupby(["strategy", "side"]).agg(
    beta_coverage=("beta_known", "mean"),
    mean_stock_return=("stock_return", "mean"),
    observations=("weight", "size"),
).to_csv(out / "legs.csv")
defs = {
    "top150": "Huber 150",
    "dynamic_count": "Dynamic Huber",
    "re_rank": "Global ranker*",
    "re_local_rank": "Local ranker",
    "re_momentum": "Momentum",
    "re_momentum_cost": "Momentum + QP",
    "joint_adaptive": "Adaptive joint QP",
    "re_momentum_ls_beta": "Matched L/S",
    "SPTR": "S&P 500 TR",
}
labels = [
    "SPTR",
    "dynamic_count",
    "re_local_rank",
    "re_momentum_cost",
    "joint_adaptive",
    "re_momentum_ls_beta",
]
palette = ["#112a43", "#8094a7", "#8d61b3", "#057c70", "#c06316", "#3379bd"]
nav = (r + 1).cumprod()
nav.loc[pd.Timestamp("2020-12-01")] = 1
nav = nav.sort_index()
nav.index = nav.index + pd.offsets.MonthEnd(0)
nav.index = nav.index[:-1].append(pd.DatetimeIndex(["2026-08-28"]))
fig, (ax, bx) = plt.subplots(
    2, 1, figsize=(9.5, 5.8), sharex=True, gridspec_kw={"height_ratios": [1.6, 1]}
)
for k, color in zip(labels, palette):
    ax.plot(nav[k], label=defs[k], color=color, lw=1.8)
    bx.plot(nav[k] / nav[k].cummax() - 1, color=color, lw=1.5)
for v in [ax, bx]:
    v.grid(axis="y", color="#e1ebf0")
    v.margins(x=0.005)
ax.set_ylabel("Wealth ($1 initial)")
bx.set_ylabel("Drawdown")
bx.yaxis.set_major_formatter(PercentFormatter(1, 0))
ax.legend(
    ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.01), frameon=False, fontsize=10
)
bx.xaxis.set_major_locator(mdates.YearLocator())
bx.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
fig.tight_layout()
for ext in ["pdf", "svg"]:
    fig.savefig(
        dest / ("wealth." + ext),
        dpi=165,
        bbox_inches="tight",
        metadata={"Date": None} if ext == "svg" else {"CreationDate": None},
    )
plt.close()
ic = pd.read_csv(out / "ic.csv")
c = pd.read_csv(out / "coverage_summary.csv", index_col=0)
l = pd.read_csv(out / "conditional_ic.csv").groupby("model").ic.mean()
fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
for v, title, values in [
    (
        ax[0],
        "Full universe",
        {
            "Huber": ic.h.mean(),
            "LambdaRank": ic["rank"].mean(),
            "Huber tree": ic.robust.mean(),
            "L2 tree": ic.square.mean(),
        },
    ),
    (
        ax[1],
        "Within top 200",
        {
            "Momentum": l.momentum,
            "Local ranker": l.local_rank,
            "Huber": c.at["h", "core_ic"],
            "Global ranker": c.at["rank", "core_ic"],
        },
    ),
]:
    v.barh(
        list(values),
        list(values.values()),
        color=["#007d77" if x > 0 else "#bd6941" for x in values.values()],
        height=0.55,
    )
    v.invert_yaxis()
    v.set_title(title)
    v.axvline(0, color="#718597", lw=0.7)
    v.xaxis.set_major_formatter(PercentFormatter(1, 0))
    v.set_xlim(-0.055, 0.065)
    for i, x in enumerate(values.values()):
        v.text(
            x + np.sign(x) * 0.002,
            i,
            f"{x:.2%}",
            ha="left" if x >= 0 else "right",
            va="center",
            fontsize=9,
        )
fig.tight_layout()
for ext in ["pdf", "svg"]:
    fig.savefig(dest / ("sorting." + ext), bbox_inches="tight")
plt.close()
(out / "verification.json").write_text(
    json.dumps(
        dict(
            full_strategies=39,
            months=68,
            reference_paths=24,
            max_linear_prediction_error=err,
            ledger_wealth_error=audit,
        ),
        indent=2,
    )
)
print(pd.DataFrame(costs).round(5))
