"""Third, exploratory cost test. All 200 candidates enter the optimizer before orders.
Use at most 1% each. A score spread of 1% per month is a fixed scenario, not fitted to realized profits.
Combine two rankings by past-only relative IC, regularized toward equal weight.
"""

from setup_lab import out, cache, pd
import trade as tr

pred = pd.read_parquet(cache / "conditional.parquet").set_index(["date", "permno"])
ics = pd.read_csv(out / "conditional_ic.csv", parse_dates=["date"]).pivot(
    index="date", columns="model", values="ic"
)
diff = (ics.local_rank - ics.momentum).shift().rolling(24, min_periods=12).mean()
weight = (0.5 + diff.fillna(0) / 0.2).clip(0.1, 0.9)
weight.to_csv(out / "lagged_weight.csv", header=["rank_weight"])
for date, g in tr.calendar:
    t = (
        g.head(200)
        .merge(pred.loc[date], on="permno", validate="1:1")
        .sort_values("hpos")
    )
    assert len(t) == 200
    m = t.momentum.rank(pct=True) - 0.5
    r = t.local_rank.rank(pct=True) - 0.5
    for key, v in [
        ("joint_mom", m),
        ("joint_adaptive", weight.at[date] * r + (1 - weight.at[date]) * m),
    ]:
        tr.order[date, key] = t.assign(mu=0.01 * v)
for key in ["joint_mom", "joint_adaptive"]:
    for fee in (10, 0, 25, 50):
        tr.run(key, key, "joint", fee)
    print(key, flush=True)
pd.DataFrame(tr.book).to_csv(out / "joint_monthly.csv", index=False)
pd.concat(tr.positions).to_parquet(cache / "joint_holdings.parquet", index=False)
