"""Exploratory second round, frozen after first-round inspection.
Historical Huber screens -> within-screen learning. Always form screen before looking up outcomes.
Two fixed small trees (percentile regression and NDCG), no hyperparameter search.
Include standalone momentum and the same cost-aware risk allocation on each 150-stock selection.
"""

from setup_lab import out, cache, F, np, pd
import models as m, lightgbm as lgb

df = m._read_panel(cache / "candidate_panel.parquet", F)
past = []
for yr in range(2018, 2021):
    hist = df[df.date.dt.year < yr]
    test = df[df.date.dt.year == yr].copy()
    pre = m.fit_preprocessor(hist, F)
    known = hist.dropna(subset=["stock_exret"])
    X = m.transform(known, F, pre)
    y = known.stock_exret.values
    co, b, ok, _, msg = m._fit_huber_ridge(
        X, y, 0.1, m._huber_delta(y, 1.345, 0.0001), m._fit_ridge(X, y, 0.1)
    )
    assert ok, msg
    test["h"] = m.transform(test, F, pre) @ co + b
    past.append(
        test.sort_values(["date", "h", "permno"], ascending=[True, False, True])
        .groupby("date")
        .head(200)
    )
u = pd.read_parquet(cache / "universe.parquet")
cols = ["date", "permno", "stock_exret", "h"]
z = u.loc[u.hpos <= 200, cols].merge(
    df[["date", "permno"] + F], on=["date", "permno"], validate="1:1"
)
z["stock_exret"] = z.merge(
    df[["date", "permno", "stock_exret"]],
    on=["date", "permno"],
    suffixes=("", "_raw"),
    validate="1:1",
).stock_exret_raw
d = pd.concat([k[cols + F] for k in past] + [z], ignore_index=True).sort_values(
    ["date", "permno"]
)
assert d.groupby("date").size().eq(200).all()
# Current ranks are observable on the formation date. No test labels enter the features.
features = F + ["h"]
d[features] = d.groupby("date")[features].rank(pct=True).fillna(0.5)
salience = []
pred = []
for year in range(2021, 2027):
    h = d[d.date.dt.year < year].dropna(subset=["stock_exret"])
    t = d[d.date.dt.year == year]
    assert h.date.max() < t.date.min()
    response = h.groupby("date").stock_exret.rank(pct=True)
    row = t[["date", "permno"]].copy()
    for model in ["local_tree", "local_rank"]:
        par = dict(
            num_threads=2,
            learning_rate=0.06,
            max_depth=2,
            num_leaves=4,
            max_bin=31,
            min_data_in_leaf=200,
            lambda_l2=10,
            seed=2026,
            deterministic=True,
            force_col_wise=True,
            verbosity=-1,
            objective="regression",
        )
        y = response
        group = None
        if model == "local_rank":
            par.update(
                objective="lambdarank",
                label_gain=list(range(5)),
                lambdarank_truncation_level=153,
            )
            y = np.ceil(response * 5).astype(int) - 1
            group = h.groupby("date").size().to_numpy()
        fit = lgb.train(
            par,
            lgb.Dataset(h[features].values, label=y, group=group),
            num_boost_round=32,
        )
        row[model] = fit.predict(t[features].values, num_threads=2)
        imp = fit.feature_importance("gain")
        salience.append(
            dict(
                year=year,
                model=model,
                train_n=len(h),
                cutoff=h.date.max(),
                **dict(zip(features, imp / imp.sum())),
            )
        )
    pred.append(row)
pd.concat(pred).to_parquet(cache / "conditional.parquet", index=False)
pd.DataFrame(salience).to_csv(out / "conditional_importance.csv", index=False)
import trade as tr

s = pd.concat(pred).set_index(["date", "permno"])
diag = []
for d, g in tr.calendar:
    z = g.head(200).merge(s.loc[d], on="permno", validate="1:1")
    assert len(z) == 200
    for sc in ["local_tree", "local_rank", "momentum"]:
        z["p_" + sc] = z[sc].rank(pct=True)
        if sc == "momentum":
            assert set(tr.order[d, "re_momentum"].head(150).permno) == set(
                z.sort_values(["momentum", "hpos"], ascending=[False, True])
                .head(150)
                .permno
            )
        tr.order[d, "re_" + sc] = z.sort_values([sc, "hpos"], ascending=[False, True])
        diag.append(
            dict(
                date=d,
                model=sc,
                ic=z.stock_exret.corr(z[sc], method="spearman"),
                unique=z[sc].nunique(),
            )
        )
pd.DataFrame(diag).to_csv(out / "conditional_ic.csv", index=False)
for sc in ["local_tree", "local_rank", "momentum"]:
    key = "re_" + sc
    for fee in [10, 0, 25, 50]:
        if sc != "momentum":
            tr.run(key, key, fee=fee)
        tr.run(key + "_cost", key, "cost", fee)
    for borrow in [0, 0.02, 0.05]:
        tr.run(key + "_ls_beta", key, "ls_beta", 10, borrow)
    print(key, flush=True)
pd.DataFrame(tr.book).to_csv(out / "second_monthly.csv", index=False)
pd.concat(tr.positions).to_parquet(cache / "second_holdings.parquet", index=False)
