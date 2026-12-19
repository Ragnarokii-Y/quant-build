from setup_lab import W, out, cache, cfg, F, np, pd, bt
import models as m, lightgbm as lgb

D = m._read_panel(cache / "candidate_panel.parquet", F)
ref = (
    bt._load_predictions(W / "results/predictions.parquet")
    .sort_values(["date", "permno"])
    .reset_index(drop=True)
)


def ic(df, score):
    a = pd.DataFrame(
        {"y": df.stock_exret.to_numpy(), "s": score, "t": df.date.to_numpy()}
    ).dropna()
    z = a.groupby("t")[["y", "s"]].rank()
    z = (z - z.groupby(a.t).transform("mean")) / z.groupby(a.t).transform("std", ddof=0)
    return (z.s * z.y).groupby(a.t).mean()


def rank(a, col):
    return a.groupby("date")[col].rank(pct=True)


def cal(frame, sc):
    q = frame.copy()
    q["s"] = q[sc]
    q = (
        q.sort_values(["date", "h", "permno"], ascending=[True, False, True])
        .groupby("date")
        .head(200)
        .copy()
    )
    q["x"] = rank(q, "s") - 0.5
    q["y"] = q.stock_exret - q.groupby("date").stock_exret.transform("mean")
    q = q.dropna(subset=["y"])
    slopes = (q.x * q.y).groupby(q.date).sum() / (q.x * q.x).groupby(q.date).sum()
    return slopes.median(), slopes.mean()


records = []
parts = []
features = []
for yr in range(2021, 2027):
    train = D[D.date.dt.year < yr - 2]
    val = D[D.date.dt.year.between(yr - 2, yr - 1)]
    hist = D[D.date.dt.year < yr]
    test = D[D.date.dt.year == yr]
    assert train.date.max() < val.date.min() <= val.date.max() < test.date.min()
    vf = val[["date", "permno", "stock_exret"]].copy()
    tf = test[["date", "permno", "stock_exret"]].copy()

    def mat(fit, pred):
        pre = m.fit_preprocessor(fit, F)
        known = fit.dropna(subset=["stock_exret"])
        return (
            m.transform(known, F, pre),
            known.stock_exret.to_numpy(),
            m.transform(pred, F, pre),
            known,
        )

    x, y, v, a = mat(train, val)
    xx, yy, t, b = mat(hist, test)
    for key in ("ridge", "huber"):
        best = None  # Selected on validation before the history refit.
        vals = []
        preds = []
        for X, Y, V in [(x, y, v), (xx, yy, t)]:
            for lam in cfg["model"]["alphas"] if X is x else [best]:
                reg = m._fit_ridge(X, Y, lam)
                if key == "huber":
                    co, inter, ok, _, msg = m._fit_huber_ridge(
                        X, Y, lam, m._huber_delta(Y, 1.345, 0.0001), reg
                    )
                    assert ok, msg
                    pred = V @ co + inter
                else:
                    pred = reg.predict(V)
                if X is x:
                    vals.append(ic(val, pred).mean())
                    preds.append(pred)
            if X is x:
                idx = int(np.argmax(vals))
                best = cfg["model"]["alphas"][idx]
                if key == "huber":
                    vf["h"] = preds[idx]
        reference = ref.loc[ref.date.dt.year == yr, "pred_" + key].to_numpy()
        err = np.max(np.abs(reference - pred))
        records.append(
            dict(year=yr, model=key, param=best, val_ic=max(vals), max_deviation=err)
        )
        tf[key if key == "ridge" else "h"] = reference
    for key, obj in [
        ("square", "regression"),
        ("robust", "huber"),
        ("rank", "lambdarank"),
    ]:
        par = dict(
            objective=obj,
            num_threads=4,
            learning_rate=0.055,
            num_leaves=7,
            max_depth=3,
            min_data_in_leaf=600,
            max_bin=63,
            lambda_l2=5,
            verbosity=-1,
            deterministic=True,
            force_col_wise=True,
            seed=2026,
        )

        def fit(X, Y, g, k):
            group = None
            if obj == "huber":
                par["alpha"] = m._huber_delta(Y, 1.345, 0.0001)
            if obj == "lambdarank":
                Y = (
                    np.ceil(g.groupby("date").stock_exret.rank(pct=True) * 10)
                    .astype(int)
                    .values
                    - 1
                )
                group = g.groupby("date").size().to_numpy()
                par.update(lambdarank_truncation_level=153, label_gain=list(range(10)))
            return lgb.train(
                par,
                lgb.Dataset(X, label=Y, group=group, feature_name=F),
                num_boost_round=k,
            )

        mod = fit(x, y, a, 64)
        trials = {k: mod.predict(v, num_iteration=k, num_threads=4) for k in [20, 64]}
        vals = {k: ic(val, p).mean() for k, p in trials.items()}
        k = max(vals, key=vals.get)
        vf[key] = trials[k]
        mod = fit(xx, yy, b, k)
        tf[key] = mod.predict(t, num_threads=4)
        gains = mod.feature_importance("gain")
        features.append(dict(year=yr, model=key, **dict(zip(F, gains / gains.sum()))))
        records.append(
            dict(
                year=yr,
                model=key,
                param=k,
                val_ic=vals[k],
                ic20=vals[20],
                ic64=vals[64],
            )
        )
    for f in [vf, tf]:
        f["mix"] = (rank(f, "robust") + rank(f, "rank")) / 2
    for key in ["h", "mix", "robust", "rank", "square"]:
        med, avg = cal(vf, key)
        records.append(
            dict(year=yr, model="cal_" + key, slope_median=med, slope_mean=avg)
        )
    print(
        yr,
        [
            (r["model"], round(r.get("max_deviation", r["val_ic"]), 8))
            for r in records
            if r["year"] == yr and "val_ic" in r
        ],
        flush=True,
    )
    parts.append(tf)
    tf.to_parquet(cache / f"pred_{yr}.parquet", index=False)
df = pd.concat(parts, ignore_index=True)
assert len(df) == 187865
ics = pd.DataFrame({c: ic(df, df[c].values) for c in df.columns[3:]})
ics.to_csv(out / "ic.csv")
pd.DataFrame(records).to_csv(out / "validation.csv", index=False)
pd.DataFrame(features).to_csv(out / "importance.csv", index=False)
y = df.stock_exret
pd.DataFrame(
    [
        dict(
            model=c,
            IC=ics[c].mean(),
            positive=(ics[c] > 0).mean(),
            r2=1 - ((y - df[c]) ** 2).sum() / (y * y).sum()
            if c not in ("mix", "rank")
            else np.nan,
            observed=y.count(),
        )
        for c in ics
    ]
).to_csv(out / "prediction.csv", index=False)
df.to_parquet(cache / "scores.parquet", index=False)
print(ics.mean())
