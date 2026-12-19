from setup_lab import raw, out, cache, np, pd, ex

if __name__ == "__main__":
    scores = pd.read_parquet(cache / "scores.parquet")
    fs = pd.read_parquet(
        cache / "candidate_panel.parquet",
        columns=[
            "date",
            "permno",
            "ret_12_1",
            "ivol_capm_252d",
            "be_me",
            "ami_126d",
            "gp_at",
        ],
    )
    pool, alloc, sales, delays = ex.prepare(raw)
    bands = ex.signal_bands(pool)
    pool = pool.merge(
        scores.drop(columns="stock_exret"), on=["date", "permno"], validate="1:1"
    ).merge(fs, on=["date", "permno"], validate="1:1")
    assert len(pool) == 187749
    pool["momentum"] = pool.ret_12_1.fillna(
        pool.groupby("date").ret_12_1.transform("median")
    )
    pool["repaired"] = False
    for (t, i), v in alloc.items():
        match = pool.date.eq(t) & pool.permno.eq(i)
        if match.any():
            pool.loc[match, "stock_return"] = sum(v.values()) - 1
            pool.loc[match, "stock_exret"] = (
                pool.loc[match, "stock_return"] - pool.loc[match, "risk_free"]
            )
            pool.loc[match, "repaired"] = True
    full = ["h", "ridge", "square", "robust", "rank", "mix", "momentum"]
    parts = []
    diags = []
    gaps = []
    norm = []
    for date, g in pool.groupby("date"):
        g = g.sort_values(["h", "permno"], ascending=[False, True]).reset_index(
            drop=True
        )
        g["hpos"] = np.arange(len(g)) + 1
        for c in ["be_me", "me", "gp_at", "ivol_capm_252d", "ami_126d", "ret_12_1"]:
            g[c + "_pct"] = g[c].rank(pct=True)
        for c in full:
            g["p_" + c] = g[c].iloc[:200].rank(pct=True)
            sel = g.sort_values([c, "permno"], ascending=[False, True]).iloc[:150]
            miss = sel[sel.stock_return.isna()]
            if len(miss):
                gaps.append(
                    miss[
                        [
                            "date",
                            "permno",
                            "ticker",
                            "company_name",
                            "prc",
                            "me",
                            "hpos",
                        ]
                    ].assign(model=c)
                )
            core = g.head(200)
            diags.append(
                dict(
                    date=date,
                    model=c,
                    missing=len(miss),
                    direct_gross=sel.stock_return.mean() if not len(miss) else np.nan,
                    overlap_h150=(sel.hpos <= 150).sum(),
                    core_ic=core[c].corr(core.stock_exret, method="spearman"),
                    direct_hit=(sel.stock_exret > 0).mean()
                    if not len(miss)
                    else np.nan,
                )
            )
        delta = g.h.iloc[:100].mean() - g.h.iloc[100:200].mean()
        norm.append(delta / (g.h.quantile(0.75) - g.h.quantile(0.25)))
        parts.append(g)
    q = pd.Series(norm, index=bands.index)
    win = q.shift().rolling(12)
    bands["scaled"] = (q > win.quantile(2 / 3)).astype(int) - (
        q < win.quantile(1 / 3)
    ).astype(int)
    panel = pd.concat(parts)
    panel.to_parquet(cache / "universe.parquet", index=False)
    bands.to_csv(cache / "bands.csv")
    pd.concat(gaps).to_csv(cache / "unresolved.csv", index=False, encoding="utf-8-sig")
    data = pd.DataFrame(diags)
    data.to_csv(out / "coverage.csv", index=False)
    print(
        data.groupby("model").agg(
            {"missing": ["sum", lambda x: (x == 0).sum()], "core_ic": "mean"}
        )
    )
    print("Top 200 missing", panel.loc[panel.hpos <= 200, "stock_return"].isna().sum())
