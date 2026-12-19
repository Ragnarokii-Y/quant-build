from setup_lab import P, R, raw, out, cache, np, pd, ex
from allocation import Allocator, Breadth
from collections import defaultdict

U = pd.read_parquet(cache / "universe.parquet")
bands = pd.read_csv(cache / "bands.csv", parse_dates=["date"], index_col="date")
_, alloc, sales, delays = ex.prepare(raw)
calendar = list(U.groupby("date"))
optimizer = Allocator(pd.read_csv(out / "validation.csv"))
market = (
    pd.read_csv(R / "sptr_monthly.csv", parse_dates=["date"]).set_index("date").SPTR
)
assert len(calendar) == 68 and market.index.equals(bands.index)
order = {}
for d, g in calendar:
    for key in ["h", "ridge", "rank", "mix", "robust", "square", "momentum"]:
        z = g.sort_values([key, "permno"], ascending=[False, True])
        order[d, key] = z
        order[d, "re_" + key] = z[z.hpos <= 200]
book = []
positions = []
styles = {"risk", "cost", "signal"}


def run(name, key="h", kind="equal", fee=10, borrow=0.0, seed=None):
    prev = {}
    wealth = peak = 1.0
    tags = set()
    agent = Breadth(seed) if seed is not None else None
    short = kind.startswith("ls")
    for j, (d, g) in enumerate(calendar):
        rf = g.risk_free.iloc[0]
        part = order[d, key]
        n = 150
        if kind in ("dynamic", "dynamic_buffer", "scaled"):
            n -= 50 * int(bands.at[d, "scaled" if kind == "scaled" else "gap"])
        if agent:
            n = agent.choose(j, bands.at[d, "scaled"])
        if kind in ["buffer", "dynamic_buffer"] and tags:
            c = round(2 * n / 3)
            end = round(4 * n / 3)
            keep = part.iloc[c:end]
            keep = keep[keep.permno.isin(tags)].iloc[: n - c]
            tail = part.iloc[c:]
            sel = pd.concat(
                [
                    part.iloc[:c],
                    keep,
                    tail[~tail.permno.isin(keep.permno)].iloc[: n - c - len(keep)],
                ]
            )
        elif short:
            sel = pd.concat([part.iloc[:75], g.tail(75)])
        else:
            sel = part.iloc[:n]
        if kind == "joint":
            sel = part.head(200)
            w = optimizer.solve(d, sel, prev, key, kind, fee)
            sel = sel[w > 0]
            w = w[w > 0]
            n = len(sel)
        elif kind in styles:
            sc = key.removeprefix("re_")
            sel = sel.assign(percentile=sel["p_" + sc] - 0.5)
            assert sel.percentile.notna().all()
            w = optimizer.solve(d, sel, prev, sc, kind, fee)
        elif short:
            b = sel.beta_60m
            if kind == "ls_fill":
                b = b.fillna(1)
            l, s = b.iloc[:75].mean(), b.iloc[75:].mean()
            assert min(l, s) > 0
            budget = 0.5 if kind == "ls_equal" else s / (s + l)
            w = np.repeat([budget / 75, (budget - 1) / 75], 75)
        else:
            w = np.full(n, 1 / n)
        ids = sel.permno.to_numpy()
        assert (
            len(set(ids)) == n
            and 100 <= n <= 200
            and abs(abs(w).sum() - 1) < 1e-8
            and np.all(w != 0)
        )
        if sel.stock_return.isna().any():
            # Standalone missing observations for all months are logged by universe.py.
            assert name.startswith("direct_"), (name, d)
            break
        tags = set(ids)
        delayed = delays.get(d, {})
        frozen = {i: prev[i] for i in prev if i in delayed}
        proceeds = sum(v * delayed[i] for i, v in frozen.items())
        lock = sum(frozen.values())
        liq = 1 - lock
        w = w * liq
        target = dict(zip(ids, w))
        keys = set(prev).difference(frozen) | tags
        traded = sum(abs(target.get(i, 0) - prev.get(i, 0)) for i in keys) + proceeds
        traded += sum(v * sales.get((d, i), 0) for i, v in target.items())
        br = -w[w < 0].sum() * borrow / 12
        cost = fee * 0.0001 * traded + br
        ret = sel.stock_exret.to_numpy()
        gross = liq * rf + w @ ret + proceeds - lock
        net = gross - cost
        if agent:
            agent.observe(net - rf)
        if fee == 10 and borrow == 0:
            positions.append(
                sel[
                    [
                        "date",
                        "permno",
                        "ticker",
                        "stock_return",
                        "stock_exret",
                        "repaired",
                    ]
                ].assign(strategy=name, weight=w, contribution=w * ret)
            )
        wealth *= 1 + net
        peak = max(peak, wealth)
        assert net > -1
        beta = sel.beta_60m
        row = dict(
            strategy=name,
            date=d,
            fee=fee,
            borrow=borrow,
            n=n,
            long_count=(w > 0).sum(),
            short_count=(w < 0).sum(),
            G=abs(w).sum(),
            N=w.sum(),
            traded=traded,
            cost=cost,
            borrow_cost=br,
            rf=rf,
            sptr=market.at[d],
            gross=gross,
            net=net,
            long_ex=w.clip(min=0) @ ret,
            short_ex=w.clip(max=0) @ ret,
            other=proceeds - lock * (1 + rf),
            wealth=wealth,
            dd=wealth / peak - 1,
            repairs=sel.repaired.sum(),
            hit=(ret > 0).mean(),
            high_weight=max(abs(w)),
            beta_coverage=abs(w) @ beta.notna().to_numpy(),
            beta_fill=w @ beta.fillna(1).to_numpy(),
            score_band=bands.at[d, "scaled"],
        )
        if fee == 10 and borrow == 0:
            for col in [
                "be_me",
                "me",
                "ret_12_1",
                "gp_at",
                "ivol_capm_252d",
                "ami_126d",
            ]:
                y = sel[col + "_pct"].to_numpy()
                row[col + "_tilt"] = np.nansum(w * (y - 0.5))
        book.append(row)
        new = defaultdict(float)
        cash = proceeds - cost + (liq - sum(w)) * (1 + rf)
        for i, weight, value in zip(ids, w, sel.stock_return.to_numpy()):
            conversion = alloc.get((d, i))
            if conversion is None:
                new[i] += weight * (1 + value)
            else:
                tags.discard(i)
                for successor, factor in conversion.items():
                    if successor is None:
                        cash += weight * factor
                    else:
                        new[successor] += weight * factor
                        if factor > 0:
                            tags.add(successor)
        assert abs(sum(new.values()) + cash - 1 - net) < 1e-9
        prev = {i: v / (1 + net) for i, v in new.items()}


def simulate():
    specs = [
        ("ridge_direct", "ridge", "equal"),
        ("ridge_buffer", "ridge", "buffer"),
        ("top150", "h", "equal"),
        ("fixed_buffer", "h", "buffer"),
        ("dynamic_count", "h", "dynamic"),
        ("dynamic_buffer", "h", "dynamic_buffer"),
        ("scaled_count", "h", "scaled"),
    ]
    for k in ["robust", "rank", "mix", "square", "momentum"]:
        specs.extend([("direct_" + k, k, "equal"), ("re_" + k, "re_" + k, "equal")])
    for k in ["h", "re_mix"]:
        for t in ["risk", "cost", "signal"]:
            specs.append((k + "_" + t, k, t))
    for k in ["h", "re_mix"]:
        for t in ["ls_equal", "ls_beta", "ls_fill"]:
            specs.append((k + "_" + t, k, t))
    for name, key, kind in specs:
        for fee in (10, 0, 25, 50):
            for borrow in (
                [0, 0.02, 0.05] if fee == 10 and kind.startswith("ls") else [0]
            ):
                run(name, key, kind, fee, borrow)
        print(name, flush=True)
    for seed in range(2026, 2031):
        for fee in [10, 0, 25, 50]:
            run(f"Q{seed}", fee=fee, seed=seed)
    df = pd.DataFrame(book)
    df.to_csv(out / "monthly.csv", index=False)
    pd.concat(positions).to_parquet(cache / "holdings.parquet", index=False)
    ref = pd.read_csv(P / "comparison_monthly.csv", parse_dates=["date"])
    z = df[(df.fee == 10) & (df.borrow == 0)].merge(
        ref, on=["date", "strategy"], suffixes=["", "_ref"], validate="1:1"
    )
    assert len(z) == 6 * 68
    for a, b in [
        ("traded", "traded_ref"),
        ("wealth", "wealth_ref"),
        ("gross", "gross_return"),
        ("net", "net_return"),
    ]:
        np.testing.assert_allclose(z[a], z[b], rtol=0, atol=1e-9)
    np.testing.assert_allclose(
        df.net, df.rf + df.long_ex + df.short_ex + df.other - df.cost, atol=1e-10
    )
    print(
        "Matched 408 reference months. Max wealth deviation",
        max(abs(z.wealth - z.wealth_ref)),
    )


if __name__ == "__main__":
    simulate()
