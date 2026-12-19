from pathlib import Path
import os, sys, subprocess, json, hashlib

BASE = Path(__file__).resolve().parent
for k in ["MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[k] = "1"
W = BASE.parent
P = W / "repair/c-backtest/portfolio-study"
R = P.parent / "pr7-68-month"
sys.path[:0] = list(map(str, [W / "code", P, R]))
raw = Path(os.environ.get("LAB_PANEL", W.parent / "chars_final_with_names.parquet"))
dest_root = W / "dev_results/strategy_lab"
out = dest_root / "results"
cache = dest_root / "private"
for d in (out, cache):
    d.mkdir(exist_ok=True, parents=True)
cfg = json.loads((W / "code/config.json").read_text(encoding="utf-8-sig"))
F = cfg["feature_sets"]["classic_10"]
import numpy as np, pandas as pd
import experiments as ex, backtest as bt

ex.ROOT = cache
if __name__ == "__main__":
    import data_prep, models, lightgbm, osqp, sklearn, pyarrow, scipy

    sha = subprocess.check_output(
        ["git", "-C", BASE, "rev-parse", "HEAD"], text=True
    ).strip()

    meta = dict(
        source=sha,
        python=sys.version,
        raw_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),
        packages={
            m.__name__: m.__version__
            for m in [np, pd, scipy, lightgbm, osqp, sklearn, pyarrow]
        },
    )
    (out / "versions.json").write_text(json.dumps(meta, indent=2))
    subprocess.run(
        [
            sys.executable,
            R / "build_settlements.py",
            "--panel",
            raw,
            "--output",
            cache / "settlements.json",
        ],
        check=True,
    )
    data_prep.run_data_prep(raw, cfg, cache)
    pool, alloc, sales, delayed = ex.prepare(raw)
    print(
        "eligible",
        pool.shape,
        "unsettled",
        len(
            pool[
                pool.stock_return.isna()
                & ~pd.MultiIndex.from_frame(pool[["date", "permno"]]).isin(alloc.keys())
            ]
        ),
    )
    print("delays", delayed, "sales", sales)
    d = models._read_panel(cache / "candidate_panel.parquet", F)
    print(d.shape, d.date.min(), d.date.max())
    ref = (
        bt._load_predictions(W / "results/predictions.parquet")
        .sort_values(["date", "permno"])
        .reset_index(drop=True)
    )
    a = d.loc[d.date.dt.year >= 2021].reset_index(drop=True)
    assert (
        a[["date", "permno"]].equals(ref[["date", "permno"]])
        or (a[["date", "permno"]].values == ref[["date", "permno"]].values).all()
    )
    for c in ["risk_free", "stock_exret", "stock_return", "me", "prc"]:
        np.testing.assert_allclose(a[c], ref[c], equal_nan=True)
    print("reference panel matched")
