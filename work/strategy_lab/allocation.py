"""Constrained monthly allocation and an online Q-table for the breadth experiment."""

from setup_lab import raw, np, pd
from scipy import sparse
import osqp


class Allocator:
    def __init__(self, valid):
        self.cal = {
            (r.year, r.model[4:]): np.clip(r.slope_median, 0, 0.02)
            for r in valid.itertuples()
            if r.model.startswith("cal_")
        }
        r = pd.read_parquet(raw, columns=["permno", "eom", "ret_exc"])
        r["m"] = pd.to_datetime(r.eom).dt.to_period("M")
        self.history = r.pivot(index="m", columns="permno", values="ret_exc")
        self.stats = {}

    def solve(self, date, chosen, prev, key, style, bps):
        floor_w = 0 if style == "joint" else 1 / 300
        n = len(chosen)
        ids = chosen.permno.values
        k = (date, tuple(ids))
        if k not in self.stats:
            hist = (
                self.history.loc[: date.to_period("M") - 1]
                .tail(24)
                .reindex(columns=ids)
            )
            assert len(hist) == 24 and hist.index.max() < date.to_period("M")
            # Missing history is centered at the monthly peer median and given a variance floor.
            centered = hist.T.fillna(hist.median(axis=1)).T
            S = np.cov(centered.values, rowvar=False)
            var = np.diag(S).copy()
            floor = np.median(var)
            var[hist.count().values < 12] = np.maximum(
                floor, var[hist.count().values < 12]
            )
            S = 0.5 * S + 0.5 * np.diag(np.maximum(var, 0.0004))
            beta = chosen.beta_60m.fillna(1).clip(-1, 4).to_numpy()
            self.stats[k] = S, beta
        S, beta = self.stats[k]
        # maximize mu'w - 1.5 w'Sw - .005(beta'w - 1)^2 - c*|w - drift|_1
        mu = (
            self.cal[date.year, key] * chosen["percentile"].values
            if style == "signal"
            else np.zeros(n)
        )
        if style == "joint":
            mu = chosen["mu"].values
        penalty = 0.005
        H = 3 * S + 2 * penalty * np.outer(beta, beta)
        q = -mu - 2 * penalty * beta
        w0 = np.array([prev.get(i, 0.0) for i in ids])
        fee = 0 if style == "risk" else bps / 10000
        eye = sparse.eye(n, format="csc")
        if fee:
            A = sparse.vstack(
                [
                    sparse.csr_matrix(np.r_[np.ones(n), np.zeros(n)][None, :]),
                    sparse.bmat([[eye, None], [eye, -eye], [-eye, -eye]]),
                ],
                format="csc",
            )
            l = np.r_[1, np.full(n, floor_w), np.full(2 * n, -np.inf)]
            u = np.r_[1, np.full(n, 0.01), w0, -w0]
            H = sparse.block_diag((H, sparse.csc_matrix((n, n))), format="csc")
            q = np.r_[q, np.full(n, fee)]
        else:
            A = sparse.vstack([np.ones((1, n)), eye], format="csc")
            l = np.r_[1, np.full(n, floor_w)]
            u = np.r_[1, np.full(n, 0.01)]
        opt = osqp.OSQP()
        opt.setup(
            P=sparse.triu(sparse.csc_matrix(H), format="csc"),
            q=q,
            A=A,
            l=l,
            u=u,
            verbose=False,
            eps_abs=1e-7,
            eps_rel=1e-7,
            max_iter=10000,
            polishing=True,
        )
        ans = opt.solve(raise_error=False)
        assert ans.info.status == "solved", ans.info.status
        w = ans.x[:n]
        assert (
            abs(w.sum() - 1) < 1e-6 and min(w) >= floor_w - 1e-6 and max(w) <= 0.010001
        )
        if style == "joint":
            w[w < 1e-6] = 0
            w = np.minimum(w, 0.01)
            free = (w > 0) & (w < 0.009999)
            if free.any():
                w[free] += (1 - w.sum()) * (0.01 - w[free]) / (0.01 - w[free]).sum()
            else:
                w[w > 0] = 1 / (w > 0).sum()
            assert max(w) <= 0.01000001 and min(w) >= 0 and sum(w > 0) >= 100
        return w / w.sum()


class Breadth:
    """After seeing the current state, update last month's action. Reward units are per dollar."""

    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.q = np.zeros((9, 3))
        self.last = None
        self.a = 1

    def choose(self, period, band):
        state = 3 * (int(band) + 1) + self.a
        if self.last is not None:
            self.q[self.last, self.a] += 0.25 * (
                self.reward + 0.8 * self.q[state].max() - self.q[self.last, self.a]
            )
        a = 1
        if period >= 12:
            a = (
                int(self.rng.integers(3))
                if self.rng.random() < 0.15
                else int(np.argmax(self.q[state] + [0, 1e-12, 0]))
            )
            self.last = state
        self.a = a
        return [100, 150, 200][a]

    def observe(self, gain):
        self.reward = gain - 2 * min(0.0, gain) ** 2
