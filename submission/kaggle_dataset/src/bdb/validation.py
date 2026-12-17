"""Class-held-out evaluation. The first axis of the GLM batches permutations."""

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata


def transform(train, test):
    med = train.median().fillna(0.0)
    x = train.fillna(med)
    mean = x.mean()
    scale = x.std(ddof=0).replace(0.0, 1.0)
    return ((x - mean) / scale).to_numpy(float), (
        (test.fillna(med) - mean) / scale
    ).to_numpy(float)


def partial(data, feature, outcome, controls):
    d = data.dropna(subset=[feature, outcome])
    result = {"n": len(d), "rho": None}
    if len(d) <= len(controls) + 2:
        return result
    x, _ = transform(d[controls], d[controls])
    z = np.column_stack((np.ones(len(d)), rankdata(x, axis=0)))
    y = rankdata(d[[feature, outcome]], axis=0)
    resid = y - z @ np.linalg.lstsq(z, y, rcond=None)[0]
    if np.all(resid.std(axis=0) > 1e-10):
        result["rho"] = np.corrcoef(resid.T)[0, 1]
    return result


def logits(x, test, k, n, l2):
    """Maximize sum(k*eta - n*softplus(eta)) minus L2/2, intercept exempt."""
    if not 0 < k.sum() < n.sum():
        raise ValueError("Degenerate training outcomes")
    b = np.zeros((len(x), x.shape[-1]))
    b[:, 0] = np.log(k.sum() / (n.sum() - k.sum()))
    penalty = np.eye(x.shape[-1]) * l2
    penalty[0, 0] = 0
    xt = x.transpose(0, 2, 1)
    for _ in range(60):
        p = expit((x @ b[..., None])[..., 0])
        g = (xt @ (k - n * p)[..., None])[..., 0] - b @ penalty
        h = (xt * (n * p * (1 - p))[:, None, :]) @ x + penalty
        step = np.linalg.solve(h, g[..., None])[..., 0]
        b += step / np.maximum(1, np.abs(step).max(axis=1, keepdims=True) / 2)
        if np.abs(step).max() < 1e-8:
            break
    else:
        raise ArithmeticError("GLM failed to converge")
    return (test @ b[..., None])[..., 0], b[:, -1]


def design(a, idx):
    return np.broadcast_to(
        np.column_stack([np.ones(len(a)), a]), (len(idx), len(a), a.shape[1] + 1)
    ).copy()


def evaluate(data, controls, signal, target, cfg, reps=0):
    rookie = target == "rk_blk_pr"
    k, n = data[["rk_k", "rk_n"] if rookie else ["reg_k", "reg_n"]].to_numpy(float).T
    year = data.draft_year.to_numpy()
    if set(year) != set(cfg["years"]):
        return {"n": len(data), "status": "missing class"}
    rng = np.random.default_rng(cfg["seed"])
    idx = np.tile(np.arange(len(n)), (reps + 1, 1))
    for y in cfg["years"]:
        mask = year == y
        idx[1:, mask] = rng.permuted(idx[1:, mask], axis=1)
    base = np.zeros(len(n))
    pred = np.zeros(idx.shape)
    rates = k / n
    observed = rates.copy()
    linear = np.zeros((2, len(n)))
    slopes = {}
    for y in cfg["years"]:
        te = year == y
        tr = ~te
        a, b = transform(
            data.loc[tr, controls + [signal]], data.loc[te, controls + [signal]]
        )
        X, T = design(a, idx), design(b, idx)
        # Permute within year after training-only preprocessing.
        values = np.empty(len(n))
        values[tr], values[te] = a[:, -1], b[:, -1]
        X[:, :, -1], T[:, :, -1] = values[idx[:, tr]], values[idx[:, te]]
        base[te] = logits(X[:1, :, :-1], T[:1, :, :-1], k[tr], n[tr], cfg["l2"])[0][0]
        pred[:, te], coef = logits(X, T, k[tr], n[tr], cfg["l2"])
        slopes[str(y)] = coef[0]
        outcome = rates
        if target == "eb_blk_pr":
            prior = cfg["prior_snaps"]
            outcome = (k + prior * k[tr].sum() / n[tr].sum()) / (n + prior)
            observed[te] = outcome[te]
        for j, end in enumerate([-1, None]):
            z = X[0, :, :end]
            penalty = cfg["l2"] * np.eye(z.shape[1])
            penalty[0, 0] = 0
            linear[j, te] = T[0, :, :end] @ np.linalg.solve(
                z.T @ z + penalty, z.T @ outcome[tr]
            )

    def ll(v):
        return (k * v - n * np.logaddexp(0, v)).sum(axis=-1)

    gain = 1000 * (ll(pred) - ll(base)) / n.sum()

    def r2(p, r, w):
        denom = np.sum(w * (r - np.average(r, weights=w)) ** 2)
        return (
            1 - np.sum(w * (p - r) ** 2, axis=-1) / denom
            if denom > 0
            else np.full(len(p), np.nan)
        )

    wr = r2(expit(np.vstack((base, pred[0]))), rates, n)
    lr = r2(linear, observed, np.ones(len(n)))
    res = {
        "n": len(n),
        "snaps": int(n.sum()),
        "pressures": int(k.sum()),
        "delta_mnats": gain[0],
        "weighted_r2": wr.tolist(),
        "delta_weighted_r2": wr[1] - wr[0],
        "ridge_r2": lr.tolist(),
        "delta_ridge_r2": lr[1] - lr[0],
        "fold_log_odds": slopes,
    }
    if reps:
        exceed = int((gain[1:] >= gain[0]).sum())
        res.update(exceedances=exceed, permutations=reps, p=(1 + exceed) / (1 + reps))
    return res


def compare(data, controls, signal, target, cfg, full=False):
    d = data.dropna(subset=[signal]).reset_index(drop=True)
    if signal in controls:
        return {"status": "already in baseline"}
    if len(d) == 0:
        return {"status": "no eligible observations", "n": 0}
    res = evaluate(d, controls, signal, target, cfg, cfg["permutations"] if full else 0)
    if full and "delta_mnats" in res:
        jack = {}
        for i in d.index:
            r = evaluate(d.drop(i), controls, signal, target, cfg)
            jack[str(d.at[i, "nfl_id"])] = r.get("delta_mnats")
        res["jackknife_mnats"] = jack
    return res
