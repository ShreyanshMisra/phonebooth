"""Count-weighted LOCO, exact inner player deletion and refit."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from ..validation import logits, partial

GRID = np.array([1, 5, 10, 25, 50, 100, 250, 500])
YEARS = (2023, 2024, 2025)


def scale(train, test):
    """Batch axis indexes distinct training sets, including inner deletions."""
    missing = np.isnan(train).all(axis=1, keepdims=True)
    med = np.nanmedian(np.where(missing, 0, train), axis=1, keepdims=True)
    a = np.where(np.isnan(train), med, train)
    b = np.where(np.isnan(test), med, test)
    mean = a.mean(axis=1, keepdims=True)
    sd = a.std(axis=1, keepdims=True)

    def design(z):
        x = (z - mean) / np.where(sd < 1e-12, 1, sd)
        return np.concatenate([np.ones((*z.shape[:2], 1)), x], axis=-1)

    return design(a), design(b)


def losses(z, k, n):
    return n * np.logaddexp(0, z) - k * z


def path(train, test, k, n):
    """Solve all L2 values and deletion fits together with damped Newton steps."""
    a, b = scale(train, test)
    x = a[:, None]
    xt = x.swapaxes(-1, -2)
    reg = np.eye(a.shape[-1])
    reg[0, 0] = 0
    penalty = GRID[None, :, None, None] * reg
    coef = np.zeros((len(a), len(GRID), a.shape[-1], 1))
    rates = k.sum(1) / n.sum(1)
    if np.any((rates <= 0) | (rates >= 1)):
        raise ValueError("Degenerate training exposure")
    coef[:, :, 0, 0] = logit(rates)[:, None]
    k, n = k[:, None, :, None], n[:, None, :, None]
    for _ in range(70):
        p = expit(x @ coef)
        grad = xt @ (k - n * p) - penalty @ coef
        h = xt @ (x * (n * p * (1 - p))) + penalty
        step = np.linalg.solve(h, grad)
        coef += step / np.maximum(1, abs(x @ step).max(axis=2, keepdims=True) / 3)
        if abs(step).max() < 1e-8:
            break
    else:
        raise ArithmeticError("No convergence")
    return (b[:, None] @ coef)[..., 0], coef[..., 0]


def inner(x, k, n):
    idx = np.arange(len(k))
    keep = np.broadcast_to(idx, (len(k), len(k)))[~np.eye(len(k), dtype=bool)].reshape(
        len(k), -1
    )
    z, _ = path(x[keep], x[:, None, :], k[keep], n[keep])
    return losses(z[:, :, 0], k[:, None], n[:, None]).sum(0) / n.sum()


def metrics(z, k, n, reference=None, second=None):
    """Player-level weighted R² and binary snap-level proper scores."""
    p = expit(z)
    rate = k / n
    nll = losses(z, k, n).sum() / n.sum()
    ref = nll if reference is None else reference

    def objective(c):
        eta = c[0] + z * c[1]
        residual = n * expit(eta) - k
        return losses(eta, k, n).sum() / n.sum(), np.array(
            [residual.sum(), residual @ z]
        ) / n.sum()

    fit = minimize(objective, [0.0, 1.0], jac=True, method="BFGS", tol=1e-10)
    denom = np.sum(n * (rate - k.sum() / n.sum()) ** 2)
    return {
        "nll": nll,
        "brier": np.sum((k if second is None else second) - 2 * k * p + n * p * p)
        / n.sum(),
        "r2": 1 - np.sum(n * (rate - p) ** 2) / denom if denom else None,
        "calibration_intercept": fit.x[0],
        "calibration_slope": fit.x[1],
        "delta_vs_mean": 1000 * (ref - nll),
    }


def loco(d, columns, drills=None, sweep=False):
    k, n = d.k.to_numpy(float), d.n.to_numpy(float)
    years = d.draft_year.to_numpy()
    if set(years) != set(YEARS):
        raise ValueError("Missing class")
    oof = np.empty(len(d))
    base = np.empty(len(d))
    grid = np.empty((len(GRID), len(d)))
    folds = {}
    for year in YEARS:
        te = years == year
        tr = ~te
        base[te] = logit(k[tr].sum() / n[tr].sum())
        x = d[columns].to_numpy(float)
        info = {}
        if drills:
            scores = {}
            for drill in drills:
                a = np.column_stack((x[tr], d.loc[tr, "drill_" + drill]))
                scores[drill] = inner(a, k[tr], n[tr]).min()
            chosen = sorted(scores, key=scores.get)[:2]
            feature = d[["drill_" + s for s in chosen]].mean(axis=1)
            x = np.column_stack((x, feature))
            info.update(selected=chosen, inner_nll=scores)
        score = inner(x[tr], k[tr], n[tr])
        j = score.argmin()
        z, coef = path(x[tr][None], x[te][None], k[tr][None], n[tr][None])
        grid[:, te] = z[0]
        oof[te] = z[0, j]
        info.update(
            l2=int(GRID[j]),
            inner_grid=score.tolist(),
            coefficients=coef[0, j].tolist(),
            n_test=int(te.sum()),
            training_rate=expit(base[te][0]),
            test_rate=k[te].sum() / n[te].sum(),
            test_exposure=int(n[te].sum()),
            delta_vs_mean=1000
            * (losses(base[te], k[te], n[te]) - losses(oof[te], k[te], n[te])).sum()
            / n[te].sum(),
        )
        folds[str(year)] = info
    second = d.second.to_numpy() if "second" in d else None
    mean = metrics(base, k, n, second=second)
    result = metrics(oof, k, n, mean["nll"], second)
    result["folds"] = folds
    if sweep:
        result["sweep"] = {
            str(v): metrics(grid[i], k, n, mean["nll"], second)
            for i, v in enumerate(GRID)
        }
    return mean, result


def benchmark(d, base, signals, drills=None, sweep=False):
    mean, ctrl = loco(d, base, sweep=sweep)
    result = {
        "players": len(d),
        "events": float(d.k.sum()),
        "exposure": int(d.n.sum()),
        "mean": mean,
        "controls": ctrl,
    }
    for name, cols in signals.items():
        _, aug = loco(d, base + cols, sweep=sweep)
        result[name] = aug
    if drills:
        result["nested"] = loco(d, base, drills)[1]
    for name, model in result.items():
        if isinstance(model, dict):
            if mean["r2"] is not None and mean["r2"] < 1:
                model["skill_vs_train_rate"] = 1 - (1 - model["r2"]) / (1 - mean["r2"])
            model["delta_vs_controls"] = 1000 * (ctrl["nll"] - model["nll"])
            for key, g in model.get("sweep", {}).items():
                g["delta_vs_same_l2_controls"] = 1000 * (
                    ctrl["sweep"][key]["nll"] - g["nll"]
                )
    return result


def permutation(d, base, cols, ctrl, reps=1000):
    """Null-selected penalty shared by both fits. No candidate-dependent tuning in test."""
    year = d.draft_year.to_numpy()
    k, n = d.k.to_numpy(float), d.n.to_numpy(float)
    idx = np.tile(np.arange(len(d)), (reps + 1, 1))
    rng = np.random.default_rng(2027)
    for y in YEARS:
        mask = year == y
        idx[1:, mask] = rng.permuted(idx[1:, mask], axis=1)
    total = np.zeros(len(idx))
    x = d[base + cols].to_numpy(float)
    for y in YEARS:
        te = year == y
        tr = ~te
        train, test = scale(x[tr][None], x[te][None])
        all_x = np.empty((len(d), x.shape[1] + 1))
        all_x[tr], all_x[te] = train[0], test[0]
        designs = np.broadcast_to(all_x, (len(idx), *all_x.shape)).copy()
        designs[:, :, -len(cols) :] = all_x[idx, -len(cols) :]
        z, _ = logits(
            designs[:, tr], designs[:, te], k[tr], n[tr], ctrl["folds"][str(y)]["l2"]
        )
        total += losses(z, k[te], n[te]).sum(1)
    count = int(np.sum(total[1:] <= total[0] + 1e-10))
    return {
        "fixed_null_delta": 1000 * (ctrl["nll"] - total[0] / n.sum()),
        "exceedances": count,
        "reps": reps,
        "p": (count + 1) / (reps + 1),
    }


def hunt(d, base, signals, reps=1000):
    d = d.assign(rate=d.k / d.n)
    out = benchmark(d, base, signals)
    for name, cols in signals.items():
        out[name]["test"] = permutation(d, base, cols, out["controls"], reps)
        out[name]["partial"] = {c: partial(d, c, "rate", base) for c in cols}
    return out
