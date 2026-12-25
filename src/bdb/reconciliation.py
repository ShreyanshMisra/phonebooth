"""Draft 2 cross-fitted predictions and conditional player-level uncertainty."""

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import spearmanr

from .discovery import AN, BASE, DRILLS, FORCE
from .models.nested import GRID, YEARS, inner, loco, metrics, path
from .validation import partial

DL = "pb_p95_an_dlz"
HEAVY = "pb_p95_an_heavyz"
PHYSICAL = ["ten_yd_split", "broad_jump", "vertical_jump", "weight", "arm_length"]
NGS = ["ngs_ath", "ngs_prod"]
EXPANDED = PHYSICAL + NGS + ["pick"]
MODELS = {
    "pick": ["pick"],
    "traditional": PHYSICAL,
    "ngs": NGS,
    "controls": BASE,
    "pb": [AN],
    "dl_pb": [DL],
    "heavy_pb": [HEAVY],
    "force": [FORCE],
    "traditional_pb": PHYSICAL + [AN],
    "ngs_pb": NGS + [AN],
    "pick_pb": ["pick", AN],
    "expanded": EXPANDED,
    "expanded_pb": EXPANDED + [AN],
    "glm": BASE + [AN],
    "glm_force": BASE + [FORCE],
    "joint": BASE + [AN, FORCE],
}


def predict_fold(train, test, cols):
    k, n = train[["k", "n"]].to_numpy(float).T
    if not cols:
        return np.full(len(test), k.sum() / n.sum()), None
    x = train[cols].to_numpy(float)
    j = inner(x, k, n).argmin()
    z, _ = path(x[None], test[cols].to_numpy(float)[None], k[None], n[None])
    return expit(z[0, j]), int(GRID[j])


def forecasts(d, cols):
    p = pd.Series(index=d.index, dtype=float)
    penalties = {}
    for y in YEARS:
        mask = d.draft_year == y
        p.loc[mask], penalties[str(y)] = predict_fold(d[~mask], d[mask], cols)
    return p, penalties


def r2(d, p, weighted=True):
    rates = d.k / d.n
    w = d.n if weighted else np.ones(len(d))
    denom = np.sum(w * (rates - np.average(rates, weights=w)) ** 2)
    return 1 - np.sum(w * (rates - p) ** 2) / denom if denom else None


def score(d, p, mean, cols):
    assert p.index.equals(d.index) and p.between(0, 1, inclusive="neither").all()
    k, n = d[["k", "n"]].to_numpy(float).T
    mean_m = metrics(logit(mean.to_numpy()), k, n)
    v = metrics(logit(p.to_numpy()), k, n, mean_m["nll"])
    rates = d.k / d.n
    m100 = d.n >= 100
    v.update(
        brier_skill=(1.0 - v["brier"] / mean_m["brier"])
        if mean_m["brier"] > 0
        else None,
        rho=rho(p, rates),
        rho_ge100=rho(p[m100], rates[m100]) if m100.sum() > 1 else None,
        unweighted_r2=r2(d, p, False),
        predictors=cols,
        predictions=p.to_dict(),
        folds={},
    )
    for y, g in d.groupby("draft_year"):
        a = p.loc[g.index]
        b = mean.loc[g.index]
        v["folds"][str(y)] = {
            "players": len(g),
            "snaps": g.n.sum(),
            "k": g.k.sum(),
            "training_rate": b.iloc[0],
            "predicted": np.average(a, weights=g.n),
            "observed": g.k.sum() / g.n.sum(),
            "r2": r2(g, a),
            "delta_r2": r2(g, a) - r2(g, b),
            "rho": rho(a, g.k / g.n),
        }
    return v


def rho(x, y):
    return (
        float(spearmanr(x, y).statistic)
        if len(x) > 1 and np.ptp(x) > 0 and np.ptp(y) > 0
        else None
    )


def correlations(d):
    g = d.assign(rate=d.k / d.n, eb=(d.k + 100 * d.k.sum() / d.n.sum()) / (d.n + 100))
    return {
        s: {target: partial(g, "drill_" + s, target, BASE) for target in ["rate", "eb"]}
        for s in DRILLS
    }


def skill(d, a, b):
    """Paired snap log score difference on resampled players, frozen forecasts."""
    gain = d.k * np.log(a / b) + (d.n - d.k) * np.log((1 - a) / (1 - b))
    idx = np.random.default_rng(2027).integers(len(d), size=(2000, len(d)))
    samples = 1000 * gain.to_numpy()[idx].sum(1) / d.n.to_numpy()[idx].sum(1)
    return {
        "delta": 1000 * gain.sum() / d.n.sum(),
        "ci95": np.quantile(samples, [0.025, 0.975]),
        "positive": (samples > 0).mean(),
    }


def evaluate(d, refit):
    from .models.bayesian import build, model_cv
    from .study import references

    forecasts_by_model = {}
    params = {}
    for key, cols in {"mean": [], **MODELS}.items():
        forecasts_by_model[key], params[key] = forecasts(d, cols)
    if refit is None:
        _, refit = model_cv(build(len(d)), d, BASE + [AN], references(d), 2029)
    pred = pd.DataFrame(refit["forecasts"]).set_index("nfl_id").loc[d.index]
    assert np.array_equal(
        pred[["year", "n", "k"]].values, d[["draft_year", "n", "k"]].values
    )
    forecasts_by_model.update(
        bayes=pred.expected / d.n, gm=d.pb_500 / 500, combine=d.combine_only_500 / 500
    )
    extras = {
        "mean": [],
        "bayes": BASE + [AN],
        "gm": BASE[1:] + ["latent DL drill pair"],
        "combine": BASE[1:],
    }
    results = {}
    for name, p in forecasts_by_model.items():
        v = score(d, p, forecasts_by_model["mean"], {**MODELS, **extras}[name])
        v["penalties"] = params.get(name)
        v["training_cut"] = (
            20 if name in ("gm", "combine") else int(100 if len(d) == 24 else 20)
        )
        if name == "bayes":
            v.update(diagnostics=refit["diagnostics"], beta=refit["beta"])
            assert abs(v["r2"] - refit["r2"]) < 1e-10
        if name in ("bayes", "pb", "glm", "gm", "traditional_pb"):
            drop = d.nlargest(3, "n")
            rest = d.drop(drop.index)
            v.update(
                omit_three={
                    "names": drop.display_name.tolist(),
                    "r2": r2(rest, p.loc[rest.index]),
                },
                omit_one={i: r2(d.drop(i), p.drop(i)) for i in d.index},
                paired={
                    k: skill(d, p, forecasts_by_model[k])
                    for k in ("mean", "glm", "bayes", "combine", "traditional")
                    if k != name
                },
            )
        results[name] = v
    return {
        "players": len(d),
        "snaps": d.n.sum(),
        "pressures": d.k.sum(),
        "models": results,
        "drills": correlations(d),
        "nested": loco(d, BASE, DRILLS)[1],
    }


def rate_ci(counts, events):
    valid = counts > 0
    return (
        np.quantile(events[valid] / counts[valid], [0.025, 0.975])
        if valid.any()
        else [None, None]
    )


def rank_stats(g, col):
    # The same prospects and outcomes must receive the same resampling weights.
    g = g.sort_index()
    x, y = g[col].to_numpy(), (g.k / g.n).to_numpy()
    value = rho(x, y)
    if value is None:
        return {"rho": None, "ci95": [None, None]}
    from scipy.stats import rankdata

    ix = np.random.default_rng(2027).integers(len(g), size=(2000, len(g)))

    def center(a):
        ranks = rankdata(a[ix], axis=1)
        return ranks - ranks.mean(1, keepdims=True)

    a, b = center(x), center(y)
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return {
        "rho": value,
        "ci95": np.quantile((a * b).sum(1)[den > 0] / den[den > 0], [0.025, 0.975]),
    }


def rookie_audit(d, snaps):
    yr = snaps[snaps.reg_year == snaps.draft_year]
    a = (
        d.drop(columns=["n", "k"])
        .join(yr.groupby("nfl_id").blocked.agg(n="size", k="sum"))
        .dropna(subset=["n"])
    )
    out = {}
    for y, g in a.groupby("draft_year"):
        out[str(y)] = {}
        for cut in [1, 20, 40, 100]:
            t = g[g.n >= cut]
            out[str(y)][str(cut)] = {
                "players": len(t),
                "snaps": t.n.sum(),
                "median": t.n.median(),
                "pressures": t.k.sum(),
                "pb": rank_stats(t, AN),
                "gm_loco": rank_stats(t, "pb_500"),
                "gm_prior": rank_stats(t, "chronological_pb_500") if y > 2023 else None,
            }
    return {
        "years": out,
        "drills": {str(c): correlations(a[a.n >= c]) for c in [1, 20, 40, 100]},
    }


def strategies(g, chrono=False):
    """Resample within class with common player multiplicities across fixed boards."""
    g = g.sort_index()
    rng = np.random.default_rng(2027)
    weights = np.zeros((100000, len(g)))
    for _, group in g.groupby("draft_year"):
        m = len(group)
        weights[:, g.index.get_indexer(group.index)] = rng.multinomial(
            m, np.ones(m) / m, size=len(weights)
        )
    result = {}
    samples = {}
    for signal in ["combine_only_500", "pb_500"]:
        key = ("chronological_" if chrono else "") + signal
        obs = g[g.n > 0]
        entry = dict(observed=len(obs), selected=len(g), **rank_stats(obs, key))
        for side in ["top", "bottom"]:
            ids = []
            for _, group in g.groupby("draft_year"):
                ids += (
                    group.sort_values(key, ascending=side == "bottom", kind="stable")
                    .head(int(np.ceil(len(group) / 4)))
                    .index.tolist()
                )
            sub = g.loc[ids]
            w = weights[:, g.index.get_indexer(ids)]
            n = w @ sub.n.to_numpy(float)
            k = w @ sub.k.to_numpy(float)
            rate = sub.k.sum() / sub.n.sum()
            estimates = np.divide(k, n, out=np.full(len(n), np.nan), where=n > 0)
            entry[side] = {
                "ids": ids,
                "selected": len(sub),
                "observed": (sub.n > 0).sum(),
                "snaps": sub.n.sum(),
                "k": sub.k.sum(),
                "rate": rate,
                "ci95": rate_ci(n, k),
                "valid": int((n > 0).sum()),
                "epa500": 500 * (sub.k * sub.epa_per_pressure).sum() / sub.n.sum(),
            }
            if signal == "pb_500":
                diff = estimates - samples[side]
                entry[side].update(
                    delta=rate - result["combine_only_500"][side]["rate"],
                    delta_ci95=np.nanquantile(diff, [0.025, 0.975]),
                    valid_pairs=np.isfinite(diff).sum(),
                )
            samples[side] = estimates
        result[signal] = entry
    return result
