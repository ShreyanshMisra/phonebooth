"""Paired bootstrap of fixed cross-fitted forecasts and exact player deletion refits."""

import numpy as np
import pandas as pd
from phonebooth.discovery import AN, BASE, save
from phonebooth.models.hierarchical_advanced import Engine, folds, population, summary
from phonebooth.models.nested import benchmark, inner, path
from scipy.special import expit


def contribution(d, p):
    k, n = d.k.to_numpy(), d.n.to_numpy()
    return k * np.log(p) + (n - k) * np.log1p(-p)


def bootstrap(gains, counts, reps=2000):
    idx = np.random.default_rng(2027).integers(0, len(counts), size=(reps, len(counts)))
    lifts = 1000 * gains[idx].sum(1) / counts[idx].sum(1)
    return {
        "delta": 1000 * gains.sum() / counts.sum(),
        "ci": np.quantile(lifts, [0.025, 0.975]).tolist(),
        "positive": float((lifts > 0).mean()),
        "reps": reps,
    }


def mean_oof(d):
    g = d.groupby("draft_year")
    return (
        (d.k.sum() - g.k.transform("sum")) / (d.n.sum() - g.n.transform("sum"))
    ).to_numpy()


def glm(d):
    r = benchmark(d, BASE, {"an": [AN]})["an"]
    x = d[BASE + [AN]].to_numpy(float)
    k, n = d.k.to_numpy(float), d.n.to_numpy(float)
    _, b = path(x[None], x[None], k[None], n[None])
    return {
        "beta": b[0, inner(x, k, n).argmin(), -1],
        "delta_mean": r["delta_vs_mean"],
        "delta_controls": r["delta_vs_controls"],
        "r2": r["r2"],
    }


def nested_oof(d, cols):
    x = d[cols].to_numpy(float)
    k, n = d.k.to_numpy(float), d.n.to_numpy(float)
    prob = np.empty(len(d))
    for year in d.draft_year.unique():
        test = d.draft_year.to_numpy() == year
        train = ~test
        j = inner(x[train], k[train], n[train]).argmin()
        logits, _ = path(x[train][None], x[test][None], k[train][None], n[train][None])
        prob[test] = expit(logits[0, j])
    return prob


def paired(engine, d, annual):
    latent, diag = folds(engine, d, annual, "latent")
    base, diag_base = folds(engine, d, annual, "base")
    a = contribution(d, latent.to_numpy())
    diffs = {
        "mean": a - contribution(d, mean_oof(d)),
        "base": a - contribution(d, base.to_numpy()),
        "nested_controls": a - contribution(d, nested_oof(d, BASE)),
        "nested_pb": a - contribution(d, nested_oof(d, BASE + [AN])),
    }
    return (
        {k: bootstrap(v, d.n.to_numpy()) for k, v in diffs.items()},
        diffs,
        {"base": diag_base, "latent": diag},
    )


def main():
    d, s = population()
    engine = Engine()
    result = {}
    tables = []
    for cut in [20, 100]:
        x = d[(d.n >= cut) & (d.edge == 0)]
        draws, full = engine.fit(x, s, "latent")
        beta = draws["beta"].mean()
        bg = glm(x)
        boot, gains, diag = paired(engine, x, s)
        tight, diag["tight"] = folds(engine, x, s, "tight")
        boot["tight"] = bootstrap(
            contribution(x, folds(engine, x, s, "latent")[0].to_numpy())
            - contribution(x, tight.to_numpy()),
            x.n.to_numpy(),
        )
        entries = []
        for j, (pid, row) in enumerate(x.iterrows()):
            reduced = x.drop(pid)
            model, checks = engine.fit(reduced, s, "latent")
            gr = glm(reduced)
            entries.append(
                {
                    "cut": cut,
                    "id": pid,
                    "name": row.display_name,
                    "beta_without": model["beta"].mean(),
                    "beta_change": model["beta"].mean() - beta,
                    "glm_beta_without": gr["beta"],
                    "glm_delta_without": gr["delta_mean"],
                    "glm_delta_change": gr["delta_mean"] - bg["delta_mean"],
                    "glm_controls_without": gr["delta_controls"],
                    "fixed_oof_without": 1000
                    * (gains["mean"].sum() - gains["mean"][j])
                    / reduced.n.sum(),
                    "fixed_oof_change": 1000
                    * (gains["mean"].sum() - gains["mean"][j])
                    / reduced.n.sum()
                    - boot["mean"]["delta"],
                    "rhat": checks["rhat"],
                    "ess": min(checks["bulk"], checks["tail"]),
                    "div": checks["div"],
                }
            )
        tables += entries
        rankings = {}
        stresses = {}
        for key in ["beta_change", "glm_delta_change", "fixed_oof_change"]:
            ordered = sorted(entries, key=lambda r: abs(r[key]), reverse=True)
            rankings[key] = ordered[:3]
            omitted = [r["id"] for r in ordered[:2]]
            reduced = x.drop(omitted)
            posterior, checks = engine.fit(reduced, s, "latent")
            paired_boot, _, rechecks = paired(engine, reduced, s)
            stresses[key] = {
                "omitted": [r["name"] for r in ordered[:2]],
                "beta": summary(posterior["beta"]),
                "glm": glm(reduced),
                "bootstrap": paired_boot,
                "diagnostics": checks,
                "folds": rechecks,
            }
            print(cut, key, stresses[key]["omitted"], paired_boot["mean"], flush=True)
        result[str(cut)] = {
            "n": len(x),
            "bootstrap": boot,
            "glm": bg,
            "beta": summary(draws["beta"]),
            "diagnostics": full,
            "folds": diag,
            "influence": entries,
            "top3": rankings,
            "stress": stresses,
        }
        save(result, "08b_uncertainty_influence")
        pd.DataFrame(tables).to_csv(
            "artifacts/tables/player_influence.csv", index=False
        )


if __name__ == "__main__":
    main()
