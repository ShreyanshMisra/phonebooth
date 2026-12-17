"""Matched player forecasts. Class-stratified paired intervals condition on trained models."""

import runpy
from itertools import combinations

import numpy as np
import pandas as pd
from phonebooth.discovery import AN, BASE, DRILLS, save
from phonebooth.models.bayesian import build, model_cv
from phonebooth.models.nested import inner
from phonebooth.reconciliation import (
    DL,
    NGS,
    PHYSICAL,
    evaluate,
    forecasts,
    predict_fold,
    r2,
    score,
)
from phonebooth.runchain import board
from phonebooth.study import references


def weights(d, B=10000):
    rng = np.random.default_rng(2027)
    w = np.zeros((B, len(d)))
    for _, g in d.groupby("draft_year"):
        m = len(g)
        w[:, d.index.get_indexer(g.index)] = rng.multinomial(m, np.ones(m) / m, size=B)
    return w


def paired(d, models):
    w = np.vstack([np.ones(len(d)), weights(d)])
    n, k = d.n.to_numpy(float), d.k.to_numpy(float)
    y = k / n

    def scores(p):
        out = {}
        for key, z in [("weighted", w * n), ("equal", w)]:
            ss = z @ (y * y) - (z @ y) ** 2 / z.sum(1)
            out[key] = 1 - (z @ ((y - p) ** 2)) / ss
            out[key + "_loss"] = (
                z @ (-y * np.log(p) - (1 - y) * np.log1p(-p)) / z.sum(1)
            )
            out[key + "_brier"] = z @ (y * (1 - p) ** 2 + (1 - y) * p**2) / z.sum(1)
        return out

    values = {
        key: scores(np.array([m["predictions"][i] for i in d.index]))
        for key, m in models.items()
    }

    def summary(v):
        return {
            "delta": v[0],
            "ci95": np.quantile(v[1:], [0.025, 0.975]),
            "positive": (v[1:] > 0).mean(),
        }

    return {
        a + " vs " + b: {k: summary(v - values[b][k]) for k, v in values[a].items()}
        for a in values
        for b in [
            "mean",
            "glm",
            "controls",
            "bayes",
            "pb",
            "combine",
            "traditional",
            "ngs",
            "pick",
            "pre",
            "pre_bayes",
            "dl_pb",
            "pre_dl",
            "slot",
            "logslot",
            "indicator",
        ]
        if a != b
    }


def pairs(d):
    result = {}
    p = pd.Series(index=d.index, dtype=float)
    for y, g in d.groupby("draft_year"):
        tr = d.drop(g.index)
        losses = {}
        for pair in combinations(DRILLS, 2):
            a = tr[["drill_" + s for s in pair]].mean(axis=1)
            losses[pair] = inner(
                tr[BASE].assign(pair=a).to_numpy(float),
                tr.k.to_numpy(float),
                tr.n.to_numpy(float),
            ).min()
        choice = min(losses, key=losses.get)
        z = d.assign(pair=d[["drill_" + s for s in choice]].mean(axis=1))
        p.loc[g.index], pen = predict_fold(
            z.loc[tr.index], z.loc[g.index], BASE + ["pair"]
        )
        result[y] = {
            "selected": choice,
            "penalty": pen,
            "loss": {" + ".join(k): v for k, v in losses.items()},
        }
    return {
        "folds": result,
        "score": score(d, p, forecasts(d, [])[0], ["selected mean", *BASE]),
    }


def metrics(d):
    graph = build(len(d))
    ref = references(d)

    def fit(cols):
        _, m = model_cv(graph, d, cols, ref, 2029)
        for diag in m["diagnostics"].values():
            assert (
                diag["divergences"] == 0
                and diag["rhat_max"] < 1.01
                and min(diag["ess_tail_min"], diag["ess_bulk_min"]) > 400
            )
        return m

    result = evaluate(d, fit(BASE + [AN]))
    models = result["models"]
    mean = forecasts(d, [])[0]
    extra = {
        "slot": ["slot"],
        "logslot": ["logslot"],
        "indicator": ["slot", "udfa"],
        "pre": BASE[1:],
        "speed": ["forty", "ten_yd_split"],
        "raw": ["pb_phys_an_mps2"],
        "grade": ["pb_movement_pct"],
    }
    for key, cols in [
        ("traditional", PHYSICAL),
        ("ngs", NGS),
        ("pick", ["pick"]),
        ("slot", ["slot"]),
        ("logslot", ["logslot"]),
        ("indicator", ["slot", "udfa"]),
        ("pre", BASE[1:]),
        ("controls", BASE),
        ("speed", ["forty", "ten_yd_split"]),
    ]:
        for tag, col in [("dt", AN), ("dl", DL)]:
            extra[key + "_" + tag] = cols + [col]
    for drill in DRILLS:
        extra[drill] = BASE + ["drill_" + drill]
    for key, cols in extra.items():
        p, grid = forecasts(d, cols)
        models[key] = dict(score(d, p, mean, cols), penalties=grid)
    for key, cols in {
        "pre_bayes": BASE[1:],
        "control_bayes": BASE,
        "bayes_dl": BASE + [DL],
        "pre_bayes_dt": BASE[1:] + [AN],
        "pre_bayes_dl": BASE[1:] + [DL],
    }.items():
        m = fit(cols)
        pred = pd.DataFrame(m["forecasts"]).set_index("nfl_id").loc[d.index]
        np.testing.assert_array_equal(
            pred[["year", "n", "k"]], d[["draft_year", "n", "k"]]
        )
        models[key] = dict(
            score(d, pred.expected / d.n, mean, cols), diagnostics=m["diagnostics"]
        )
    result["paired"] = paired(d, models)
    result["pairs"] = pairs(d)
    result["missing"] = (
        d.groupby("draft_year")[list(dict.fromkeys([*PHYSICAL, *BASE, *NGS]))]
        .agg(lambda x: x.isna().sum())
        .to_dict("index")
    )
    result["complete"] = {}
    for key, cols in [
        ("traditional", PHYSICAL),
        ("ngs", NGS),
        ("pre", BASE[1:]),
        ("controls", BASE),
        ("pick", ["pick"]),
    ]:
        g = d.dropna(subset=cols)
        result["complete"][key] = {
            "ids": g.index.tolist(),
            "players": len(g),
            "snaps": g.n.sum(),
            "r2": {
                k: r2(g, forecasts(g, cols + c)[0])
                for k, c in [("base", []), ("dt", [AN]), ("dl", [DL])]
            },
        }
    result["peers"] = {}
    for label, (dt, dl) in {
        "standalone": ("pb", "dl_pb"),
        "primary": ("bayes", "bayes_dl"),
        **{
            k: (k + "_dt", k + "_dl")
            for k in [
                "traditional",
                "ngs",
                "controls",
                "pick",
                "slot",
                "logslot",
                "indicator",
                "pre",
                "pre_bayes",
                "speed",
            ]
        },
    }.items():
        t, u = models[dt]["r2"], models[dl]["r2"]
        result["peers"][label] = {"tackle": t, "all_dl": u, "change": u - t}
    for key in ["bayes", "glm", "gm", "pb", "dl_pb", "pre_dl"]:
        m = models[key]
        p = pd.Series(m["predictions"]).loc[d.index]
        sq = d.n * (p - d.k / d.n) ** 2
        bias = sum(
            v["snaps"] * (v["predicted"] - v["observed"]) ** 2
            for v in m["folds"].values()
        )
        m["decomposition"] = {
            "error": sq.to_dict(),
            "total": sq.sum(),
            "class_bias": bias,
            "within": sq.sum() - bias,
        }
    a, b = [models[k]["decomposition"] for k in ["glm", "bayes"]]
    result["bias_share"] = (a["class_bias"] - b["class_bias"]) / (
        a["total"] - b["total"]
    )
    drop = d.nlargest(3, "n")
    g = d.drop(drop.index)
    _, m = model_cv(build(len(g)), g, BASE + [AN], references(g), 2029)
    result["refit"] = {
        "removed": drop.index.tolist(),
        "snaps": drop.n.sum(),
        "bayes": m["r2"],
        "diagnostics": m["diagnostics"],
        "ridge": {
            k: r2(g, forecasts(g, models[k]["predictors"])[0])
            for k in ["pb", "glm", "dl_pb", "traditional_pb"]
        },
    }
    return result


def run():
    e = runpy.run_path("experiments/10_draft2_reconciliation.py")
    _, d, *_ = e["canonical"](board())
    d = d.assign(
        slot=d.pick.fillna(260),
        logslot=np.log(d.pick.fillna(260)),
        udfa=d.pick.isna().astype(int),
    )
    out = {str(c): metrics(d[d.n >= c]) for c in [100, 20]}
    save(e["clean"](out), "13_draft3_models")


if __name__ == "__main__":
    from phonebooth.runchain import stage

    stage(13, run)
