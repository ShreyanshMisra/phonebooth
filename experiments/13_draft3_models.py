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
    HEAVY,
    NGS,
    PHYSICAL,
    evaluate,
    forecasts,
    predict_fold,
    r2,
    score,
    skill,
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

    legacy_b = [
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
    out = {
        a + " vs " + b: {k: summary(v - values[b][k]) for k, v in values[a].items()}
        for a in values
        if not a.endswith(("_heavy", "_shrunk")) and a not in ("heavy_pb", "heavy_grade")
        for b in legacy_b
        if a != b and b in values
    }
    for a, b in [
        ("heavy_pb", "mean"),
        ("heavy_pb", "pb"),
        ("heavy_pb", "dl_pb"),
        ("bayes_heavy", "control_bayes"),
        ("bayes_heavy", "bayes"),
        ("bayes_shrunk", "control_bayes_shrunk"),
        ("bayes_heavy_shrunk", "control_bayes_shrunk"),
        ("bayes_dl_shrunk", "control_bayes_shrunk"),
        ("pre_bayes_heavy", "pre_bayes"),
        ("pre_bayes_heavy_shrunk", "pre_bayes_shrunk"),
        ("traditional_heavy", "traditional"),
        ("ngs_heavy", "ngs"),
        ("pick_heavy", "pick"),
        ("controls_heavy", "controls"),
        ("pre_heavy", "pre"),
    ]:
        if a in values and b in values:
            out[a + " vs " + b] = {
                k: summary(v - values[b][k]) for k, v in values[a].items()
            }
    return out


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
    graph_shrunk = build(len(d), beta_scale="sqrt_p")
    ref = references(d)

    def fit(cols, *, shrunk=False, beta_scale=None):
        if shrunk:
            g_use = graph_shrunk
            bs = "sqrt_p" if beta_scale is None else beta_scale
        else:
            g_use = graph
            bs = None
        _, m = model_cv(g_use, d, cols, ref, 2029, beta_scale=bs)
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
        "heavy_grade": ["heavy_movement_pct"],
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
        for tag, col in [("dt", AN), ("dl", DL), ("heavy", HEAVY)]:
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
        "bayes_heavy": BASE + [HEAVY],
        "pre_bayes_dt": BASE[1:] + [AN],
        "pre_bayes_dl": BASE[1:] + [DL],
        "pre_bayes_heavy": BASE[1:] + [HEAVY],
    }.items():
        m = fit(cols)
        pred = pd.DataFrame(m["forecasts"]).set_index("nfl_id").loc[d.index]
        np.testing.assert_array_equal(
            pred[["year", "n", "k"]], d[["draft_year", "n", "k"]]
        )
        models[key] = dict(
            score(d, pred.expected / d.n, mean, cols), diagnostics=m["diagnostics"]
        )
    # Dimension-scaled hierarchical shrinkage (beta_scale = 0.35 / sqrt(p)) to fix 6-control overfitting
    for key, cols in {
        "control_bayes_shrunk": BASE,
        "bayes_shrunk": BASE + [AN],
        "bayes_heavy_shrunk": BASE + [HEAVY],
        "bayes_dl_shrunk": BASE + [DL],
        "pre_bayes_shrunk": BASE[1:],
        "pre_bayes_dt_shrunk": BASE[1:] + [AN],
        "pre_bayes_heavy_shrunk": BASE[1:] + [HEAVY],
        "pre_bayes_dl_shrunk": BASE[1:] + [DL],
    }.items():
        m = fit(cols, shrunk=True)
        pred = pd.DataFrame(m["forecasts"]).set_index("nfl_id").loc[d.index]
        np.testing.assert_array_equal(
            pred[["year", "n", "k"]], d[["draft_year", "n", "k"]]
        )
        models[key] = dict(
            score(d, pred.expected / d.n, mean, cols),
            diagnostics=m["diagnostics"],
            beta_scale=float(0.35 / np.sqrt(max(1, len(cols)))),
        )
    # Also record fixed beta_scale=0.20 sensitivity on cut=100
    if len(d) == 24:
        prior_sens = {}
        for label, bscale in [("fixed_020", 0.20)]:
            sub_s = {}
            p_map = {}
            for tag, cols in [
                ("control_bayes", BASE),
                ("bayes", BASE + [AN]),
                ("bayes_heavy", BASE + [HEAVY]),
                ("bayes_dl", BASE + [DL]),
            ]:
                m = fit(cols, shrunk=True, beta_scale=bscale)
                pred = pd.DataFrame(m["forecasts"]).set_index("nfl_id").loc[d.index]
                p_ser = pred.expected / d.n
                p_map[tag] = p_ser
                sc = score(d, p_ser, mean, cols)
                sub_s[tag] = {
                    "r2": sc["r2"],
                    "nll": sc["nll"],
                    "delta_vs_mean": sc["delta_vs_mean"],
                    "brier": sc["brier"],
                    "brier_skill": sc["brier_skill"],
                    "rho": sc["rho"],
                    "diagnostics": m["diagnostics"],
                }
            for tag in ("bayes", "bayes_heavy", "bayes_dl"):
                sub_s[tag]["vs_controls"] = skill(d, p_map[tag], p_map["control_bayes"])
            prior_sens[label] = sub_s
        result["prior_sensitivity"] = prior_sens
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
        g_mean = forecasts(g, [])[0]
        g_preds = {
            k: forecasts(g, cols + c)[0]
            for k, c in [("base", []), ("dt", [AN]), ("dl", [DL]), ("heavy", [HEAVY])]
        }
        g_scores = {
            k: score(g, p_g, g_mean, cols + c)
            for (k, c), p_g in zip(
                [("base", []), ("dt", [AN]), ("dl", [DL]), ("heavy", [HEAVY])],
                g_preds.values(),
                strict=True,
            )
        }
        result["complete"][key] = {
            "ids": g.index.tolist(),
            "players": len(g),
            "snaps": g.n.sum(),
            "r2": {k: g_scores[k]["r2"] for k in ("base", "dt", "dl", "heavy")},
            "metrics": {
                k: {
                    "r2": g_scores[k]["r2"],
                    "nll": g_scores[k]["nll"],
                    "delta_vs_mean": g_scores[k]["delta_vs_mean"],
                    "brier": g_scores[k]["brier"],
                    "brier_skill": g_scores[k]["brier_skill"],
                    "rho": g_scores[k]["rho"],
                }
                for k in ("base", "dt", "dl", "heavy")
            },
            "skill_vs_base": {
                k: skill(g, g_preds[k], g_preds["base"])
                for k in ("heavy", "dt", "dl")
            },
        }
    result["peers"] = {}
    for label, (dt_k, hv_k, dl_k) in {
        "standalone": ("pb", "heavy_pb", "dl_pb"),
        "primary": ("bayes", "bayes_heavy", "bayes_dl"),
        **{
            k: (k + "_dt", k + "_heavy", k + "_dl")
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
        t, h, u = models[dt_k]["r2"], models[hv_k]["r2"], models[dl_k]["r2"]
        result["peers"][label] = {
            "tackle": t,
            "heavy_dl": h,
            "all_dl": u,
            "change": u - t,
            "change_heavy": h - t,
        }

    def _pair_entry(df_sub, base_key, aug_key, base_p=None, aug_p=None, base_m=None, aug_m=None):
        bp = (
            pd.Series(models[base_key]["predictions"]).loc[df_sub.index]
            if base_p is None
            else base_p
        )
        ap = (
            pd.Series(models[aug_key]["predictions"]).loc[df_sub.index]
            if aug_p is None
            else aug_p
        )
        bm = models[base_key] if base_m is None else base_m
        am = models[aug_key] if aug_m is None else aug_m
        sk = skill(df_sub, ap, bp)
        return {
            "base": base_key,
            "aug": aug_key,
            "base_nll": bm["nll"],
            "aug_nll": am["nll"],
            "delta_vs_controls": 1000.0 * (bm["nll"] - am["nll"]),
            "ci95": sk["ci95"],
            "positive": sk["positive"],
            "base_r2": bm["r2"],
            "aug_r2": am["r2"],
            "base_brier_skill": bm["brier_skill"],
            "aug_brier_skill": am["brier_skill"],
            "base_rho": bm["rho"],
            "aug_rho": am["rho"],
        }

    result["skill_pairs"] = {
        "traditional": {
            "heavy": _pair_entry(d, "traditional", "traditional_heavy"),
            "tackle": _pair_entry(d, "traditional", "traditional_dt"),
            "all_dl": _pair_entry(d, "traditional", "traditional_dl"),
        },
        "traditional_complete_19": {
            k: {
                "base": "traditional_complete_base",
                "aug": f"traditional_complete_{k}",
                "base_nll": result["complete"]["traditional"]["metrics"]["base"]["nll"],
                "aug_nll": result["complete"]["traditional"]["metrics"][tag]["nll"],
                "delta_vs_controls": 1000.0
                * (
                    result["complete"]["traditional"]["metrics"]["base"]["nll"]
                    - result["complete"]["traditional"]["metrics"][tag]["nll"]
                ),
                "ci95": result["complete"]["traditional"]["skill_vs_base"][tag]["ci95"],
                "positive": result["complete"]["traditional"]["skill_vs_base"][tag]["positive"],
                "base_r2": result["complete"]["traditional"]["metrics"]["base"]["r2"],
                "aug_r2": result["complete"]["traditional"]["metrics"][tag]["r2"],
                "base_brier_skill": result["complete"]["traditional"]["metrics"]["base"]["brier_skill"],
                "aug_brier_skill": result["complete"]["traditional"]["metrics"][tag]["brier_skill"],
                "base_rho": result["complete"]["traditional"]["metrics"]["base"]["rho"],
                "aug_rho": result["complete"]["traditional"]["metrics"][tag]["rho"],
            }
            for k, tag in [("heavy", "heavy"), ("tackle", "dt"), ("all_dl", "dl")]
        },
        "ngs": {
            "heavy": _pair_entry(d, "ngs", "ngs_heavy"),
            "tackle": _pair_entry(d, "ngs", "ngs_dt"),
            "all_dl": _pair_entry(d, "ngs", "ngs_dl"),
        },
        "pick": {
            "heavy": _pair_entry(d, "pick", "pick_heavy"),
            "tackle": _pair_entry(d, "pick", "pick_dt"),
            "all_dl": _pair_entry(d, "pick", "pick_dl"),
        },
        "controls": {
            "heavy": _pair_entry(d, "controls", "controls_heavy"),
            "tackle": _pair_entry(d, "controls", "controls_dt"),
            "all_dl": _pair_entry(d, "controls", "controls_dl"),
        },
        "pre": {
            "heavy": _pair_entry(d, "pre", "pre_heavy"),
            "tackle": _pair_entry(d, "pre", "pre_dt"),
            "all_dl": _pair_entry(d, "pre", "pre_dl"),
        },
        "bayes": {
            "heavy": _pair_entry(d, "control_bayes", "bayes_heavy"),
            "tackle": _pair_entry(d, "control_bayes", "bayes"),
            "all_dl": _pair_entry(d, "control_bayes", "bayes_dl"),
        },
        "bayes_shrunk": {
            "heavy": _pair_entry(d, "control_bayes_shrunk", "bayes_heavy_shrunk"),
            "tackle": _pair_entry(d, "control_bayes_shrunk", "bayes_shrunk"),
            "all_dl": _pair_entry(d, "control_bayes_shrunk", "bayes_dl_shrunk"),
        },
        "pre_bayes_shrunk": {
            "heavy": _pair_entry(d, "pre_bayes_shrunk", "pre_bayes_heavy_shrunk"),
            "tackle": _pair_entry(d, "pre_bayes_shrunk", "pre_bayes_dt_shrunk"),
            "all_dl": _pair_entry(d, "pre_bayes_shrunk", "pre_bayes_dl_shrunk"),
        },
        "standalone": {
            "heavy": _pair_entry(d, "mean", "heavy_pb"),
            "tackle": _pair_entry(d, "mean", "pb"),
            "all_dl": _pair_entry(d, "mean", "dl_pb"),
        },
    }
    for key in ["bayes", "glm", "gm", "pb", "heavy_pb", "dl_pb", "pre_dl", "pre_heavy"]:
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
