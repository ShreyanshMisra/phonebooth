"""Render all Phase 2B comparisons from the four result files."""

import json
from pathlib import Path


def load(name):
    return json.loads(Path(f"artifacts/metrics/{name}.json").read_text())


surv, bayes, ml, frames = [
    load(n) for n in ("03_survival", "04_bayesian", "05_frontier_ml", "06_transformer")
]
lines = [
    "# Pass Rush in a Phone Booth | Phase 2B",
    "",
    "**The Bayesian turning-acceleration model leads the held-out player comparison.** The acceleration effect also survives earlier censoring. Frame-level prediction works, but the proposed link from Combine turning acceleration to the Transformer trajectory is unsupported.",
    "",
    "Every row uses held-out draft years except the cohort-level hazard ratios and Bayesian model diagnostics. Positive ΔLL favors the added model. Scores per snap, time bin and frame have different denominators. The [experiment log](experiment_log.md) defines the methods and limits.",
    "",
]


def fmt(value):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.7f}"
    return str(value)


def table(title, headers, rows):
    lines.extend(
        ["## " + title, "", " | ".join(headers), " | ".join(["---"] * len(headers))]
    )
    for row in rows:
        assert len(row) == len(headers)
        lines.append(" | ".join(map(fmt, row)))
    lines.append("")


scores = [
    "nll",
    "brier",
    "r2",
    "calibration_slope",
    "calibration_intercept",
    "delta_vs_mean",
    "delta_vs_controls",
]
headers = [
    "NLL",
    "Brier",
    "Weighted R²",
    "Slope",
    "Intercept",
    "ΔLL vs mean",
    "ΔLL vs controls",
]
table(
    "Interior DT benchmark, 24 players and 6,665 snaps",
    ["Model", *headers],
    [[name, *[r[k] for k in scores]] for name, r in ml["leaderboard"].items()],
)
lines.extend(
    [
        "The unit of ΔLL is milli-nats per snap. The mean uses training rates. Controls are nested ridge logistic regression. The suffix an denotes phone-booth turning acceleration. The suffix only omits base controls. The model names pfn and pfn_rocket denote TabPFN v2 and TabPFN v2 on training-fold MiniROCKET components. The latter is a combined benchmark. No separately pretrained RocketPFN checkpoint was used.",
        "",
    ]
)
table(
    "Full-cohort Bayesian diagnostics",
    [
        "Model",
        "PSIS ELPD",
        "Max Pareto k",
        "WAIC ELPD",
        "WAIC warning",
        "Max R-hat",
        "Min bulk ESS",
        "Min tail ESS",
        "Divergences",
    ],
    [
        [
            k,
            bayes["loo"][k]["elpd_loo"],
            max(r["pareto_k"]),
            bayes["waic"][k]["elpd_waic"],
            bayes["waic"][k]["warning"],
            max(d["rhat_max"] for d in r["diagnostics"].values()),
            min(d["ess_bulk_min"] for d in r["diagnostics"].values()),
            min(d["ess_tail_min"] for d in r["diagnostics"].values()),
            sum(d["divergences"] for d in r["diagnostics"].values()),
        ]
        for k, r in bayes["models"].items()
    ],
)
table(
    "Survival and clock sensitivity",
    [
        "Cohort",
        "Added signal",
        "Events",
        "C-index",
        "Partial LL",
        "Δ partial LL",
        "HR",
        "95% low",
        "95% high",
        "Bin NLL",
        "Δ milli-nats/bin",
    ],
    [
        [
            g,
            k,
            surv[g]["events"],
            r["c_index"],
            r["partial_ll"],
            r.get("delta_partial_ll"),
            r.get("hr"),
            *r.get("ci95", [None, None]),
            r["discrete"]["nll"],
            r["discrete"].get("delta_vs_context"),
        ]
        for g in ["all", "rookie", "strict_stop", "strict_4s"]
        for k in ["context", "an", "force"]
        for r in [surv[g][k]]
    ],
)
r = surv["rookie"]
table(
    "Rookie rates before 3.6 seconds",
    ["Player model", *headers],
    [
        [name, *[row[k] for k in scores]]
        for name, row in [
            (key, r["player_reference_3_6"][key])
            for key in ["mean", "controls", "an", "force"]
        ]
        + [
            (key + " " + kind, r[key][kind + "_player_3_6"])
            for key in ["context", "an", "force"]
            for kind in ["hazard", "binary_context"]
        ]
    ],
)
table(
    "Frame prediction",
    [
        "Model",
        "NLL",
        "Brier",
        "AUROC",
        "Average precision",
        "Slope",
        "Intercept",
        "Δ milli-nats/frame vs time",
    ],
    [
        [
            name,
            *[
                r[k]
                for k in [
                    "nll",
                    "brier",
                    "auc",
                    "ap",
                    "calibration_slope",
                    "calibration_intercept",
                    "delta_vs_time",
                ]
            ],
        ]
        for name, r in frames["models"].items()
    ],
)
table(
    "Combine acceleration and pre-event trajectories",
    [
        "Model",
        "Window",
        "Snaps",
        "Players",
        "xPressure ρ",
        "Two-sided p",
        "Δh ρ",
        "Two-sided p",
    ],
    [
        [
            name,
            t,
            r["eligible_snaps"],
            r["xPressure"]["n"],
            r["xPressure"]["rho"],
            r["xPressure"]["p_two_sided"],
            r["delta_h"]["rho"],
            r["delta_h"]["p_two_sided"],
        ]
        for name, data in frames["bridge"].items()
        for t, r in data.items()
    ],
)
lines.extend(
    [
        "Snaps count all eligible windows before applying the player minimum of 20. Partial rank associations include class and the six player controls. P-values use 1,000 within-class permutations without multiplicity correction.",
        "",
    ]
)
Path("docs/phase2b_scorecard.md").write_text("\n".join(lines))
