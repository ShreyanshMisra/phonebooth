"""Generate a reviewable companion to the full precision metrics."""

import json
from pathlib import Path


def load(name):
    return json.loads(Path(f"artifacts/metrics/{name}.json").read_text())


a = load("02a_calibration_geometry")
b = load("02b_frontier_hunts")
lines = [
    "# Pass Rush in a Phone Booth | Phase 2A",
    "",
    "**Lead with turning acceleration among experienced DTs.** The nested pair repeats in all three REG 100+ folds. Its rookie results fail to generalize. The geometry ranks also rule out a claim that this pair is uniquely compact.",
    "",
    "All ΔLL values are milli-nats per exposure. Positive values favor the added signal. R² compares player rates with the pooled exposure-weighted mean. See the [experiment log](experiment_log.md) for denominators, calibration definitions and permutation design.",
    "",
]


def fmt(v):
    if isinstance(v, float):
        return f"{v:.6f}"
    return "—" if v is None else str(v)


def table(title, head, rows):
    lines.extend(["## " + title, "", " | ".join(head), " | ".join(["---"] * len(head))])
    for row in rows:
        assert len(row) == len(head)
        lines.append(" | ".join(map(fmt, row)))
    lines.append("")


def scores(v):
    return [
        v[t]
        for t in [
            "nll",
            "brier",
            "r2",
            "calibration_slope",
            "calibration_intercept",
            "delta_vs_mean",
        ]
    ]


bench = a["benchmarks"]
names = {"reg100": "REG ≥100", "reg20": "All REG ≥20", "rk40": "Rookie ≥40"}
models = ["mean", "controls", "an", "force", "nested"]
table(
    "Absolute held-out accuracy",
    [
        "Sample",
        "N",
        "Model",
        "NLL",
        "Brier",
        "R²",
        "Slope",
        "Intercept",
        "ΔLL vs mean",
        "ΔLL vs controls",
        "L2 by held-out year",
    ],
    [
        [
            names[t],
            g["players"],
            k,
            *scores(g[k]),
            g[k]["delta_vs_controls"],
            ", ".join(str(f["l2"]) for f in g[k].get("folds", {}).values()) or "—",
        ]
        for t, g in bench.items()
        for k in models
    ],
)
table(
    "Drills selected inside training",
    ["Sample", "Held out", "First", "Second"],
    [
        [names[t], y, *f["selected"]]
        for t, g in bench.items()
        for y, f in g["nested"]["folds"].items()
    ],
)
table(
    "Geometry from player tracks",
    ["Drill", "Reps", "Box yd²", "Rank", "Ratio", "Rank", "Reversals/s", "Rank"],
    [
        [
            name,
            v["reps"],
            v["box_yd2"],
            int(v["box_yd2_rank"]),
            v["energy_ratio"],
            int(v["energy_ratio_rank"]),
            v["reversals_s"],
            int(v["reversals_s_rank"]),
        ]
        for name, v in a["geometry"].items()
    ],
)
table(
    "Interior role and hybrid sensitivity",
    [
        "Group",
        "Restriction",
        "N",
        "Snaps",
        "Interior % mean",
        "Signal",
        "ΔLL",
        "R²",
        "ΔLL controlling for share",
        "R² controlling for share",
    ],
    [
        [
            label,
            t,
            r[t]["players"],
            r[t]["exposure"],
            r[t]["interior_share_mean_pct"],
            key,
            r[t][key]["delta_vs_controls"],
            r[t][key]["r2"],
            r[t + "_controlled"][key]["delta_vs_controls"],
            r[t + "_controlled"][key]["r2"],
        ]
        for label, r in a["interior"].items()
        for t in ["reg", "int"]
        for key in ["an", "force"]
    ],
)
table(
    "Combine DL at 280–289 lb",
    ["Player", "Year", "Weight", "NFL", "Snaps", "Interior", "Interior %"],
    [list(row.values()) for row in a["hybrids"]],
)
table(
    "Nonmissing pass results only",
    ["Threshold", "N", "Pressures", "Snaps", "Model", "ΔLL", "R²"],
    [
        [
            k,
            d["players"],
            int(d["events"]),
            d["exposure"],
            model,
            d[model]["delta_vs_controls"],
            d[model]["r2"],
        ]
        for k, d in a["pass_only"].items()
        for model in ["an", "force", "nested"]
    ],
)
lines.extend(
    [
        "The following tests use a separate, shared penalty selected from controls alone in each training fold. The p-value applies to the test ΔLL column. Each permutation shuffles feature rows within year. These are exploratory one-sided tests without multiplicity correction.",
        "",
    ]
)


def hunts(title, entries):
    rows = []
    for name, r in entries:
        for s, v in r.items():
            if not isinstance(v, dict) or "test" not in v:
                continue
            t = v["test"]
            rows.append(
                [
                    name,
                    s,
                    r["players"],
                    r["events"],
                    r["exposure"],
                    v["nll"],
                    v["r2"],
                    v["delta_vs_controls"],
                    t["fixed_null_delta"],
                    f"{t['exceedances'] + 1}/{t['reps'] + 1}",
                    ", ".join(fmt(p["rho"]) for p in v["partial"].values()),
                ]
            )
    table(
        title,
        [
            "Outcome",
            "Signal",
            "N",
            "Events or sum",
            "Exposure",
            "NLL",
            "R²",
            "Tuned ΔLL",
            "Test ΔLL",
            "p",
            "Partial ρ",
        ],
        rows,
    )


hunts(
    "Cut mechanics and availability",
    [
        ("Pressure", b["pressure"]),
        ("Speed given curvature", b["pressure"]["speed"]["conditional"]),
        ("Curvature given speed", b["pressure"]["peak_kappa"]["conditional"]),
        ("Availability", b["availability"]),
    ],
)
hunts("Run defense", [(k, v) for k, v in b["runs"].items() if k != "audit"])
lines.extend(
    [
        "Run is solo tackle, loss is run TFL, all is defensive TFL and broad includes designed runs with numeric get-off. Suffixes give minimum exposures.",
        "",
    ]
)
m = b["micro"]
table(
    "Interior snap separation",
    [
        "Seconds",
        "Metric",
        "Sample",
        "Positive",
        "Negative",
        "Pressure mean",
        "Other mean",
        "Gap",
        "Standardized gap",
    ],
    [
        [t, k, s, *v.values()]
        for t, g in m["windows"].items()
        for k, h in g.items()
        for s, v in h.items()
    ],
)
hunts("Still-live player-level models", m["landmark"].items())
for group, label in [("iol", "Guards and centers"), ("tackle", "Tackles")]:
    hunts(
        label,
        [
            (drill + " / " + target, b["ol"][group][drill][target])
            for drill in b["ol"][group]
            for target in ["pressure", "peak", "sack"]
        ],
    )
table(
    "Fixed penalty sweep",
    [
        "Sample",
        "Model",
        "L2",
        "NLL",
        "Brier",
        "R²",
        "Slope",
        "Intercept",
        "ΔLL vs mean",
        "ΔLL vs matched controls",
    ],
    [
        [names[t], key, l2, *scores(r), r["delta_vs_same_l2_controls"]]
        for t, g in bench.items()
        for key in ["controls", "an", "force"]
        for l2, r in g[key]["sweep"].items()
    ],
)
Path("docs/phase2_scorecard.md").write_text("\n".join(lines))
