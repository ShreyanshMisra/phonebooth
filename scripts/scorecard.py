"""Render the numerical audit for review. JSON retains unrounded values and LOO details."""

import json
from pathlib import Path

m = json.loads(Path("artifacts/metrics/01_formalization.json").read_text())
lines = [
    "# Pass Rush in a Phone Booth",
    "",
    "All exposure counts use regular-season pass rushes. Full precision and per-player jackknife estimates are in [the audit JSON](../artifacts/metrics/01_formalization.json). See the [experiment log](experiment_log.md) for assumptions.",
    "",
]


def table(title, cols, rows):
    lines.extend(["## " + title, "", " | ".join(cols), " | ".join(["---"] * len(cols))])
    for row in rows:
        lines.append(
            " | ".join(f"{x:.6f}" if isinstance(x, float) else str(x) for x in row)
        )
    lines.append("")


def optouts(name, o):
    table(
        name + " opt-outs",
        ["Year", *o["2023"]],
        [
            [
                year,
                *[
                    f"{d['missing']}/{d['n']} ({100 * d['rate']:.3f}%)"
                    for d in row.values()
                ],
            ]
            for year, row in o.items()
        ],
    )


optouts("Combine DL", m["dl_optouts"])
table(
    "REG ball snap tracking",
    [
        "Year",
        "Players on a play (count → plays)",
        "Draft year → players",
        "Matched rushes",
        "Center matches",
    ],
    [
        [
            year,
            d["players_per_play"],
            d["draft_year_counts"],
            d["matched"],
            d["center_matches"],
        ]
        for year, d in m["coverage"].items()
    ],
)
for name, c in m["cohorts"].items():
    optouts(name, c["optouts"])
    table(
        name + " partial Spearman",
        ["Drill", "EB n", "EB ρ", "REG n", "REG ρ"],
        [
            [
                drill,
                *[
                    v
                    for t in c["partial"].values()
                    for v in (t[drill]["n"], t[drill]["rho"])
                ],
            ]
            for drill in m["drills"]
        ],
    )
    table(
        name + " selection",
        ["Signal", "Below 20 n", "20+ n", "Below 20 median", "20+ median", "U", "p"],
        [
            [s, *v["n"], *v["medians"], v.get("U"), v.get("p")]
            for s, v in c["selection"].items()
        ],
    )
    rows = []
    for target, models in c["cv"].items():
        for model, tests in models.items():
            for s, r in tests.items():
                if "status" in r:
                    continue
                jack = list(r["jackknife_mnats"].values())
                rows.append(
                    [
                        target,
                        model,
                        s,
                        r["n"],
                        r["pressures"],
                        r["snaps"],
                        r["delta_mnats"],
                        *r["weighted_r2"],
                        r["delta_weighted_r2"],
                        r["delta_ridge_r2"],
                        f"{r['exceedances'] + 1}/1001",
                        min(jack),
                        max(jack),
                    ]
                )
    table(
        name + " LOCO",
        [
            "Target",
            "Controls",
            "Added signal",
            "N",
            "Pressures",
            "Snaps",
            "Δ milli-nats/snap",
            "Baseline R²",
            "Augmented R²",
            "Δ weighted R²",
            "Δ ridge R²",
            "p",
            "LOO min",
            "LOO max",
        ],
        rows,
    )
    if "alignment" in c:
        a = c["alignment"]
        table(
            "DT alignment",
            [
                "Model",
                "N",
                "Δ milli-nats/snap",
                "Δ weighted R²",
                "2023 slope",
                "2024 slope",
                "2025 slope",
            ],
            [
                [
                    label,
                    r["n"],
                    r["delta_mnats"],
                    r["delta_weighted_r2"],
                    *r["fold_log_odds"].values(),
                ]
                for label, r in [
                    ("Base", c["cv"]["reg_blk_pr"]["base"]["pb_p95_an_dtz"]),
                    ("Lateral only", a["lateral_only"]),
                    ("Adjusted", a["adjusted"]),
                ]
                if r
            ],
        )
        lines.append("Added controls include " + ", ".join(a["controls"]) + ".\n")
Path("docs/scorecard.md").write_text("\n".join(lines))
