"""Build and execute the standalone Kaggle-ready Technical Appendix notebook at repo root."""

import json
import os
from pathlib import Path
from time import perf_counter

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
FIGURES_DIR = ARTIFACTS / "figures"
TABLES_DIR = ARTIFACTS / "tables"
NOTEBOOK = ROOT / "phonebooth_bdb2027.ipynb"

STATIC_FIGURES = [
    (
        "fig2_opt_out_cliff.png",
        "Figure 2. Timed-agility opt-out rates (left) and Murphy's mandatory drill vectors (right).",
    ),
    (
        "fig4_transfer_and_pocket_depth.png",
        "Figure 4. Pre-draft PBS vs. early NFL bend (left) and 2.5 s QB pocket closure (right).",
    ),
    (
        "fig5_drills_and_benchmark.png",
        "Figure 5. Partial correlations across six drills (left) and out-of-class PBS log-score gain (right).",
    ),
    (
        "fig6_survival_race.png",
        "Figure 6. Cumulative pressure through four seconds (left) and survival hazard ratios (right).",
    ),
    (
        "fig7_scouting_quadrant.png",
        "Figure 7. Combine weight vs. turning acceleration with equal turning-force curves.",
    ),
]
APPENDIX_FIGURE = (
    "figA1_cox_sensitivity.png",
    "Figure A1. Full 10-row adjusted Cox hazard-ratio sensitivity across rush counts, tie-breaking rules, and rookie classes (2023–25).",
)
TABLE_FILES = [
    "table1_scouting_board.md",
    "tableA1_pre_draft_peers.md",
    "tableA2_model_comparison.md",
    "tableA3_false_positive_audit.md",
    "tableA4_frontier_ml_benchmarks.md",
]

HEADER_MD = """# Pass Rush in a Phone Booth — Technical Appendix & Reproducible Pipeline

**Shreyansh Misra and Benjamin Glaser** · *NFL Big Data Bowl 2027*

- **Kaggle Writeup:** https://kaggle.com/competitions/nfl-big-data-bowl-2027/writeups/phonebooth
- **Interactive Explorer:** https://phoneboothnfl.vercel.app/
- **GitHub Repository:** https://github.com/ShreyanshMisra/phonebooth

This standalone notebook verifies every metric reported in the Kaggle writeup against `artifacts/web_bundle.json` and provides the full **Technical Appendix (Tables A1–A4, Figure A1, and Section A5 Frontier ML benchmarks)** with all visuals embedded inline."""

SETUP_CODE = """\
import base64
import importlib.util
import json
import sys
from pathlib import Path

from IPython.display import HTML, display

kaggle_input = Path("/kaggle/input")
candidates = [
    Path("artifacts"),
    Path("../artifacts"),
    kaggle_input / "phonebooth-bdb2027",
    *(p.parent for p in sorted(kaggle_input.glob("*/web_bundle.json"))),
    *(p.parent for p in sorted(kaggle_input.glob("*/*/*/web_bundle.json"))),
]
asset_root = next((p.resolve() for p in candidates if (p / "web_bundle.json").is_file()), None)
if asset_root is None:
    raise FileNotFoundError("Attach the Phone Booth bundle or run from the project repository root.")

# Load the local phonebooth package when running from a checkout.
source_root = asset_root.parent / "src" / "bdb"
if not source_root.is_dir():
    source_root = asset_root / "src" / "bdb"
if source_root.is_dir():
    spec = importlib.util.spec_from_file_location(
        "phonebooth",
        source_root / "__init__.py",
        submodule_search_locations=[str(source_root)],
    )
    package = importlib.util.module_from_spec(spec)
    sys.modules["phonebooth"] = package
    spec.loader.exec_module(package)

LB_TO_KG = 0.453592
bundle = json.loads((asset_root / "web_bundle.json").read_text(encoding="utf-8"))
players = bundle["players"]
cohort = bundle["funnel"]

assert len(players) == cohort["players"] == 52
assert sum(p["clean_interior_snaps"] for p in players) == cohort["snaps"] == 7429
assert sum(p["clean_interior_blk_pressures"] for p in players) == cohort["pressures"] == 540

by_name = {p["display_name"]: p for p in players}
for name, expected_an in [("Byron Murphy II", 5.52), ("Darius Robinson", 3.41)]:
    player = by_name[name]
    accel = player["pb_force_an_N"] / (player["weight"] * LB_TO_KG)
    assert abs(accel - player["pb_phys_an_mps2"]) < 0.0001
    assert round(accel, 2) == expected_an
    n = player["clean_interior_snaps"]
    assert player["realized_blk_pr"] == player["clean_interior_blk_pressures"] / n

print(
    f"Verified {len(players)} tackles, {cohort['snaps']:,} interior snaps, "
    f"and {cohort['pressures']} blocked pressures."
)"""

VERIFY_CODE = """\
if "phonebooth" in sys.modules:
    from phonebooth.verify import reconcile

    reconcile(bundle)

# Core model benchmarks (n = 24 regulars, >= 100 snaps)
assert round(bundle["benchmarks"]["100"]["models"]["bayes"]["r2"], 3) == 0.475
assert round(bundle["benchmarks"]["100"]["models"]["heavy_pb"]["r2"], 3) == 0.509
assert round(bundle["benchmarks"]["100"]["skill_pairs"]["bayes_shrunk"]["heavy"]["delta_vs_controls"], 2) == 3.36
assert round(bundle["gm"]["valuation"]["epa"]["adjusted_prevented"], 3) == 0.520

# Robustness, transfer, single-drill shrinkage, weight-only sensitivity, and noise Monte Carlo
p13 = bundle["p13_robustness"]
tp = bundle["trench_pitch"]
heavy = bundle["sensitivity"]["heavy"]
noise = bundle["movement"]["noise"]
sds = p13["single_drill_shrinkage"]

assert p13["rookie_apples_to_apples"]["100"]["r2_heavy_pb_alone"] == 0.221
assert p13["sustained_turning_estimators_r2"]["trim_top10"] == 0.513
assert (heavy["players"], heavy["exposure"]) == (30, 9035)
assert round(heavy["pb"]["r2"], 3) == 0.275
assert sds["single_drill_player"] == "Payton Page" and sds["shrinkage_factor"] == 0.7071
assert noise["draws"] == 500 and noise["sd_yd"] == 0.02
assert round(tp["pocket_collapse"]["all_classes_ge20"]["early_an_heavy_pb"]["rho"], 2) == 0.49
assert round(tp["pocket_collapse"]["all_classes_ge20"]["pocket_close_25_heavy_pb"]["rho"], 2) == 0.45
assert round(tp["pocket_collapse"]["rookies_2025_ge20"]["pocket_close_25_heavy_pb"]["rho"], 2) == 0.66

sr = tp["dataset_scope"]["snap_reconciliation"]
assert (sr["total_clean_interior_snaps"], sr["anchored_snaps"], sr["excluding_unblocked_pressure_snaps"]) == (7429, 7427, 7419)
assert tp["all22_cases"][0]["game_id"] == 2025092110 and tp["all22_cases"][0]["play_id"] == 2994
assert tp["all22_cases"][1]["game_id"] == 2025110300 and tp["all22_cases"][1]["play_id"] == 2406

print("All headline metrics, transfer checks, sensitivity audits, and snap reconciliations passed.")"""


def hidden_code(source, cell_id, **metadata):
    return nbf.v4.new_code_cell(
        "# _kg_hide-input\n" + source.strip(),
        id=cell_id,
        metadata={
            "_kg_hide-input": True,
            "jupyter": {"source_hidden": True},
            **metadata,
        },
    )


def inline_image_cell(asset_name, caption, cell_id, **metadata):
    """Render an image directly as inline base64 HTML cell output (no relative markdown paths)."""
    template = (
        '<figure style="margin:1.25em auto;max-width:56rem;background:#FFFFFF">'
        '<img src="data:image/png;base64,ENCODED" '
        f'alt="{caption}" style="width:100%;max-width:100%;height:auto;display:block">'
        f'<figcaption style="margin-top:0.6em;font:500 0.88rem/1.45 system-ui,-apple-system,sans-serif;color:#374151">{caption}</figcaption>'
        "</figure>"
    )
    source = (
        f"image = (asset_root / 'figures' / {asset_name!r}).read_bytes()\n"
        f"display(HTML({template!r}.replace('ENCODED', base64.b64encode(image).decode())))"
    )
    return hidden_code(source, cell_id, figure=asset_name, **metadata)


def build_notebook():
    bundle = json.loads((ARTIFACTS / "web_bundle.json").read_text(encoding="utf-8"))
    sr = bundle["trench_pitch"]["dataset_scope"]["snap_reconciliation"]
    fb_audit = bundle["p13_robustness"]["four_bag_duration_audit"]
    sds = bundle["p13_robustness"]["single_drill_shrinkage"]
    heavy = bundle["sensitivity"]["heavy"]
    noise = bundle["movement"]["noise"]
    ml = json.loads((ARTIFACTS / "metrics" / "05_frontier_ml.json").read_text(encoding="utf-8"))
    b100 = bundle["benchmarks"]["100"]["models"]

    cells = [
        nbf.v4.new_markdown_cell(HEADER_MD.strip(), id="header"),
        nbf.v4.new_code_cell(SETUP_CODE.strip(), id="setup"),
        nbf.v4.new_code_cell(VERIFY_CODE.strip(), id="headline-check"),
        nbf.v4.new_markdown_cell(
            "## Core Scouting Board & Figures\n\n"
            "All static figures below are embedded directly as inline base64 outputs so the notebook renders cleanly standalone on Kaggle.",
            id="core-intro",
        ),
        nbf.v4.new_markdown_cell(
            (TABLES_DIR / "table1_scouting_board.md").read_text(encoding="utf-8").rstrip(),
            id="table-1",
            metadata={"table": "1"},
        ),
    ]

    for idx, (asset, caption) in enumerate(STATIC_FIGURES, 1):
        cells.append(inline_image_cell(asset, caption, f"figure-{idx}"))

    # Technical Appendix
    appendix_a1_a2 = f"""---

## Technical Appendix

### A1. Signal Processing, Kinematic Filter, Single-Drill Shrinkage & Noise Monte Carlo

- **Filter & kinematics:** Each 10 Hz Combine and NFL trajectory is smoothed with a zero-phase 2nd-order Butterworth low-pass filter (`cutoff = 2.5 Hz`, `scipy.signal.sosfiltfilt`). Velocity and acceleration are computed via centered finite differences on interior frames; active motion QC retains frames with speed `1.5–12.0 yd/s` and acceleration `|a_t|, |a_n| ≤ 25 yd/s²` without bridging excluded gaps. Sensitivity at 2.0 Hz and 3.0 Hz cutoffs yields rank correlation `ρ > 0.99` with the 2.5 Hz primary estimator.
- **Four-Bag 2023–25 window shift:** Median Four-Bag clip duration dropped from `{fb_audit['2023']['median_duration_s']:.2f} s` (`{fb_audit['2023']['median_total_frames']:.0f}` frames) in 2023 and `{fb_audit['2024']['median_duration_s']:.2f} s` in 2024 to `{fb_audit['2025']['median_duration_s']:.2f} s` (`{fb_audit['2025']['median_total_frames']:.0f}` frames) in 2025 due to tighter pre-start clip trimming (median pre-start offset `{fb_audit['2023']['median_offset_s']:.2f} s → {fb_audit['2025']['median_offset_s']:.2f} s`) and shorter recorded path length (`{fb_audit['2023']['median_total_path_yd']:.2f} yd → {fb_audit['2025']['median_total_path_yd']:.2f} yd`), while retained active frames stayed stable (`{fb_audit['2023']['median_retained_frames']:.0f}` / `{fb_audit['2024']['median_retained_frames']:.0f}` / `{fb_audit['2025']['median_retained_frames']:.0f}`). Within-year standardization removes this window drift cleanly.
- **Single-drill Empirical Bayes shrinkage (`single_drill_shrinkage`):** `51` of `52` tackles completed both Four-Bag Agility and Body Control. The lone single-drill tackle, **{sds['single_drill_player']}** (2025, Four-Bag only, `{sds['payton_page_fb_p95_mps2']:.3f} m/s²`), receives an Empirical Bayes shrinkage factor of **`{sds['shrinkage_factor']:.4f}`** (`1 / √2`), moving him from raw rank `#{sds['payton_page_raw_rank']}` to EB-shrunk rank `#{sds['payton_page_eb_rank']}` and excluding him from the 51-player two-drill Table 1 scouting board.
- **Tracking-noise Monte Carlo (`500` draws, `±{noise['sd_yd']:.2f} yd`):** Adding independent `±{noise['sd_yd']:.2f} yd` Gaussian coordinate noise to raw 10 Hz Combine tracking across `{noise['draws']}` Monte Carlo draws (`seed = {noise['seed']}`) preserves positive out-of-class predictive skill: mean held-out weighted `R² = {noise['mean']:+.3f}` with a 90% simulation band of `[{noise['band90'][0]:+.3f}, {noise['band90'][1]:+.3f}]`.

### A2. Canonical Snap Reconciliation Funnel & Weight-Only (`≥ 280 lb`) Sensitivity

- **7,429 canonical clean interior snaps** (`{sr['total_credited_blocked_pressures']}` credited blocked pressures; `{sr['players_observed']}` observed tackles, `{sr['players_ge20']}` with ≥ 20 snaps, `{sr['players_ge100']}` with ≥ 100 snaps): regular-season `INTERIOR_LINE` rushes with numeric `player_get_off`, non-null `pass_result`, and no nullifying penalty.
- **7,427 ball-snap-anchored snaps** (`540` pressures): drops exactly `{sr['missing_ball_snap_anchor_snaps']}` non-pressure snaps lacking a `ball_snap` tracking anchor (`2023121710/4231/55918` and `2024102003/479/57218`); all `7,427` anchored snaps are retained in trench tracking and Cox survival analyses.
- **7,419 denominator-sensitivity snaps** (`540` pressures): removes `{sr['unblocked_pressure_snaps']}` snaps flagged `unblocked_pressure == 'TRUE'` (already scored `blocked = 0` in the 7,429 cohort).
- **Weight-only pre-draft cohort (`sensitivity.heavy`):** Removing all NFL position hindsight and evaluating every Combine defensive lineman weighing `≥ 280 lb` yields **`n = {heavy['players']}` players across `{heavy['exposure']:,}` interior snaps** (`{int(heavy['events'])}` pressures). On that broader weight-only cohort, PBS maintains held-out weighted `R² = {heavy['pb']['r2']:+.3f}` (`ΔNLL = {heavy['pb']['delta_vs_mean']:+.2f} mnat` vs. class mean; `{heavy['pb']['delta_vs_controls']:+.2f} mnat` over six controls)."""

    cells.append(
        nbf.v4.new_markdown_cell(
            appendix_a1_a2.strip(),
            id="appendix-methods",
            metadata={"appendix": True},
        )
    )
    cells.append(
        nbf.v4.new_markdown_cell(
            (TABLES_DIR / "tableA1_pre_draft_peers.md").read_text(encoding="utf-8").rstrip(),
            id="appendix-table-a1",
            metadata={"appendix": True, "table": "A1"},
        )
    )
    cells.append(
        nbf.v4.new_markdown_cell(
            (TABLES_DIR / "tableA2_model_comparison.md").read_text(encoding="utf-8").rstrip(),
            id="appendix-table-a2",
            metadata={"appendix": True, "table": "A2"},
        )
    )
    cells.append(
        inline_image_cell(
            APPENDIX_FIGURE[0],
            APPENDIX_FIGURE[1],
            "appendix-figure-a1",
            appendix=True,
            appendix_figure=APPENDIX_FIGURE[0],
        )
    )
    cells.append(
        nbf.v4.new_markdown_cell(
            (TABLES_DIR / "tableA3_false_positive_audit.md").read_text(encoding="utf-8").rstrip(),
            id="appendix-table-a3",
            metadata={"appendix": True, "table": "A3"},
        )
    )

    appendix_a5_prose = f"""### A5. Physics vs. Frontier ML Trajectory Benchmarks (`05_frontier_ml.json`, `n = 24`)

Across leave-one-class-out folds on the 24 regular tackles (≥ 100 snaps, `6,665` snaps), unconstrained high-capacity trajectory representations overfit small draft classes relative to the training base rate:
- **ROCKET ridge convolutions:** `{ml['models']['rocket_ridge']['delta_vs_mean']:+.2f} mnat` (`R² = {ml['models']['rocket_ridge']['r2']:+.3f}`)
- **TabPFN (6 controls):** `{ml['models']['pfn_base']['delta_vs_mean']:+.2f} mnat` (`R² = {ml['models']['pfn_base']['r2']:+.3f}`); adding `|aₙ|` lifts TabPFN to `{ml['models']['pfn_an']['delta_vs_mean']:+.2f} mnat` (`R² = {ml['models']['pfn_an']['r2']:+.3f}`)
- **Lévy area signature:** `{ml['models']['levy']['delta_vs_mean']:+.2f} mnat` (`R² = {ml['models']['levy']['r2']:+.3f}`)
- **Optimal Transport:** `{ml['models']['ot']['delta_vs_mean']:+.2f} mnat` (`R² = {ml['models']['ot']['r2']:+.3f}`)
- **Path log-signatures:** `{ml['models']['logsig']['delta_vs_mean']:+.2f} mnat` (`R² = {ml['models']['logsig']['r2']:+.3f}`)

In the same benchmark, low-dimensional turning physics dominated: pre-draft Heavy-DL PBS alone delivered **`{b100['heavy_pb']['delta_vs_mean']:+.2f} mnat`** (`R² = {b100['heavy_pb']['r2']:+.3f}`), and inside the shrunk six-control Bayesian model delivered **`{b100['bayes_heavy_shrunk']['delta_vs_mean']:+.2f} mnat`** (`R² = {b100['bayes_heavy_shrunk']['r2']:+.3f}`), confirming that explicit turning acceleration physics generalizes substantially better than black-box trajectory encoders."""

    cells.append(
        nbf.v4.new_markdown_cell(
            appendix_a5_prose.strip(),
            id="appendix-a5-prose",
            metadata={"appendix": True},
        )
    )
    cells.append(
        nbf.v4.new_markdown_cell(
            (TABLES_DIR / "tableA4_frontier_ml_benchmarks.md").read_text(encoding="utf-8").rstrip(),
            id="appendix-table-a4",
            metadata={"appendix": True, "table": "A4"},
        )
    )

    return nbf.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python"},
        },
    )


def execute_notebook(notebook):
    started = perf_counter()
    NotebookClient(notebook, timeout=60, record_timing=False).execute(
        cwd=str(ROOT),
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )
    return perf_counter() - started


def main():
    notebook = build_notebook()
    elapsed = execute_notebook(notebook)
    nbf.validate(notebook)
    nbf.write(notebook, NOTEBOOK)
    size = NOTEBOOK.stat().st_size
    assert size <= 4_500_000, f"Notebook exceeds 4.5 MB ({size:,} bytes)"
    print(f"Built and executed {NOTEBOOK.name} in {elapsed:.2f} s ({size:,} bytes).")


if __name__ == "__main__":
    main()
