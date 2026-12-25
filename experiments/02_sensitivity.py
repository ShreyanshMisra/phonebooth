"""Fixed penalty grid and missing-drill sensitivity. No tuning on held-out scores."""

import json
from pathlib import Path

import pandas as pd
import yaml
from phonebooth.validation import compare, partial

config = yaml.safe_load(Path("configs/experiment.yaml").read_text())
d = pd.read_parquet("artifacts/tables/dt_master_panel.parquet")
results = {}
for target, mask in [("eb_blk_pr", d.reg_n >= 20), ("reg_blk_pr", d.reg_n >= 100)]:
    sub = d.loc[mask].copy()
    # Descriptive sensitivity only. No missing signal is filled in prediction experiments.
    correlations = {}
    for drill in config["drills"]:
        col = "drill_" + drill
        sub[col] = sub[col].fillna(sub[col].median())
        correlations[drill] = partial(sub, col, target, config["base"])
    grid = {}
    for penalty in [1, 10, 100, 1000]:
        grid[penalty] = {}
        for name, controls in [
            ("base", config["base"]),
            ("mega_force", config["mega"] + ["pb_force_raw_a_dtz"]),
            ("intercept", []),
        ]:
            grid[penalty][name] = compare(
                sub, controls, "pb_p95_an_dtz", target, {**config, "l2": penalty}
            )
    results[target] = {"median_filled_partial": correlations, "penalty": grid}
Path("artifacts/metrics/02_sensitivity.json").write_text(
    json.dumps(results, allow_nan=False, indent=2) + "\n"
)
