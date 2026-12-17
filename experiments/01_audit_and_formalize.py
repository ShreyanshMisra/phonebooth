"""Run from the project root. Never substitute synthetic data for absent raw tables."""

import json
from pathlib import Path

import numpy as np
import yaml
from phonebooth import io, panel
from phonebooth.alignment import alignment
from phonebooth.validation import compare, partial
from scipy.stats import mannwhitneyu


def selection(d, signals):
    result = {}
    for s in signals:
        low = d.loc[d.reg_n < 20, s].dropna()
        high = d.loc[d.reg_n >= 20, s].dropna()
        entry = {"n": [len(low), len(high)], "medians": [low.median(), high.median()]}
        if len(low) and len(high):
            u, p = mannwhitneyu(low, high, alternative="two-sided")
            entry.update(U=u, p=p)
        result[s] = entry
    return result


def audit(d, cfg, drills, context):
    d = d.reset_index()
    summary = {
        "n": len(d),
        "selection": selection(d, cfg["signals"][:2]),
        "partial": {},
        "cv": {},
    }
    for target, mask in [
        ("eb_blk_pr", d.reg_n >= 20),
        ("reg_blk_pr", d.reg_n >= 100),
        ("rk_blk_pr", d.rk_n >= 40),
    ]:
        sub = d.loc[mask]
        if target != "rk_blk_pr":
            summary["partial"][target] = {
                drill: partial(sub, "drill_" + drill, target, cfg["base"])
                for drill in drills
            }
        summary["cv"][target] = {}
        for label, ctrls in [
            ("base", cfg["base"]),
            ("mega_force", cfg["mega"] + ["pb_force_raw_a_dtz"]),
        ]:
            summary["cv"][target][label] = {
                s: compare(sub, ctrls, s, target, cfg, True) for s in cfg["signals"]
            }
        if context and target == "reg_blk_pr":
            controls = [c for c in context if sub[c].nunique() > 1]
            summary["alignment"] = {
                "controls": controls,
                "matched_players": int((sub.matched_snaps > 0).sum()),
                "lateral_only": compare(
                    sub, cfg["base"] + ["lateral"], cfg["signals"][0], target, cfg
                )
                if "lateral" in controls
                else None,
                "adjusted": compare(
                    sub, cfg["base"] + controls, cfg["signals"][0], target, cfg
                ),
            }
    return summary


def native(v):
    if isinstance(v, dict):
        return {str(k): native(item) for k, item in v.items()}
    if isinstance(v, (list, tuple)):
        return [native(x) for x in v]
    if isinstance(v, np.generic):
        return native(v.item())
    if isinstance(v, float) and not np.isfinite(v):
        return None
    return v


def run(root, cfg):
    raw = root / "data/raw"
    metrics = {"config": cfg, "rows": io.verify(raw)}
    db = io.connect(raw)
    for table, mapping in cfg.get("columns", {}).items():
        if table not in io.TABLES:
            raise ValueError(table)
        rename = ", ".join(
            f'"{source}" AS "{dest}"' for dest, source in mapping.items()
        )
        db.read_parquet(str(raw / f"{table}.parquet")).project(
            f"* RENAME ({rename})"
        ).create_view(table, replace=True)
    io.clean_snaps(db, require_pass_result=False)
    metrics["clean_snaps"] = (
        db.sql(
            "select count(*) as n,sum(blocked) as k,count(distinct nfl_id) as players from snaps"
        )
        .df()
        .iloc[0]
        .to_dict()
    )
    people, tracks, reps, drills, attendance = panel.inputs(db, cfg)
    metrics.update(drills=drills, attendance=attendance, reps=len(reps))
    context, metrics["coverage"] = alignment(db)
    metrics["cohorts"] = {}
    metrics["dl_optouts"] = panel.optouts(
        people[people.combine_position == "DL"], tracks, cfg
    )
    groups = {
        "dt": people.nfl_position.isin(["DT", "NT"]),
        "edge": people.nfl_position.isin(["DE", "OLB"]),
    }
    for cutoff in [280, 285]:
        groups[f"dl_{cutoff}"] = (people.combine_position == "DL") & (
            people.combine_weight >= cutoff
        )
    for name, mask in groups.items():
        print("Evaluating", name, int(mask.sum()), flush=True)
        players = people.loc[mask]
        if name.startswith("dl_"):
            players = players.drop(columns="nfl_position")
        d = panel.standardize(players, reps, drills, cfg["phone"])
        d = d.join(panel.outcomes(db, players, cfg["prior_snaps"]))
        controls = []
        if name == "dt":
            d = d.join(context)
            controls = context.columns.drop("matched_snaps").tolist()
            master = d.reset_index()
        result = audit(d, cfg, drills, controls)
        result["exposure_counts"] = {
            "reg20": int((d.reg_n >= 20).sum()),
            "reg100": int((d.reg_n >= 100).sum()),
            "rookie40": int((d.rk_n >= 40).sum()),
        }
        result["optouts"] = panel.optouts(players, tracks, cfg)
        metrics["cohorts"][name] = result
    db.close()
    metrics = native(metrics)
    for folder in ["metrics", "tables"]:
        (root / "artifacts" / folder).mkdir(exist_ok=True, parents=True)
    master.to_parquet(root / "artifacts/tables/dt_master_panel.parquet", index=False)
    (root / "artifacts/metrics/01_formalization.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n"
    )
    return metrics


if __name__ == "__main__":
    run(Path.cwd(), yaml.safe_load(Path("configs/experiment.yaml").read_text()))
