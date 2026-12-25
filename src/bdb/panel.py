"""Separate pre-draft predictors from outcome construction."""

import numpy as np
import pandas as pd

from .kinematics import repetitions


def inputs(db, cfg):
    players = db.table("players").df()
    results = db.table("combine_results").df()
    merged = players.merge(
        results, on="nfl_id", validate="1:1", suffixes=("_player", "")
    )
    aliases = {
        "weight": ["combine_weight"],
        "pick": ["draft_pick", "overall_pick", "draft_overall", "draft_overall_pick"],
        "forty": ["forty_yard_dash", "forty_time"],
        "ngs_ath": ["ngs_athleticism_score", "athleticism_score"],
        "ngs_final": ["ngs_final_score", "final_score"],
        "ngs_prod": [
            "ngs_college_production_score",
            "ngs_production_score",
            "production_score",
        ],
        "height": ["combine_height"],
        "vertical_jump": ["vertical"],
        "bench_press": ["bench_reps"],
        "hand_size": ["hand_length"],
    }
    required = [
        "draft_year",
        "nfl_position",
        "combine_position",
        "combine_weight",
        *cfg["mega"],
    ]
    for name in required:
        if name in merged:
            continue
        for source in aliases.get(name, []):
            if source in merged:
                merged[name] = merged[source]
                break
    missing = set(required) - set(merged)
    if missing:
        raise ValueError(
            f"Configure missing columns {missing}. Available: {merged.columns.tolist()}"
        )
    people = merged[["nfl_id", *required]].copy()
    # Seconds. Legacy fixtures predate the split field.
    people["ten_yd_split"] = merged.get("ten_yd_split", np.nan)
    people["weight"] = people.combine_weight
    for c in people.columns.difference(["combine_position", "nfl_position", "nfl_id"]):
        people[c] = pd.to_numeric(people[c], errors="coerce")
    people = people.loc[people.draft_year.isin(cfg["years"])].set_index("nfl_id")
    db.register("eligible_ids", people.reset_index()[["nfl_id"]])
    columns = db.table("combine_tracking").columns
    frame = "frame_id" if "frame_id" in columns else "epoch_ms(time)//100 as frame_id"
    skill = "and drill_type='SKILL_DRILLS_DL'" if "drill_type" in columns else ""
    tracks = db.sql(f"""select nfl_id, event_id, drill_name, {frame}, x,y,s,a
        from combine_tracking semi join eligible_ids using(nfl_id)
        where entity_type='PLAYER' {skill}""").df()
    # Use the six most attended DL events unless explicitly configured.
    dl = people.index[people.combine_position == "DL"]
    counts = (
        tracks[tracks.nfl_id.isin(dl)]
        .groupby("drill_name")
        .nfl_id.nunique()
        .sort_values(ascending=False)
    )
    drills = cfg.get("drills", counts.head(6).index.tolist())
    if len(drills) != 6 or not set(cfg["phone"]) <= set(drills):
        raise ValueError(
            f"Specify six DL drills in config. Attendance: {counts.to_dict()}"
        )
    tracks = tracks[tracks.drill_name.isin(drills)]
    reps = repetitions(tracks, people.weight)
    return people, tracks, reps, drills, counts.to_dict()


def standardize(people, reps, drills, phone):
    r = reps[reps.nfl_id.isin(people.index)].drop(columns="event_id")
    r = r.groupby(["nfl_id", "drill_name"]).mean().reset_index()
    r = r.join(people.draft_year, on="nfl_id")
    cols = r.columns.difference(["nfl_id", "drill_name", "draft_year"])
    groups = r.groupby(["draft_year", "drill_name"])[cols.tolist()]
    z = (r[cols] - groups.transform("mean")) / groups.transform("std").replace(
        0, np.nan
    )
    z = z.rename(
        columns={"force_an_N": "force_an", "force_raw_a_N": "force_raw_a"}
    ).add_suffix("_dtz")
    z = z.join(r[["nfl_id", "drill_name"]])
    out = people.copy()
    for prefix, subset in [("", drills), ("pb_", phone)]:
        g = z[z.drill_name.isin(subset)].drop(columns="drill_name").groupby("nfl_id")
        out = out.join(g.mean().add_prefix(prefix))
        out[prefix + "drill_count"] = g.size().reindex(out.index, fill_value=0)
    return out.join(
        z.pivot(index="nfl_id", columns="drill_name", values="p95_an_dtz")
        .reindex(columns=drills)
        .add_prefix("drill_")
    )


def outcomes(db, people, prior):
    db.register("classes", people.draft_year.reset_index())
    totals = (
        db.sql("""select nfl_id,count(*) reg_n,sum(blocked) reg_k,
      count(*) filter(where reg_year=draft_year) rk_n,
      sum(blocked) filter(where reg_year=draft_year) rk_k
      from snaps join classes using(nfl_id) group by nfl_id""")
        .df()
        .set_index("nfl_id")
    )
    t = totals.reindex(people.index).fillna(0).astype(int)
    for prefix in ["reg", "rk"]:
        t[prefix + "_blk_pr"] = t[prefix + "_k"] / t[prefix + "_n"].replace(0, np.nan)
    eligible = t.reg_n >= 20
    t["eb_blk_pr"] = (
        t.reg_k + prior * t.reg_k[eligible].sum() / max(1, t.reg_n[eligible].sum())
    ) / (t.reg_n + prior)
    return t


def optouts(people, tracks, cfg):
    table = {}
    for y in cfg["years"]:
        d = people[people.draft_year == y]
        row = {}
        for name in ["three_cone", "short_shuttle", *cfg["phone"]]:
            present = (
                d[name].notna()
                if name in d
                else d.index.isin(tracks.loc[tracks.drill_name == name, "nfl_id"])
            )
            missing = int(len(d) - present.sum())
            row[name] = {
                "missing": missing,
                "n": len(d),
                "rate": missing / len(d) if len(d) else None,
            }
        table[y] = row
    return table
