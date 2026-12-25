"""Run from project root. No historical output is overwritten."""

import hashlib
import json
import runpy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from phonebooth import io, kinematics, panel
from phonebooth.discovery import AN, BASE, DRILLS, PB, dt, geometry, setup
from phonebooth.enrichment import attach
from phonebooth.incidence import survival
from phonebooth.models.nested import benchmark
from phonebooth.reconciliation import (
    DL,
    HEAVY,
    PHYSICAL,
    evaluate,
    forecasts,
    r2,
    rho,
    rookie_audit,
    strategies,
)
from phonebooth.timing import KEY, timeline
from scipy.signal import butter

OUT = Path("artifacts/metrics/10_draft2_reconciliation.json")


def load(prefix):
    return json.loads(next(OUT.parent.glob(prefix + "*.json")).read_text())


def clean(v):
    if isinstance(v, dict):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [clean(x) for x in v]
    if isinstance(v, np.generic):
        return clean(v.item())
    return None if pd.isna(v) else v


def canonical(board=None):
    db, p, t, reps = setup()
    db.execute("set threads=1")
    io.clean_snaps(db)
    names = db.table("players").df().set_index("nfl_id")
    dl = panel.standardize(p[p.combine_position == "DL"], reps, DRILLS, PB)
    heavy = panel.standardize(
        p[(p.combine_position == "DL") & (p.weight >= 280)], reps, DRILLS, PB
    )
    d = panel.standardize(dt(p), reps, DRILLS, PB).join(
        names[["display_name", "draft_round", "college_name"]]
    )
    d["draft_round"] = pd.to_numeric(d.draft_round, errors="coerce")
    d[DL] = dl[AN]
    d[HEAVY] = heavy[AN].reindex(d.index)
    heavy_fallback = int(d[HEAVY].isna().sum())
    if heavy_fallback > 0:
        print(
            f"Heavy-DL (<280 lb) fallback to all-DL z-score for {heavy_fallback} tackles",
            flush=True,
        )
        d[HEAVY] = d[HEAVY].fillna(d[DL])
    # Within-year midranks on a 0–100 endpoint scale among measurable Combine DL.
    grp = dl.groupby("draft_year")[AN]
    d["pb_movement_pct"] = 100 * (grp.rank() - 1) / (grp.transform("count") - 1)
    d["reference_n"] = grp.transform("count")
    hgrp = heavy.groupby("draft_year")[AN]
    d["heavy_movement_pct"] = (
        (100 * (hgrp.rank() - 1) / (hgrp.transform("count") - 1))
        .reindex(d.index)
        .fillna(d["pb_movement_pct"])
    )
    d["heavy_reference_n"] = (
        hgrp.transform("count").reindex(d.index).fillna(d["reference_n"]).astype(int)
    )
    d["display_name"] = d.display_name.replace({"Byron Murphy": "Byron Murphy II"})
    f = attach(db, d)
    d = d.join(f.groupby("nfl_id").blocked.agg(n="size", k="sum"))
    d[["n", "k"]] = d[["n", "k"]].fillna(0).astype(int)
    b = (
        pd.read_csv("artifacts/tables/predraft_gm_board.csv")
        .set_index("nfl_id")
        .loc[d.index]
    )
    assert (b.realized_interior_snaps == d.n).all() and (
        b.realized_blocked_pressures == d.k
    ).all()
    assert (b.draft_year == d.draft_year).all()
    if board is not None:
        import pandas as _pd

        fresh = _pd.DataFrame(board).set_index("nfl_id")
        assert fresh.index.is_unique and set(fresh.index) == set(d.index)
        for col in fresh:
            b[col] = fresh[col]
    d = d.join(
        b[
            [
                "pb_500",
                "predictive_p05",
                "predictive_p95",
                "combine_only_500",
                "chronological_pb_500",
                "chronological_combine_only_500",
                "epa_per_pressure",
            ]
        ]
    )
    repeats = {}
    for tag, drill in zip(["fb", "bc"], PB, strict=True):
        rr = reps[reps.drill_name == drill].groupby("nfl_id").p95_an
        d[tag + "_p95_an_mps2"] = rr.mean()
        d[tag + "_rep_count"] = rr.size().reindex(d.index, fill_value=0)
        counts = rr.size()
        repeats[tag] = {
            "players": len(counts),
            "events": counts.sum(),
            "repeated": (counts > 1).sum(),
            "names": names.loc[counts[counts > 1].index].display_name.tolist(),
        }
    d["pb_phys_an_mps2"] = d[["bc_p95_an_mps2", "fb_p95_an_mps2"]].mean(axis=1)
    d["pb_force_an_N"] = d.weight * kinematics.LB * d.pb_phys_an_mps2
    np.testing.assert_allclose(d.pb_force_an_N, b.pb_force_an_N)
    d["realized_blk_pr"] = d.k / d.n.replace(0, np.nan)
    d["missing_either"] = d.three_cone.isna() | d.short_shuttle.isna()
    d["missing_both"] = d.three_cone.isna() & d.short_shuttle.isna()
    d["movement_rank"] = (
        d.sort_values(["pb_movement_pct", DL], ascending=False)
        .reset_index()
        .set_index("nfl_id")
        .assign(rank=np.arange(1, len(d) + 1))["rank"]
    )
    seasonal = f.groupby(["nfl_id", "reg_year"]).blocked.agg(n="size", k="sum")
    fields = [
        "display_name",
        "draft_year",
        "nfl_position",
        "draft_round",
        "college_name",
        "pick",
        "weight",
        "forty",
        "arm_length",
        "ten_yd_split",
        "broad_jump",
        "vertical_jump",
        "three_cone",
        "short_shuttle",
        "ngs_ath",
        "ngs_prod",
        "ngs_final",
        "missing_either",
        "missing_both",
        AN,
        DL,
        HEAVY,
        "pb_movement_pct",
        "reference_n",
        "heavy_movement_pct",
        "heavy_reference_n",
        "movement_rank",
        "pb_phys_an_mps2",
        "pb_force_an_N",
        "pb_drill_count",
        "bc_rep_count",
        "fb_rep_count",
        "bc_p95_an_mps2",
        "fb_p95_an_mps2",
        "pb_500",
        "predictive_p05",
        "predictive_p95",
        "combine_only_500",
        "chronological_pb_500",
        "chronological_combine_only_500",
        "realized_blk_pr",
        "k",
        "n",
    ]
    players = (
        d[fields]
        .rename(
            columns={
                "k": "clean_interior_blk_pressures",
                "n": "clean_interior_snaps",
                "pick": "draft_overall_pick",
            }
        )
        .reset_index()
        .to_dict("records")
    )
    for row in players:
        i = row["nfl_id"]
        row["seasons"] = (
            seasonal.loc[i].to_dict("index") if i in seasonal.index.levels[0] else {}
        )
    return db, d, dl, t, f, players, repeats


def movement(d, t):
    sub = t[t.nfl_id.isin(d.index) & t.drill_name.isin(PB)]
    items = []
    for (i, drill, event), rep in sub.groupby(["nfl_id", "drill_name", "event_id"]):
        rep = rep.sort_values("frame_id")
        item = dict(
            nfl_id=i,
            year=d.at[i, "draft_year"],
            drill=drill,
            seconds=(len(rep) - 1) / 10,
            **geometry(rep),
        )
        for freq in [2, 2.5, 3]:
            fr = kinematics.frames(
                rep[["x", "y"]], sos=butter(2, freq, fs=10, output="sos")
            )
            item[str(freq)] = fr.a_n.abs().quantile(0.95) * kinematics.YD
        items.append(item)
    g = pd.DataFrame(items)
    physical = (
        g.groupby(["nfl_id", "drill"])[["2", "2.5", "3"]].mean().groupby(level=0).mean()
    )
    np.testing.assert_allclose(
        physical["2.5"], d.loc[physical.index, "pb_phys_an_mps2"]
    )
    return {
        "geometry": g.groupby(["year", "drill"])
        .median()
        .drop(columns="nfl_id")
        .reset_index()
        .to_dict("records"),
        "cutoff_rho": {c: rho(physical[c], physical["2.5"]) for c in ["2", "3"]},
    }


def sensitivity(d, dl, f, db):
    sub = f[f.unblocked_pressure != "TRUE"]
    counts = sub.groupby("nfl_id").blocked.agg(n="size", k="sum")
    g = d.drop(columns=["n", "k"]).join(counts).query("n>=100")
    heavy = (
        db.sql(
            "select nfl_id,count(*) n,sum(blocked) k from snaps where lined_up_position='INTERIOR_LINE' group by 1"
        )
        .df()
        .set_index("nfl_id")
    )
    h = dl.join(heavy).query("weight>=280 and n>=100").dropna(subset=[AN])
    pair = d.query("n>=100").dropna(subset=["three_cone", "short_shuttle"])
    paired = {
        key: r2(pair, forecasts(pair, cols)[0])
        for key, cols in {
            "timed": ["three_cone", "short_shuttle"],
            "pb": [AN],
            "both": ["three_cone", "short_shuttle", AN],
        }.items()
    }
    return {
        "unblocked": {
            "removed": len(f) - len(sub),
            "snaps": len(sub),
            "k": sub.blocked.sum(),
            "players": len(g),
            "pb_r2": r2(g, forecasts(g, [AN])[0]),
        },
        "heavy": benchmark(h, BASE, {"pb": [AN]}),
        "paired": {"players": len(pair), "snaps": pair.n.sum(), "r2": paired},
        "availability": d[
            [
                *PHYSICAL,
                "forty",
                "three_cone",
                "short_shuttle",
                "ngs_ath",
                "ngs_prod",
                "pick",
            ]
        ]
        .count()
        .to_dict(),
    }


def context(db, d, f):
    a, diag = timeline(db, d)
    s = a.merge(
        f[
            KEY
            + [
                "time_to_throw",
                "number_of_pass_rushers",
                "is_play_action",
                "is_rpo",
                "is_screen_pass",
            ]
        ],
        on=KEY,
        validate="1:1",
    )
    ext = runpy.run_path("experiments/07_nflverse_context.py")
    from phonebooth.models.survival import hazard

    tim = survival(s, ext["hazard"], hazard)
    tim.update(
        clocks=diag, throw_mean=f.time_to_throw.mean(), throw_n=f.time_to_throw.count()
    )
    assert f.nflverse_game_id.notna().all() and f.ftn_play_id.notna().all()
    # Earliest qualifying short pressure by either featured rusher.
    cand = s[
        s.display_name.isin(["Byron Murphy II", "T'Vondre Sweat"])
        & (s.blocked == 1)
        & (s.ttp <= 2.5)
        & (s.ttp <= s.stop)
        & (s.number_of_pass_rushers >= 5)
    ].sort_values(["ttp", *KEY])
    case = (
        cand.head(1)
        .merge(
            f[
                KEY
                + [
                    "possession_team",
                    "quarter",
                    "game_clock",
                    "team_abbr",
                    "play_description",
                    "lined_up_position",
                    "yards_gained",
                    "nflverse_game_id",
                ]
            ],
            on=KEY,
        )
        .iloc[0]
    )
    play = case[
        KEY
        + [
            "display_name",
            "possession_team",
            "quarter",
            "game_clock",
            "team_abbr",
            "play_description",
            "lined_up_position",
            "yards_gained",
            "number_of_pass_rushers",
            "ttp",
            "stop",
            "pass_result",
            "nflverse_game_id",
        ]
    ].to_dict()
    play["game_clock"] = str(play["game_clock"])[:5]
    play["tracked_frames"] = db.execute(
        "select count(*) from tracked where game_id=? and play_id=? and nfl_id=?",
        [int(case[c]) for c in KEY],
    ).fetchall()[0][0]
    gm = runpy.run_path("experiments/09_gm_decision_engine.py")
    ns = gm["plays"](f, db, d)

    def value(x, y=None):
        return gm["value"](gm["collapse"](x, y))

    v = value(ns)
    v["folds"] = {}
    chrono = {}
    for year, g in d.groupby("draft_year"):
        e = value(ns, year)["epa"]["adjusted_prevented"]
        np.testing.assert_allclose(e, g.epa_per_pressure)
        v["folds"][str(year)] = e
        if year > 2023:
            train = ns[ns.reg_year < year]
            prior = value(train)["epa"]["adjusted_prevented"]
            training = (f[f.reg_year < year].groupby("nfl_id").size() >= 20).sum()
            chrono[str(year)] = {
                "training": training,
                "through": year - 1,
                "years": 2026 - year,
                "epa": prior,
                "rankings": strategies(g.assign(epa_per_pressure=prior), True),
            }
    v["formula"] = (
        "500 × sum(pressures × training-fold adjusted EPA) / sum(opportunities)"
    )
    return (
        tim,
        play,
        {
            "valuation": v,
            "chronological": chrono,
            "all": strategies(d),
            "missing": strategies(d[d.missing_either]),
        },
    )


def checks():
    pfr = load("07")["pfr"]["tests"]["prss100"]
    adv = load("08_")
    u = load("08b")
    return {
        "pfr": {
            "rho": pfr["partial"]["rho"],
            "players": pfr["partial"]["n"],
            "snaps": pfr["exposure"],
            "r2": pfr["an"]["r2"],
            "gain_p": pfr["permutation"]["p"],
        },
        "edge": {
            c: adv[c]["models"]["pool"]["posterior"]["dt_minus_edge"]["positive"]
            for c in ["20", "100"]
        },
        "latent": {
            c: {
                "bootstrap": u[c]["bootstrap"],
                "stress": {
                    k: {
                        "omitted": z["omitted"],
                        "beta": z["beta"],
                        "mean": z["bootstrap"]["mean"],
                    }
                    for k, z in u[c]["stress"].items()
                },
            }
            for c in ["20", "100"]
        },
        "suite": {
            k: {m: v[m] for m in ["r2", "nll", "brier"]}
            for k, v in load("05")["leaderboard"].items()
        },
    }


def missing(g):
    values = {
        "three": g.three_cone.isna(),
        "shuttle": g.short_shuttle.isna(),
        "either": g.missing_either,
        "both": g.missing_both,
        "fb": g.fb_rep_count.eq(0),
        "bc": g.bc_rep_count.eq(0),
    }
    return {
        "n": len(g),
        "counts": {k: v.sum() for k, v in values.items()},
        "rates": {k: v.mean() for k, v in values.items()},
    }


def main():
    db, d, dl, t, f, players, reps = canonical()
    print("Canonical counts verified", flush=True)
    tests = sensitivity(d, dl, f, db)
    scores = {}
    for cut in [100, 20]:
        key = str(cut)
        cache = Path("data/processed") / f"draft2_bayes_{cut}.json"
        sub = d[d.n >= cut]
        token = hashlib.sha256(
            sub[["draft_year", "n", "k", *BASE, AN]].to_csv().encode()
            + b"".join(
                Path("src/bdb/models", n + ".py").read_bytes()
                for n in ["bayesian", "nested"]
            )
        ).hexdigest()
        frozen = json.loads(cache.read_text()) if cache.exists() else {}
        ref = (
            frozen.get("result")
            if frozen.get("token") == token and "--refit" not in sys.argv
            else None
        )
        if ref is None:
            from phonebooth.models.bayesian import build, model_cv
            from phonebooth.study import references

            _, ref = model_cv(build(len(sub)), sub, BASE + [AN], references(sub), 2029)
            cache.parent.mkdir(exist_ok=True, parents=True)
            cache.write_text(json.dumps({"token": token, "result": clean(ref)}))
        scores[key] = evaluate(sub, ref)
        print(
            cut,
            {k: round(v["r2"], 4) for k, v in scores[key]["models"].items()},
            flush=True,
        )
    tim, play, gm = context(db, d, f)
    funnel = {
        "dl": len(dl),
        "players": len(d),
        "dt": (d.nfl_position == "DT").sum(),
        "nt": (d.nfl_position == "NT").sum(),
        "drafted": d.pick.notna().sum(),
        "udfa": d.pick.isna().sum(),
        "recorded": (d.pb_drill_count >= 1).sum(),
        "both": (d.pb_drill_count == 2).sum(),
        "observed": (d.n > 0).sum(),
        "cut20": (d.n >= 20).sum(),
        "cut100": (d.n >= 100).sum(),
        "snaps": d.n.sum(),
        "pressures": d.k.sum(),
        "plays": len(f.drop_duplicates(KEY[:2])),
        "anchored": tim["clocks"]["anchored"],
        "non_screen": (~f.is_screen_pass).sum(),
        "unique_non_screen": gm["valuation"]["plays"],
        "pressured_plays": gm["valuation"]["pressured"],
    }
    out = clean(
        {
            "funnel": funnel,
            "players": players,
            "repeats": reps,
            "agility": {
                **{str(y): missing(g) for y, g in d.groupby("draft_year")},
                "pooled": missing(d),
            },
            "movement": movement(d, t),
            "sensitivity": tests,
            "benchmarks": scores,
            "rookie": rookie_audit(d, f.join(d.draft_year, on="nfl_id")),
            "survival": tim,
            "case": play,
            "gm": gm,
            "validation": checks(),
            "provenance": {
                "seed": 2027,
                "bootstrap": 2000,
                "inputs": {
                    str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                    for pat in [
                        "data/raw/*.parquet",
                        "data/external/*.parquet",
                        "artifacts/metrics/0*.json",
                        "artifacts/tables/predraft_gm_board.csv",
                        "configs/experiment.yaml",
                    ]
                    for p in sorted(Path().glob(pat))
                },
            },
        }
    )
    from phonebooth.verify import reconcile

    reconcile(out)
    OUT.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print("Gate A passed", funnel)


if __name__ == "__main__":
    main()
