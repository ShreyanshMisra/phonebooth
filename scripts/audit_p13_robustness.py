"""P1.3 robustness diagnostics persisted to artifacts/metrics/p13_robustness.json."""

import json
import runpy
from pathlib import Path

import numpy as np
import pandas as pd
from phonebooth.discovery import AN, BASE, PB
from phonebooth.kinematics import YD, frames
from phonebooth.reconciliation import DL, HEAVY, forecasts, r2, rho, score, skill

OUT = Path("artifacts/metrics/p13_robustness.json")


def main():
    e = runpy.run_path("experiments/10_draft2_reconciliation.py")
    _, d, _, t, f, *_ = e["canonical"]()

    # 1. Apples-to-apples Year-1 rookie benchmark across 2023-2025
    rook = (
        f.join(d.draft_year, on="nfl_id")
        .query("reg_year == draft_year")
        .groupby("nfl_id")
        .blocked.agg(n="size", k="sum")
    )
    dr = d.drop(columns=["n", "k"]).join(rook, how="inner")
    dr["realized_blk_pr"] = dr["k"] / dr["n"]

    rookie_summary = {}
    for cut in (20, 40, 100):
        g = dr[dr.n >= cut].copy()
        p_mean = forecasts(g, [])[0]
        p_ctrl = forecasts(g, BASE)[0]
        p_pb = forecasts(g, [AN])[0]
        p_heavy = forecasts(g, [HEAVY])[0]
        p_dl = forecasts(g, [DL])[0]
        sc_mean = score(g, p_mean, p_mean, [])
        sc_ctrl = score(g, p_ctrl, p_mean, BASE)
        sc_pb = score(g, p_pb, p_mean, [AN])
        sc_heavy = score(g, p_heavy, p_mean, [HEAVY])
        sc_dl = score(g, p_dl, p_mean, [DL])
        sk_pb = skill(g, p_pb, p_ctrl)
        sk_heavy = skill(g, p_heavy, p_ctrl)
        rookie_summary[str(cut)] = {
            "players": int(len(g)),
            "snaps": int(g.n.sum()),
            "pressures": int(g.k.sum()),
            "class_rates": {
                str(int(y)): round(float(gy.k.sum() / gy.n.sum()), 4)
                for y, gy in g.groupby("draft_year")
            },
            "r2_mean": round(float(r2(g, p_mean)), 3),
            "r2_controls": round(float(r2(g, p_ctrl)), 3),
            "r2_pb_alone": round(float(r2(g, p_pb)), 3),
            "r2_heavy_pb_alone": round(float(r2(g, p_heavy)), 3),
            "r2_dl_pb_alone": round(float(r2(g, p_dl)), 3),
            "nll_mean": round(float(sc_mean["nll"]), 5),
            "nll_controls": round(float(sc_ctrl["nll"]), 5),
            "nll_pb_alone": round(float(sc_pb["nll"]), 5),
            "nll_heavy_pb_alone": round(float(sc_heavy["nll"]), 5),
            "nll_dl_pb_alone": round(float(sc_dl["nll"]), 5),
            "delta_vs_controls_pb": round(float(sk_pb["delta"]), 3),
            "delta_vs_controls_heavy_pb": round(float(sk_heavy["delta"]), 3),
            "brier_skill_pb": round(float(sc_pb["brier_skill"]), 4),
            "brier_skill_heavy_pb": round(float(sc_heavy["brier_skill"]), 4),
            "rho_pb": round(float(sc_pb["rho"]), 4) if sc_pb["rho"] is not None else None,
            "rho_heavy_pb": round(float(sc_heavy["rho"]), 4) if sc_heavy["rho"] is not None else None,
            "fold_rho_pb": {
                str(int(y)): round(float(rho(gy[AN], gy.realized_blk_pr)), 3)
                for y, gy in g.groupby("draft_year")
            },
            "fold_rho_heavy_pb": {
                str(int(y)): round(float(rho(gy[HEAVY], gy.realized_blk_pr)), 3)
                for y, gy in g.groupby("draft_year")
            },
        }

    # Year-1 2025 rookie-aligned n=17 cohort (>=20 snaps)
    r25 = dr[(dr.draft_year == 2025) & (dr.n >= 20)].copy()
    rookie_2025_ge20 = {
        "players": int(len(r25)),
        "snaps": int(r25.n.sum()),
        "pressures": int(r25.k.sum()),
        "rate": round(float(r25.k.sum() / r25.n.sum()), 4),
        "rho_tackle_pb": round(float(rho(r25[AN], r25.realized_blk_pr)), 4),
        "rho_heavy_pb": round(float(rho(r25[HEAVY], r25.realized_blk_pr)), 4),
        "rho_all_dl_pb": round(float(rho(r25[DL], r25.realized_blk_pr)), 4),
        "rho_gm_loco": round(float(rho(r25["pb_500"], r25.realized_blk_pr)), 4),
        "rho_gm_prior": round(float(rho(r25["chronological_pb_500"], r25.realized_blk_pr)), 4),
    }

    # 2. Sustained multi-frame turning estimators vs. p95
    rows = []
    for (i, drill, _event), rep in t[
        t.drill_name.isin(PB) & t.nfl_id.isin(d.index)
    ].groupby(["nfl_id", "drill_name", "event_id"]):
        rep = rep.sort_values("frame_id")
        fr = frames(rep[["x", "y"]].to_numpy(float))
        idx = fr.index.to_numpy()
        a = np.abs(fr.a_n.to_numpy()) * YD
        trim_mask = idx < len(rep) - 10
        at = a[trim_mask] if trim_mask.sum() >= 5 else a
        full_a = pd.Series(np.nan, index=np.arange(len(rep)))
        full_a.loc[idx] = a
        rec = {"nfl_id": i, "drill": drill, "duration": (len(rep) - 1) / 10}
        rec["p95"] = float(np.quantile(a, 0.95))
        rec["p925"] = float(np.quantile(a, 0.925))
        n_top10 = max(1, int(np.ceil(len(at) * 0.10)))
        rec["trim_top10"] = float(np.sort(at)[-n_top10:].mean())
        for w in (4, 5, 6, 8):
            val = full_a.rolling(w, min_periods=w).mean().max()
            rec[f"roll_{w * 100}ms"] = float(val if pd.notna(val) else np.nanmean(a))
        rows.append(rec)

    sub = pd.DataFrame(rows)
    sub["year"] = sub.nfl_id.map(d.draft_year)

    def eval_estimator(col):
        g = sub.groupby(["nfl_id", "year", "drill"], as_index=False)[col].mean()
        peer = g.groupby(["year", "drill"])[col]
        sc = (g[col] - peer.transform("mean")) / peer.transform("std")
        h = d[d.n >= 100].assign(signal=sc.groupby(g.nfl_id).mean())
        return round(float(r2(h, forecasts(h, ["signal"])[0])), 3)

    estimators = {
        k: eval_estimator(k)
        for k in (
            "p95",
            "p925",
            "trim_top10",
            "roll_400ms",
            "roll_500ms",
            "roll_600ms",
            "roll_800ms",
        )
    }

    # 3. 2025 fold diagnostics + 1-drill Empirical Bayes shrinkage from verified reconciliation
    src = json.loads(Path("artifacts/metrics/17_draft3_reconciliation.json").read_text())
    m100 = src["benchmarks"]["100"]["models"]
    diag_2025 = {
        "bayes_r2": round(float(m100["bayes"]["folds"]["2025"]["r2"]), 3),
        "bayes_rho": round(float(m100["bayes"]["folds"]["2025"]["rho"]), 3),
        "pb_rho": round(float(m100["pb"]["folds"]["2025"]["rho"]), 3),
        "observed_rate": round(float(m100["bayes"]["folds"]["2025"]["observed"]), 4),
        "training_rate": round(
            float(m100["bayes"]["folds"]["2025"]["training_rate"]), 4
        ),
        "rookie_hr": round(
            float(src["survival"]["rookie_years"]["2025"]["strict"]["hr"]), 2
        ),
        "rookie_40_rho": round(
            float(rookie_summary["40"]["fold_rho_pb"]["2025"]), 3
        ),
        "prior_gm_rho": round(
            float(src["gm"]["chronological"]["2025"]["rankings"]["pb_500"]["rho"]), 2
        ),
    }

    df = pd.DataFrame(src["players"])
    df["eb_dlz"] = df["pb_p95_an_dlz"] * np.where(
        df["pb_drill_count"] == 1, 1.0 / np.sqrt(2.0), 1.0
    )
    two_drill = df[df["pb_drill_count"] == 2].sort_values("movement_rank")
    eb_sorted = df.sort_values("eb_dlz", ascending=False).reset_index(drop=True)
    page_row = eb_sorted[eb_sorted["display_name"] == "Payton Page"].iloc[0]
    page_eb_rank = int(eb_sorted.index[eb_sorted["display_name"] == "Payton Page"][0]) + 1

    # 4. Four-Bag Agility 2023 vs 2024 vs 2025 duration/offset/distance audit
    fb_audit_rows = []
    for (i, _event), rep in t[
        (t.drill_name == "FOUR_BAG_AGILITY_DRILL") & t.nfl_id.isin(d.index)
    ].groupby(["nfl_id", "event_id"]):
        rep = rep.sort_values("frame_id")
        xy = rep[["x", "y"]].to_numpy(float)
        fr = frames(xy)
        idx = fr.index.to_numpy()
        total_path_yd = float(np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1])).sum())
        active_xy = xy[idx[0] : idx[-1] + 1]
        active_path_yd = float(
            np.hypot(np.diff(active_xy[:, 0]), np.diff(active_xy[:, 1])).sum()
        )
        fb_audit_rows.append(
            {
                "year": int(d.at[i, "draft_year"]),
                "total_frames": int(len(rep)),
                "duration_s": (len(rep) - 1) / 10.0,
                "retained_frames": int(len(idx)),
                "offset_s": idx[0] / 10.0,
                "active_span_s": (idx[-1] - idx[0]) / 10.0,
                "total_path_yd": total_path_yd,
                "total_path_m": total_path_yd * YD,
                "active_path_m": active_path_yd * YD,
            }
        )
    fb_audit_df = pd.DataFrame(fb_audit_rows)
    four_bag_duration_audit = {
        str(int(yr)): {
            "reps": int(len(gy)),
            "median_total_frames": round(float(gy.total_frames.median()), 1),
            "median_duration_s": round(float(gy.duration_s.median()), 2),
            "median_retained_frames": round(float(gy.retained_frames.median()), 1),
            "median_offset_s": round(float(gy.offset_s.median()), 2),
            "median_active_span_s": round(float(gy.active_span_s.median()), 2),
            "median_total_path_yd": round(float(gy.total_path_yd.median()), 2),
            "median_total_path_m": round(float(gy.total_path_m.median()), 2),
            "median_active_path_m": round(float(gy.active_path_m.median()), 2),
        }
        for yr, gy in fb_audit_df.groupby("year")
    }

    # 5. False-positive & contrast audit (Tafuna, Farmer, Lovett, Randolph + Sweat, Dexter, Adebawore, Murphy, Robinson)
    tp_path = Path("artifacts/metrics/trench_pitch.json")
    tp_players = (
        json.loads(tp_path.read_text())["pocket_collapse"]["players"]
        if tp_path.is_file()
        else {}
    )
    audit_names = [
        "Junior Tafuna",
        "Joshua Farmer",
        "Fabien Lovett",
        "Keith Randolph",
        "T'Vondre Sweat",
        "Gervon Dexter",
        "Adetomiwa Adebawore",
        "Byron Murphy II",
        "Darius Robinson",
    ]
    false_positive_audit = {}
    for name in audit_names:
        match = df[df["display_name"] == name]
        if len(match) == 0:
            continue
        r = match.iloc[0]
        pid_str = str(int(r["nfl_id"]))
        tp_rec = tp_players.get(pid_str, {})

        def _val(v, nd=4):
            return None if pd.isna(v) else round(float(v), nd)

        def _ival(v):
            return None if pd.isna(v) else int(v)

        false_positive_audit[name] = {
            "nfl_id": int(r["nfl_id"]),
            "draft_year": int(r["draft_year"]),
            "draft_round": _ival(r["draft_round"]),
            "draft_overall_pick": _ival(r["draft_overall_pick"]),
            "weight": _val(r["weight"], 1),
            "arm_length": _val(r["arm_length"], 3),
            "forty": _val(r["forty"], 2),
            "ngs_ath": _val(r["ngs_ath"], 1),
            "ngs_prod": _val(r["ngs_prod"], 1),
            "pb_p95_an_dtz": _val(r["pb_p95_an_dtz"], 4),
            "pb_p95_an_heavyz": _val(r["pb_p95_an_heavyz"], 4),
            "heavy_movement_pct": _val(r["heavy_movement_pct"], 1),
            "pb_force_an_N": _val(r["pb_force_an_N"], 1),
            "clean_interior_snaps": int(r["clean_interior_snaps"]),
            "clean_interior_blk_pressures": int(r["clean_interior_blk_pressures"]),
            "realized_blk_pr": _val(r["realized_blk_pr"], 4),
            "nfl_an_p95_mps2": tp_rec.get("an_p95_mps2"),
            "nfl_an_p95_20_mps2": tp_rec.get("an_p95_20_mps2"),
            "nfl_corridor_pen_25_m": tp_rec.get("corridor_pen_25_m"),
            "nfl_pocket_close_25_m": tp_rec.get("pocket_close_25_m"),
            "nfl_pen_25_m": tp_rec.get("pen_25_m"),
        }

    report = {
        "rookie_apples_to_apples": rookie_summary,
        "rookie_2025_ge20": rookie_2025_ge20,
        "sustained_turning_estimators_r2": estimators,
        "diagnostics_2025": diag_2025,
        "four_bag_duration_audit": four_bag_duration_audit,
        "false_positive_audit": false_positive_audit,
        "single_drill_shrinkage": {
            "complete_two_drill_count": int(len(two_drill)),
            "total_tackle_count": int(len(df)),
            "shrinkage_factor": round(float(1.0 / np.sqrt(2.0)), 4),
            "single_drill_player": "Payton Page",
            "payton_page_raw_rank": int(page_row["movement_rank"]),
            "payton_page_eb_rank": page_eb_rank,
            "payton_page_fb_p95_mps2": round(float(page_row["fb_p95_an_mps2"]), 3),
            "complete_two_drill_top5": [
                {
                    "rank": idx + 1,
                    "display_name": str(r["display_name"]),
                    "draft_year": int(r["draft_year"]),
                    "pb_movement_pct": round(float(r["pb_movement_pct"]), 1),
                    "pb_force_an_N": int(round(float(r["pb_force_an_N"]))),
                }
                for idx, (_, r) in enumerate(two_drill.head(5).iterrows())
            ],
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Wrote {OUT} ({OUT.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
