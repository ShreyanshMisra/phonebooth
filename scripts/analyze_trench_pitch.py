"""Compute and persist verified multi-player NFL trench, alignment, contact, stunt, pocket-penetration, and showcase play artifacts."""

import json
import runpy
from pathlib import Path

import numpy as np
import pandas as pd
from phonebooth.clocks import normalize
from phonebooth.discovery import AN
from phonebooth.kinematics import YD, frames
from phonebooth.reconciliation import HEAVY
from phonebooth.timing import KEY, timeline
from scipy.stats import pearsonr, spearmanr

OUT = Path("artifacts/metrics/trench_pitch.json")


def _corr(x, y):
    mask = np.isfinite(x) & np.isfinite(y)
    xv, yv = np.asarray(x)[mask], np.asarray(y)[mask]
    n = int(len(xv))
    if n < 6 or np.std(xv) == 0 or np.std(yv) == 0:
        return {"n": n, "rho": None, "rho_p": None, "r": None, "r_p": None}
    sp = spearmanr(xv, yv)
    pr = pearsonr(xv, yv)
    return {
        "n": n,
        "rho": round(float(sp.statistic), 4),
        "rho_p": round(float(sp.pvalue), 4),
        "r": round(float(pr.statistic), 4),
        "r_p": round(float(pr.pvalue), 4),
    }


def _bucket_summary(g, min_player_snaps=10):
    pg = (
        g.dropna(subset=["an_p95"])
        .groupby("nfl_id")
        .agg(
            an=("an_p95", "median"),
            pr=("blocked", "mean"),
            pen20=("pen_20", "median"),
            pb=("pb", "first"),
            force=("force", "first"),
            n=("an_p95", "size"),
        )
    )
    pg_cut = pg[pg.n >= min_player_snaps]
    return {
        "snaps": int(len(g)),
        "pressures": int(g.blocked.sum()),
        "pressure_rate": round(float(g.blocked.mean()), 4) if len(g) else None,
        "median_an_mps2": round(float(g.an_p95.median()), 4)
        if g.an_p95.notna().any()
        else None,
        "median_pen_2s_m": round(float(g.pen_20.median()), 4)
        if g.pen_20.notna().any()
        else None,
        "players_ge10": int(len(pg_cut)),
        "pb_to_nfl_an": _corr(pg_cut.pb, pg_cut.an),
        "force_to_nfl_an": _corr(pg_cut.force, pg_cut.an),
        "pb_to_pressure_rate": _corr(pg_cut.pb, pg_cut.pr),
    }


def _export_case(db, d, f, tag, label, nfl_id, game_id, play_id):
    yr = str(game_id)[:4]
    if yr == "2026":
        yr = "2025"
    gt = db.sql(f"""
        SELECT g.nfl_id, g.time, g.x, g.y, g.s, g.a, g.event,
               p.display_name, p.nfl_position, pp.lined_up_position,
               pp.team_abbr, pp.possession_team, pp.play_direction,
               pp.yardline_side, pp.yardline_number
        FROM 'data/raw/game_tracking_{yr}.parquet' g
        LEFT JOIN players p USING (nfl_id)
        LEFT JOIN player_play pp USING (game_id, play_id, nfl_id)
        WHERE g.game_id = {game_id} AND g.play_id = {play_id}
        ORDER BY g.nfl_id, g.time
    """).df()
    snap_rows = gt[gt.event.str.lower().fillna("") == "ball_snap"]
    t0 = pd.to_datetime(snap_rows.iloc[0]["time"])
    gt["ms"] = (
        ((pd.to_datetime(gt["time"]) - t0) / pd.Timedelta("1ms"))
        .div(100.0)
        .round()
        .astype(int)
        * 100
    )
    gt = gt[(gt.ms >= 0) & (gt.ms <= 2500)].copy()

    row_f = f[
        (f.game_id == game_id) & (f.play_id == play_id) & (f.nfl_id == nfl_id)
    ].iloc[0]
    play_dir = str(row_f.play_direction)
    # Normalize field coordinates so offense always sits to the right (+x = upfield into backfield!)
    # When play_direction == 'left', offense moves -x so offensive backfield is +x relative to LOS.
    # When play_direction == 'right', offense moves +x so offensive backfield is -x relative to LOS.
    sign_x = 1.0 if play_dir == "left" else -1.0

    dt_df = gt[gt.nfl_id == nfl_id].sort_values("ms").drop_duplicates("ms")
    los_x = float(dt_df.iloc[0].x)
    # Use tracked Center y if present, else mean of tracked OL y at snap, else DT y
    at0 = gt[gt.ms == 0].drop_duplicates("nfl_id")
    c_rows = at0[at0.lined_up_position == "C"]
    ol_rows = at0[at0.lined_up_position.isin(["C", "G", "T", "EXTRA_OL"])]
    if len(c_rows):
        ref_y = float(c_rows.y.mean())
        shade_source = "tracked_center"
    elif len(ol_rows):
        ref_y = float(ol_rows.y.mean())
        shade_source = "tracked_ol_midpoint"
    else:
        ref_y = 80.0 / 3.0
        shade_source = "field_midpoint"

    # Canonical yardline LOS position on 0..120 field for yard-line tick labels
    yard_num = (
        int(row_f.yardline_number) if pd.notna(row_f.yardline_number) else None
    )
    yard_side = (
        str(row_f.yardline_side) if pd.notna(row_f.yardline_side) else ""
    )

    xy_dt = dt_df[["x", "y"]].to_numpy(float)
    fr = frames(xy_dt)
    ms_arr = dt_df.ms.to_numpy(int)
    an_signed = fr.a_n.to_numpy(float) * YD
    at_signed = fr.a_t.to_numpy(float) * YD
    fr_idx = fr.index.to_numpy(int)
    peak_i = int(np.argmax(np.abs(an_signed)))
    peak_ms = int(ms_arr[fr_idx[peak_i]])
    peak_an = float(abs(an_signed[peak_i]))

    # Compute normalized DT coordinates (yards relative to LOS x, lateral y in yards relative to ref_y)
    # Keep sign_y = sign_x so handedness of normal vectors is preserved (+x right, +y up)
    sign_y = sign_x

    def to_box(x_arr, y_arr):
        rx = (np.asarray(x_arr, float) - los_x) * sign_x
        ry = (np.asarray(y_arr, float) - ref_y) * sign_y
        return np.round(rx, 3).tolist(), np.round(ry, 3).tolist()

    # Determine tracked players to export (DT + all tracked OL + neighboring DL)
    poss = str(row_f.possession_team)
    players_out = []
    for pid, grp in gt.groupby("nfl_id"):
        grp = grp.sort_values("ms").drop_duplicates("ms")
        pos = (
            str(grp.lined_up_position.iloc[0])
            if pd.notna(grp.lined_up_position.iloc[0])
            else str(grp.nfl_position.iloc[0])
        )
        team = (
            str(grp.team_abbr.iloc[0])
            if pd.notna(grp.team_abbr.iloc[0])
            else ""
        )
        is_off = team == poss or pos in ("C", "G", "T", "EXTRA_OL", "TE", "WR", "RB", "FB")
        is_trench = (
            int(pid) == int(nfl_id)
            or pos in ("C", "G", "T", "EXTRA_OL", "INTERIOR_LINE", "EDGE")
        )
        if not is_trench:
            continue
        rx, ry = to_box(grp.x, grp.y)
        disp = str(grp.display_name.iloc[0]).replace("Byron Murphy", "Byron Murphy II")
        role = (
            "DT_FOCUS"
            if int(pid) == int(nfl_id)
            else (f"OL_{pos}" if is_off else f"DL_{pos}")
        )
        players_out.append(
            {
                "nfl_id": int(pid),
                "display_name": disp,
                "position": pos,
                "side": "offense" if is_off else "defense",
                "role": role,
                "ms": grp.ms.astype(int).tolist(),
                "x_yd": rx,
                "y_yd": ry,
            }
        )

    dt_rx, dt_ry = to_box(dt_df.x, dt_df.y)
    lateral_snap = abs(float(dt_df.iloc[0].y) - ref_y)
    shade = (
        "0/1-tech"
        if lateral_snap < 1.5
        else ("3-tech" if lateral_snap <= 3.25 else "4i/wide")
    )
    # Count tracked OL within 1.75 yd of DT during 0.5-1.5s
    ol_near = 0
    for pl in players_out:
        if pl["side"] == "offense":
            om = {m: (x, y) for m, x, y in zip(pl["ms"], pl["x_yd"], pl["y_yd"])}
            dists = [
                np.hypot(om[m][0] - dx, om[m][1] - dy)
                for m, dx, dy in zip(ms_arr, dt_rx, dt_ry)
                if 500 <= m <= 1500 and m in om
            ]
            if dists and min(dists) <= 1.75:
                ol_near += 1

    # Hash marks in normalized y_yd coordinates (NFL hash marks are 23.583 yd and 29.75 yd on 53.333 yd field)
    hash_y = sorted(
        [round((23.583 - ref_y) * sign_y, 2), round((29.75 - ref_y) * sign_y, 2)]
    )

    def _num(val, ndigits=2):
        v = pd.to_numeric(val, errors="coerce")
        return None if pd.isna(v) else round(float(v), ndigits)

    def _int(val):
        v = pd.to_numeric(val, errors="coerce")
        return None if pd.isna(v) else int(v)

    p_info = d.loc[nfl_id]
    return {
        "tag": tag,
        "label": label,
        "game_id": int(game_id),
        "play_id": int(play_id),
        "nfl_id": int(nfl_id),
        "display_name": str(p_info.display_name),
        "combine_fb_p95_mps2": round(float(p_info.fb_p95_an_mps2), 3),
        "combine_pb_phys_mps2": round(float(p_info.pb_phys_an_mps2), 3),
        "combine_force_N": round(float(p_info.pb_force_an_N), 1),
        "team_abbr": str(row_f.team_abbr),
        "possession_team": poss,
        "quarter": int(row_f.quarter),
        "game_clock": str(row_f.game_clock),
        "down": _int(row_f.down),
        "yards_to_go": _int(row_f.yards_to_go),
        "yardline": f"{yard_side} {yard_num}".strip() if yard_num is not None else "",
        "offense_formation": str(row_f.offense_formation)
        if pd.notna(row_f.offense_formation)
        else "",
        "number_of_pass_rushers": _int(row_f.number_of_pass_rushers),
        "pass_result": str(row_f.pass_result),
        "sack": _num(row_f.sack, 1) or 0.0,
        "blocked_pressure": int(row_f.blocked),
        "time_to_pressure_s": _num(row_f.time_to_pressure, 2),
        "epa": _num(row_f.expected_points_added, 2),
        "play_description": str(row_f.play_description).replace("\r", " ").replace("\n", " ").strip(),
        "shade": shade,
        "shade_source": shade_source,
        "tracked_ol_count": sum(1 for pl in players_out if pl["side"] == "offense"),
        "tracked_ol_near_175yd": ol_near,
        "block_label": (
            "Confirmed 2+ OL tracked"
            if ol_near >= 2
            else ("1 tracked OL engaged" if ol_near == 1 else "Tracked OL nearby")
        ),
        "hash_y_yd": hash_y,
        "dt_trace": {
            "ms": ms_arr.tolist(),
            "x_yd": dt_rx,
            "y_yd": dt_ry,
            "kin_ms": ms_arr[fr_idx].tolist(),
            "an_mps2": np.round(an_signed, 3).tolist(),
            "at_mps2": np.round(at_signed, 3).tolist(),
            "peak_ms": peak_ms,
            "peak_an_mps2": round(peak_an, 3),
            "penetration_m": round(float(max(dt_rx) * YD), 2),
        },
        "players": players_out,
        "tracking_note": "NFL Big Data Bowl 2027 tracking includes 2023-2025 Combine-cohort players only (0 QBs; veteran OL are untracked).",
    }


def main():
    e = runpy.run_path("experiments/10_draft2_reconciliation.py")
    db, d, _, _, f, *_ = e["canonical"]()
    raw, diag = timeline(db, d)
    s, _ = normalize(raw)
    missing_anchors = (
        db.sql(
            "select game_id, play_id, nfl_id, anchors, blocked from clocks where coalesce(anchors,0)<>1 order by 1,2,3"
        )
        .df()
        .to_dict("records")
    )
    extra_cols = [
        c
        for c in ["play_direction", "expected_points_added", "sack", "pass_result", "reg_year"]
        if c not in s.columns
    ]
    if extra_cols:
        s = s.merge(f[KEY + extra_cols], on=KEY, how="inner")

    db.register("study_keys", s[["game_id", "play_id"]].drop_duplicates())
    db.execute("""
        CREATE OR REPLACE TEMP TABLE play_snap_time AS
        WITH all_gt AS (
            SELECT game_id, play_id, nfl_id, time, x, y, s, a, event FROM 'data/raw/game_tracking_2023.parquet'
            UNION ALL SELECT game_id, play_id, nfl_id, time, x, y, s, a, event FROM 'data/raw/game_tracking_2024.parquet'
            UNION ALL SELECT game_id, play_id, nfl_id, time, x, y, s, a, event FROM 'data/raw/game_tracking_2025.parquet'
        )
        SELECT g.game_id, g.play_id, MIN(EPOCH_MS(CAST(g.time AS TIMESTAMP))) AS snap_ms
        FROM all_gt g
        SEMI JOIN study_keys USING (game_id, play_id)
        WHERE lower(g.event) = 'ball_snap'
        GROUP BY 1, 2
    """)
    all_tr = db.sql("""
        WITH all_gt AS (
            SELECT game_id, play_id, nfl_id, time, x, y, s, a FROM 'data/raw/game_tracking_2023.parquet'
            UNION ALL SELECT game_id, play_id, nfl_id, time, x, y, s, a FROM 'data/raw/game_tracking_2024.parquet'
            UNION ALL SELECT game_id, play_id, nfl_id, time, x, y, s, a FROM 'data/raw/game_tracking_2025.parquet'
        )
        SELECT g.game_id, g.play_id, g.nfl_id,
               CAST(ROUND((EPOCH_MS(CAST(g.time AS TIMESTAMP)) - st.snap_ms) / 100.0) * 100 AS INTEGER) AS ms,
               g.x, g.y, g.s, pp.lined_up_position
        FROM all_gt g
        JOIN play_snap_time st USING (game_id, play_id)
        LEFT JOIN player_play pp USING (game_id, play_id, nfl_id)
        WHERE (EPOCH_MS(CAST(g.time AS TIMESTAMP)) - st.snap_ms) BETWEEN -50 AND 2550
    """).df()

    at0 = all_tr[all_tr.ms == 0]
    centers = (
        at0[at0.lined_up_position == "C"]
        .groupby(["game_id", "play_id"])
        .y.mean()
        .rename("cy")
    )
    by_play = dict(iter(all_tr.groupby(["game_id", "play_id"])))

    recs = []
    for row in s.itertuples(index=False):
        key = (row.game_id, row.play_id)
        gplay = by_play.get(key)
        if gplay is None:
            continue
        dt_g = gplay[gplay.nfl_id == row.nfl_id].sort_values("ms").drop_duplicates("ms")
        if len(dt_g) < 6 or dt_g.iloc[0].ms != 0:
            continue
        x0, y0 = float(dt_g.iloc[0].x), float(dt_g.iloc[0].y)
        cy = centers.get(key, np.nan)
        used_center = bool(pd.notna(cy))
        ref_y = float(cy) if used_center else (80.0 / 3.0)
        lateral = abs(y0 - ref_y)
        shade = (
            "0/1-tech" if lateral < 1.5 else ("3-tech" if lateral <= 3.25 else "4i/wide")
        )
        sign_upfield = 1.0 if row.play_direction == "left" else -1.0

        w15 = dt_g[dt_g.ms <= 1500]
        w20 = dt_g[dt_g.ms <= 2000]
        w25 = dt_g[dt_g.ms <= 2500]
        pen_20 = float(((w20.x - x0) * sign_upfield).max() * YD) if len(w20) else np.nan
        pen_25 = float(((w25.x - x0) * sign_upfield).max() * YD) if len(w25) else np.nan

        corr_pens = {}
        for w_yd in (3.0, 3.5, 4.0):
            in_corr = w25[np.abs(w25.y - ref_y) <= w_yd]
            corr_pens[w_yd] = (
                float(max(0.0, ((in_corr.x - x0) * sign_upfield).max()) * YD)
                if len(in_corr)
                else 0.0
            )
        corridor_pen_25_30 = corr_pens[3.0]
        corridor_pen_25 = corr_pens[3.5]
        corridor_pen_25_40 = corr_pens[4.0]

        qb_x = x0 + 7.0 * sign_upfield
        qb_y = ref_y
        initial_dist = float(np.hypot(x0 - qb_x, y0 - qb_y) * YD)
        if len(w25):
            dists_25 = (
                np.hypot(
                    w25.x.to_numpy(float) - qb_x, w25.y.to_numpy(float) - qb_y
                )
                * YD
            )
            pocket_dist_25 = float(np.min(dists_25))
            pocket_close_25 = float(initial_dist - pocket_dist_25)
        else:
            pocket_dist_25 = np.nan
            pocket_close_25 = np.nan

        an_p95 = np.nan
        an_inward_p95 = np.nan
        if len(w15) == 16 and np.array_equal(w15.ms.to_numpy(), np.arange(0, 1600, 100)):
            xy = w15[["x", "y"]].to_numpy(float)
            fr = frames(xy)
            if len(fr) >= 2:
                an_p95 = float(fr.a_n.abs().quantile(0.95) * YD)
                inward_vals = []
                for k_idx, an_val in zip(fr.index.to_numpy(), fr.a_n.to_numpy()):
                    if 0 < k_idx < len(xy) - 1:
                        v = xy[k_idx + 1] - xy[k_idx - 1]
                        nv = np.linalg.norm(v)
                        if nv > 1e-6:
                            n_left = np.array([-v[1] / nv, v[0] / nv])
                            to_pocket = np.array(
                                [sign_upfield * 5.0, ref_y - xy[k_idx, 1]]
                            )
                            to_pocket /= np.linalg.norm(to_pocket)
                            a_vec = an_val * n_left * YD
                            inward_vals.append(max(0.0, float(np.dot(a_vec, to_pocket))))
                if inward_vals:
                    an_inward_p95 = float(np.quantile(inward_vals, 0.95))

        an_p95_20 = np.nan
        if len(w20) == 21 and np.array_equal(w20.ms.to_numpy(), np.arange(0, 2100, 100)):
            xy20 = w20[["x", "y"]].to_numpy(float)
            fr20 = frames(xy20)
            if len(fr20) >= 2:
                an_p95_20 = float(fr20.a_n.abs().quantile(0.95) * YD)

        ol_g = gplay[
            (gplay.lined_up_position.isin(["C", "G", "T", "EXTRA_OL"]))
            & (gplay.ms >= 500)
            & (gplay.ms <= 1500)
        ]
        n_ol_play = int(
            gplay[gplay.lined_up_position.isin(["C", "G", "T", "EXTRA_OL"])].nfl_id.nunique()
        )
        ol_near = 0
        if len(ol_g):
            merged = ol_g.merge(dt_g[["ms", "x", "y"]], on="ms", suffixes=("_ol", "_dt"))
            if len(merged):
                dist = np.hypot(merged.x_ol - merged.x_dt, merged.y_ol - merged.y_dt)
                ol_near = int(merged.loc[dist <= 1.75, "nfl_id"].nunique())

        dl_g = gplay[
            (gplay.nfl_id != row.nfl_id)
            & (gplay.lined_up_position.isin(["INTERIOR_LINE", "EDGE"]))
            & (gplay.ms <= 1500)
        ]
        n_dl_other = int(dl_g.nfl_id.nunique())
        stunt = False
        if n_dl_other > 0:
            for _, od in dl_g.groupby("nfl_id"):
                m_dl = od.merge(
                    dt_g[["ms", "x", "y"]], on="ms", suffixes=("_o", "_d")
                ).sort_values("ms")
                if len(m_dl) >= 4:
                    dy = m_dl.y_o.to_numpy() - m_dl.y_d.to_numpy()
                    dist_dl = np.hypot(m_dl.x_o - m_dl.x_d, dy)
                    if np.min(dist_dl) <= 3.0 and (
                        np.any(dy > 0.2) and np.any(dy < -0.2)
                    ):
                        stunt = True
                        break

        recs.append(
            {
                "game_id": int(row.game_id),
                "play_id": int(row.play_id),
                "nfl_id": int(row.nfl_id),
                "blocked": int(row.blocked),
                "used_center": used_center,
                "lateral": lateral,
                "shade": shade,
                "pen_20": pen_20,
                "pen_25": pen_25,
                "corridor_pen_25_30": corridor_pen_25_30,
                "corridor_pen_25": corridor_pen_25,
                "corridor_pen_25_40": corridor_pen_25_40,
                "pocket_dist_25": pocket_dist_25,
                "pocket_close_25": pocket_close_25,
                "an_p95": an_p95,
                "an_p95_20": an_p95_20,
                "an_inward_p95": an_inward_p95,
                "n_ol_play": n_ol_play,
                "ol_near": ol_near,
                "n_dl_other": n_dl_other,
                "stunt": stunt,
                "draft_year": int(d.loc[row.nfl_id, "draft_year"]),
                "pb": float(d.loc[row.nfl_id, AN]),
                "heavy_pb": float(d.loc[row.nfl_id, HEAVY]),
                "force": float(d.loc[row.nfl_id, "pb_force_an_N"]),
            }
        )

    df = pd.DataFrame(recs)

    def pocket_block(sub):
        pg = (
            sub.groupby("nfl_id")
            .agg(
                snaps=("blocked", "size"),
                pen_20=("pen_20", "median"),
                pen_25=("pen_25", "median"),
                corridor_pen_25_30=("corridor_pen_25_30", "median"),
                corridor_pen_25=("corridor_pen_25", "median"),
                corridor_pen_25_40=("corridor_pen_25_40", "median"),
                pocket_dist_25=("pocket_dist_25", "median"),
                pocket_close_25=("pocket_close_25", "median"),
                an_p95=("an_p95", "median"),
                an_p95_20=("an_p95_20", "median"),
                an_inward_p95=("an_inward_p95", "median"),
                pb=("pb", "first"),
                heavy_pb=("heavy_pb", "first"),
                force=("force", "first"),
            )
            .query("snaps >= 20")
        )
        return {
            "players": int(len(pg)),
            "snaps": int(pg.snaps.sum()),
            "pen_20_pb": _corr(pg.pb, pg.pen_20),
            "pen_20_force": _corr(pg.force, pg.pen_20),
            "pen_25_pb": _corr(pg.pb, pg.pen_25),
            "pen_25_heavy_pb": _corr(pg.heavy_pb, pg.pen_25),
            "pen_25_force": _corr(pg.force, pg.pen_25),
            "corridor_pen_25_pb": _corr(pg.pb, pg.corridor_pen_25),
            "corridor_pen_25_heavy_pb": _corr(pg.heavy_pb, pg.corridor_pen_25),
            "corridor_pen_25_30_pb": _corr(pg.pb, pg.corridor_pen_25_30),
            "corridor_pen_25_30_heavy_pb": _corr(pg.heavy_pb, pg.corridor_pen_25_30),
            "corridor_pen_25_40_pb": _corr(pg.pb, pg.corridor_pen_25_40),
            "corridor_pen_25_40_heavy_pb": _corr(pg.heavy_pb, pg.corridor_pen_25_40),
            "pocket_close_25_pb": _corr(pg.pb, pg.pocket_close_25),
            "pocket_close_25_heavy_pb": _corr(pg.heavy_pb, pg.pocket_close_25),
            "pocket_dist_25_pb": _corr(pg.pb, pg.pocket_dist_25),
            "pocket_dist_25_heavy_pb": _corr(pg.heavy_pb, pg.pocket_dist_25),
            "early_an_pb": _corr(pg.pb, pg.an_p95),
            "early_an_heavy_pb": _corr(pg.heavy_pb, pg.an_p95),
            "an_p95_20_pb": _corr(pg.pb, pg.an_p95_20),
            "an_p95_20_heavy_pb": _corr(pg.heavy_pb, pg.an_p95_20),
            "inward_an_pb": _corr(pg.pb, pg.an_inward_p95),
            "inward_an_force": _corr(pg.force, pg.an_inward_p95),
        }

    murphy_id = int(d[d.display_name == "Byron Murphy II"].index[0])
    robinson_id = int(d[d.display_name == "Darius Robinson"].index[0])

    cases = [
        _export_case(
            db,
            d,
            f,
            "hero_win",
            "Byron Murphy II: Interior Sack (-2.30 EPA)",
            murphy_id,
            2025092110,
            2994,
        ),
        _export_case(
            db,
            d,
            f,
            "contrast",
            "Darius Robinson: Washed Wide (+1.34 EPA)",
            robinson_id,
            2025110300,
            2406,
        ),
    ]

    pg_all = (
        df.groupby("nfl_id")
        .agg(
            snaps=("blocked", "size"),
            pen_20=("pen_20", "median"),
            pen_25=("pen_25", "median"),
            corridor_pen_25_30=("corridor_pen_25_30", "median"),
            corridor_pen_25=("corridor_pen_25", "median"),
            corridor_pen_25_40=("corridor_pen_25_40", "median"),
            pocket_dist_25=("pocket_dist_25", "median"),
            pocket_close_25=("pocket_close_25", "median"),
            an_p95=("an_p95", "median"),
            an_p95_20=("an_p95_20", "median"),
            draft_year=("draft_year", "first"),
        )
        .query("snaps >= 20")
    )
    pocket_players = {
        str(int(pid)): {
            "snaps": int(r["snaps"]),
            "draft_year": int(r["draft_year"]),
            "pen_20_m": round(float(r["pen_20"]), 4),
            "pen_25_m": round(float(r["pen_25"]), 4),
            "corridor_pen_25_30_m": round(float(r["corridor_pen_25_30"]), 4),
            "corridor_pen_25_m": round(float(r["corridor_pen_25"]), 4),
            "corridor_pen_25_40_m": round(float(r["corridor_pen_25_40"]), 4),
            "pocket_dist_25_m": round(float(r["pocket_dist_25"]), 4),
            "pocket_close_25_m": round(float(r["pocket_close_25"]), 4),
            "an_p95_mps2": round(float(r["an_p95"]), 4)
            if pd.notna(r["an_p95"])
            else None,
            "an_p95_20_mps2": round(float(r["an_p95_20"]), 4)
            if pd.notna(r["an_p95_20"])
            else None,
        }
        for pid, r in pg_all.iterrows()
    }

    murphy_vs_robinson = {
        name: {
            "nfl_id": int(pid),
            **pocket_players[str(int(pid))],
        }
        for name, pid in [
            ("Byron Murphy II", murphy_id),
            ("Darius Robinson", robinson_id),
        ]
    }
    print(
        "Byron Murphy II vs Darius Robinson:",
        json.dumps(murphy_vs_robinson, indent=2),
    )

    unblocked_count = int((f.unblocked_pressure == "TRUE").sum())
    anchored_non_unblocked = int(
        s.merge(
            f[KEY + ["unblocked_pressure"]], on=KEY, how="inner"
        ).unblocked_pressure.ne("TRUE").sum()
    )
    snap_reconciliation = {
        "total_clean_interior_snaps": int(len(f)),
        "total_credited_blocked_pressures": int(f.blocked.sum()),
        "players_observed": int((d.n > 0).sum()),
        "players_ge20": int((d.n >= 20).sum()),
        "players_ge100": int((d.n >= 100).sum()),
        "anchored_snaps": int(diag["anchored"]),
        "missing_ball_snap_anchor_snaps": int(len(f) - diag["anchored"]),
        "missing_anchor_records": [
            {
                "game_id": int(r["game_id"]),
                "play_id": int(r["play_id"]),
                "nfl_id": int(r["nfl_id"]),
                "anchors": int(r["anchors"]) if pd.notna(r["anchors"]) else 0,
                "blocked": int(r["blocked"]),
            }
            for r in missing_anchors
        ],
        "trench_pitch_retained_snaps": int(len(df)),
        "trench_pitch_dropped_after_anchor": int(len(s) - len(df)),
        "unblocked_pressure_snaps": unblocked_count,
        "excluding_unblocked_pressure_snaps": int(len(f) - unblocked_count),
        "anchored_and_excluding_unblocked_snaps": anchored_non_unblocked,
        "canonical_explanation": (
            "7,429 is the canonical clean regular-season interior pass-rush snap cohort "
            "(540 credited blocked pressures, 42 observed tackles, 37 with >=20 snaps, 24 with >=100 snaps); "
            "7,427 is the ball-snap-anchored tracking subset (dropping exactly 2 snaps with 0 ball_snap tracking anchors, "
            "both non-pressures, retaining all 540 pressures and all 7,427 snaps in trench tracking analysis); "
            "7,419 is the denominator-sensitivity subset removing 10 unblocked_pressure=='TRUE' snaps (already scored as blocked=0 in the 7,429 cohort)."
        ),
    }

    out = {
        "dataset_scope": {
            "anchored_snaps": int(len(df)),
            "tracked_center_snaps": int(df.used_center.sum()),
            "tracked_ol_snaps": int((df.n_ol_play >= 1).sum()),
            "tracked_2ol_snaps": int((df.n_ol_play >= 2).sum()),
            "tracked_qb_snaps": 0,
            "tracked_22_snaps": 0,
            "snap_reconciliation": snap_reconciliation,
            "note": "NFL Big Data Bowl 2027 game tracking covers 2023-2025 Combine-eligible players only (no QBs and no full 22-player snaps).",
        },
        "alignment_shades": {
            "center_tracked": {
                tag: _bucket_summary(df[df.used_center & (df.shade == sh)])
                for tag, sh in (
                    ("0_1_tech", "0/1-tech"),
                    ("3_tech", "3-tech"),
                    ("4i_wide", "4i/wide"),
                )
            },
            "all_anchored_midpoint": {
                tag: _bucket_summary(df[df.shade == sh])
                for tag, sh in (
                    ("0_1_tech", "0/1-tech"),
                    ("3_tech", "3-tech"),
                    ("4i_wide", "4i/wide"),
                )
            },
        },
        "contact_and_stunt": {
            "solo_tracked_ol": _bucket_summary(df[df.ol_near == 1]),
            "double_tracked_ol": _bucket_summary(df[df.ol_near >= 2]),
            "no_tracked_ol_near": _bucket_summary(
                df[(df.ol_near == 0) & (df.n_ol_play > 0)]
            ),
            "tracked_dl_stunt": _bucket_summary(df[df.stunt]),
            "non_stunt": _bucket_summary(df[~df.stunt]),
        },
        "pocket_collapse": {
            "all_classes_ge20": pocket_block(df),
            "rookies_2025_ge20": pocket_block(df[df.draft_year == 2025]),
            "murphy_vs_robinson": murphy_vs_robinson,
            "players": pocket_players,
        },
        "all22_cases": cases,
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print(f"Wrote {OUT} ({OUT.stat().st_size:,} bytes)")
    print(
        "Pocket collapse 2025 rookies:",
        json.dumps(out["pocket_collapse"]["rookies_2025_ge20"], indent=2),
    )


if __name__ == "__main__":
    main()
