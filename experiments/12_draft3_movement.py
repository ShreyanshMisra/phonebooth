"""Analyze complete measured events without bridging excluded frames."""

import runpy

import numpy as np
import pandas as pd
from phonebooth.discovery import PB, save
from phonebooth.kinematics import YD, frames
from phonebooth.reconciliation import rho
from phonebooth.validation import partial


def describe(rep):
    rep = rep.sort_values("frame_id")
    assert rep.frame_id.diff().dropna().eq(1).all()
    xy = rep[["x", "y"]].to_numpy()
    f = frames(xy)
    idx = f.index.to_numpy()
    a = abs(f.a_n) * YD
    i = a.idxmax()
    u = (idx - idx[0]) / 10
    rel = idx / (len(rep) - 1)
    high = a >= a.quantile(0.95)
    seg = np.cumsum(np.r_[0, np.diff(idx) > 1])
    run = (
        high.ne(high.shift())
        | f.index.to_series().diff().ne(1)
        | np.sign(f.a_n).diff().ne(0)
    ).cumsum()
    turn = u[(run == run.loc[i]).values]

    total_path_yd = float(np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1])).sum())
    active_xy = xy[idx[0] : idx[-1] + 1]
    active_path_yd = float(
        np.hypot(np.diff(active_xy[:, 0]), np.diff(active_xy[:, 1])).sum()
    )
    return {
        "total_frames": int(len(rep)),
        "duration": (len(rep) - 1) / 10,
        "retained": len(idx),
        "gaps": seg[-1],
        "peak_s": (i - idx[0]) / 10,
        "active_span_s": (idx[-1] - idx[0]) / 10,
        "active_fraction": (i - idx[0]) / (idx[-1] - idx[0]),
        "relative_peak": i / (len(rep) - 1),
        "peak_speed": f.s[i] * YD,
        "omega": abs(f.a_n[i]) / f.s[i],
        "curvature": f.kappa[i] / YD,
        "peak": a.max(),
        "turn_start": turn.min(),
        "turn_end": turn.max(),
        "high_times": u[high],
        "first": a[rel < 0.5].quantile(0.95),
        "second": a[rel >= 0.5].quantile(0.95),
        "trim": a[idx < len(rep) - 10].quantile(0.95),
        "p95": a.quantile(0.95),
        "p90": a.quantile(0.9),
        "p99": a.quantile(0.99),
        "speed": f.s.quantile(0.95) * YD,
        "angular": (abs(f.a_n) / f.s).quantile(0.95),
        "tight": a[f.s > 2].quantile(0.95),
        "upper_frames": high.sum(),
        "offset": idx[0] / 10,
        "path_yd": total_path_yd,
        "path_m": total_path_yd * YD,
        "active_path_yd": active_path_yd,
        "active_path_m": active_path_yd * YD,
    }


def run():
    e = runpy.run_path("experiments/10_draft2_reconciliation.py")
    _, d, _, t, *_ = e["canonical"]()
    rng = np.random.default_rng(2027)
    rows = []
    trials = []
    for (i, drill, event), rep in t[t.drill_name.isin(PB)].groupby(
        ["nfl_id", "drill_name", "event_id"]
    ):
        if (
            i in d.index
            or len(t[(t.nfl_id == i) & (t.drill_name == drill)].event_id.unique()) > 1
        ):
            if i in d.index:
                xy = rep.sort_values("frame_id")[["x", "y"]].to_numpy(float)
                trials.append(
                    [
                        frames(xy + rng.normal(0, 0.02, xy.shape))
                        .a_n.abs()
                        .quantile(0.95)
                        * YD
                        for _ in range(500)
                    ]
                )
            rows.append(dict(nfl_id=i, drill=drill, event=str(event), **describe(rep)))
    allrows = pd.DataFrame(rows)
    sub = allrows[allrows.nfl_id.isin(d.index)].copy()
    sub["year"] = sub.nfl_id.map(d.draft_year)
    out = e["movement"](d, t)
    out["events"] = sub.to_dict("records")
    out["repeats"] = allrows[allrows.duplicated(["nfl_id", "drill"], False)].to_dict(
        "records"
    )
    from phonebooth.reconciliation import forecasts, r2

    def evaluate(values):
        grouped = (
            sub.assign(measure=values)
            .groupby(["nfl_id", "year", "drill"], as_index=False)
            .measure.mean()
        )
        peer = grouped.groupby(["year", "drill"]).measure
        score = (grouped.measure - peer.transform("mean")) / peer.transform("std")
        g = d[d.n >= 100].assign(signal=score.groupby(grouped.nfl_id).mean())
        return r2(g, forecasts(g, ["signal"])[0])

    out["grid"] = {
        key: evaluate(sub[key])
        for key in (
            "p95",
            "p90",
            "p99",
            "first",
            "second",
            "trim",
            "tight",
            "speed",
            "angular",
        )
    }
    assert abs(out["grid"]["p95"] - 0.610146) < 1e-5
    sims = [evaluate(v) for v in np.array(trials).T]
    out["noise"] = {
        "seed": 2027,
        "sd_yd": 0.02,
        "draws": len(sims),
        "mean": np.mean(sims),
        "band90": np.quantile(sims, [0.05, 0.95]),
        "scores": sims,
    }
    out["checks"] = {}
    for name, g in sub.groupby("drill"):
        h = (
            g.groupby("nfl_id")
            .mean(numeric_only=True)
            .join(d[["realized_blk_pr", "n", "weight"]])
        )
        z = h[h.n >= 100]
        out["checks"][name] = {
            "players": len(h),
            "late_active": (h.active_fraction > 0.5).sum(),
            "late": (h.relative_peak > 0.5).sum(),
            "median": h.median().to_dict(),
            "rank": {
                c: rho(h.p95, h[c])
                for c in [
                    "first",
                    "second",
                    "trim",
                    "p90",
                    "p99",
                    "tight",
                    "speed",
                    "angular",
                ]
                if h[c].notna().all()
            },
            "matched": {
                c: {
                    "raw": rho(z[c], z.realized_blk_pr),
                    "adjusted": partial(
                        z, c, "realized_blk_pr", ["speed", "weight", "year"]
                    ),
                }
                for c in ["p95", "first", "second", "trim", "angular", "peak_speed"]
            },
            "year": g.drop(columns="nfl_id")
            .groupby("year")
            .median(numeric_only=True)
            .to_dict("index"),
        }
    print(
        len(sub),
        sum(sub.gaps > 0),
        sub[
            sub.nfl_id.isin(
                d[d.display_name.isin(["Byron Murphy II", "Darius Robinson"])].index
            )
        ].to_string(),
        out["checks"][PB[0]]["late"],
    )
    fb_sub = sub[sub.drill == "FOUR_BAG_AGILITY_DRILL"]
    out["four_bag_year_audit"] = {
        str(int(yr)): {
            "reps": int(len(gy)),
            "median_total_frames": float(gy.total_frames.median()),
            "median_duration_s": float(gy.duration.median()),
            "median_retained_frames": float(gy.retained.median()),
            "median_offset_s": float(gy.offset.median()),
            "median_active_span_s": float(gy.active_span_s.median()),
            "median_path_yd": float(gy.path_yd.median()),
            "median_path_m": float(gy.path_m.median()),
            "median_active_path_m": float(gy.active_path_m.median()),
        }
        for yr, gy in fb_sub.groupby("year")
    }
    print("Four-Bag year audit:", out["four_bag_year_audit"])
    assert len(sub) == 105 and sum(sub.gaps > 0) == 71
    assert len(out["repeats"]) == 4
    save(e["clean"](out), "12_draft3_movement")


if __name__ == "__main__":
    from phonebooth.runchain import stage

    stage(12, run)
