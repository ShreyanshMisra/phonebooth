"""Replay the original operational model with disjoint training and test classes."""

import runpy

import numpy as np
from phonebooth.discovery import BASE, counts, save
from phonebooth.models.hierarchical_advanced import DRILL, Engine, population
from phonebooth.reconciliation import DL, PHYSICAL, rank_stats, rookie_audit
from phonebooth.runchain import read


def generate():
    gm = runpy.run_path("experiments/09_gm_decision_engine.py")
    players, annual = population()
    dt = players.query("edge==0")
    engine = Engine()
    rows = []
    fits = {}
    for year, g in dt.groupby("draft_year"):
        prospects = g[["draft_year", *BASE[1:], *["pre_" + s for s in DRILL]]]
        for prior in [False, True] if year > 2023 else [False]:
            hist = annual[annual.season < year] if prior else annual
            train = dt[dt.draft_year != year].query("n>=20")
            if prior:
                train = (
                    dt[dt.draft_year < year]
                    .drop(columns=["n", "k"])
                    .join(hist.groupby("nfl_id")[["n", "k"]].sum())
                    .query("n>=20")
                )
                assert train.draft_year.max() < year and hist.season.max() < year
            b, diag = gm["prospect_fold"](engine, train, prospects, hist, year)
            if not prior:
                current = b[
                    ["pb_500", "combine_only_500", "predictive_p05", "predictive_p95"]
                ].copy()
            else:
                for c in ["pb_500", "combine_only_500"]:
                    current["chronological_" + c] = b[c]
            fits.setdefault(str(year), {})["prior_fit" if prior else "loco_fit"] = {
                "training": train.index.tolist(),
                "last_season": hist.season.max(),
                "diagnostics": diag,
            }
        rows.extend(current.reset_index().to_dict("records"))
    return rows, fits


def run():
    e = runpy.run_path("experiments/10_draft2_reconciliation.py")
    db, d, _, _, f, *_ = e["canonical"]()
    hist = d.copy()
    batch = read(11)
    db, d, _, _, f, *_ = e["canonical"](batch["fresh_board"])
    drift = {}
    for col in [
        "pb_500",
        "combine_only_500",
        "chronological_pb_500",
        "chronological_combine_only_500",
        "predictive_p05",
        "predictive_p95",
    ]:
        assert d[col].isna().equals(hist[col].isna())
        drift[col] = (d[col] - hist[col]).abs().max()
        # Compare historical values only as a gross drift alarm. Observed initial
        # differences <=0.5 in means, <=3 at predictive endpoints (per 500).
        if drift[col] > (6 if col.startswith("predictive") else 1):
            raise ValueError((col, drift[col]))
    out = rookie_audit(d, f.join(d.draft_year, on="nfl_id"))
    roles = counts(db, d)
    rook = (
        f.join(d.draft_year, on="nfl_id")
        .query("reg_year==draft_year")
        .groupby("nfl_id")
        .blocked.agg(n="size", k="sum")
    )
    out["historical_max_abs_change"] = drift
    for year, g in d.groupby("draft_year"):
        group = out["years"][str(year)]
        group.update(batch["fit_log"][str(year)])
        a = d.loc[g.index].drop(columns=["n", "k"]).join(rook).join(roles[["rk_n"]])
        group["role"] = {
            "players": len(a),
            "interior": a.n.sum(),
            "all_role": a.rk_n.sum(),
            "observed": a.n.count(),
        }
        for cut in [1, 20, 40, 100]:
            z = a[a.n >= cut]
            row = group[str(cut)]
            row.update(
                ids=z.index.tolist(),
                missing=z[[*PHYSICAL, "forty"]].isna().sum().to_dict(),
                both_speed_missing=z[["forty", "ten_yd_split"]]
                .isna()
                .all(axis=1)
                .sum(),
            )
            for key in [
                DL,
                "pb_phys_an_mps2",
                "pb_movement_pct",
                "combine_only_500",
            ] + (["chronological_combine_only_500"] if year > 2023 else []):
                row[key] = rank_stats(z, key)
            for key in ["pb_500", "combine_only_500"] + (
                ["chronological_pb_500", "chronological_combine_only_500"]
                if year > 2023
                else []
            ):
                p = z[key] / 500
                rng = np.random.default_rng(2027)
                sim = rng.binomial(
                    z.n.to_numpy(int), p.to_numpy(), size=(10000, len(p))
                )
                row[key + "_calibration"] = {
                    "expected": (p * z.n).sum(),
                    "observed": z.k.sum(),
                    "binomial_count95": np.quantile(sim.sum(1), [0.025, 0.975]),
                    "loss": -(z.k * np.log(p) + (z.n - z.k) * np.log1p(-p)).sum()
                    / z.n.sum(),
                }
    assert out["years"]["2025"]["100"]["both_speed_missing"] == 4
    save(e["clean"](out), "14_draft3_generalization")


if __name__ == "__main__":
    from phonebooth.runchain import stage

    stage(14, run)
