"""Fail closed on drift from the locked competition inputs and historical checks."""

import numpy as np

TARGETS = {
    "Byron Murphy II": (58, 580),
    "Darius Robinson": (5, 250),
    "T'Vondre Sweat": (38, 424),
    "Ruke Orhorhoro": (36, 400),
    "Gervon Dexter": (85, 823),
    "Alfred Collins": (8, 219),
    "C.J. West": (8, 137),
    "Tyleik Williams": (13, 182),
    "Ty Robinson": (0, 33),
    "Joshua Farmer": (3, 86),
    "Zion Logue": (1, 45),
}


def reconcile(x):
    assert x["funnel"] == {
        "dl": 118,
        "players": 52,
        "dt": 47,
        "nt": 5,
        "drafted": 38,
        "udfa": 14,
        "recorded": 52,
        "both": 51,
        "observed": 42,
        "cut20": 37,
        "cut100": 24,
        "snaps": 7429,
        "pressures": 540,
        "plays": 7007,
        "anchored": 7427,
        "non_screen": 6905,
        "unique_non_screen": 6514,
        "pressured_plays": 519,
    }, x["funnel"]
    p = {v["display_name"]: v for v in x["players"]}
    assert len(p) == len({t["nfl_id"] for t in p.values()}) == 52
    assert p["Darius Robinson"]["draft_overall_pick"] == 27
    for name, v in p.items():
        k, n = v["clean_interior_blk_pressures"], v["clean_interior_snaps"]
        assert 0 <= k <= n and v["realized_blk_pr"] == (k / n if n else None)
        if name in TARGETS:
            assert (k, n) == TARGETS[name]
        assert (v["bc_p95_an_mps2"] is None) == (name == "Payton Page")
        assert 0 <= v["pb_movement_pct"] <= 100
        assert (
            abs(v["weight"] * 0.453592 * v["pb_phys_an_mps2"] - v["pb_force_an_N"])
            < 1e-7
        )
    assert set(TARGETS) <= set(p)
    np.testing.assert_allclose(
        [p[k]["pb_phys_an_mps2"] for k in list(TARGETS)[:2]],
        [5.523, 3.413],
        atol=0.0006,
    )
    for yr, counts in zip(
        ["2023", "2024", "2025", "pooled"],
        [(4, 5, 5, 4), (12, 10, 13, 9), (17, 16, 17, 16), (33, 31, 35, 29)],
        strict=True,
    ):
        assert (
            tuple(
                x["agility"][yr]["counts"][k]
                for k in ["three", "shuttle", "either", "both"]
            )
            == counts
        )
    s = x["survival"]
    current = x.get("schema_version") in (3, 4)
    assert [
        len(s["audit"][k])
        for k in ["post_stop", "post_forward", "post_four", "zero_rushers"]
    ] == ([19, 0, 82, 28] if current else [29, 15, 82, 28])
    assert sum(s["rush_counts"].values()) == 7427
    z = s["strict" if current else "primary"]["interaction"]
    np.testing.assert_allclose(
        [z["hr"], *z["ci95"]],
        [1.004975, 0.826837, 1.221492] if current else [1.10893, 0.907218, 1.355492],
        atol=0.00001,
    )
    assert s["strict"]["all"]["k"] == (444 if current else 435)
    for v in s["curves"].values():
        assert abs(v["at3"] - v["by3"] / v["snaps"]) < 1e-12
    assert (
        x["sensitivity"]["paired"]["players"] == 9
        and x["sensitivity"]["unblocked"]["removed"] == 10
    )
    assert [x["repeats"][k]["repeated"] for k in ["fb", "bc"]] == [0, 2]
    assert x["case"]["tracked_frames"] > 0 and x["case"]["ttp"] <= x["case"]["stop"]
    a = x["benchmarks"]["100"]
    assert (a["players"], a["snaps"], a["pressures"]) == (24, 6665, 506)
    assert all(
        set(v["selected"]) == {"BODY_CONTROL_DRILL", "FOUR_BAG_AGILITY_DRILL"}
        for v in a["nested"]["folds"].values()
    )
    for k, r in {
        "bayes": 0.474546,
        "pb": 0.610146,
        **({} if x.get("schema_version") == 4 else {"gm": -0.06211}),
        "combine": -0.63693,
        "traditional_pb": 0.26125,
        "ngs_pb": 0.46343,
    }.items():
        assert abs(a["models"][k]["r2"] - r) < 0.00001, (k, a["models"][k]["r2"])
    assert all(
        len(v["predictions"]) == z["players"]
        for z in x["benchmarks"].values()
        for v in z["models"].values()
    )
    assert abs(x["gm"]["valuation"]["epa"]["adjusted_prevented"] - 0.520489) < 0.000001
    assert (
        abs(x["gm"]["chronological"]["2025"]["rankings"]["pb_500"]["rho"] + 0.165476)
        < 0.000001
    )

    if current:
        assert [s["curves"][k]["by3"] for k in ["top", "middle", "bottom"]] == [
            143,
            106,
            36,
        ]
        assert (
            s["strict"]["four"]["k"] + s["strict"]["blitz"]["k"]
            == s["strict"]["interaction"]["k"]
            == 435
        )
        assert s["sensitivity"]["reverse"]["k"] == 429
        assert a["pairs"]["folds"]["2024"]["selected"] == [
            "BODY_CONTROL_DRILL",
            "RUN_THE_HOOP_DRILL",
        ]
        assert x["movement"]["checks"]["FOUR_BAG_AGILITY_DRILL"]["late"] == 50
        assert x["transfer"]["1500"]["cuts"]["20"]["windows"] == 6931
        assert (
            x["decisions"]["all"]["years"]["2025"]["prior"]["gm"]["top"]["snaps"] == 681
        )
        for z in x["benchmarks"].values():
            ids = {
                str(i["nfl_id"]): i
                for i in p.values()
                if i["clean_interior_snaps"] >= int(100 if z["players"] == 24 else 20)
            }
            for model in z["models"].values():
                assert set(ids) == set(model["predictions"])

                def residual(pred):
                    return sum(
                        v["clean_interior_snaps"]
                        * (v["realized_blk_pr"] - pred[k]) ** 2
                        for k, v in ids.items()
                    )

                np.testing.assert_allclose(
                    model["r2"],
                    1
                    - residual(model["predictions"])
                    / residual(dict.fromkeys(ids, z["pressures"] / z["snaps"])),
                )
