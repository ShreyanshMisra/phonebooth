"""Recompute cross-surface scientific and run contracts."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from phonebooth import runchain as chain

b = json.loads(Path("artifacts/web_bundle.json").read_bytes())


def test_chain():
    state = json.loads(chain.STATE.read_bytes())
    chain.verify(state, 18)
    assert state["inputs"] == chain.inputs()
    assert state["run_id"] == b["provenance"]["run_id"]


@pytest.mark.parametrize(
    "fault", ["missing", "stale", "foreign", "failed", "interrupted"]
)
def test_reject(fault, tmp_path, monkeypatch):
    for j in range(11, 17):
        shutil.copy(chain.artifact(j), tmp_path)
    state = json.loads(chain.STATE.read_bytes())
    monkeypatch.setattr(chain, "ROOT", tmp_path)
    monkeypatch.setattr(chain, "STATE", tmp_path / "run.json")
    p = chain.artifact(14)
    if fault == "missing":
        p.unlink()
    elif fault in ("failed", "interrupted"):
        state["status"] = "failed" if fault == "failed" else "running"
    else:
        d = json.loads(p.read_bytes())
        if fault == "foreign":
            d["_run"]["run_id"] = "another"
        else:
            d["years"]["2025"]["1"]["ids"] = []
        chain.atomic(p, d)
        state["outputs"]["14"] = chain.digest(p)
    chain.atomic(chain.STATE, state)
    with pytest.raises((RuntimeError, ValueError)):
        chain.stage(17, lambda: pytest.fail("invalid chain reached reconciliation"))
    assert json.loads(chain.STATE.read_bytes())["status"] == "failed"


@pytest.mark.dev
def test_archive():
    import hashlib

    root = Path("submission_v3_archive")
    for line in (root / "SHA256SUMS").read_text().splitlines():
        assert hashlib.sha256((root / line[66:]).read_bytes()).hexdigest() == line[:64]


def test_forecasts_flow():
    players = {p["nfl_id"]: p for p in b["players"]}
    for row in chain.board():
        p = players[row["nfl_id"]]
        for key, value in row.items():
            assert p[key] == value
        for cut, m in b["benchmarks"].items():
            if p["clean_interior_snaps"] >= int(cut):
                assert m["models"]["gm"]["predictions"][
                    str(row["nfl_id"])
                ] == pytest.approx(row["pb_500"] / 500)
    for g in b["rookie"]["years"].values():
        for name in ("prior_fit", "loco_fit"):
            if name in g:
                for diag in g[name]["diagnostics"].values():
                    assert (
                        diag["identity"]["seed"]
                        and diag["div"] == 0
                        and diag["rhat"] < 1.01
                    )


def test_science():
    a = b["benchmarks"]["100"]
    c = a["complete"]["traditional"]
    assert (c["players"], c["snaps"]) == (19, 5792)
    np.testing.assert_allclose(
        [c["r2"][k] for k in ("base", "dt", "dl")], [0.504, 0.595, 0.477], atol=0.00051
    )
    m = b["movement"]
    n = m["noise"]
    assert len(n["scores"]) == 500 and n["mean"] == pytest.approx(np.mean(n["scores"]))
    np.testing.assert_allclose(n["band90"], np.quantile(n["scores"], [0.05, 0.95]))
    assert m["grid"]["p95"] == pytest.approx(a["models"]["pb"]["r2"])
    r = b["survival"]["sensitivity"]
    assert 0 <= r["schoenfeld"]["p"] <= 1
    assert (
        len(
            {
                b["transfer"][k]["robustness"]["common"]["windows"]
                for k in ["1000", "1500", "2000"]
            }
        )
        == 1
    )
    for k in ["1000", "1500", "2000"]:
        t = b["transfer"][k]
        assert t["robustness"]["original"]["linear"]["rho"] == pytest.approx(
            t["cuts"]["20"]["speed_adjusted"]["rho"]
        )
    z = b["decisions"]["missing"]
    assert [
        v["loco"]["gm"]["top"]["k"] - v["loco"]["base"]["top"]["k"]
        for v in z["years"].values()
    ] == [37, -5, -6]
    for row, expected in [
        (z["years"]["2024"]["prior"], [140, 1511, 140, 1511]),
        (z["years"]["2025"]["prior"], [41, 672, 39, 552]),
        (z["rookie"], [107, 1500, 103, 1214]),
    ]:
        assert [
            row[k]["top"][field] for k in ["base", "gm"] for field in ["k", "snaps"]
        ] == expected
    assert (
        z["loco"]["gm"]["top"]["differences"]["rate"]["ci95"]
        == b["gm"]["missing"]["pb_500"]["top"]["delta_ci95"]
    )


def test_decision_uncertainty_and_coverage():
    z = b["decisions"]["missing"]
    players = {p["nfl_id"]: p for p in b["players"] if p["missing_either"]}
    assert len(players) == 35
    for key, expected in [
        ("base", (257, 3151)),
        ("gm", (283, 3015)),
        ("grade", (238, 2481)),
    ]:
        top = z["loco"][key]["top"]
        subset = [players[i] for i in top["ids"]]
        assert len(subset) == 11
        k = sum(p["clean_interior_blk_pressures"] for p in subset)
        n = sum(p["clean_interior_snaps"] for p in subset)
        observed = sum(p["clean_interior_snaps"] > 0 for p in subset)
        assert (k, n) == expected[:2]
        assert observed == top["observed"]
        assert top["production"] == pytest.approx(k / 11)
        assert top["availability"] == pytest.approx(observed / 11)
        assert top["opportunity"] == pytest.approx(n / 11)
    for y in (2024, 2025):
        cal = b["rookie"]["years"][str(y)]["1"]["chronological_pb_500_calibration"]
        subset = [
            p for p in b["players"] if p["draft_year"] == y and str(y) in p["seasons"]
        ]
        assert cal["observed"] == sum(p["seasons"][str(y)]["k"] for p in subset)
        assert cal["expected"] == pytest.approx(
            sum(
                p["seasons"][str(y)]["n"] * p["chronological_pb_500"] / 500
                for p in subset
            )
        )


def test_peak_frames():
    for name in ("Byron Murphy II", "Darius Robinson"):
        i = next(p["nfl_id"] for p in b["players"] if p["display_name"] == name)
        tr = next(
            r
            for r in b["drill_trajectories"]
            if r["nfl_id"] == i and r["drill_name"].startswith("FOUR")
        )
        row = next(
            r
            for r in b["movement"]["events"]
            if r["nfl_id"] == i and r["drill"].startswith("FOUR")
        )
        an = np.abs(tr["a_n"]) * 0.9144
        j = np.argmax(an)
        speed = tr["s"][j] * 0.9144
        np.testing.assert_allclose(
            [row["peak_speed"], row["omega"], row["curvature"]],
            [speed, an[j] / speed, an[j] / speed**2],
            atol=3e-5,
        )
        assert sum(an >= np.quantile(an, 0.95)) == row["upper_frames"] == 4


def test_ledger_fields():
    import csv

    with Path("artifacts/claim_ledger.csv").open() as f:
        for row in csv.DictReader(f):
            v = b
            for key in row["bundle_pointer"].split("/")[1:]:
                assert key not in {
                    "nfl_id",
                    "ids",
                    "game_id",
                    "play_id",
                    "frame",
                    "index",
                }
                v = v[int(key)] if isinstance(v, list) else v[key]
            assert v == float(row["exact_value"])


def test_rendered_claim_context():
    """Bind headline comparisons to their population, source and display precision."""
    import runpy

    page = runpy.run_path("scripts/build_kaggle_submission.py")["visible_text"]()
    z = b["benchmarks"]["100"]
    c = z["complete"]["traditional"]
    r = c["r2"]
    assert (
        f"Refitting on the {c['players']} complete-measurement tackles ({c['snaps']:,} snaps) put traditional drills alone at {r['base']:+.3f}, versus {r['dt']:+.3f} with tackle PB"
        in page
    )
    assert f"{r['dl']:+.3f} using pre-draft all-DL peers" in page
    g = b["movement"]["grid"]
    assert f"p90 scores {g['p90']:+.3f}, p99 {g['p99']:+.3f}" in page
    s = b["survival"]
    assert (
        "rookie HRs were {:.2f} (2023), {:.2f} (2024), and {:.2f} (2025)".format(
            *(s["rookie_years"][str(y)]["strict"]["hr"] for y in range(2023, 2026))
        )
        in page
    )
    q = b["decisions"]["missing"]
    r = q["years"]["2025"]["prior"]

    def count(key):
        top = r[key]["top"]
        return f"{top['k']}/{top['snaps']}"

    assert f"pressures slipped from {count('base')} to {count('gm')}" in page
    d = q["loco"]["gm"]["top"]["differences"]
    rate = d["rate"]
    assert (
        f"a {rate['delta'] * 100:+.2f} percentage-point gain across 100,000 paired player draws (95% interval {100 * rate['ci95'][0]:+.2f} to {100 * rate['ci95'][1]:+.2f})"
        in page
    )
    assert (
        f"total production moved just {d['production']['delta']:+.2f} pressures per pick"
        in page
    )
    assert (
        f"operational GM R² was {z['models']['gm']['r2']:+.3f}".replace("-", "−")
        in page
    )
    assert f"{z['players']} reached 100 opportunities" in page
    assert 1750 < len(page.split()) <= 1850


def test_heavy_and_peer_summaries():
    heavy = b["sensitivity"]["heavy"]
    assert (heavy["players"], heavy["exposure"]) == (30, 9035)
    assert heavy["pb"]["r2"] == pytest.approx(0.275, abs=0.0005)
    for cut in ["20", "100"]:
        z = b["benchmarks"][cut]
        for k, peer in z["peers"].items():
            t, a = {
                "primary": ("bayes", "bayes_dl"),
                "standalone": ("pb", "dl_pb"),
            }.get(k, (k + "_dt", k + "_dl"))
            assert peer["tackle"] == z["models"][t]["r2"]
            assert peer["all_dl"] == z["models"][a]["r2"]
            assert peer["change"] == pytest.approx(peer["all_dl"] - peer["tackle"])
