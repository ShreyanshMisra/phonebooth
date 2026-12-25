"""Cross-check outputs against source rows and independent arithmetic."""

import hashlib
import json
import runpy
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
import pytest
from phonebooth import incidence, kinematics
from phonebooth.models.nested import scale
from phonebooth.reconciliation import MODELS, forecasts, r2
from phonebooth.verify import reconcile

A = Path("artifacts")
X = json.loads((A / "web_bundle.json").read_text())
E = runpy.run_path("experiments/10_draft2_reconciliation.py")
NOTEBOOK = Path("phonebooth_bdb2027.ipynb")


@pytest.fixture(scope="module")
def raw():
    db, d, dl, t, f, players, reps = E["canonical"](
        __import__("phonebooth.runchain", fromlist=["board"]).board()
    )
    yield db, d, t, f
    db.close()


def test_all_players_and_agility(raw):
    _, d, t, f = raw
    reconcile(X)
    assert len(d) == 52 and len(f) == 7429
    assert len(X["drill_trajectories"]) == 103
    for p in X["players"]:
        snaps = f[f.nfl_id == p["nfl_id"]]
        assert len(snaps) == p["clean_interior_snaps"]
        assert snaps.blocked.sum() == p["clean_interior_blk_pressures"]
        assert p["realized_blk_pr"] == (snaps.blocked.mean() if len(snaps) else None)
        assert "reg_blk_pr" not in p
        assert sum(v["k"] for v in p["seasons"].values()) == snaps.blocked.sum()
        assert sum(v["n"] for v in p["seasons"].values()) == len(snaps)
    for year, a in X["agility"].items():
        g = d if year == "pooled" else d[d.draft_year == int(year)]
        assert len(g) == a["n"]
        missing = g[["three_cone", "short_shuttle"]].isna()
        for key, z in [
            ("either", missing.any(axis=1)),
            ("both", missing.all(axis=1)),
            ("three", missing.three_cone),
            ("shuttle", missing.short_shuttle),
        ]:
            assert (z.sum(), z.mean()) == (a["counts"][key], a["rates"][key])
    check = E["movement"](d, t)
    assert min(check["cutoff_rho"].values()) > 0.99
    assert check["cutoff_rho"] == X["movement"]["cutoff_rho"]


@pytest.mark.parametrize(
    "speed,tangential,normal,keep",
    [
        (1.5, 0, 0, False),
        (12.5, 0, 0, False),
        (5, 25, 0, False),
        (5, 0, -25, False),
        (5, 24, 24, True),
    ],
)
def test_qc_edges(monkeypatch, speed, tangential, normal, keep):
    # Set the two centered stencils directly, with exact binary differences.
    xy = np.zeros((13, 2))
    xy[7, 0] = speed / 5
    xy[8] = [tangential / 25, normal / 25]
    monkeypatch.setattr(kinematics, "sosfiltfilt", lambda sos, x, axis: x)
    assert (6 in kinematics.frames(xy).index) == keep


def test_training_only_scale():
    x = np.array([[[1.0], [3.0], [np.nan]]])
    a, b = scale(x, np.array([[[np.nan], [1e6]]]))
    np.testing.assert_allclose(a[0, :, 1], [-np.sqrt(1.5), np.sqrt(1.5), 0])
    assert b[0, 0, 1] == 0
    np.testing.assert_array_equal(a, scale(x, x * 100)[0])


@pytest.mark.parametrize("cut", [20, 100])
def test_predictions_by_id_and_fold(raw, cut):
    _, d, _, _ = raw
    d = d[d.n >= cut]
    models = X["benchmarks"][str(cut)]["models"]
    mean = forecasts(d, [])[0]
    for name, m in models.items():
        p = pd.Series(m["predictions"])
        p.index = p.index.astype(int)
        assert set(p.index) == set(d.index)
        p = p.loc[d.index]
        if name in MODELS:
            np.testing.assert_allclose(forecasts(d, MODELS[name])[0], p, atol=1e-10)
        elif name in ("gm", "combine"):
            np.testing.assert_allclose(
                d["pb_500" if name == "gm" else "combine_only_500"] / 500, p
            )
        assert m["r2"] == pytest.approx(r2(d, p))
        assert m["nll"] == pytest.approx(
            -(d.k * np.log(p) + (d.n - d.k) * np.log(1 - p)).sum() / d.n.sum()
        )
        assert m["brier"] == pytest.approx(
            (d.k * (1 - p) ** 2 + (d.n - d.k) * p**2).sum() / d.n.sum()
        )
        for y, g in d.groupby("draft_year"):
            f = m["folds"][str(y)]
            train = d[d.draft_year != y]
            assert f["training_rate"] == pytest.approx(train.k.sum() / train.n.sum())
            assert f["r2"] == pytest.approx(r2(g, p.loc[g.index]))
            assert f["delta_r2"] == pytest.approx(f["r2"] - r2(g, mean.loc[g.index]))
    changed = d.copy()
    changed.loc[d.draft_year == 2025, "k"] = 0
    mask = d.draft_year == 2025
    np.testing.assert_allclose(
        forecasts(d, MODELS["traditional_pb"])[0][mask],
        forecasts(changed, MODELS["traditional_pb"])[0][mask],
    )


def test_stops_ties_and_late_events():
    z = pd.DataFrame(
        {"ttp": [1, 1, 3, 4, 4.1], "stop": [1, 2, 2, 5, 6], "blocked": [1, 0, 1, 1, 1]}
    )
    t, e, c = incidence.endpoints(z)
    assert e.tolist() == [True, False, False, True, False]
    assert c.tolist() == [False, True, True, False, False]
    np.testing.assert_allclose(
        incidence.aj(t, e, c, [0, 1, 2, 3, 4]), [0, 0.2, 0.2, 0.2, 0.4]
    )


def test_timing_and_valuation(raw):
    db, d, _, f = raw
    s, play, gm = E["context"](db, d, f)
    for attr in ["ttp", "stop"]:
        play[attr] = round(play[attr], 3)
    assert play == X["case"]
    archived = json.loads((A / "metrics/10_draft2_reconciliation.json").read_bytes())[
        "survival"
    ]
    for key in ["primary", "strict"]:
        for label, r in s[key].items():
            assert np.isclose(r["hr"], archived[key][label]["hr"])
            np.testing.assert_allclose(r["ci95"], archived[key][label]["ci95"])
        assert s[key]["interaction"]["n"] == s[key]["four"]["n"] + s[key]["blitz"]["n"]
    assert sum(s["rush_counts"].values()) == 7427
    for name, c in s["curves"].items():
        np.testing.assert_allclose(c["cif"], archived["curves"][name]["cif"])
        assert np.min(np.diff(c["cif"])) >= 0
        assert c["at3"] == pytest.approx(c["by3"] / c["snaps"])
    unique = f[~f.is_screen_pass].groupby(["game_id", "play_id"]).blocked.max()
    assert (len(unique), unique.sum()) == (6514, 519)
    for year, result in gm["chronological"].items():
        prior = f[f.reg_year < int(year)]
        assert result["through"] == int(year) - 1
        assert (prior.groupby("nfl_id").size() >= 20).sum() == result["training"]
        assert d.loc[prior.nfl_id, "draft_year"].max() < int(year)
        assert result["rankings"]["pb_500"]["rho"] == pytest.approx(
            X["gm"]["chronological"][year]["rankings"]["pb_500"]["rho"]
        )
    assert d.loc[d.draft_year == 2023, "chronological_pb_500"].isna().all()


def test_publication_and_layout():
    nb = nbformat.reads(NOTEBOOK.read_text(encoding="utf-8"), as_version=4)
    all_md = "\n".join(c.source for c in nb.cells if c.cell_type == "markdown")
    assert "https://phoneboothnfl.vercel.app/" in all_md
    assert "https://kaggle.com/competitions/nfl-big-data-bowl-2027/writeups/phonebooth" in all_md
    report = json.loads((A / "layout_checks.json").read_text())
    assert set(report) == set("1234567") | {"A1", "cover"}
    for r in report.values():
        assert (
            r["labels_checked"] > 10
            and r["overlaps"] == r["outside"] == r["border"] == 0
        )
        for file, h in r["sha256"].items():
            assert hashlib.sha256((A / "figures" / file).read_bytes()).hexdigest() == h
    by_name = {p["display_name"]: p for p in X["players"]}
    ordered = [
        p
        for p in sorted(
            X["players"],
            key=lambda p: (-p["pb_p95_an_heavyz"], -p["heavy_movement_pct"]),
        )
        if p["pb_drill_count"] == 2
    ]
    rank_of = {p["display_name"]: idx + 1 for idx, p in enumerate(ordered)}
    t1_lines = [
        line
        for line in (A / "tables/table1_scouting_board.md").read_text().splitlines()
        if line.startswith("|")
    ]
    data_rows = [[c.strip() for c in line.strip("|").split("|")] for line in t1_lines[2:]]
    assert len(data_rows) == 10
    for row in data_rows:
        name = row[1].split(" (")[0]
        p = by_name[name]
        assert int(row[0]) == rank_of[name]
        assert row[4:6] == [
            f"{p['heavy_movement_pct']:.1f}",
            str(round(p["pb_force_an_N"])),
        ]
        expected_nfl = (
            f"{p['clean_interior_blk_pressures']}/{p['clean_interior_snaps']} ({p['realized_blk_pr']:.1%})"
            if p["clean_interior_snaps"]
            else "N/A (0 opps)"
        )
        assert row[-1] == expected_nfl
    t_a1_md = (A / "tables/tableA1_pre_draft_peers.md").read_text()
    m = X["benchmarks"]["100"]["models"]
    sp = X["benchmarks"]["100"]["skill_pairs"]["bayes_shrunk"]["heavy"]
    assert f"{m['heavy_pb']['r2']:+.3f}" in t_a1_md
    assert f"+{sp['delta_vs_controls']:.2f} mnat" in t_a1_md


def test_bundle_lineage():
    path = A / "metrics/17_draft3_reconciliation.json"
    src = json.loads(path.read_bytes())
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == X["provenance"]["reconciliation_sha256"]
    )
    for key in src:
        if key not in ("provenance", "_run"):
            assert src[key] == X[key]
    assert (A / "web_bundle.json").read_bytes() == Path(
        "web/public/data/web_bundle.json"
    ).read_bytes()
