"""Cross-check outputs against source rows and independent arithmetic."""

import csv
import hashlib
import json
import re
import runpy
import zipfile
from pathlib import Path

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
P = Path("submission")
B = runpy.run_path("scripts/build_kaggle_submission.py")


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
    text = B["visible_text"]()
    page = B["PREVIEW"].read_text()
    assert re.findall(r"<figcaption>Figure (\d)", page) == list("123456")
    assert page.count("<h1>") == 1 and page.count("<h3>Table") == 2
    assert not re.search(
        r"\b(nan|None|verification|undefined)\b|artifacts/|\.json|\$", text, re.I
    )
    assert "https://phoneboothnfl.vercel.app/" in page
    assert 1750 < len(text.split()) <= 1850
    report = json.loads((A / "layout_checks.json").read_text())
    assert set(report) == set("123456")
    for r in report.values():
        assert r["labels_checked"] > 10 and r["overlaps"] == r["outside"] == 0
        for file, h in r["sha256"].items():
            assert hashlib.sha256((A / "figures" / file).read_bytes()).hexdigest() == h
    for path in (A / "tables_kaggle").glob("*.csv"):
        md = path.with_suffix(".md").read_text()
        rows = list(csv.reader(path.open()))
        assert all("| " + " | ".join(row) + " |" in md for row in rows)
        if path.name.startswith("table1"):
            ordered = sorted(
                X["players"], key=lambda p: (-p["pb_movement_pct"], -p["pb_p95_an_dlz"])
            )
            for row, p in zip(rows[1:], ordered[:5] + ordered[-5:], strict=True):
                assert int(row[0]) == ordered.index(p) + 1
                assert row[1] == f"{p['display_name']} ({p['draft_year']})"
                assert row[4:6] == [
                    f"{p['pb_movement_pct']:.1f}",
                    str(round(p["pb_force_an_N"])),
                ]
                assert row[-1] == (
                    f"{p['clean_interior_blk_pressures']}/{p['clean_interior_snaps']} ({p['realized_blk_pr']:.2%})"
                    if p["clean_interior_snaps"]
                    else "— (0 opps)"
                )
    m = X["benchmarks"]["100"]["models"]
    for key in [
        "bayes",
        "pb",
        "traditional",
        "traditional_pb",
        "mean",
        "gm",
        "combine",
        "dl_pb",
    ]:
        assert f"{m[key]['r2']:+.3f}".replace("-", "−") in text
    for c in X["survival"]["curves"].values():
        rate = f"{c['at3']:.2%}"
        counts = f"({c['by3']}/{c['snaps']:,})"
        assert f"{rate} {counts}" in text or f"{rate} of snaps {counts}" in text
    for p in X["players"]:
        if p["display_name"] in [
            "Byron Murphy II",
            "Darius Robinson",
            "Joshua Farmer",
            "Alfred Collins",
            "T'Vondre Sweat",
        ]:
            counts = f"{p['clean_interior_blk_pressures']}/{p['clean_interior_snaps']}"
            if p["display_name"] == "T'Vondre Sweat":
                counts += " snaps"
            assert f"{counts} ({p['realized_blk_pr']:.2%})" in text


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
    assert (
        json.loads(
            (P / "companion.html")
            .read_text()
            .split('id="bundle" type="application/json">')[1]
            .split("</script>")[0]
        )
        == X
    )
    with zipfile.ZipFile(P / "source.zip") as z:
        assert "src/bdb/models/nested.py" in z.namelist()
        for name in z.namelist():
            assert not name.startswith(("data/", ".env"))
            assert z.read(name) == Path(name).read_bytes()
