import duckdb
import numpy as np
import pandas as pd
import pytest
from phonebooth.discovery import counts, dt, exposure, geometry, save
from phonebooth.kinematics import features
from phonebooth.micro import penetration, slip_angle, windows
from phonebooth.models.nested import (
    GRID,
    benchmark,
    hunt,
    inner,
    loco,
    losses,
    metrics,
    path,
    scale,
)
from phonebooth.validation import logits
from scipy.special import expit


def fixture():
    rng = np.random.default_rng(77)
    n = 24
    return pd.DataFrame(
        {
            "draft_year": np.repeat([2023, 2024, 2025], 8),
            "k": rng.integers(1, 15, n),
            "n": rng.integers(90, 130, n),
            "control": rng.normal(size=n),
            "drill_a": rng.normal(size=n),
            "drill_b": rng.normal(size=n),
            "drill_c": rng.normal(size=n),
        }
    )


def test_exact_loo_path_and_scaling():
    d = fixture().iloc[:9]
    x = d[["control", "drill_a"]].to_numpy(copy=True)
    x[2, 0] = np.nan
    k, n = d.k.to_numpy(), d.n.to_numpy()
    scores = inner(x, k, n)
    total = np.zeros(len(GRID))
    for i in range(len(k)):
        tr = np.arange(len(k)) != i
        a, b = scale(x[tr][None], x[~tr][None])
        z, _ = path(x[tr][None], x[~tr][None], k[tr][None], n[tr][None])
        for j, l2 in enumerate(GRID):
            ref = logits(a, b, k[tr], n[tr], l2)[0][0, 0]
            assert z[0, j, 0] == pytest.approx(ref, abs=1e-8)
            total[j] += losses(ref, k[i], n[i])
    np.testing.assert_allclose(scores, total / n.sum())
    a, b = scale(np.array([[[1.0], [3.0], [np.nan]]]), np.array([[[100.0], [np.nan]]]))
    assert b[0, 1, 1] == 0 and b[0, 0, 1] > 100


def test_nested_selection_ignores_outer_class():
    d = fixture()
    drills = ["a", "b", "c"]
    r = benchmark(d, ["control"], {"a": ["drill_a"]}, drills, True)
    d.loc[d.draft_year == 2025, ["k", "drill_a", "control"]] = [65, -10, 100.0]
    changed = loco(d, ["control"], drills)[1]
    before = r["nested"]["folds"]["2025"]
    after = changed["folds"]["2025"]
    for key in (
        "selected",
        "inner_nll",
        "l2",
        "inner_grid",
        "coefficients",
        "training_rate",
    ):
        assert before[key] == after[key]
    assert before["test_rate"] != after["test_rate"]
    assert before["delta_vs_mean"] != after["delta_vs_mean"]
    assert len(r["controls"]["sweep"]) == 8


def test_scores_and_permutation():
    k, n = np.array([1, 3, 4]), np.array([5, 8, 9])
    z = np.array([-2.0, -0.5, 0.1])
    y = np.concatenate([np.arange(b) < a for a, b in zip(k, n)])
    p = np.repeat(expit(z), n)
    r = metrics(z, k, n)
    assert r["brier"] == pytest.approx(np.mean((y - p) ** 2))
    assert r["nll"] == pytest.approx(-np.mean(np.where(y, np.log(p), np.log1p(-p))))
    d = fixture()
    r = hunt(d, ["control"], {"a": ["drill_a"]}, reps=9)
    t = r["a"]["test"]
    assert t["p"] == (t["exceedances"] + 1) / 10


def test_micro():
    assert slip_angle(359, 1) == 2 and slip_angle(10, 190) == 180
    np.testing.assert_allclose(
        penetration(3, np.array([90, 270]), np.array([1, -1])), [3, 3]
    )
    values = np.array([[1, 2, 3], [4, 5, 6], [np.nan, 1.0, 2.0]])
    r, _ = windows(
        values, 0, 2, np.array([True, False, False]), np.array([True, True, False])
    )
    assert r["difference"] == -3


def test_geometry_and_decomposition():
    t = np.arange(110) * 0.1
    d = pd.DataFrame({"x": 5 * np.cos(t), "y": 5 * np.sin(t), "s": 5.0, "a": 5.0})
    r = geometry(d)
    assert r["box_yd2"] == pytest.approx(100, rel=0.01)
    assert r["reversals_s"] == 0
    f = features(d, 300)
    assert f["strong_side_an"] >= f["weak_side_an"]
    assert f["kappa_at_peak_an"] * f["v_at_peak_an"] ** 2 == pytest.approx(
        f["p95_an"], rel=0.08
    )
    assert f["radius_yd"] == pytest.approx(5, rel=0.02)


def test_interior_denominator(tmp_path, monkeypatch):
    db = duckdb.connect()
    db.execute(
        """create table snaps as select * from (values (1,2023,1,'EDGE'),(1,2024,0,'INTERIOR_LINE')) t(nfl_id,reg_year,blocked,lined_up_position)"""
    )
    players = pd.DataFrame(
        {"nfl_id": [1, 2], "nfl_position": ["DT", "T"], "draft_year": [2023, 2024]}
    ).set_index("nfl_id")
    d = counts(db, dt(players))
    assert d.pct_interior_snaps.iloc[0] == 50
    assert exposure(d, "int", 1).k.sum() == 0 and exposure(d, "rk", 1).k.sum() == 1
    monkeypatch.chdir(tmp_path)
    (tmp_path / "artifacts/metrics").mkdir(parents=True)
    save({"n": np.int64(3)}, "test")
    assert (tmp_path / "artifacts/metrics/test.json").exists()


def test_local_data_contracts(monkeypatch):
    """Optional integration check of role filters, mirror aliases and event timing."""
    import runpy
    from pathlib import Path

    import phonebooth.frontier as frontier
    import phonebooth.micro as micro
    from phonebooth.discovery import BASE, setup
    from phonebooth.io import clean_snaps

    if not Path("data/raw/players.parquet").exists():
        pytest.skip("Private input files unavailable")
    db, people, tracks, reps = setup()
    players = dt(people)
    summarize = runpy.run_path("experiments/02a_calibration_and_geometry.py")[
        "summarize"
    ]
    summary = summarize(tracks, players)
    assert len(summary) == 6
    assert summary["RUN_THE_HOOP_DRILL"]["box_yd2_rank"] == 1
    clean_snaps(db, require_pass_result=False)

    def totals(d, base, signals):
        assert (d.k >= 0).all() and (d.k <= d.n).all()
        return len(d), d.n.sum()

    monkeypatch.setattr(
        frontier,
        "hunt",
        lambda d, base, signals: (
            {name: {} for name in signals} | {"totals": totals(d, base, signals)}
        ),
    )
    monkeypatch.setattr(micro, "hunt", totals)
    defense = frontier.defensive(db, people, reps)
    assert defense["runs"]["run_1"]["totals"] == (42, 5354)
    assert defense["availability"]["totals"] == (52, 1564)
    offense = frontier.offensive(db, people)
    assert len(offense["iol"]) == 7
    assert offense["iol"]["PASS_PRO_MIRROR_DRILL"]["pressure"]["totals"] == (54, 28189)
    info = micro.audit(db, players, BASE)
    assert info["valid_sequences"] == 8956
    assert info["positive"] + info["negative"] == info["n"]
    assert info["frames"] == info["n"] * 26
    assert len(info["rolling_live"]) == 24
    assert (
        info["windows"]["2.0-2.5"]["penetration"]["still_live"]["positive"]
        < info["positive"]
    )
