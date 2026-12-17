import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from phonebooth.models.hierarchical_advanced import BASE, DRILL, inputs, predict

gm = runpy.run_path("experiments/09_gm_decision_engine.py")
audit = runpy.run_path("experiments/08b_uncertainty_and_influence.py")


def test_clustered_scores():
    data = pd.DataFrame(
        {"k": [1, 2, 3], "n": [10, 10, 20], "draft_year": [2023, 2023, 2024]}
    )
    # A change in the held-out class cannot move its own reference.
    old = audit["mean_oof"](data)
    data.loc[0, "k"] = 8
    new = audit["mean_oof"](data)
    np.testing.assert_allclose(new[:2], old[:2])
    assert new[2] == 0.5
    b = audit["bootstrap"](np.zeros(3), data.n.to_numpy())
    assert b["ci"] == [0, 0] and b["positive"] == 0


def test_unique_plays_and_fold_exclusion():
    data = pd.DataFrame(
        {
            "game_id": 1,
            "play_id": [1, 1, 2],
            "draft_year": [2023, 2024, 2023],
            "blocked": [0, 1, 0],
            "epa": 1,
            "wpa": 0,
            "down": 3,
            "yards_to_go": 7,
            "yard": 22,
        }
    )
    assert gm["collapse"](data).blocked.tolist() == [1, 0]
    assert gm["collapse"](data, 2024).play_id.tolist() == [2]


def test_single_drill_and_unseen_response():
    x = pd.DataFrame({c: [1.0, 2.0] for c in BASE + DRILL}).assign(
        n=50, k=4, draft_year=2023
    )
    x.loc[0, DRILL[0]] = np.nan
    assert inputs(x, None, "latent")["obs_mask"].tolist() == [[0, 1], [1, 1]]
    p = {
        "alpha": np.zeros(8),
        "gamma": np.ones((8, 6)),
        "sigma": np.ones((8, 2)),
        "tau": np.ones(8),
        "beta": np.ones(8),
        "year": np.zeros((8, 3)),
        "sy": np.ones(8),
    }
    a = predict(x, x, None, "latent", p)
    b = predict(x, x.drop(columns=["n", "k"]), None, "latent", p)
    np.testing.assert_array_equal(a, b)
    assert np.isfinite(b).all()
    with pytest.raises(AssertionError):
        gm["prospect_fold"](None, x, x, None, 2023)


def test_published_board():
    path = Path("artifacts/tables/predraft_gm_board.csv")
    if not path.exists():
        pytest.skip("Run experiment 09 for the board check")
    b = pd.read_csv(path)
    assert len(b) == b.nfl_id.nunique() == 52
    assert b.pb_500.between(b.predictive_p05, b.predictive_p95).all()
    assert b.chronological_pb_500.isna().equals(b.draft_year.eq(2023))
    assert b.realized_rate.isna().equals(b.realized_interior_snaps.eq(0))
