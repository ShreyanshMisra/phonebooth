import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from phonebooth.models.foundation import signature, transport
from phonebooth.models.survival import bins, cox, partial_ll
from phonebooth.models.transformer import (
    HazardTransformer,
    channels,
    cumulative,
    frame_targets,
)


def test_release_and_exact_event_masks():
    y, mask, live = frame_targets(
        np.array([0.8, 1.0, np.nan, 2.5, 1.02]),
        np.array([1.0, 0.9, 1.0, 3.0, 2.0]),
        np.array([1, 1, 0, 1, 0]),
    )
    assert np.array_equal(np.argwhere(y), [[0, 8], [3, 25]])
    assert live.sum(axis=1).tolist() == [8, 9, 10, 25, 11]
    assert mask.sum(axis=1).tolist() == [9, 9, 10, 26, 11]
    assert np.all(~y | mask)
    p = cumulative(np.zeros_like(mask, float), mask)
    assert p[0, -1] == pytest.approx(1 - 2**-9)


def test_transformer_future_invariance():
    torch.manual_seed(21)
    model = HazardTransformer().eval()
    x = torch.randn(3, 26, 12)
    changed = x.clone()
    changed[:, 12:] *= -10
    with torch.no_grad():
        torch.testing.assert_close(
            model(x)[:, :12], model(changed)[:, :12], rtol=0, atol=1e-6
        )
    args = [np.ones((3, 26)) for _ in range(5)]
    before = channels(*args, np.ones(3))
    args[2][:, 12:] = 10
    after = channels(*args, np.ones(3))
    np.testing.assert_equal(before[:, :12], after[:, :12])


def test_breslow_ties_and_bins():
    t = np.array([0.8, 0.8, 1.0, 1.1, 3.6])
    e = np.array([1, 1, 0, 0, 1])
    assert partial_ll(np.zeros(5), t, e) == pytest.approx(-2 * np.log(5))
    i, j, target = bins(t, e)
    assert list(zip(i[target == 1], j[target == 1])) == [(0, 1), (1, 1)]
    assert (j[i == 2] == [0, 1]).all()


def test_cox_against_lifelines():
    from lifelines import CoxPHFitter

    rng = np.random.default_rng(123)
    x = rng.normal(size=(300, 2))
    event = rng.exponential(np.exp(-x[:, 0] * 0.3))
    t = np.minimum(2, event)
    e = (event < 2).astype(int)
    ids = np.arange(300) // 5
    b, se = cox(x, t, e, ids, penalty=0.0)
    fit = CoxPHFitter().fit(
        pd.DataFrame(
            {"a": x[:, 0], "b": x[:, 1], "time": t, "observed": e, "group": ids}
        ),
        "time",
        "observed",
        cluster_col="group",
        robust=True,
    )
    np.testing.assert_allclose(fit.params_, b, atol=0.0001)
    np.testing.assert_allclose(fit.standard_errors_, se, atol=0.001)


def test_signature_and_transport():
    path = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]])
    np.testing.assert_equal(signature(path), [0, 0, 1, 1])
    assert signature(path[::-1])[2] == -1
    rng = np.random.default_rng(2)
    clouds = [rng.normal(size=(25, 2)) + i for i in range(7)]
    labels = np.arange(7.0)
    a, b = transport(clouds, labels, np.arange(6), np.array([6]))
    labels[6] = -100
    x, y = transport(clouds, labels, np.arange(6), np.array([6]))
    np.testing.assert_allclose(a, x)
    np.testing.assert_allclose(b, y)
    assert y[0] > 0


def test_artifacts_if_available():
    root = Path("artifacts")
    files = [
        root / "metrics" / (s + ".json")
        for s in ["03_survival", "04_bayesian", "05_frontier_ml", "06_transformer"]
    ]
    if not all(p.exists() for p in files):
        pytest.skip("Run Phase 2B first")
    s, b, f, t = [json.loads(p.read_text()) for p in files]
    assert s["denominator"] == b["denominator"] == f["denominator"] == t["denominator"]
    assert b["reference"]["exposure"] == f["reference"]["exposure"] == 6665
    for model in b["models"].values():
        assert len({p["nfl_id"] for p in model["forecasts"]}) == 24
        for v in model["diagnostics"].values():
            assert (
                v["rhat_max"] < 1.01
                and v["ess_bulk_min"] > 400
                and not v["divergences"]
            )


@pytest.mark.private_data
def test_private_trace():
    root = Path("artifacts")
    trace = root / "tables/transformer_xpressure_examples.parquet"
    assert trace.exists()
    t = json.loads((root / "metrics/06_transformer.json").read_text())
    d = pd.read_parquet(trace)
    assert d.display_name.nunique() == 4 and len(d) == sum(t["exported"].values()) * 26
    assert d.loc[~(d.live | d.target), "transformer_hazard"].isna().all()
    assert (
        d.groupby(["nfl_id", "game_id", "play_id"])
        .transformer_xPressure.diff()
        .dropna()
        >= 0
    ).all()
    board = pd.read_csv(root / "tables/bayesian_scouting_board.csv")
    assert (
        len(board) == 52
        and board.expected_500.between(board.q05_500, board.q95_500).all()
    )
