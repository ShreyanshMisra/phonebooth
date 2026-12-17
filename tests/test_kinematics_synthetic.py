import numpy as np
import pandas as pd
import pytest
from phonebooth.kinematics import LB, YD, features, frames


@pytest.mark.parametrize("omega", [-1.0, 0.6, 1.6])
def test_circle(omega):
    angle = np.arange(300) * omega / 10
    xy = 6 * np.column_stack((np.cos(angle), np.sin(angle)))
    f = frames(xy)
    assert len(f) == 296
    # Check even the trimmed endpoints in the mean, then each settled frame.
    for name, expected in [
        ("a_n", np.sign(omega) * 6 * omega**2),
        ("a_t", 0),
        ("kappa", 1 / 6),
    ]:
        tolerance = 0.02 * (abs(expected) or 6 * omega**2)
        assert abs(f[name].mean() - expected) < tolerance
        assert (abs(f[name].iloc[10:-10] - expected) < tolerance).all()
    rep = pd.DataFrame(xy, columns=["x", "y"]).assign(s=6 * abs(omega), a=2.0)
    r = features(rep, 300)
    assert np.isfinite(list(r.values())).all()
    assert r["force_an_N"] == pytest.approx(300 * LB * YD * 6 * omega**2, rel=0.02)
    assert r["force_raw_a_N"] == pytest.approx(300 * LB * YD * 2)


@pytest.mark.parametrize(
    "xy",
    [
        np.zeros((50, 2)),
        np.ones((9, 2)),
        np.full((50, 2), np.nan),
        np.full((50, 2), np.inf),
    ],
)
def test_excluded(xy):
    assert frames(xy).empty


def test_straight():
    rep = pd.DataFrame({"x": np.arange(60) * 0.5, "y": 0, "s": 5, "a": 0})
    r = features(rep, 280)
    assert np.isfinite(list(r.values())).all()
    assert r["lr_symmetry"] == r["p95_an"] == 0


def test_path_invariance_and_scaling():
    t = np.arange(300) / 10
    xy = 6 * np.column_stack((np.cos(t), np.sin(t)))
    a = frames(xy)
    b = frames(xy @ np.array([[0.6, -0.8], [0.8, 0.6]]) + [12, -9])
    np.testing.assert_allclose(a[["a_n", "a_t"]], b[["a_n", "a_t"]], atol=1e-10)
    np.testing.assert_allclose(a.a_n, -frames(xy * [1, -1]).a_n, atol=1e-10)
    df = pd.DataFrame(xy, columns=["x", "y"]).assign(s=6, a=6)
    assert features(df, 320)["force_an_N"] == pytest.approx(
        features(df, 160)["force_an_N"] * 2
    )
    noise = xy + np.random.default_rng(2027).normal(0, 0.005, xy.shape)
    assert abs(frames(noise).a_n.abs().mean() - 6) < 0.1
    for v in [1.0, 13.0]:
        assert frames(np.column_stack((t * v, t * 0))).empty


def test_circular_error_definition():
    errs = []
    for speed in [-1, 0.6, 1.6]:
        t = np.arange(300) * speed / 10
        v = frames(6 * np.column_stack((np.cos(t), np.sin(t)))).a_n.abs() / (
            6 * speed**2
        )
        errs.append([abs(v.mean() - 1), abs(v.quantile(0.95) - 1), abs(v - 1).max()])
    mean, p95, worst = np.max(errs, axis=0) * 100
    assert round(mean, 3) == 0.836 and round(p95, 3) == 0.855 and worst > 3
