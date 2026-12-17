"""10 Hz positions (yd), centered differences, then SI rep summaries.

Second-order 2.5 Hz Butterworth, forward/backward sosfiltfilt (zero phase).
Normal acceleration is (vx*ay - vy*ax)/||v|| from the path, not torso bearing.
Use 1.5 < speed < 12.5 yd/s and |at|, |an| < 25 yd/s². On the three
noiseless six-yard circles the worst mean and p95 magnitude errors are
0.836% and 0.855%. Boundary frames have larger errors. These are numerical
checks, not estimates of athlete tracking error.
"""

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

SOS = butter(2, 2.5, fs=10, output="sos")
YD = 0.9144
LB = 0.453592
COLUMNS = ["vx", "vy", "s", "ax", "ay", "a_t", "a_n", "kappa"]


def frames(xy, *, sos=SOS):
    xy = np.asarray(xy, float)
    if len(xy) < 10 or not np.isfinite(xy).all():
        return pd.DataFrame(columns=COLUMNS, dtype=float)
    pos = sosfiltfilt(sos, xy, axis=0)
    vel = (pos[2:] - pos[:-2]) * 5
    acc = (vel[2:] - vel[:-2]) * 5
    v = vel[1:-1]
    s = np.linalg.norm(v, axis=1)
    t = v / np.maximum(s[:, None], 1e-12)
    at = (acc * t).sum(axis=1)
    an = t[:, 0] * acc[:, 1] - t[:, 1] * acc[:, 0]
    k = np.abs(an) / np.maximum(s * s, 1e-6)
    keep = (s > 1.5) & (s < 12.5) & (abs(at) < 25) & (abs(an) < 25)
    return pd.DataFrame(
        np.column_stack((v, s, acc, at, an, k)),
        columns=COLUMNS,
        index=np.arange(2, len(pos) - 2),
    ).loc[keep]


def features(rep, weight):
    """Raw baselines use vendor s and a on the same retained frames."""
    f = frames(rep[["x", "y"]])
    if len(f) < 2:
        return None
    raw = rep.iloc[f.index]
    mass = weight * LB
    an = f.a_n.to_numpy() * YD
    at = f.a_t.to_numpy() * YD
    p95 = np.quantile(abs(an), 0.95)

    def side(a):
        return np.quantile(a, 0.95) if len(a) else 0.0

    pos, neg = side(an[an > 0]), side(-an[an < 0])
    weak = min(pos, neg)
    speed = raw.s.max() * YD
    accel = raw.a.quantile(0.9) * YD
    return {
        "p95_an": p95,
        "fc_area": np.sqrt(max(np.linalg.det(np.cov(at, an)), 0)),
        "force_an_N": mass * p95,
        "p95_kappa": f.kappa.quantile(0.95) / YD,
        "v_at_peak_an": f.s.iloc[np.argmax(abs(an))] * YD,
        "an_pos_p95": pos,
        "an_neg_p95": neg,
        "strong_side_an": max(pos, neg),
        "kappa_at_peak_an": f.kappa.iloc[np.argmax(abs(an))] / YD,
        "radius_yd": 1 / max(f.kappa.quantile(0.95), 1e-12),
        "weak_side_an": weak,
        "lr_symmetry": weak / max(pos, neg, 1e-12),
        "raw_max_s": speed,
        "raw_p90_a": accel,
        "force_raw_a_N": mass * accel,
        "mom_raw_s": mass * speed,
    }


def repetitions(tracks, weights):
    records = []
    for (pid, event, drill), rep in tracks.groupby(
        ["nfl_id", "event_id", "drill_name"]
    ):
        rep = rep.sort_values("frame_id")
        if not (rep.frame_id.diff().dropna() == 1).all():
            continue
        values = features(rep, weights.loc[pid])
        if values is not None:
            records.append(dict(nfl_id=pid, event_id=event, drill_name=drill, **values))
    if not records:
        raise ValueError("No eligible player reps")
    return pd.DataFrame(records)
