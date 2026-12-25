"""Depth-two paths, Wasserstein templates and convolutional benchmarks."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from ..discovery import AN, BASE, PB
from ..kinematics import frames
from ..validation import logits
from .nested import YEARS, scale


def signature(points):
    """Two level-one increments, Lie bracket coefficient, and uncentered line integral."""
    p = np.asarray(points)
    delta = p[-1] - p[0]

    def area(q):
        return 0.5 * (q[:-1, 0] @ q[1:, 1] - q[:-1, 1] @ q[1:, 0])

    return np.r_[delta, area(p - p[0]), area(p)]


def paths(tracks, d):
    rows = []
    cloud = {}
    series = {}
    subset = tracks[tracks.nfl_id.isin(d.index) & tracks.drill_name.isin(PB)]
    for (pid, drill, event), rep in subset.groupby(
        ["nfl_id", "drill_name", "event_id"]
    ):
        f = frames(rep.sort_values("frame_id")[["x", "y"]])
        if len(f) < 2:
            continue
        xy = f[["a_t", "a_n"]].to_numpy()
        rows.append([pid, drill, *signature(xy)])
        cloud.setdefault(pid, []).append(xy)
        arr = np.zeros((4, 128), dtype=np.float32)
        loc = f.index.to_numpy() - 2
        keep = loc < 128
        arr[:, loc[keep]] = f[["s", "a_t", "a_n", "kappa"]].to_numpy()[keep].T
        series.setdefault(pid, []).append(arr)
    sig = pd.DataFrame(rows, columns=["nfl_id", "drill", "dx", "dy", "lie", "area"])
    sig = sig.groupby(["nfl_id", "drill"]).mean().groupby(level=0).mean()
    return d.join(sig), [np.vstack(cloud[i]) for i in d.index], series


def proximity(clouds, rates, train, query):
    """Cross-fit templates so a training player's label never enters its own score."""
    import ot

    order = train[np.argsort(rates[train])]
    m = max(1, len(train) // 3)
    rng = np.random.default_rng(2027)
    init = np.vstack([clouds[i] for i in train])
    init = init[rng.choice(len(init), 24, replace=False)]
    distances = []
    for group in [order[:m], order[-m:]]:
        locations = [clouds[i] for i in group]
        weights = [np.full(len(c), 1 / len(c)) for c in locations]
        center = ot.lp.free_support_barycenter(
            locations, weights, init.copy(), numItermax=60, stopThr=1e-7
        )
        distances.append(
            [
                np.sqrt(
                    max(
                        0.0,
                        ot.emd2(
                            [], [], ot.dist(center, clouds[i], metric="sqeuclidean")
                        ),
                    )
                )
                for i in query
            ]
        )
    return np.subtract(*distances)


def transport(clouds, rates, tr, te):
    a = np.array([proximity(clouds, rates, tr[tr != i], [i])[0] for i in tr])
    return a, proximity(clouds, rates, tr, te)


def rocket(series, ids, tr, te):
    from aeon.transformations.collection.convolution_based import MiniRocket

    reps = np.stack([r for i in tr for r in series[ids[i]]])
    model = MiniRocket(n_kernels=10000, n_jobs=1, random_state=2027).fit(reps)

    def design(rows):
        lengths = [len(series[ids[i]]) for i in rows]
        features = np.asarray(
            model.transform(np.stack([r for i in rows for r in series[ids[i]]]))
        )
        return np.vstack(
            [part.mean(0) for part in np.split(features, np.cumsum(lengths)[:-1])]
        )

    a, b = design(tr), design(te)
    sc = StandardScaler().fit(a)
    return sc.transform(a), sc.transform(b)


def pfn(tasks):
    # The v2 client uses sklearn's pre-1.6 validation interface. Isolate it from aeon.
    worker = Path(__file__).with_name("pfn_worker.py")
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "inputs.npz"
        dest = Path(tmp) / "outputs.npz"
        np.savez(
            src,
            **{
                f"{name}_{i}": v
                for name, values in tasks.items()
                for i, v in enumerate(values)
            },
        )
        env = {**os.environ, "PYTHONPATH": str(Path("data/pfn_deps").resolve())}
        subprocess.run(
            [sys.executable, str(worker), str(src), str(dest)], env=env, check=True
        )
        with np.load(dest) as pred:
            return dict(pred)


def compare(d, clouds, series, refs):
    keys = ["ot", "ot_an", "rocket_ridge", "pfn_base", "pfn_an", "pfn_rocket"]
    outputs = {key: np.zeros(len(d)) for key in keys}
    rates = (d.k / d.n).to_numpy()
    tasks = {}
    splits = {}
    for year in YEARS:
        print("Frontier fold", year, flush=True)
        te = np.where(d.draft_year == year)[0]
        tr = np.where(d.draft_year != year)[0]
        splits[year] = te
        a, b = transport(clouds, rates, tr, te)
        for name, cols in [("ot", BASE), ("ot_an", BASE + [AN])]:
            x = d[cols].to_numpy(float)
            train, test = scale(
                np.column_stack((x[tr], a))[None], np.column_stack((x[te], b))[None]
            )
            penalty = refs["controls"]["folds"][str(year)]["l2"]
            outputs[name][te] = expit(
                logits(train, test, d.k.to_numpy()[tr], d.n.to_numpy()[tr], penalty)[0][
                    0
                ]
            )
            tasks[f"pfn_{'base' if name == 'ot' else 'an'}_{year}"] = (
                train[0, :, 1:-1],
                test[0, :, 1:-1],
                rates[tr],
            )
        u, v = rocket(series, d.index.to_numpy(), tr, te)
        ridge = Ridge(alpha=u.shape[1], solver="cholesky").fit(
            u, rates[tr], sample_weight=d.n.to_numpy()[tr] / d.n.to_numpy()[tr].mean()
        )
        outputs["rocket_ridge"][te] = ridge.predict(v)
        pca = PCA(n_components=min(len(tr) - 1, 10), svd_solver="full").fit(u)
        tasks[f"pfn_rocket_{year}"] = (pca.transform(u), pca.transform(v), rates[tr])
    for name, values in pfn(tasks).items():
        key, year = name.rsplit("_", 1)
        outputs[key][splits[int(year)]] = values
    return outputs
