"""Cross-fitted frame hazards and descriptive bridge to the Combine."""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from phonebooth.discovery import AN, BASE, save
from phonebooth.models.nested import benchmark
from phonebooth.models.transformer import cumulative, dataset, frame_metrics, predict
from phonebooth.study import study
from phonebooth.timing import KEY, timeline
from phonebooth.validation import transform
from scipy.special import expit
from scipy.stats import rankdata


def openmp():
    # macOS wheels can reuse torch's bundled runtime. No system packages needed.
    if sys.platform == "darwin":
        folder = (
            Path(sys.prefix)
            / "lib"
            / f"python{sys.version_info.major}.{sys.version_info.minor}"
            / "site-packages/torch/lib"
        )
        if (folder / "libomp.dylib").exists() and str(folder) not in os.getenv(
            "DYLD_LIBRARY_PATH", ""
        ).split(":"):
            os.environ["DYLD_LIBRARY_PATH"] = (
                str(folder) + ":" + os.getenv("DYLD_LIBRARY_PATH", "")
            )
            os.execv(sys.executable, [sys.executable, *sys.argv])


def association(players, target):
    """Partial rank association adjusted for player controls and held-out fold."""
    d = players.dropna(subset=[AN, target])
    a, _ = transform(d[BASE], d[BASE])
    x = np.column_stack(
        (rankdata(a, axis=0), pd.get_dummies(d.draft_year, dtype=float))
    )
    residual = np.eye(len(d)) - x @ np.linalg.pinv(x)
    signal, outcome = rankdata(d[[AN, target]], axis=0).T
    r = residual @ outcome

    def corr(v):
        z = v @ residual.T
        return (z @ r) / (np.linalg.norm(z, axis=1) * np.linalg.norm(r))

    rng = np.random.default_rng(2027)
    perms = np.tile(signal, (1001, 1))
    for year in d.draft_year.unique():
        idx = (d.draft_year == year).to_numpy()
        perms[1:, idx] = rng.permuted(perms[1:, idx], axis=1)
    rho = corr(perms)
    return {
        "n": len(d),
        "rho": rho[0],
        "p_two_sided": (1 + int((abs(rho[1:]) >= abs(rho[0]) - 1e-12).sum())) / 1001,
    }


def bridge(meta, z, live):
    h = expit(z)
    xp = cumulative(z, live)
    change = np.diff(h, axis=1, prepend=h[:, :1])
    result = {}
    players = meta.drop_duplicates("nfl_id").set_index("nfl_id")[
        ["draft_year", *BASE, AN]
    ]
    for start in [5, 10, 15, 20]:
        s = slice(start, start + 5)
        # Keep only snaps still at risk through the final prediction instant.
        valid = live[:, start + 4]
        table = pd.DataFrame(
            {"nfl_id": meta.nfl_id, "xp": xp[:, s].mean(1), "dh": change[:, s].mean(1)}
        )
        g = table[valid].groupby("nfl_id")
        d = players.join(g.mean()).join(g.size().rename("n")).query("n>=20")
        d = d.assign(k=d.xp * d.n, second=g.xp.apply(lambda a: np.sum(a**2)))
        result[f"{start / 10}-{(start + 5) / 10}"] = {
            "eligible_snaps": int(valid.sum()),
            "xPressure": association(d, "xp"),
            "delta_h": association(d, "dh"),
            "fractional_xpressure": benchmark(d, BASE, {"an": [AN]}),
        }
    return result


def export(meta, forecasts, live, mask, y):
    ids = meta.display_name.isin(
        ["Byron Murphy", "T'Vondre Sweat", "Gervon Dexter", "Darius Robinson"]
    ).to_numpy()
    records = (
        meta.loc[ids, [*KEY, "display_name", "draft_year", "blocked", "ttp", "stop"]]
        .loc[lambda f: f.index.repeat(26)]
        .reset_index(drop=True)
    )
    records["seconds"] = np.tile(np.arange(26) / 10, ids.sum())
    records["live"] = live[ids].ravel()
    records["target"] = y[ids].ravel()
    for name, z in forecasts.items():
        records[name + "_hazard"] = np.where(mask, expit(z), np.nan)[ids].ravel()
        records[name + "_xPressure"] = np.where(mask, cumulative(z, mask), np.nan)[
            ids
        ].ravel()
    records["delta_h"] = records.groupby(KEY).transformer_hazard.diff()
    records.to_parquet(
        "artifacts/tables/transformer_xpressure_examples.parquet", index=False
    )
    return meta.display_name[ids].value_counts().to_dict()


def main():
    db, d, _, _, audit = study()
    target, clocks = timeline(db, d)
    meta, x, y, mask, live = dataset(db, target)
    pred, folds = predict(meta, x, y, mask)
    models = {name: frame_metrics(z[mask], y[mask]) for name, z in pred.items()}
    for model in models.values():
        model["delta_vs_time"] = 1000 * (models["time"]["nll"] - model["nll"])
        model["delta_vs_tree"] = 1000 * (models["lightgbm"]["nll"] - model["nll"])
    result = {
        "denominator": audit,
        "clocks": clocks,
        "snap_count": len(meta),
        "positive_snaps": int(meta.blocked.sum()),
        "events_in_window": int(y.sum()),
        "at_risk_frames": int(mask.sum()),
        "folds": folds,
        "models": models,
        "bridge": {
            name: bridge(meta, pred[name], live) for name in ["transformer", "lightgbm"]
        },
        "exported": export(meta, pred, live, mask, y),
    }
    save(result, "06_transformer")


if __name__ == "__main__":
    openmp()
    main()
