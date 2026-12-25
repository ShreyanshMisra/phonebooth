"""Join audited, versioned experiment outputs. Fail on stale raw inputs."""

import hashlib
import runpy
from pathlib import Path

import numpy as np
from phonebooth.discovery import save
from phonebooth.runchain import board, read
from phonebooth.verify import reconcile


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    e = runpy.run_path("experiments/10_draft2_reconciliation.py")
    load = e["load"]
    b = load("10_")
    reconcile(b)
    for path, h in b["provenance"]["inputs"].items():
        assert sha(path) == h, path
    db, d, dl, t, f, players, reps = e["canonical"](board())
    b["players"] = e["clean"](players)

    assert e["clean"](reps) == b["repeats"]
    assert e["clean"](e["sensitivity"](d, dl, f, db)) == b["sensitivity"]
    _, case, gm = e["context"](db, d, f)
    b["gm"] = e["clean"](gm)
    assert e["clean"](case) == b["case"]
    np.testing.assert_allclose(
        gm["valuation"]["epa"]["adjusted_prevented"],
        b["gm"]["valuation"]["epa"]["adjusted_prevented"],
    )
    case.update(ttp=round(case["ttp"], 3), stop=round(case["stop"], 3))
    b.update(
        schema_version=4,
        survival=read(11),
        movement=read(12),
        benchmarks=read(13),
        rookie=read(14),
        decisions=read(15),
        transfer=read(16),
        case=e["clean"](case),
    )
    for k in ("ttp", "stop"):
        for rows in b["survival"]["audit"].values():
            for row in rows:
                if row[k] is not None:
                    row[k] = round(row[k], 3)
    for key in ("clock_audit", "fresh_board", "fit_log"):
        b["survival"].pop(key)
    b["survival"]["no_throw"]["historical"] = b["survival"]["no_throw"].pop("all")
    b["provenance"].update(
        draws={
            "paired_models": 10000,
            "pooled_decisions": 100000,
            "other_decisions": 100000,
            "curves": 2000,
            "ranks": 2000,
        },
        analysis="Draft 4",
        bayes_seed=2029,
    )
    for pat in [
        "artifacts/metrics/1[0-6]*json",
        "experiments/*.py",
        "src/bdb/**/*.py",
        "configs/*",
    ]:
        for p in sorted(Path().glob(pat)):
            if p.is_file():
                b["provenance"]["inputs"][str(p)] = sha(p)
    for cut, v in b["benchmarks"].items():
        for model in v["models"].values():
            model.pop("paired", None)
            model.setdefault("training_cut", int(cut))
        assert len(v["pairs"]["folds"]["2024"]["loss"]) == 15
    reconcile(b)
    save(b, "17_draft3_reconciliation")


if __name__ == "__main__":
    from phonebooth.runchain import stage

    stage(17, main)
