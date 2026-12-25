"""Phase 2 common data and outcome-independent motion summaries."""

import json
from pathlib import Path

import numpy as np
import yaml

from . import io, panel
from .kinematics import frames

CFG = yaml.safe_load(Path("configs/experiment.yaml").read_text())
BASE = CFG["base"]
DRILLS = CFG["drills"]
PB = CFG["phone"]
AN = "pb_p95_an_dtz"
FORCE = "pb_force_an_dtz"


def save(data, file):
    def convert(x):
        if isinstance(x, np.generic):
            return x.item()
        raise TypeError(type(x))

    Path("artifacts/metrics/" + file + ".json").write_text(
        json.dumps(data, default=convert, allow_nan=False, indent=2) + "\n"
    )


def setup():
    db = io.connect("data/raw")
    people, tracks, reps, _, _ = panel.inputs(db, CFG)
    return db, people, tracks, reps


def dt(people):
    return people[people.nfl_position.isin(["DT", "NT"])]


def geometry(rep):
    f = frames(rep[["x", "y"]])
    signs = np.sign(f.a_n[abs(f.a_n) > 1.5].to_numpy())
    changes = int((np.diff(signs) != 0).sum())
    return {
        "box_yd2": np.ptp(rep.x.to_numpy()) * np.ptp(rep.y.to_numpy()),
        "energy_ratio": abs(f.a_n).mean() / abs(f.a_t).mean(),
        "reversals_s": changes * 10 / len(f),
    }


def counts(db, players):
    db.register("cohort", players.reset_index()[["nfl_id", "draft_year"]])
    t = (
        db.sql("""select nfl_id,count(*) reg_n,sum(blocked) reg_k,
       countif(reg_year=draft_year) rk_n,sum(blocked) filter(where reg_year=draft_year) rk_k,
       countif(lined_up_position='INTERIOR_LINE') int_n,
       sum(blocked) filter(where lined_up_position='INTERIOR_LINE') int_k
       from snaps join cohort using(nfl_id) group by 1""")
        .df()
        .set_index("nfl_id")
    )
    t = t.reindex(players.index).fillna(0)
    t["pct_interior_snaps"] = 100 * t.int_n / t.reg_n.replace(0, np.nan)
    return t


def exposure(d, prefix="reg", minimum=100):
    return (
        d.assign(k=d[prefix + "_k"], n=d[prefix + "_n"])
        .loc[lambda t: t.n >= minimum]
        .copy()
    )
