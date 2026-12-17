"""Common exposure contract for Phase 2B."""

import numpy as np
from scipy.special import logit

from . import io, panel
from .discovery import AN, BASE, CFG, DRILLS, FORCE, PB, counts, dt, exposure, setup
from .models.nested import benchmark, metrics

CONF = CFG["phase2b"]


def study():
    db, people, tracks, reps = setup()
    players = dt(people)
    d = panel.standardize(players, reps, DRILLS, PB)
    d = d.join(db.table("players").df().set_index("nfl_id").display_name)
    d["pb_force_an_N"] = (
        reps[reps.drill_name.isin(PB)]
        .groupby(["nfl_id", "drill_name"])
        .force_an_N.mean()
        .groupby(level=0)
        .mean()
    )
    audit = {}
    for label, rule in [("original", False), ("primary", CONF["require_pass_result"])]:
        io.clean_snaps(db, require_pass_result=rule)
        c = counts(db, players)
        audit[label] = {
            p: {
                "n": int(c[p + "_n"].sum()),
                "k": int(c[p + "_k"].sum()),
                "eligible": int((c[p + "_n"] >= CONF["min_snaps"]).sum()),
            }
            for p in ["reg", "int"]
        }
    d = d.join(c)
    d = d.assign(n=d.int_n, k=d.int_k)
    return db, d, exposure(d, "int", CONF["min_snaps"]), tracks, audit


def references(d):
    return benchmark(d, BASE, {"an": [AN], "force": [FORCE]})


def score(d, p, ref):
    r = metrics(
        logit(np.clip(p, 1e-8, 1 - 1e-8)),
        d.k.to_numpy(float),
        d.n.to_numpy(float),
        ref["mean"]["nll"],
    )
    r["delta_vs_controls"] = 1000 * (ref["controls"]["nll"] - r["nll"])
    return r
