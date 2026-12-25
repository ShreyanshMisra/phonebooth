"""Integer time adjudication. Raw audit retains source precision."""

import numpy as np

from .timing import KEY


def normalize(frame):
    d = frame.copy()
    fields = ["ttp", "forward_s", "release_s", "duration", "end_s", "last_s"]
    times = np.rint(d[fields] * 1000)
    assert (
        (d.loc[d.blocked == 1, "ttp"] * 10)
        .sub((d.loc[d.blocked == 1, "ttp"] * 10).round())
        .abs()
        < 1e-4
    ).all()
    stop = times.iloc[:, 2:].where(lambda x: x > 0)
    times["stop"] = stop.min(axis=1)
    assert times.stop.gt(0).all()
    credited = d.blocked.eq(1)
    ties = credited & times.ttp.eq(times.stop)
    raw_after = credited & (d.ttp > d.stop + 1e-8)
    raw_forward = credited & (d.ttp > d.forward_s + 1e-8)
    audit = d.loc[credited, KEY + fields + ["stop"]].assign(
        stop_source=stop.idxmin(axis=1),
        raw_after=raw_after,
        raw_forward=raw_forward,
        tie=ties,
        after=times.ttp > times.stop,
        after_forward=times.ttp > times.forward_s,
        after_four=times.ttp > 4000,
        ttp_ms=times.ttp,
        stop_ms=times.stop,
    )
    d[times.columns] = times / 1000
    d["censor"] = d.stop.clip(upper=4)
    d["T"] = np.where(credited, d.ttp, d.censor)
    return d, audit


def adjudicate(d, pressure_first=True):
    t = np.rint(d.ttp * 1000)
    stop = np.rint(d.stop * 1000)
    event = (
        d.blocked.eq(1) & (t <= 4000) & ((t <= stop) if pressure_first else (t < stop))
    )
    return d.assign(
        T=np.where(event, t, stop.clip(upper=4000)) / 1000, blocked=event.astype(int)
    )
