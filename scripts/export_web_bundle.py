"""Publish only reconciled interior results and representative measured reps."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from phonebooth import kinematics
from phonebooth.verify import reconcile
from scipy.signal import sosfiltfilt

ROOT = Path(__file__).resolve().parents[1]
DRILLS = ("BODY_CONTROL_DRILL", "FOUR_BAG_AGILITY_DRILL")


def pick_rep(rep):
    """Canonical rep: most valid active frames, tie-break earliest event_id."""
    rep = rep.sort_values("frame_id")
    if not (rep.frame_id.diff().dropna() == 1).all():
        return None
    f = kinematics.frames(rep[["x", "y"]])
    if len(f) < 2:
        return None
    return rep, f


def build_trajectories(board_ids, weights):
    tracks = pd.read_parquet(
        ROOT / "data" / "raw" / "combine_tracking.parquet",
        columns=["nfl_id", "event_id", "drill_name", "time", "x", "y", "s", "a"],
    )
    tracks = tracks[(tracks.drill_name.isin(DRILLS)) & (tracks.nfl_id.isin(board_ids))]
    tracks["frame_id"] = (
        pd.to_datetime(tracks.time) - pd.Timestamp("1970-01-01")
    ) // pd.Timedelta("100ms")

    candidates = {}
    for (pid, event, drill), rep in tracks.groupby(
        ["nfl_id", "event_id", "drill_name"]
    ):
        got = pick_rep(rep)
        if got is None:
            continue
        rep, f = got
        key = (pid, drill)
        if key not in candidates or len(f) > candidates[key][2]:
            candidates[key] = (event, rep, len(f))

    out = []
    for (pid, drill), (event, rep, _) in sorted(candidates.items()):
        xy = rep[["x", "y"]].to_numpy(float)
        pos = sosfiltfilt(kinematics.SOS, xy, axis=0)
        f = kinematics.frames(xy)
        idx = f.index.to_numpy()
        t = (idx - idx[0]) / 10.0
        x = pos[idx, 0] - pos[idx[0], 0]
        y = pos[idx, 1] - pos[idx[0], 1]
        feats = kinematics.features(rep, weights.loc[pid])
        out.append(
            {
                "event_id": str(event),
                "drill_name": drill,
                "nfl_id": int(pid),
                "t": t,
                "frame": idx.tolist(),
                "segment": np.cumsum(np.r_[0, np.diff(idx) > 1]).tolist(),
                "excluded": [
                    {
                        "frame": j,
                        "reason": "derivative boundary"
                        if j < 2 or j >= len(pos) - 2
                        else "motion QC",
                    }
                    for j in range(len(pos))
                    if j not in idx
                ],
                "duration": (len(pos) - 1) / 10,
                "x": x,
                "y": y,
                "s": f.s.to_numpy(),
                "a_t": f.a_t.to_numpy(),
                "a_n": f.a_n.to_numpy(),
                "kappa": f.kappa.to_numpy(),
                "p95_an": feats["p95_an"],
                "fc_area": feats["fc_area"],
                "force_an_N": feats["force_an_N"],
            }
        )
    return out


def build():
    source = ROOT / "artifacts/metrics/17_draft3_reconciliation.json"
    from phonebooth.runchain import STATE, verify

    verify(json.loads(STATE.read_bytes()), 18)
    x = json.loads(source.read_text())
    x["provenance"]["run_id"] = x.pop("_run")["run_id"]
    reconcile(x)
    for file, h in x["provenance"]["inputs"].items():
        if hashlib.sha256((ROOT / file).read_bytes()).hexdigest() != h:
            raise ValueError(f"Input changed since reconciliation: {file}")
    x["provenance"]["reconciliation_sha256"] = hashlib.sha256(
        source.read_bytes()
    ).hexdigest()
    df = pd.DataFrame(x["players"]).set_index("nfl_id")
    tracks = build_trajectories(df.index, df.weight)
    for tr in tracks:
        for key in ["x", "y", "s", "a_n", "a_t", "kappa", "t"]:
            tr[key] = np.round(tr[key], 5).tolist()
        p = df.loc[tr["nfl_id"]]
        tag = "bc" if tr["drill_name"] == DRILLS[0] else "fb"
        if p[tag + "_rep_count"] == 1:
            np.testing.assert_allclose(tr["p95_an"], p[tag + "_p95_an_mps2"])
    assert len(tracks) == df.pb_drill_count.sum()
    x["drill_trajectories"] = tracks
    for key, fname in [
        ("p13_robustness", "p13_robustness.json"),
        ("trench_pitch", "trench_pitch.json"),
    ]:
        extra = ROOT / "artifacts" / "metrics" / fname
        if not extra.is_file():
            raise FileNotFoundError(f"Missing required metric artifact: {extra}")
        x[key] = json.loads(extra.read_text(encoding="utf-8"))
    return x


if __name__ == "__main__":
    data = build()
    out = ROOT / "artifacts/web_bundle.json"
    serialized = json.dumps(
        data, separators=(",", ":"), allow_nan=False, default=lambda v: v.item()
    )
    out.write_text(serialized)
    web_out = ROOT / "web/public/data/web_bundle.json"
    if web_out.parent.is_dir():
        web_out.write_text(serialized)
    ledger = ROOT / "artifacts/claim_ledger.csv"
    import csv

    def numbers(obj, key):
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k == "removed" and isinstance(v, list):
                    continue
                if k not in {
                    "ids",
                    "nfl_id",
                    "event_id",
                    "game_id",
                    "play_id",
                    "training",
                    "frame",
                    "index",
                    "added",
                    "shared",
                    "removed_ids",
                    "segment",
                    "frame_id",
                    "all22_cases",
                }:
                    yield from numbers(v, key + "/" + k)
        elif isinstance(obj, list):
            for j, v in enumerate(obj):
                yield from numbers(v, key + "/" + str(j))
        elif isinstance(obj, (float, int)) and not isinstance(obj, bool):
            yield key, obj

    with ledger.open("w") as fp:
        writer = csv.writer(fp)
        writer.writerow(["bundle_pointer", "exact_value"])
        writer.writerows(numbers(data, ""))
    print(len(data["players"]), len(data["drill_trajectories"]), out.stat().st_size)
