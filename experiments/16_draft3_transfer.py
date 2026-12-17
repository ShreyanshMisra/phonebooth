"""Fixed-window game motion. Never smooth through an event or a window boundary."""

import runpy

import numpy as np
import pandas as pd
from phonebooth.clocks import normalize
from phonebooth.discovery import AN, save
from phonebooth.kinematics import YD, frames
from phonebooth.reconciliation import DL, rank_stats
from phonebooth.timing import KEY, timeline
from phonebooth.validation import partial


def robustness(d, rows):
    from scipy.stats import rankdata

    z = rows.groupby("nfl_id").agg(
        game=("an", "median"), speed=("speed", "median"), windows=("an", "size")
    )
    g = d.join(z).query("windows>=20").copy()
    g["y24"] = (g.draft_year == 2024).astype(float)
    g["y25"] = (g.draft_year == 2025).astype(float)
    idx = np.random.default_rng(2027).integers(len(g), size=(2000, len(g)))

    def estimate(cols):
        # Re-rank and refit both residual models in each paired player draw.
        a = g[[AN, "game", *cols]].to_numpy(float)
        x = rankdata(a[np.vstack([np.arange(len(g)), idx])], axis=1)
        y = x[:, :, :2]
        design = np.concatenate([np.ones_like(x[:, :, :1]), x[:, :, 2:]], axis=2)
        r = y - design @ (np.linalg.pinv(design) @ y)
        r /= np.linalg.norm(r, axis=1, keepdims=True)
        rho = (r[:, :, 0] * r[:, :, 1]).sum(1)
        return {"rho": rho[0], "ci95": np.quantile(rho[1:], [0.025, 0.975])}

    return {
        "players": len(g),
        "windows": g.windows.sum(),
        "raw": estimate([]),
        "linear": estimate(["speed", "weight", "draft_year"]),
        "categorical": estimate(["speed", "weight", "y24", "y25"]),
    }


def run():
    e = runpy.run_path("experiments/10_draft2_reconciliation.py")
    db, d, *_ = e["canonical"]()
    raw, _ = timeline(db, d)
    s, _ = normalize(raw)
    data = db.sql(
        """select game_id,play_id,nfl_id,ms-anchor delta,x,y from tracked join clocks using(game_id,play_id,nfl_id) where anchors=1 and ms-anchor between 0 and 2200 order by 1,2,3,4"""
    ).df()
    table = s.set_index(KEY)
    paths = dict(iter(data.groupby(KEY)))
    key = (2025110908, 298, 57137)
    assert table.loc[key].ttp == 2.2 and table.loc[key].blocked == 1
    h = paths[key]
    xy = h[["x", "y"]].to_numpy(float)
    case = frames(xy)
    out = {
        "case": {
            "ids": key,
            "ms": h.delta.to_list(),
            "relative_m": (xy - xy[0]) * YD,
            "frame": case.index.tolist(),
            "an": case.a_n.to_numpy() * YD,
            "at": case.a_t.to_numpy() * YD,
        }
    }
    panels = {}
    for ms in [1000, 1500, 2000]:
        eligible = table[
            (table.stop * 1000 >= ms) & (table.ttp.isna() | (table.ttp * 1000 >= ms))
        ]
        rows = []
        valid = 0
        for k in eligible.index:
            a = paths[k].iloc[: ms // 100 + 1]
            if not np.array_equal(a.delta, np.arange(0, ms + 1, 100)):
                continue
            valid += 1
            f = frames(a[["x", "y"]])
            if len(f) >= 2:
                rows.append(
                    [
                        k[-1],
                        f.a_n.abs().quantile(0.95) * YD,
                        f.s.mean() * YD,
                        table.at[k, "blocked"],
                    ]
                )
                rows[-1].extend([k, len(f)])
        panels[ms] = pd.DataFrame(
            rows, columns=["nfl_id", "an", "speed", "event", "key", "frames"]
        ).set_index("key")
        z = (
            panels[ms]
            .groupby("nfl_id")
            .agg(
                game=("an", "median"),
                speed=("speed", "median"),
                windows=("an", "size"),
                events=("event", "sum"),
            )
        )
        a = d.join(z)
        result = {
            "candidates": len(eligible),
            "continuous": valid,
            "used": len(rows),
            "pressures": z.events.sum(),
            "players": z.to_dict("index"),
            "cuts": {},
        }
        for cut in [1, 20, 100]:
            g = a[a.windows >= cut].assign(k=lambda x: x.game, n=1)
            result["cuts"][cut] = dict(
                players=len(g),
                windows=g.windows.sum(),
                speed_adjusted=partial(
                    g, AN, "game", ["speed", "weight", "draft_year"]
                ),
                **{col: rank_stats(g, col) for col in [AN, DL, "pb_phys_an_mps2"]},
            )
        out[ms] = result
        print(ms, len(rows), result["cuts"][20])
    common = set.intersection(*(set(z.index) for z in panels.values()))
    for ms, z in panels.items():
        out[ms]["robustness"] = {
            "original": robustness(d, z),
            "common": robustness(d, z.loc[z.index.isin(common)]),
            "min5": robustness(d, z[z.frames >= 5]),
        }
    save(e["clean"](out), "16_draft3_transfer")


if __name__ == "__main__":
    from phonebooth.runchain import stage

    stage(16, run)
