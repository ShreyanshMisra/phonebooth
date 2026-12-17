"""Tied-time Aalen–Johansen for player pressure versus observed opportunity end."""

import numpy as np

from .discovery import AN


def endpoints(s):
    t = s.ttp.to_numpy()
    stop = s.stop.to_numpy()
    assert np.isfinite(stop).all() and (stop > 0).all()
    event = (s.blocked.to_numpy() == 1) & (t <= stop + 1e-8) & (t <= 4)
    # All exits before four seconds are observed competing events.
    return np.where(event, t, np.minimum(stop, 4)), event, (~event) & (stop <= 4)


def aj(times, event, exit_event, grid):
    """CIF(t) = sum_{u<=t} S(u-) d_pressure(u)/Y(u), handling ties jointly."""
    unique, i, n = np.unique(times, return_inverse=True, return_counts=True)
    at_risk = n[::-1].cumsum()[::-1]
    d = np.bincount(i, weights=event)
    exits = np.bincount(i, weights=exit_event)
    before = np.r_[1, np.cumprod(1 - (d + exits) / at_risk)[:-1]]
    return np.r_[0, np.cumsum(before * d / at_risk)][
        np.searchsorted(unique, grid, side="right")
    ]


def curves(s):
    cut = s.drop_duplicates("nfl_id")[AN].quantile([0.25, 0.75]).to_numpy()
    groups = np.select(
        [s[AN] >= cut[1], s[AN] <= cut[0]], ["top", "bottom"], default="middle"
    )
    out = {}
    for tag in ["top", "middle", "bottom"]:
        g = s[groups == tag]
        t, e, x = endpoints(g)
        # Exact event times and a 100 ms evaluation grid. Before 4s there is
        # no independent censoring, so clustered event counts give exact AJ
        # bootstrap curves. Verify this identity against the full recursion.
        grid = np.union1d(np.arange(41) / 10, t[e])
        cif = aj(t, e, x, grid)
        ids, owner, n = np.unique(g.nfl_id, return_inverse=True, return_counts=True)
        counts = np.array(
            [
                (np.sort(t[e & (owner == i)])).searchsorted(grid, side="right")
                for i in range(len(ids))
            ]
        )
        np.testing.assert_allclose(cif, counts.sum(0) / len(t), atol=1e-12)
        w = np.random.default_rng(2027).multinomial(
            len(ids), np.ones(len(ids)) / len(ids), size=2000
        )
        bands = np.quantile((w @ counts) / (w @ n)[:, None], [0.025, 0.975], axis=0)
        out[tag] = {
            "players": len(ids),
            "snaps": len(t),
            "events": e.sum(),
            "by3": (e & (t <= 3)).sum(),
            "raw3": ((g.blocked == 1) & (g.ttp <= 3)).sum(),
            "at3": cif[grid.searchsorted(3)],
            "t": grid,
            "cif": cif,
            "low": bands[0],
            "high": bands[1],
        }
    return out


def survival(s, hazard, old_hazard):
    def standardize(z):
        a = z[AN]
        return z.assign(**{AN: (a - a.mean()) / a.std(ddof=0)})

    raw = s.copy()
    full = standardize(raw)
    strict = full.copy()
    strict["T"], event, _ = endpoints(full)
    strict["blocked"] = event.astype(int)
    rookie = full.draft_year == full.reg_year
    eligible = rookie & (rookie.groupby(full.nfl_id).transform("sum") >= 40)

    def forest(f):
        r = f.number_of_pass_rushers
        return {
            key: hazard(f[mask], True, key == "interaction")
            for key, mask in [
                ("all", r.notna()),
                ("rookie", eligible),
                ("four", r == 4),
                ("blitz", r >= 5),
                ("interaction", r >= 4),
                ("positive_rush", r > 0),
            ]
        }

    base = forest(full)
    exact = forest(strict)
    legacy = raw[eligible & (raw.draft_year == 2025)]
    _, _, _, b, se, _ = old_hazard(legacy, legacy, [AN])

    def after(col):
        return (raw.blocked == 1) & (raw.ttp > col + 1e-8)

    flags = {
        "post_stop": after(raw.stop),
        "post_forward": after(raw.forward_s),
        "post_release": after(raw.release_s),
        "post_four": after(4),
        "zero_rushers": raw.number_of_pass_rushers.eq(0),
    }
    audit = {
        key: raw.loc[
            mask,
            ["game_id", "play_id", "nfl_id", "blocked", "ttp", "stop", "pass_result"],
        ].to_dict("records")
        for key, mask in flags.items()
    }
    return {
        "curves": curves(raw),
        "primary": base,
        "strict": exact,
        "no_throw": {
            key: hazard(frame, False)
            for key, frame in [("all", full), ("strict", strict)]
        },
        "rookie2025_legacy": {
            "players": legacy.nfl_id.nunique(),
            "snaps": len(legacy),
            "k": legacy.blocked.sum(),
            "hr": np.exp(b[8]),
            "ci95": np.exp(b[8] + np.array([-1, 1]) * 1.96 * se[8]),
        },
        "rookie_years": {
            str(y): {
                tag: hazard(frame[eligible & (frame.draft_year == y)], True)
                for tag, frame in [("primary", full), ("strict", strict)]
            }
            for y in [2023, 2024, 2025]
        },
        "audit": audit,
        "rush_counts": raw.number_of_pass_rushers.value_counts().to_dict(),
        "scale": raw[AN].std(ddof=0),
    }
