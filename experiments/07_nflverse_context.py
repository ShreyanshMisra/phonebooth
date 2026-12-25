"""FTN Data via nflverse. See README for attribution and source URLs."""

import numpy as np
import pandas as pd
from phonebooth.discovery import AN, BASE, save
from phonebooth.enrichment import acquire, attach, pfr_rows, roster
from phonebooth.models.nested import benchmark, permutation
from phonebooth.models.survival import cox
from phonebooth.study import references, study
from phonebooth.timing import KEY, timeline
from phonebooth.validation import partial, transform


def roll(d, f):
    return (
        d.drop(columns=["n", "k"])
        .join(f.groupby("nfl_id").blocked.agg(n="size", k="sum"))
        .dropna(subset=["n"])
    )


def hazard(d, clock, interaction=False):
    cols = [
        *BASE,
        "down",
        "yards_to_go",
        "number_of_pass_rushers",
        "is_play_action",
        "is_rpo",
    ]
    frame = d.copy()
    if clock:
        frame["throw_missing"] = frame.time_to_throw.isna().astype(int)
        cols += ["time_to_throw", "throw_missing"]
    frame["pb"] = frame[AN]
    # Keep the exposure unit fixed across different rush strata.
    x, _ = transform(frame[cols].astype(float), frame[cols].astype(float))
    x = np.column_stack(
        [
            x,
            pd.get_dummies(frame.offense_formation, drop_first=True, dtype=float),
            frame.pb,
        ]
    )
    if interaction:
        blitz = (frame.number_of_pass_rushers >= 5).astype(float)
        x = np.column_stack([x, blitz, blitz * frame.pb])
    b, se = cox(x, frame["T"].to_numpy(), frame.blocked.to_numpy(float), frame.nfl_id)
    return {
        "n": len(frame),
        "k": int(frame.blocked.sum()),
        "players": frame.nfl_id.nunique(),
        "hr": np.exp(b[-1]),
        "ci95": np.exp(b[-1] + np.array([-1, 1]) * 1.96 * se[-1]).tolist(),
        "se": se[-1],
    }


def schemes(s):
    s = s.copy()
    s[AN] = (s[AN] - s[AN].mean()) / s[AN].std(ddof=0)
    r = s.number_of_pass_rushers
    masks = {
        "all": r.notna(),
        "le4": r <= 4,
        "3to4": r.between(3, 4),
        "four": r == 4,
        "blitz": r >= 5,
    }
    out = {
        name: {"clock": hazard(s[mask], True), "no_clock": hazard(s[mask], False)}
        for name, mask in masks.items()
    }
    out["blitz_to_four_interaction"] = hazard(s[r >= 4], True, True)
    return out


def validation(db, d):
    rows = pfr_rows(db)
    extra = db.sql("""select distinct nfl_id,reg_year season,prss,qbkd,p.player,p.tm from snaps s join ids i using(nfl_id)
      join 'data/external/advstats_season_def.parquet' p on p.player=i.display_name and s.team_abbr=p.tm and s.reg_year=p.season
      where p.pfr_id is null and p.pos in ('DT','NT','DL','DE')""").df()
    resolved = rows.merge(
        extra,
        on=["nfl_id", "season"],
        how="left",
        validate="1:1",
        suffixes=("", "_team"),
    )
    for c in ["prss", "qbkd"]:
        resolved[c] = resolved[c].fillna(resolved[c + "_team"])
    matched = resolved.dropna(subset=["prss", "qbkd"])
    data = (
        d.drop(columns=["n", "k"])
        .join(matched.groupby("nfl_id")[["n", "interior", "prss", "qbkd"]].sum())
        .dropna(subset=["n"])
    )
    result = {
        "player_seasons": len(rows),
        "by_id": int(rows.prss.notna().sum()),
        "team_recovery": extra.to_dict("records"),
        "matched": len(matched),
        "players": len(data),
        "exposures": int(data.n.sum()),
        "tests": {},
    }
    for minimum in [20, 100]:
        for outcome in ["prss", "qbkd"]:
            sub = data[data.interior >= minimum].copy()
            sub["k"] = sub[outcome]
            sub["rate"] = sub.k / sub.n
            assert (sub.k <= sub.n).all()
            b = benchmark(sub, BASE, {"an": [AN]})
            b["partial"] = partial(sub, AN, "rate", BASE)
            b["permutation"] = permutation(sub, BASE, [AN], b["controls"])
            result["tests"][outcome + str(minimum)] = b
    return result


def main():
    sources = acquire()
    db, d, _, _, _ = study()
    f = attach(db, d)
    a, _ = timeline(db, d)
    context = a.merge(
        f[
            KEY
            + [
                "is_screen_pass",
                "is_rpo",
                "is_play_action",
                "time_to_throw",
                "number_of_pass_rushers",
            ]
        ],
        on=KEY,
        validate="1:1",
    )
    nonscreen = f[f.is_screen_pass.eq(False)]
    clean = roll(d, nonscreen)
    coverage = {}
    for year, g in f.groupby("reg_year"):
        coverage[str(year)] = {
            "snaps": len(g),
            "plays": len(g.drop_duplicates(KEY[:2])),
            "participation": int(g.nflverse_game_id.notna().sum()),
            "ftn": int(g.ftn_play_id.notna().sum()),
            "screens": int(g.is_screen_pass.sum()),
            "rpo": int(g.is_rpo.sum()),
            "throw": int(g.time_to_throw.notna().sum()),
        }
    result = {
        "sources": sources,
        "coverage": coverage,
        "rusher_counts": f.number_of_pass_rushers.value_counts().to_dict(),
        "screen": {},
    }
    for threshold in [20, 100]:
        sub = clean[clean.n >= threshold]
        nr = roll(d, nonscreen[~nonscreen.is_rpo])
        result["screen"][threshold] = {
            "all": references(d[d.n >= threshold]),
            "matched_before": references(d.loc[sub.index]),
            "no_screen": references(sub),
            "no_screen_rpo": references(nr[nr.n >= threshold]),
        }
    result["scheme"] = schemes(context)
    result["scheme_no_screen"] = schemes(context[~context.is_screen_pass])
    result["pfr"] = validation(db, d)
    result["low_snaps"] = roster(db, d)
    save(result, "07_nflverse_context")


if __name__ == "__main__":
    main()
