"""Compare normalized cause-specific fits to the frozen clock interpretation."""

import json
import runpy
from pathlib import Path

import numpy as np
from phonebooth.clocks import adjudicate, normalize
from phonebooth.discovery import AN
from phonebooth.incidence import survival
from phonebooth.models.survival import hazard
from phonebooth.timing import KEY, timeline


def context_checks(frame, fit):
    import pandas as pd
    from lifelines import CoxPHFitter
    from lifelines.statistics import proportional_hazard_test
    from phonebooth.discovery import BASE
    from phonebooth.models.survival import cox
    from phonebooth.validation import transform

    f = frame.copy()
    f["experience"] = f.reg_year - f.draft_year
    f["missing"] = f.time_to_throw.isna().astype(float)
    cols = [
        *BASE,
        "down",
        "yards_to_go",
        "number_of_pass_rushers",
        "is_play_action",
        "is_rpo",
        "time_to_throw",
        "missing",
    ]
    x = transform(f[cols].astype(float), f[cols].astype(float))[0]

    def indicators(c):
        return pd.get_dummies(f[c], drop_first=True, dtype=float).to_numpy()

    x = np.column_stack([x, indicators("offense_formation"), f[AN]])

    def adjusted(extra):
        b, se = cox(
            np.column_stack([extra, x]),
            f["T"].to_numpy(),
            f.blocked.to_numpy(float),
            f.nfl_id,
        )
        return {
            "hr": np.exp(b[-1]),
            "ci95": np.exp(b[-1] + np.array([-1, 1]) * 1.96 * se[-1]),
            "players": f.nfl_id.nunique(),
            "n": len(f),
            "k": f.blocked.sum(),
        }

    # Ancillary Efron fit for a rank-time scaled Schoenfeld diagnostic.
    z = pd.DataFrame(x, columns=[f"x{i}" for i in range(x.shape[1] - 1)] + ["pb"])
    z = z.loc[:, z.std() > 1e-9].assign(
        duration=f["T"].to_numpy(),
        event=f.blocked.to_numpy(),
        player=f.nfl_id.to_numpy(),
    )
    model = CoxPHFitter(penalizer=1 / len(f)).fit(
        z, "duration", "event", cluster_col="player"
    )
    ph = proportional_hazard_test(model, z, time_transform="rank").summary.loc["pb"]
    return {
        "draft": adjusted(indicators("draft_year")),
        "season_experience": adjusted(
            np.column_stack([indicators("reg_year"), indicators("experience")])
        ),
        "omit2024": fit(f[f.draft_year != 2024], True),
        "schoenfeld": {
            "method": "Efron, player clusters, rank time, PB",
            "statistic": ph.test_statistic,
            "p": ph.p,
        },
    }


def run():
    core = runpy.run_path("experiments/10_draft2_reconciliation.py")
    db, d, _, _, f, *_ = core["canonical"]()
    raw, diag = timeline(db, d)
    raw = raw.merge(
        f[
            KEY
            + [
                "time_to_throw",
                "number_of_pass_rushers",
                "is_play_action",
                "is_rpo",
                "is_screen_pass",
            ]
        ],
        on=KEY,
        validate="1:1",
    )
    s, a = normalize(raw)
    fit = runpy.run_path("experiments/07_nflverse_context.py")["hazard"]
    out = survival(s, fit, hazard)
    out["historical"] = out.pop("primary")
    for row in out["rookie_years"].values():
        row["historical"] = row.pop("primary")
    out["clocks"] = {
        **diag,
        "after_stop": a.after.sum(),
        "after_forward": a.after_forward.sum(),
        "ties": a.tie.sum(),
        "raw_after_stop": a.raw_after.sum(),
        "raw_after_forward": a.raw_forward.sum(),
    }
    out["missing_anchors"] = (
        db.sql(
            "select game_id,play_id,nfl_id,anchors from clocks where coalesce(anchors,0)<>1"
        )
        .df()
        .to_dict("records")
    )
    out["throw_mean"] = f.time_to_throw.mean()
    out["throw_n"] = f.time_to_throw.count()
    z = s.assign(**{AN: (s[AN] - s[AN].mean()) / out["scale"]})
    exact = adjudicate(z)
    checks = context_checks(exact, fit)
    for tag, sub in [
        ("reverse", adjudicate(z, False)),
        (
            "early",
            exact.assign(
                T=exact["T"].clip(upper=2.5), blocked=exact.blocked * exact["T"].le(2.5)
            ),
        ),
        ("late", exact[exact["T"] > 2.5]),
        ("game", exact.assign(nfl_id=exact.game_id)),
        ("intersection", exact.assign(nfl_id=exact.game_id * 1000000 + exact.nfl_id)),
    ]:
        checks[tag] = fit(sub, True)
        checks[tag]["clusters"] = checks[tag]["players"]
        checks[tag]["players"] = exact.loc[sub.index, "nfl_id"].nunique()
    main = out["strict"]["all"]
    se = np.sqrt(
        main["se"] ** 2 + checks["game"]["se"] ** 2 - checks["intersection"]["se"] ** 2
    )
    checks["two_way_ci95"] = main["hr"] * np.exp(np.array([-1, 1]) * 1.96 * se)
    out["sensitivity"] = checks
    out["rush_audit"] = (
        exact.groupby("number_of_pass_rushers")
        .blocked.agg(["size", "sum"])
        .assign(recorded=s.groupby("number_of_pass_rushers").blocked.sum())
        .to_dict("index")
    )
    print(out["clocks"], out["strict"], checks, flush=True)
    assert [
        a.raw_forward.sum(),
        a.after_forward.sum(),
        a.raw_after.sum(),
        a.after.sum(),
        a.after_four.sum(),
    ] == [15, 0, 29, 19, 82]
    assert [out["strict"][k]["k"] for k in ["all", "four", "blitz", "interaction"]] == [
        444,
        339,
        96,
        435,
    ]
    assert checks["reverse"]["k"] == 429
    assert [v["by3"] for v in out["curves"].values()] == [143, 106, 36]
    out["fresh_board"], out["fit_log"] = runpy.run_path(
        "experiments/14_draft3_generalization.py"
    )["generate"]()
    out["clock_audit"] = a.to_dict("records")
    Path("artifacts/metrics/11_draft3_timing.json").write_text(
        json.dumps(core["clean"](out), allow_nan=False)
    )


if __name__ == "__main__":
    from phonebooth.runchain import stage

    stage(11, run)
