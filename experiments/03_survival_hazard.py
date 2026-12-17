import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from phonebooth import io
from phonebooth.discovery import AN, BASE, FORCE, counts, exposure, save
from phonebooth.models.nested import benchmark
from phonebooth.models.survival import analyze
from phonebooth.study import CONF, references, study
from phonebooth.timing import timeline


def binary(d):
    players = d.drop_duplicates("nfl_id").set_index("nfl_id")[
        ["draft_year", *BASE, AN, FORCE]
    ]
    for_title = {}
    for name, events in [("any", d.blocked), ("by_3_6", d.blocked * (d["T"] < 3.6))]:
        data = players.join(events.groupby(d.nfl_id).agg(k="sum", n="size"))
        for_title[name] = benchmark(data, BASE, {"an": [AN], "force": [FORCE]})
    return for_title


def main():
    db, players, _, _, audit = study()
    d, clocks = timeline(db, players)
    rookie = d[d.draft_year == d.reg_year]
    rookie = rookie[
        rookie.groupby("nfl_id").game_id.transform("size") >= CONF["rookie_min"]
    ]
    strict = d.copy()
    late = (d.blocked == 1) & (d.ttp > d.stop + 1e-8)
    strict.loc[late, "blocked"] = 0
    strict.loc[late, "T"] = strict.loc[late, "censor"]
    administrative = strict.copy()
    administrative.loc[administrative["T"] > CONF["horizon"], "blocked"] = 0
    administrative["T"] = administrative["T"].clip(upper=CONF["horizon"])
    results = {
        "strict_4s": analyze(administrative),
        "denominator": audit,
        "timing": clocks,
        "all": analyze(d),
        "rookie": analyze(rookie),
        "strict_stop": analyze(strict),
        "naive_rookie": binary(rookie),
    }
    io.clean_snaps(db, require_pass_result=False)
    old = counts(db, players)
    old = players[["draft_year", *BASE, AN, FORCE]].join(old)
    results["original_interior_100"] = references(
        exposure(old, "int", CONF["min_snaps"])
    )
    results["primary_interior_100"] = references(
        exposure(players, "int", CONF["min_snaps"])
    )
    q = d.drop_duplicates("nfl_id")[AN].quantile([0.25, 0.75])
    tables = []
    for label, sub in [
        ("bottom", d[d[AN] <= q.iloc[0]]),
        ("top", d[d[AN] >= q.iloc[1]]),
    ]:
        km = KaplanMeierFitter().fit(sub["T"], sub.blocked, timeline=np.arange(41) / 10)
        curve = km.survival_function_.join(km.confidence_interval_)
        curve.columns = ["survival", "lower95", "upper95"]
        curve["quartile"] = label
        curve["players"] = sub.nfl_id.nunique()
        curve["at_risk"] = [int((sub["T"] >= s).sum()) for s in curve.index]
        tables.append(curve)
    pd.concat(tables).rename_axis("seconds").to_csv(
        "artifacts/tables/survival_curves.csv"
    )
    save(results, "03_survival")


if __name__ == "__main__":
    main()
