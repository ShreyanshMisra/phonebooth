"""No game table is queried until the geometry summaries have been frozen."""

import pandas as pd
from phonebooth import io, panel
from phonebooth.discovery import (
    AN,
    BASE,
    DRILLS,
    FORCE,
    PB,
    counts,
    dt,
    exposure,
    geometry,
    save,
    setup,
)
from phonebooth.models.nested import GRID, benchmark


def summarize(tracks, players):
    rows = []
    for (name, event), r in tracks[tracks.nfl_id.isin(players.index)].groupby(
        ["drill_name", "event_id"]
    ):
        rows.append({"drill": name, **geometry(r.sort_values("frame_id"))})
    group = pd.DataFrame(rows).groupby("drill")
    table = group.mean()
    for c in table.columns.tolist():
        table[c + "_rank"] = table[c].rank(ascending=c == "box_yd2")
    table["reps"] = group.size()
    return table.to_dict("index")


def main():
    db, people, tracks, reps = setup()
    result = {
        "grid": GRID.tolist(),
        "geometry": summarize(tracks, dt(people)),
        "benchmarks": {},
        "interior": {},
    }
    io.clean_snaps(db, require_pass_result=False)
    totals = counts(db, people)
    signals = {"an": [AN], "force": [FORCE]}
    groups = {"dt": dt(people)}
    for w in (280, 285, 290):
        groups[str(w)] = people[
            (people.combine_position == "DL") & (people.combine_weight >= w)
        ].drop(columns="nfl_position")
    for name, group in groups.items():
        d = panel.standardize(group, reps, DRILLS, PB).join(totals)
        if name == "dt":
            actual = (
                db.sql("""select nfl_id,count(*) pass_n,sum(blocked) pass_k from snaps
              where pass_result is not null group by 1""")
                .df()
                .set_index("nfl_id")
            )
            measured = d.join(actual)
            result["no_pass_result"] = {
                "snaps": int(d.reg_n.sum() - measured.pass_n.sum()),
                "pressures": int(d.reg_k.sum() - measured.pass_k.sum()),
            }
            result["pass_only"] = {
                str(cut): benchmark(
                    exposure(measured, "pass", cut), BASE, signals, DRILLS
                )
                for cut in [20, 100]
            }
            result["pass_only"]["matched"] = benchmark(
                exposure(measured).assign(k=lambda t: t.pass_k, n=lambda t: t.pass_n),
                BASE,
                signals,
                DRILLS,
            )
            for prefix, threshold in [("reg", 100), ("reg", 20), ("rk", 40)]:
                sub = exposure(d, prefix, threshold)
                result["benchmarks"][prefix + str(threshold)] = benchmark(
                    sub, BASE, signals, DRILLS, True
                )
        entry = {}
        for prefix in ["reg", "int"]:
            sub = exposure(d, prefix)
            entry[prefix] = benchmark(sub, BASE, signals)
            entry[prefix]["interior_share_mean_pct"] = sub.pct_interior_snaps.mean()
            entry[prefix + "_controlled"] = benchmark(
                sub, BASE + ["pct_interior_snaps"], signals
            )
        entry["player_shares"] = d.loc[d.reg_n > 0, "pct_interior_snaps"].to_dict()
        result["interior"][name] = entry
    band = people[
        (people.combine_position == "DL") & people.weight.between(280, 289)
    ].join(totals)
    band = band.join(db.table("players").df().set_index("nfl_id").display_name)
    fields = [
        "display_name",
        "draft_year",
        "weight",
        "nfl_position",
        "reg_n",
        "int_n",
        "pct_interior_snaps",
    ]
    result["hybrids"] = (
        band[fields]
        .sort_values("weight")
        .astype(object)
        .where(band[fields].notna(), None)
        .to_dict("records")
    )
    save(result, "02a_calibration_geometry")


if __name__ == "__main__":
    main()
