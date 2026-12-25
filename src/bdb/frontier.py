"""Frontier outcomes. Missing exposure never becomes a negative label."""

from . import kinematics, panel
from .discovery import AN, BASE, DRILLS, FORCE, PB, counts, dt, exposure
from .models.nested import hunt


def defensive(db, people, reps):
    d = panel.standardize(dt(people), reps, DRILLS, PB).join(counts(db, people))
    active = (
        db.table("player_career_successes").df().set_index("nfl_id").career_games_active
    )
    z = d.assign(k=active, n=17 * (2026 - d.draft_year))
    if not z.k.between(0, z.n).all():
        raise ValueError("Invalid career games")
    x = exposure(d)
    signals = {
        "an": [AN],
        "force": [FORCE],
        "speed": ["pb_v_at_peak_an_dtz"],
        "peak_kappa": ["pb_kappa_at_peak_an_dtz"],
        "p95_kappa": ["pb_p95_kappa_dtz"],
        "radius": ["pb_radius_yd_dtz"],
        "joint": ["pb_v_at_peak_an_dtz", "pb_kappa_at_peak_an_dtz"],
        "speed_p95": ["pb_v_at_peak_an_dtz", "pb_p95_kappa_dtz"],
        "strong": ["pb_strong_side_an_dtz"],
        "weak": ["pb_weak_side_an_dtz"],
        "symmetry": ["pb_lr_symmetry_dtz"],
    }
    pressure = hunt(x, BASE, signals)
    for model, other in [("speed", "peak_kappa"), ("peak_kappa", "speed")]:
        pressure[model]["conditional"] = hunt(
            x, BASE + signals[other], {model: signals[model]}
        )
    return {
        "pressure": pressure,
        "availability": hunt(z, BASE, {k: signals[k] for k in ["weak", "symmetry"]}),
        "runs": runs(db, d),
    }


def runs(db, d):
    db.register("dt_ids", d.reset_index()[["nfl_id"]])
    db.execute("""create or replace temp table defense as
        select p.*,try_cast(player_get_off as double) is null as no_rush,
        (pass_result is null and regexp_matches(lower(play_description),
        'left (end|guard|tackle)|right (end|guard|tackle)|up the middle|rushes')
        and not regexp_matches(lower(play_description),'kneel|spike|punt|kick|scrambl|sack|pass |aborted')) as designed,
        coalesce(try_cast(tackle as int),0) as solo,
        (tackle_for_loss='TRUE')::int as tfl
        from player_play p join games using(game_id) join dt_ids using(nfl_id)
        where season_type='REG' and coalesce(play_nullified_by_penalty,'N')!='Y'
        and team_abbr<>possession_team""")
    audit = (
        db.sql("""select count(*) defensive,countif(no_rush) nonrush,
        countif(no_rush and pass_result is not null) nonrush_pass,
        countif(no_rush and pass_result is null) possible_runs,
        countif(no_rush and designed) runs,countif(designed and not no_rush) runs_with_getoff,
        countif(tfl and sack='1') sack_tfl from defense""")
        .df()
        .iloc[0]
        .to_dict()
    )
    agg = (
        db.sql("""select nfl_id,count(*) all_n,sum(tfl) all_k,
        countif(no_rush and designed) run_n,
        sum(solo) filter(where no_rush and designed) run_k,
        sum(tfl) filter(where no_rush and designed) loss_k,
        countif(designed) broad_n,sum(tfl) filter(where designed) broad_k,
        sum(solo) filter(where designed) broad_tackle_k
        from defense group by 1""")
        .df()
        .set_index("nfl_id")
    )
    t = d.join(agg).assign(loss_n=agg.run_n, broad_tackle_n=agg.broad_n)
    out = {"audit": audit}
    for key in ["run", "loss", "all", "broad", "broad_tackle"]:
        for minimum in [1, 100] if key in ["run", "loss", "all"] else [1]:
            out[f"{key}_{minimum}"] = hunt(
                exposure(t, key, minimum), BASE, {"an": [AN], "force": [FORCE]}
            )
    return out


def offensive(db, people):
    tracks = db.sql("""select nfl_id,event_id,epoch_ms(time)//100 frame_id,
        replace(drill_name,'PASS_PRO-MIRROR','PASS_PRO_MIRROR') drill_name,x,y,s,a
        from combine_tracking where entity_type='PLAYER' and drill_type='SKILL_DRILLS_OL'""").df()
    reps = kinematics.repetitions(tracks, people.weight)
    db.execute("""create or replace temp table protection as select p.*,
        try_cast(peak_pressure_probability_allowed as double) as peak
        from player_play p join games using(game_id) join players pl using(nfl_id)
        where season_type='REG' and coalesce(play_nullified_by_penalty,'N')!='Y'
        and p.team_abbr=p.possession_team and pl.nfl_position in ('G','C','T')
        and pressure_allowed in ('TRUE','FALSE')""")
    agg = (
        db.sql("""select nfl_id,count(*) pressure_n,countif(pressure_allowed='TRUE') pressure_k,
        count(try_cast(sack_allowed as int)) sack_n,sum(try_cast(sack_allowed as int)) sack_k,
        count(peak) peak_n,sum(peak) peak_k,sum(peak*peak) second_moment
        from protection group by 1""")
        .df()
        .set_index("nfl_id")
    )
    out = {
        "events": len(reps),
        "raw": db.sql("""select count(*) n,countif(pass_result is null) no_pass_result,
        countif(peak is null) missing_peak,countif(try_cast(pass_rushers_encountered as int)=0) no_rusher
        from protection""")
        .df()
        .iloc[0]
        .to_dict(),
    }
    features = ["p95_an", "fc_area", "force_an"]
    for label, pos in [("iol", ["G", "C"]), ("tackle", ["T"])]:
        cohort = people[people.nfl_position.isin(pos)]
        group = {}
        for drill in sorted(reps.drill_name.unique()):
            r = reps[reps.drill_name == drill]
            z = panel.standardize(cohort, r, [drill], [drill]).join(agg)
            signals = {s: [s + "_dtz"] for s in features}
            z = z.dropna(subset=[s + "_dtz" for s in features])
            entry = {"eligible": len(z)}
            for target in ["pressure", "peak", "sack"]:
                sub = exposure(z, target, 1)
                if target == "peak":
                    sub = sub.assign(second=sub.second_moment)
                entry[target] = hunt(sub, BASE, signals)
            group[drill] = entry
            print(label, drill, flush=True)
        out[label] = group
    return out
