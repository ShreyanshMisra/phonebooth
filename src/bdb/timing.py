"""Use observed play clocks without filling missing release times with pressure times."""

import numpy as np

from .study import CONF

KEY = ["game_id", "play_id", "nfl_id"]


def timeline(db, players):
    db.register("dt_ids", players.reset_index()[["nfl_id"]])
    db.execute(
        """create or replace temp table eligible as
      select game_id,play_id,nfl_id,reg_year,play_direction,down,yards_to_go,
      offense_formation,blocked,try_cast(time_to_pressure as double) ttp,pass_result
      from snaps semi join dt_ids using(nfl_id) where lined_up_position=?""",
        [CONF["role"]],
    )
    union = " union all ".join(
        f"""select game_id,play_id,nfl_id,epoch_ms(time) ms,x,y,s,o,dir,event
        from game_tracking_{y} semi join eligible using(game_id,play_id,nfl_id)"""
        for y in range(2023, 2026)
    )
    db.execute(f"create or replace temp table tracked as {union}")
    db.execute("""create or replace temp table clocks as
        with p as (select game_id,play_id,median(try_cast(dropback_duration as double)) as duration
        from player_play group by 1,2), t as (
        select game_id,play_id,nfl_id,countif(event='ball_snap') anchors,
        min(ms) filter(where event='ball_snap') anchor,
        min(ms) filter(where event='pass_forward') forward_ms,
        min(ms) filter(where event in ('pass_forward','pass_shovel')) release_ms,
        min(ms) filter(where event in ('qb_sack','qb_strip_sack','tackle','out_of_bounds',
        'touchdown','fumble','qb_slide','pass_outcome_incomplete','pass_outcome_caught','pass_outcome_interception')) end_ms,
        max(ms) last_ms from tracked group by 1,2,3)
        select e.*,anchor,anchors,(forward_ms-anchor)/1000.0 forward_s,(release_ms-anchor)/1000.0 release_s,
        duration,(end_ms-anchor)/1000.0 end_s,(last_ms-anchor)/1000.0 last_s
        from eligible e left join t using(game_id,play_id,nfl_id) left join p using(game_id,play_id)""")
    raw = db.table("clocks").df()
    d = raw.loc[raw.anchors == 1].copy()
    both = (d.forward_s - d.duration).abs().dropna()
    d["stop"] = (
        d[["release_s", "duration", "end_s", "last_s"]]
        .where(lambda f: f > 0)
        .min(axis=1)
    )
    d["censor"] = d.stop.clip(upper=CONF["horizon"])
    d["T"] = np.where(d.blocked == 1, d.ttp, d.censor)
    pre = d.ttp > d.stop + 1e-8
    diag = {
        "target": len(raw),
        "anchored": len(d),
        "clock_counts": d[["forward_s", "release_s", "duration", "end_s", "last_s"]]
        .count()
        .to_dict(),
        "both": len(both),
        "mae": both.mean(),
        "median_abs": both.median(),
        "within_100ms": int((both <= 0.10001).sum()),
        "no_clock_except_last": int(
            d[["release_s", "duration", "end_s"]].isna().all(axis=1).sum()
        ),
        "blocked": int(d.blocked.sum()),
        "after_stop": int((pre & (d.blocked == 1)).sum()),
        "after_forward": int(((d.ttp > d.forward_s + 1e-8) & (d.blocked == 1)).sum()),
        "events_after_4": int(((d.ttp > 4) & (d.blocked == 1)).sum()),
    }
    if not (d["T"] > 0).all():
        raise ValueError("Invalid time")
    return d.join(players, on="nfl_id").reset_index(drop=True), diag
