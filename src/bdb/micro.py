"""Snap-anchored motion. Time is integer tenths and penetration points into the offense."""

import numpy as np

from .models.nested import hunt


def slip_angle(o, direction):
    return abs((o - direction + 180) % 360 - 180)


def penetration(speed, direction, side):
    return speed * np.sin(np.deg2rad(direction)) * side


def windows(values, start, end, blocked, eligible=None):
    # Closed ends for position samples. Windows share boundary observations.
    a = values[:, start : end + 1]
    den = np.isfinite(a).sum(1)
    z = np.nansum(a, axis=1) / np.maximum(den, 1)
    valid = den > 0
    if eligible is not None:
        valid &= eligible
    pos = z[valid & blocked]
    neg = z[valid & ~blocked]
    return {
        "positive": len(pos),
        "negative": len(neg),
        "pressure_mean": pos.mean(),
        "other_mean": neg.mean(),
        "difference": pos.mean() - neg.mean(),
        "standardized_difference": (pos.mean() - neg.mean()) / z[valid].std(),
    }, np.where(valid, z, np.nan)


def audit(db, people, base):
    db.register("dts", people.reset_index()[["nfl_id"]])
    db.execute("""create or replace temp table target as select game_id,play_id,nfl_id,blocked,
       try_cast(time_to_pressure as double) ttp,play_direction
       from snaps semi join dts using(nfl_id) where lined_up_position='INTERIOR_LINE'""")
    raw = db.sql("select count(*),sum(blocked) from target").fetchall()[0]
    union = " union all ".join(
        f"""select game_id,play_id,nfl_id,epoch_ms(time) ms,x,y,s,o,dir,event
        from game_tracking_{y} semi join target using(game_id,play_id,nfl_id)"""
        for y in range(2023, 2026)
    )
    db.execute(f"""create or replace temp table tracked as {union}""")
    db.execute("""create or replace temp table anchors as
        select game_id,play_id,nfl_id,min(ms) start_ms,count(*) hits
        from tracked where event='ball_snap' group by 1,2,3""")
    anchors = db.sql("select count(*),countif(hits!=1) from anchors").fetchall()[0]
    df = db.sql("""with w as (select t.*,ms-start_ms as elapsed from tracked t
        join anchors using(game_id,play_id,nfl_id) where hits=1 and ms-start_ms between 0 and 2500),
        good as (select game_id,play_id,nfl_id from w group by 1,2,3
        having count(*)=26 and count(distinct elapsed)=26 and countif(elapsed%100!=0)=0)
        select w.*,p.blocked,p.ttp,p.play_direction
        from w join good using(game_id,play_id,nfl_id) join target p using(game_id,play_id,nfl_id)
        order by game_id,play_id,nfl_id,elapsed""").df()

    def matrix(col):
        return df[col].to_numpy(float).reshape(-1, 26)

    meta = df.iloc[::26].reset_index(drop=True).copy()
    blocked = meta.blocked.to_numpy(bool)
    if not meta.play_direction.isin(["left", "right"]).all():
        raise ValueError("Unknown play direction")
    side = np.where(meta.play_direction == "left", 1.0, -1.0)[:, None]
    speed, o, direction = map(matrix, ["s", "o", "dir"])
    ok = (o >= 0) & (o <= 360) & (direction >= 0) & (direction <= 360) & (speed >= 0)
    slip = slip_angle(o, direction)
    pen = penetration(speed, direction, side)
    dx = np.gradient(matrix("x"), 0.1, axis=1) * side
    moving = ok & (speed >= 0.5)
    features = {"slip": np.where(moving, slip, np.nan), "penetration": pen}
    data = {
        "n": len(meta),
        "positive": int(blocked.sum()),
        "negative": int((~blocked).sum()),
        "target": int(raw[0]),
        "target_positive": int(raw[1]),
        "anchored": anchors[0],
        "multiple_anchors": anchors[1],
        "frames": int(ok.size),
        "invalid_frames": int((~ok).sum()),
        "low_speed_frames": int((speed < 0.5).sum()),
        "valid_sequences": int(ok.all(axis=1).sum()),
        "vpen_dx_corr": np.corrcoef(dx[moving], pen[moving])[0, 1],
        "vpen_dx_mae": abs(dx[moving] - pen[moving]).mean(),
        "windows": {},
        "rolling_200ms": {},
        "landmark": {},
    }
    ended = (
        df.event.isin(
            [
                "pass_forward",
                "handoff",
                "qb_sack",
                "qb_strip_sack",
                "pass_shovel",
                "qb_spike",
                "tackle",
                "out_of_bounds",
                "fumble",
                "qb_kneel",
                "touchdown",
                "run",
                "qb_slide",
            ]
        )
        .to_numpy()
        .reshape(-1, 26)
    )

    def at_risk(t):
        return (~ended[:, : t + 1].any(1)) & ~(meta.ttp.to_numpy() <= t / 10)

    data["rolling_live"] = {}
    for start in range(24):
        data["rolling_live"][f"{start / 10:.1f}-{(start + 2) / 10:.1f}"] = {
            k: windows(v, start, start + 2, blocked, at_risk(start + 2))[0]
            for k, v in features.items()
        }
        data["rolling_200ms"][f"{start / 10:.1f}-{(start + 2) / 10:.1f}"] = {
            k: windows(v, start, start + 2, blocked)[0] for k, v in features.items()
        }
    for start in range(0, 25, 5):
        end = start + 5
        label = f"{start / 10:.1f}-{end / 10:.1f}"
        data["windows"][label] = {}
        risk = at_risk(end)
        rows = meta[["nfl_id", "blocked"]].copy()
        for k, v in features.items():
            descriptive, _ = windows(v, start, end, blocked)
            censored, z = windows(v, start, end, blocked, risk)
            data["windows"][label][k] = {"all": descriptive, "still_live": censored}
            rows[k] = z
        grouped = (
            rows[risk]
            .groupby("nfl_id")
            .agg(
                k=("blocked", "sum"),
                n=("blocked", "size"),
                slip=("slip", "mean"),
                penetration=("penetration", "mean"),
            )
        )
        sub = people.join(grouped, how="inner").query("n>=100")
        data["landmark"][label] = hunt(
            sub,
            base,
            {
                "slip": ["slip"],
                "penetration": ["penetration"],
                "joint": ["slip", "penetration"],
            },
        )
    return data
