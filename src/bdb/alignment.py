"""Snap coverage is measured before restricting to the target players."""

import pandas as pd

from .io import YEARS


def alignment(db):
    reports = {}
    tables = []
    for year in YEARS:
        table = f"game_tracking_{year}"
        cols = db.table(table).columns
        player = "and t.entity_type='PLAYER'" if "entity_type" in cols else ""
        db.execute(f"""create or replace temp table at_snap as
          select t.game_id,t.play_id,t.nfl_id,avg(t.y) as y
          from {table} t join games g using(game_id)
          where g.season_type='REG' and lower(t.event)='ball_snap'
          and t.nfl_id is not null {player}
          group by 1,2,3""")
        db.execute("""create or replace temp table coverage as
          select game_id,play_id,count(*) as tracked from at_snap group by 1,2""")
        hist = dict(
            db.sql("select tracked,count(*) from coverage group by tracked").fetchall()
        )
        years = db.sql("""select p.draft_year,count(distinct t.nfl_id)
          from at_snap t left join players p using(nfl_id) group by 1""").fetchall()
        reports[str(year)] = {
            "players_per_play": hist,
            "draft_year_counts": {str(k): v for k, v in years},
        }
        # Use an identified center on complete plays, field midpoint otherwise.
        center = "null::double"
        if "lined_up_position" in db.table("snaps").columns:
            center = """(select avg(a.y) from at_snap a join player_play p using(game_id,play_id,nfl_id)
                where a.game_id=t.game_id and a.play_id=t.play_id and p.lined_up_position in ('C','OC'))"""
        df = db.sql(f"""with centers as (select t.game_id,t.play_id,
            case when tracked=22 then {center} end as cy from coverage t)
            select t.*,abs(y-coalesce(cy,80.0/3)) as lateral,cy is not null as used_center
            from at_snap t join centers using(game_id,play_id)
            semi join snaps using(game_id,play_id,nfl_id)""").df()
        reports[str(year)].update(
            matched=len(df), center_matches=int(df.used_center.sum())
        )
        tables.append(df)
    locations = pd.concat(tables)
    snaps = db.table("snaps").df()
    snaps = snaps.merge(
        locations,
        on=["game_id", "play_id", "nfl_id"],
        how="left",
        validate="1:1",
        suffixes=("_play", ""),
    )
    controls = snaps[["lateral"]].copy()
    for key in ["down", "yards_to_go"]:
        if key in snaps:
            controls[key] = pd.to_numeric(snaps[key], errors="coerce")
    if "blitzing" in snaps:
        controls["blitzing"] = (
            snaps.blitzing.astype("string")
            .str.upper()
            .map({"TRUE": 1, "FALSE": 0, "1": 1, "0": 0, "Y": 1, "N": 0})
        )
        controls["blitz_flag_share"] = (
            snaps.blitzing.astype("string")
            .str.upper()
            .isin(["TRUE", "Y", "1"])
            .astype(float)
        )
    for key in ["lined_up_position", "offense_formation"]:
        if key in snaps:
            s = snaps[key]
            if key == "lined_up_position" and "INTERIOR_LINE" in s.values:
                # EDGE is the reference category for this two-level DT split.
                s = s.mask(s == "EDGE")
            controls = controls.join(pd.get_dummies(s, prefix=key, dtype=float))
    result = controls.groupby(snaps.nfl_id).mean().dropna(axis=1, how="all")
    result["matched_snaps"] = snaps.lateral.notna().groupby(snaps.nfl_id).sum()
    return result, reports
