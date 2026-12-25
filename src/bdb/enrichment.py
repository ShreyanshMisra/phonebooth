"""nflverse ID bridges and left joins. Never infer health from absent injury reports."""

import hashlib
import subprocess
from pathlib import Path

import pyarrow.parquet as pq

from .io import YEARS

ROOT = Path("data/external")
URL = "https://github.com/nflverse/nflverse-data/releases/download/"
KEYS = [
    f"{folder}/{prefix}_{y}"
    for folder, prefix in [
        ("pbp_participation", "pbp_participation"),
        ("ftn_charting", "ftn_charting"),
        ("injuries", "injuries"),
        ("weekly_rosters", "roster_weekly"),
    ]
    for y in YEARS
] + ["pfr_advstats/advstats_season_def", "players/players"]


def acquire():
    ROOT.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for key in KEYS:
        url = URL + key + ".parquet"
        path = ROOT / url.split("/")[-1]
        if not path.exists():
            tmp = path.with_suffix(".part")
            subprocess.run(
                ["curl", "-fsSL", "--retry", "3", url, "-o", str(tmp)], check=True
            )
            pq.ParquetFile(tmp)
            tmp.replace(path)
        manifest[url] = {
            "rows": pq.ParquetFile(path).metadata.num_rows,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    return manifest


def attach(db, players):
    db.register(
        "dtlist", players.reset_index()[["nfl_id", "draft_year", "display_name"]]
    )
    db.execute("""create or replace temp table ids as select d.*,p.gsis_id,p.pfr_id
      from dtlist d left join 'data/external/players.parquet' p
      on try_cast(p.nfl_id as bigint)=d.nfl_id""")
    if (
        db.sql(
            "select count(*),count(distinct gsis_id),count(distinct pfr_id) from ids"
        ).fetchall()[0]
        != (len(players),) * 3
    ):
        raise ValueError("Player ID collision or missing match")
    db.execute("""create or replace temp table enriched as
      with p as (select *,cast(old_game_id as bigint) game_id from read_parquet('data/external/pbp_participation_*.parquet',union_by_name=true)),
      games_map as (select distinct game_id,nflverse_game_id from p),
      f as (select game_id,nflverse_play_id play_id,ftn_play_id,is_play_action,is_screen_pass,is_rpo
          from read_parquet('data/external/ftn_charting_*.parquet',union_by_name=true) join games_map using(nflverse_game_id))
      select s.*,p.nflverse_game_id,p.number_of_pass_rushers,p.time_to_throw,
      f.ftn_play_id,f.is_play_action,f.is_screen_pass,f.is_rpo
      from snaps s join ids using(nfl_id) left join p using(game_id,play_id)
      left join f using(game_id,play_id)
      where s.lined_up_position='INTERIOR_LINE'""")
    if db.sql(
        "select 1 from enriched group by game_id,play_id,nfl_id having count(*)>1 limit 1"
    ).fetchall():
        raise ValueError("Duplicate external keys")
    return db.table("enriched").df()


def pfr_rows(db):
    return db.sql("""with p as (select pfr_id,season,
      coalesce(max(prss) filter(where regexp_matches(tm,'^[0-9]TM')),sum(prss)) prss,
      coalesce(max(qbkd) filter(where regexp_matches(tm,'^[0-9]TM')),sum(qbkd)) qbkd
      from 'data/external/advstats_season_def.parquet' where season between 2023 and 2025 group by 1,2),
      a as (select nfl_id,reg_year season,count(*) n,countif(lined_up_position='INTERIOR_LINE') interior
      from snaps join ids using(nfl_id) group by 1,2)
      select a.*,p.prss,p.qbkd from a join ids using(nfl_id) left join p using(pfr_id,season)
      order by nfl_id,season""").df()


def roster(db, d):
    data = db.sql("""with inj as (
       select gsis_id,season,week,bool_or(report_status='Out') as ruled_out,
         bool_or(coalesce(report_primary_injury,practice_primary_injury,'')!='' and
          not regexp_matches(lower(coalesce(report_primary_injury,practice_primary_injury,'')),'rest|not injury|personal')) as logged
       from read_parquet('data/external/injuries_*.parquet',union_by_name=true)
       where game_type='REG' group by 1,2,3),
       gameweeks as (select season,week,home_team_abbr team from games where season_type='REG' union
       select season,week,visitor_team_abbr team from games where season_type='REG')
       select nfl_id,season,week,status,coalesce(logged,false) logged,coalesce(ruled_out,false) ruled_out
       from read_parquet('data/external/roster_weekly_*.parquet',union_by_name=true) r
       join ids i using(gsis_id) join gameweeks using(season,week,team) left join inj using(gsis_id,season,week)
       where game_type='REG' and season>=i.draft_year
       qualify row_number() over(partition by nfl_id,season,week order by (status='ACT') desc,(status='INA') desc,status)=1""").df()
    out = []
    for pid, row in d[d.n < 20].iterrows():
        sub = data[data.nfl_id == pid]
        ina = sub[sub.status == "INA"]
        out.append(
            {
                "name": row.display_name,
                "n": int(row.n),
                "weeks": len(sub),
                "status": sub.status.value_counts().to_dict(),
                "injury_weeks": int(sub.logged.sum()),
                "out": int(sub.ruled_out.sum()),
                "inactive_logged": int(ina.logged.sum()),
                "inactive_unlisted": int((~ina.logged).sum()),
            }
        )
    return out
