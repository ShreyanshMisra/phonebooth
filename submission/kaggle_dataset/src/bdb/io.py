"""Input contract and the only source of pass-rush outcomes."""

from pathlib import Path

import duckdb
import pyarrow.parquet as pq

YEARS = (2023, 2024, 2025)
TABLES = (
    "players",
    "combine_results",
    "combine_tracking",
    "player_career_successes",
    "player_play",
    "games",
    *(f"game_tracking_{y}" for y in YEARS),
)
FILES = {f"{t}.parquet" for t in TABLES}


def verify(root):
    missing = FILES - {p.name for p in Path(root).glob("*.parquet")}
    if missing:
        raise FileNotFoundError("Missing raw files: " + ", ".join(sorted(missing)))
    counts = {
        t: pq.ParquetFile(Path(root) / f"{t}.parquet").metadata.num_rows for t in TABLES
    }
    if not all(counts.values()):
        raise ValueError(f"Empty table: {counts}")
    return counts


def connect(root):
    verify(root)
    db = duckdb.connect()
    for t in TABLES:
        db.read_parquet(str(Path(root) / f"{t}.parquet")).create_view(t)
    return db


def clean_snaps(db, *, require_pass_result=True):
    db.execute(
        """CREATE OR REPLACE TEMP TABLE snaps AS
    SELECT p.*, g.season AS reg_year,
      (TRY_CAST(time_to_pressure AS DOUBLE) IS NOT NULL AND
       COALESCE(upper(CAST(unblocked_pressure AS VARCHAR)), 'FALSE') != 'TRUE')::INT AS blocked
    FROM player_play p JOIN games g USING(game_id)
    WHERE g.season_type='REG'
      AND COALESCE(play_nullified_by_penalty,'N') != 'Y'
      AND TRY_CAST(player_get_off AS DOUBLE) IS NOT NULL"""
        + (" AND p.pass_result IS NOT NULL" if require_pass_result else "")
    )
    if db.sql(
        "select 1 from snaps group by game_id, play_id, nfl_id having count(*)>1 limit 1"
    ).fetchall():
        raise ValueError("Duplicate player snaps")
