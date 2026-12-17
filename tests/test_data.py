import runpy
import tarfile
from pathlib import Path

import pandas as pd
import pytest
from phonebooth.io import FILES, verify
from phonebooth.panel import standardize


def test_local_bundle(tmp_path, monkeypatch):
    main = runpy.run_path("scripts/download_data.py")["main"]
    monkeypatch.chdir(tmp_path)
    folder = Path("data")
    folder.mkdir()
    one = folder / "one.parquet"
    pd.DataFrame({"id": [1]}).to_parquet(one)
    bundle = folder / "bdb2027_parquet.tar"
    monkeypatch.setenv("BDB_SOURCE", str(bundle))
    with tarfile.open(bundle, "w") as tar:
        tar.add(one, arcname="games.parquet")
    with pytest.raises(FileNotFoundError):
        main()
    assert not list((folder / "raw").iterdir())
    with tarfile.open(bundle, "w") as tar:
        for f in FILES:
            tar.add(one, arcname=f)
        tar.add(one, arcname="../escape")
    main()
    assert sum(verify(folder / "raw").values()) == 9
    assert not (folder / "escape").exists()


def test_no_outside_cohort_or_year_in_dtz():
    people = pd.DataFrame(
        {"nfl_id": [1, 2, 3, 4], "draft_year": [2023, 2023, 2024, 2024]}
    ).set_index("nfl_id")
    reps = pd.DataFrame(
        {
            "nfl_id": [1, 1, 2, 3, 4, 5],
            "event_id": range(6),
            "drill_name": "A",
            "p95_an": [0, 2, 3, 101, 102, 9999],
        }
    )
    panel = standardize(people, reps, ["A"], ["A"])
    assert panel.pb_p95_an_dtz.tolist() == pytest.approx([-(2**-0.5), 2**-0.5] * 2)


def test_center_and_partial_tracking():
    import duckdb
    from phonebooth.alignment import alignment

    db = duckdb.connect()
    db.execute("""create table games as select i game_id,'REG' season_type from range(2023,2026) a(i);
    create table players as select i nfl_id,2023 draft_year from range(22) a(i);
    create table player_play as select game_id,1 play_id,nfl_id,
        case when nfl_id=0 then 'C' else 'DT' end lined_up_position from games cross join players;
    create table snaps as select * from player_play where nfl_id=1""")
    for year in range(2023, 2026):
        db.execute(f"""create table game_tracking_{year} as select game_id,play_id,nfl_id,
        10+nfl_id y,'ball_snap' event from player_play where game_id={year} and
        ({year}=2023 or nfl_id=1)""")
    control, report = alignment(db)
    assert report["2023"]["center_matches"] == 1
    assert report["2024"]["center_matches"] == 0
    assert control.loc[1, "lateral"] == pytest.approx((1 + 2 * (80 / 3 - 11)) / 3)
