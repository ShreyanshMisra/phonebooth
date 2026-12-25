import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def test_full_pipeline(tmp_path):
    cfg = yaml.safe_load(Path("configs/experiment.yaml").read_text())
    cfg["permutations"] = 1000
    raw = tmp_path / "data/raw"
    raw.mkdir(parents=True)

    def save(name, df):
        df.to_parquet(raw / f"{name}.parquet", index=False)

    rng = np.random.default_rng(234)
    ids = np.arange(36)
    y = 2023 + ids % 3
    save(
        "players",
        pd.DataFrame(
            {
                "nfl_id": ids,
                "draft_year": y,
                "nfl_position": np.where(ids % 2, "DT", "DE"),
            }
        ),
    )
    save(
        "combine_results",
        pd.DataFrame(
            {
                **{k: rng.normal(size=len(ids)) for k in cfg["mega"]},
                "nfl_id": ids,
                "combine_position": "DL",
                "combine_weight": 290 + ids,
            }
        ),
    )
    save("player_career_successes", pd.DataFrame({"nfl_id": ids}))
    save(
        "games",
        pd.DataFrame(
            {"game_id": cfg["years"], "season": cfg["years"], "season_type": "REG"}
        ),
    )
    reps = []
    snaps = []
    for i in ids:
        for j, drill in enumerate(cfg["drills"]):
            time = np.arange(45) * 0.1
            w = rng.uniform(0.6, 1.3)
            reps.append(
                pd.DataFrame(
                    {
                        "nfl_id": i,
                        "event_id": i * 6 + j,
                        "drill_name": drill,
                        "frame_id": np.arange(45),
                        "x": 5 * np.cos(w * time),
                        "y": 5 * np.sin(w * time),
                        "entity_type": "PLAYER",
                        "s": 5 * w,
                        "a": 5 * w * w,
                    }
                )
            )
        snaps.append(
            pd.DataFrame(
                {
                    "nfl_id": i,
                    "game_id": y[i],
                    "play_id": np.arange(10 if i < 6 else 105),
                    "player_get_off": 0.2,
                    "time_to_pressure": np.where(
                        np.arange(10 if i < 6 else 105) < i % 9 + 2, 1.0, np.nan
                    ),
                    "unblocked_pressure": False,
                    "play_nullified_by_penalty": "N",
                    "lined_up_position": "DT",
                    "down": i % 4 + 1,
                }
            )
        )
    save("combine_tracking", pd.concat(reps))
    pp = pd.concat(snaps)
    save("player_play", pp)
    for year in cfg["years"]:
        save(
            f"game_tracking_{year}",
            pp.loc[pp.game_id == year, ["game_id", "play_id", "nfl_id"]].assign(
                y=23.0, event="ball_snap"
            ),
        )
    audit = runpy.run_path("experiments/01_audit_and_formalize.py")
    report = audit["run"](tmp_path, cfg)
    assert report["coverage"]["2023"]["players_per_play"]["12"] == 10
    result = report["cohorts"]["dt"]["cv"]["reg_blk_pr"]["base"]["pb_p95_an_dtz"]
    assert result["n"] == 15 and result["snaps"] == 1575
    assert len(result["jackknife_mnats"]) == 15
    assert result["p"] == (result["exceedances"] + 1) / 1001
    assert (
        len(pd.read_parquet(tmp_path / "artifacts/tables/dt_master_panel.parquet"))
        == 18
    )
    assert report["cohorts"]["dl_285"]["n"] == 36
