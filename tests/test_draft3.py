"""Recompute evidence from sources that do not depend on the renderer."""

import hashlib
import json
import runpy
import zipfile
from itertools import combinations
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest
from phonebooth.clocks import adjudicate
from phonebooth.discovery import AN, BASE, DRILLS
from phonebooth.models.nested import inner
from scipy.stats import spearmanr

b = json.loads(Path("artifacts/web_bundle.json").read_bytes())
p = pd.DataFrame(b["players"]).set_index("nfl_id")
s = b["survival"]
models = b["benchmarks"]["100"]
txt = runpy.run_path("scripts/build_kaggle_submission.py")["visible_text"]()


def test_millisecond_decision():
    d = pd.DataFrame(
        {
            "ttp": [2.400000095367, 2.4, 4.0, 4.1, 2.4],
            "stop": [2.4, 2.399, 4.1, 5, 2.401],
            "blocked": [1] * 5,
        }
    )
    assert adjudicate(d).blocked.tolist() == [1, 0, 1, 0, 1]
    assert adjudicate(d, False).blocked.tolist() == [0, 0, 1, 0, 1]


def test_independent_source_sql():
    db = duckdb.connect()
    db.register("ids", p.reset_index()[["nfl_id"]])
    z = db.sql("""with e as (select game_id,play_id,nfl_id,round(1000*try_cast(time_to_pressure as double)) t,
     unblocked_pressure is distinct from 'TRUE' and try_cast(time_to_pressure as double) is not null credited
     from 'data/raw/player_play.parquet' join 'data/raw/games.parquet' using(game_id)
     join ids using(nfl_id) where season_type='REG' and play_nullified_by_penalty is distinct from 'Y'
     and try_cast(player_get_off as double) is not null and pass_result is not null and lined_up_position='INTERIOR_LINE'),
     dur as (select game_id,play_id,round(1000*median(try_cast(dropback_duration as double))) duration from 'data/raw/player_play.parquet' group by 1,2),
     clock as (select game_id,play_id,nfl_id,countif(event='ball_snap') anchors,
     min(epoch_ms(time)) filter(where event='ball_snap') a,
     min(epoch_ms(time)) filter(where event in ('pass_forward','pass_shovel')) rel,
     min(epoch_ms(time)) filter(where event in ('qb_sack','qb_strip_sack','tackle','out_of_bounds','touchdown','fumble','qb_slide','pass_outcome_incomplete','pass_outcome_caught','pass_outcome_interception')) fin,
     max(epoch_ms(time)) last_time from 'data/raw/game_tracking_*.parquet' semi join e using(game_id,play_id,nfl_id) group by 1,2,3)
     select e.*,anchors,rel-a release_ms,least(if(rel>a,rel-a,null),if(fin>a,fin-a,null),if(duration>0,duration,null),last_time-a) stop
     from e left join clock using(game_id,play_id,nfl_id) left join dur using(game_id,play_id)""").df()
    assert len(z) == 7429
    g = z.groupby("nfl_id").credited.agg(["sum", "size"]).reindex(p.index, fill_value=0)
    np.testing.assert_array_equal(
        g, p[["clean_interior_blk_pressures", "clean_interior_snaps"]]
    )
    z = z[z.anchors == 1].copy()
    assert len(z) == 7427
    assert (z.credited & z.t.gt(z.stop)).sum() == 19
    assert not (z.credited & z.t.gt(z.release_ms)).any()
    z["hit"] = z.credited & z.t.le(z.stop) & z.t.le(4000)
    assert z.hit.sum() == 444
    z["pb"] = z.nfl_id.map(p[AN])
    lo, hi = z.drop_duplicates("nfl_id").pb.quantile([0.25, 0.75])
    for name, mask in [
        ("top", z.pb >= hi),
        ("bottom", z.pb <= lo),
        ("middle", (z.pb > lo) & (z.pb < hi)),
    ]:
        c = s["curves"][name]
        np.testing.assert_allclose(
            c["cif"],
            [(z.hit & mask & z.t.le(t * 1000)).sum() / mask.sum() for t in c["t"]],
        )
    db.close()


def test_clock_trace():
    data = json.loads(Path("artifacts/metrics/11_draft3_timing.json").read_bytes())
    a = pd.DataFrame(data["clock_audit"])
    assert len(a) == 540 and a.raw_forward.sum() == 15
    assert (
        (a.loc[a.raw_forward, "forward_s"] * 1000)
        .round()
        .eq(a.loc[a.raw_forward, "ttp_ms"])
        .all()
    )
    assert a.tie.sum() == 17 and (a.tie & (a.ttp_ms <= 4000)).sum() == 15
    assert sum(i["sum"] for i in s["rush_audit"].values()) == 444
    assert [s["rush_counts"][str(i)] for i in range(9)] == [
        28,
        1,
        3,
        152,
        5299,
        1429,
        442,
        67,
        6,
    ]
    assert s["rush_audit"]["0"]["sum"] == 3 and s["rush_audit"]["0"]["recorded"] == 4
    assert (
        s["strict"]["interaction"]["ci95"][0]
        < 1
        < s["strict"]["interaction"]["ci95"][1]
    )


def test_gaps_and_turn():
    assert sum(max(t["segment"]) > 0 for t in b["drill_trajectories"]) == 71
    for t in b["drill_trajectories"]:
        np.testing.assert_array_equal(np.diff(t["segment"]), np.diff(t["frame"]) > 1)
        assert sorted(t["frame"] + [m["frame"] for m in t["excluded"]]) == list(
            range(round(10 * t["duration"]) + 1)
        )
    fb = [t for t in b["drill_trajectories"] if t["drill_name"].startswith("FOUR")]
    assert (
        sum(t["frame"][np.argmax(np.abs(t["a_n"]))] > 5 * t["duration"] for t in fb)
        == 50
    )
    murphy = next(t for t in fb if t["nfl_id"] == 57137)
    assert np.array(murphy["t"])[
        abs(np.array(murphy["a_n"])) * 0.9144 >= murphy["p95_an"]
    ].tolist() == [7.5, 7.6, 7.7, 7.8]
    assert len(b["movement"]["events"]) == 105 and len(b["movement"]["repeats"]) == 4


def test_exhaustive_selection():
    db, d, *_ = runpy.run_path("experiments/10_draft2_reconciliation.py")["canonical"]()
    for y, v in models["pairs"]["folds"].items():
        z = d[(d.n >= 100) & (d.draft_year != int(y))]
        losses = {}
        for pair in combinations(DRILLS, 2):
            col = z[["drill_" + a for a in pair]].mean(axis=1)
            losses[pair] = inner(
                z[BASE].assign(pair=col).to_numpy(float),
                z.k.to_numpy(float),
                z.n.to_numpy(float),
            ).min()
        assert list(min(losses, key=losses.get)) == v["selected"]
        assert len(v["loss"]) == len(losses) == 15
    db.close()


def test_player_interval_and_influence():
    m = models["models"]
    z = p[p.clean_interior_snaps >= 100]
    w = z.clean_interior_snaps
    r = z.realized_blk_pr
    for name, model in m.items():
        a = pd.Series(model["predictions"]).rename(index=int).loc[z.index]
        assert model["unweighted_r2"] == pytest.approx(
            1 - ((a - r) ** 2).sum() / ((r - r.mean()) ** 2).sum()
        )
        if name in ["pb", "glm", "bayes", "gm"]:
            assert model["decomposition"]["total"] == pytest.approx(
                (w * (a - r) ** 2).sum()
            )
        if "diagnostics" in model:
            for diag in model["diagnostics"].values():
                assert diag["divergences"] == 0 and diag["rhat_max"] < 1.01
    assert w.nlargest(3).sum() == models["refit"]["snaps"] == 2272
    assert models["refit"]["bayes"] == pytest.approx(0.114, abs=0.0001)
    for key, row in models["paired"].items():
        a, c = key.split(" vs ")
        assert row["weighted"]["delta"] == pytest.approx(m[a]["r2"] - m[c]["r2"])
        assert row["weighted_loss"]["delta"] == pytest.approx(m[a]["nll"] - m[c]["nll"])
        assert row["weighted_brier"]["delta"] == pytest.approx(
            m[a]["brier"] - m[c]["brier"]
        )


def test_decisions():
    for name, pop in b["decisions"].items():
        z = p if name == "all" else p[p.missing_either]
        for year, row in pop["years"].items():
            h = z[z.draft_year == int(year)]
            for key, board in row.items():
                for side in ["top", "bottom"]:
                    for strategy, field in [
                        ("base", "combine_only_500"),
                        ("gm", "pb_500"),
                        ("grade", "pb_p95_an_dlz"),
                        ("physical", "pb_phys_an_mps2"),
                    ]:
                        if key.startswith("prior") and strategy in ["base", "gm"]:
                            field = "chronological_" + field
                        expected = (
                            h.sort_index()
                            .sort_values(
                                field, ascending=side == "bottom", kind="stable"
                            )
                            .head(int(np.ceil(len(h) / 4)))
                        )
                        r = board[strategy][side]
                        assert r["ids"] == list(expected.index)
                        stats = [
                            t.get(year, {"k": 0, "n": 0}) for t in expected.seasons
                        ]
                        k, n = (
                            (sum(v[a] for v in stats) for a in ["k", "n"])
                            if "rookie" in key
                            else (
                                expected.clean_interior_blk_pressures.sum(),
                                expected.clean_interior_snaps.sum(),
                            )
                        )
                        assert (k, n) == (r["k"], r["snaps"])
    top = b["decisions"]["missing"]["loco"]["gm"]["top"]
    assert top["differences"]["rate"]["valid"] == 99995
    assert (
        top["differences"]["production"]["ci95"][0]
        < 0
        < top["differences"]["production"]["ci95"][1]
    )


def test_rookie_and_motion():
    for y, row in b["rookie"]["years"].items():
        if y == "2023":
            assert "prior_fit" not in row
        else:
            assert p.loc[row["prior_fit"]["training"]].draft_year.max() < int(y)
            assert row["prior_fit"]["last_season"] < int(y)
        for cut in ["1", "20", "40", "100"]:
            z = p.loc[row[cut]["ids"]]
            a = pd.DataFrame([g[y] for g in z.seasons])
            assert a.n.min() >= int(cut) and a.n.sum() == row[cut]["snaps"]
            assert spearmanr(a.k / a.n, z[AN]).statistic == pytest.approx(
                row[cut]["pb"]["rho"]
            )
    for ms in ["1000", "1500", "2000"]:
        a = b["transfer"][ms]
        z = (
            pd.DataFrame.from_dict(a["players"], orient="index")
            .rename(index=int)
            .query("windows>=20")
        )
        assert spearmanr(z.game, p.loc[z.index, AN]).statistic == pytest.approx(
            a["cuts"]["20"][AN]["rho"]
        )
        assert a["used"] <= a["continuous"] <= a["candidates"] <= 7427


def test_package_and_prose():
    for path, h in b["provenance"]["inputs"].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == h
    for clause in [
        "7.5–7.8",
        "Fifty of 52 tackles",
        "444 strict events",
        "429",
        "1.005",
        "0.827–1.221",
        "−0.087 to +0.366",
        "257/3,151 (8.16%)",
        "283/3,015 (9.39%)",
        "−10.98 to +15.71",
        "+0.114 refit",
        "−0.682",
    ]:
        assert clause in txt
    assert all(
        r["border"] == 0
        for r in json.loads(Path("artifacts/layout_checks.json").read_bytes()).values()
    )
    with zipfile.ZipFile("submission/source.zip") as z:
        assert {
            "docs/experiment_log.md",
            "docs/distributed_inputs.sha256",
            ".python-version",
            "artifacts/claim_ledger.csv",
        } <= set(z.namelist())
        assert "upload_bdb_r2" not in z.read("docs/distributed_inputs.sha256").decode()
        assert not any(
            k.startswith(("data/", ".env", "submission_v")) or "upload_bdb" in k
            for k in z.namelist()
        )


def test_independent_cox_and_value():
    """Explicit risk sets and Newton updates, independent of production optimizer."""
    from phonebooth.timing import KEY, timeline

    db, d, _, _, f, *_ = runpy.run_path("experiments/10_draft2_reconciliation.py")[
        "canonical"
    ]()
    a, _ = timeline(db, d)
    g = a.merge(
        f[
            KEY
            + ["time_to_throw", "number_of_pass_rushers", "is_play_action", "is_rpo"]
        ],
        on=KEY,
        validate="1:1",
    )
    g["throw_missing"] = g.time_to_throw.isna().astype(int)
    g["pb"] = (g[AN] - g[AN].mean()) / g[AN].std(ddof=0)
    for tag in ["all", "interaction"]:
        z = g if tag == "all" else g[g.number_of_pass_rushers >= 4]
        t = np.minimum(z.stop.round(3), 4)
        hit = z.blocked.eq(1) & z.ttp.round(3).le(t)
        t = t.where(~hit, z.ttp.round(3))
        m = z[
            [
                *BASE,
                "down",
                "yards_to_go",
                "number_of_pass_rushers",
                "is_play_action",
                "is_rpo",
                "time_to_throw",
                "throw_missing",
            ]
        ].astype(float)
        m = m.fillna(m.median())
        x = np.column_stack(
            [
                (m - m.mean()) / m.std(ddof=0).replace(0, 1),
                pd.get_dummies(z.offense_formation, drop_first=True, dtype=float),
                z.pb,
            ]
        )
        if tag == "interaction":
            blitz = (z.number_of_pass_rushers >= 5).astype(int)
            x = np.column_stack([x, blitz, z.pb * blitz])
        times, events = np.unique(t[hit], return_counts=True)
        y = t.to_numpy()[:, None] >= times
        beta = np.zeros(x.shape[1])
        for _ in range(25):
            risk = y * np.exp(x @ beta)[:, None]
            prob = risk / risk.sum(0)
            means = prob.T @ x
            expected = prob @ events
            info = (
                x.T @ (expected[:, None] * x)
                - means.T @ (events[:, None] * means)
                + np.eye(len(beta))
            )
            step = np.linalg.solve(info, x.T @ (hit.to_numpy(float) - expected) - beta)
            beta += step
            if abs(step).max() < 1e-9:
                break
        assert np.exp(beta[-1]) == pytest.approx(s["strict"][tag]["hr"], abs=1e-6)
        score = x * (hit.to_numpy(float) - expected)[:, None] + prob @ (
            events[:, None] * means
        )
        score[hit] -= means[np.searchsorted(times, t[hit])]
        cl = pd.DataFrame(score).groupby(z.nfl_id.to_numpy()).sum()
        var = (
            np.sum((cl.to_numpy() @ np.linalg.inv(info)[:, -1]) ** 2)
            * len(cl)
            / (len(cl) - 1)
        )
        np.testing.assert_allclose(
            np.exp(beta[-1] + np.array([-1, 1]) * 1.96 * np.sqrt(var)),
            s["strict"][tag]["ci95"],
            atol=1e-6,
        )
    plays = f[~f.is_screen_pass].copy()
    plays["yard"] = np.where(
        plays.possession_team == plays.yardline_side,
        100 - plays.yardline_number,
        plays.yardline_number,
    )
    key = KEY[:2]
    plays["pressure"] = plays.groupby(key).blocked.transform("max")
    z = plays.drop_duplicates(key)
    x = np.column_stack(
        [
            np.ones(len(z)),
            z.pressure,
            z.yards_to_go,
            z.yard,
            pd.get_dummies(z.down, drop_first=True, dtype=float),
        ]
    )
    assert np.linalg.lstsq(x, z.expected_points_added, rcond=None)[0][
        1
    ] == pytest.approx(-b["gm"]["valuation"]["epa"]["adjusted_prevented"])
    db.close()
