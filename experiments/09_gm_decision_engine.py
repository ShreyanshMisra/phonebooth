"""Class-held-out forecasts. Outcomes and actual draft selections are joined last."""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from phonebooth.discovery import BASE, save
from phonebooth.enrichment import acquire, attach
from phonebooth.models.hierarchical_advanced import (
    DRILL,
    YEARS,
    Engine,
    population,
    predict,
)
from phonebooth.study import references, score, study
from phonebooth.validation import transform
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import ndcg_score


def plays(f, db, d):
    g = f[f.is_screen_pass.eq(False)].merge(
        db.table("games").df()[["game_id", "home_team_abbr"]],
        on="game_id",
        validate="m:1",
    )
    home = g.possession_team == g.home_team_abbr
    g["wpa"] = np.where(
        home, g.home_team_win_probability_added, g.visitor_team_win_probility_added
    ).astype(float)
    g["epa"] = g.expected_points_added
    g["yard"] = np.where(
        g.possession_team == g.yardline_side, 100 - g.yardline_number, g.yardline_number
    )
    return g.join(d.draft_year, on="nfl_id")


def collapse(g, exclude=None):
    keys = ["game_id", "play_id"]
    if exclude is not None:
        g = g[
            ~g.draft_year.eq(exclude).groupby([g.game_id, g.play_id]).transform("any")
        ]
    return g.groupby(keys, as_index=False).agg(
        blocked=("blocked", "max"),
        epa=("epa", "first"),
        wpa=("wpa", "first"),
        down=("down", "first"),
        distance=("yards_to_go", "first"),
        yard=("yard", "first"),
    )


def value(plays):
    out = {"plays": len(plays), "pressured": int(plays.blocked.sum())}
    for key in ["epa", "wpa"]:
        d = plays.dropna(subset=[key])
        x = pd.get_dummies(
            d[["blocked", "distance", "yard", "down"]],
            columns=["down"],
            drop_first=True,
            dtype=float,
        )
        fit = sm.OLS(d[key], sm.add_constant(x.astype(float))).fit(
            cov_type="cluster", cov_kwds={"groups": d.game_id}
        )
        no, yes = d.groupby("blocked")[key].mean().reindex([0, 1])
        out[key] = {
            "without": no,
            "with": yes,
            "raw_prevented": no - yes,
            "adjusted_prevented": -fit.params.blocked,
            "ci95": (-fit.conf_int().loc["blocked"].to_numpy()[::-1]).tolist(),
        }
    return out


def prospect_fold(engine, train, prospects, annual, year):
    # Slot proxy is fitted exclusively from other classes. No draft outcomes in prospects.
    assert (
        "pick" not in prospects
        and set(prospects.draft_year) == {year}
        and year not in train.draft_year.values
    )
    a, b = transform(train[BASE[1:]], prospects[BASE[1:]])
    slot_model = Ridge(alpha=10).fit(a, train.pick.fillna(260))
    out = pd.DataFrame(index=prospects.index)
    out["projected_pick"] = np.clip(slot_model.predict(b), 1, 260)
    prospects = prospects.assign(pick=out.projected_pick)
    rng = np.random.default_rng(900 + year)
    diagnostics = {}
    for key, name in [
        ("pre", "pb_500"),
        ("prebase", "combine_only_500"),
        ("slot", "slot_500"),
        ("base", "baseline_500"),
    ]:
        p, diagnostics[key] = engine.fit(train, annual, key)
        mu = predict(train, prospects, annual, key, p, seed=year)
        out[name] = 500 * mu.mean(0)
        if key == "pre":
            phi = p["phi"][:, None]
            simulated = rng.binomial(500, rng.beta(mu * phi, (1 - mu) * phi))
            out["predictive_p05"], out["predictive_p95"] = np.quantile(
                simulated, [0.05, 0.95], axis=0
            )
    out["added_vs_projected_slot"] = out.pb_500 - out.slot_500
    return out, diagnostics


def evaluate(g, signal):
    # Select quartiles before seeing whether any player received an NFL opportunity.
    g = g.sort_values(signal, ascending=False, kind="stable")
    q = int(np.ceil(len(g) / 4))
    observed = g[g.n > 0]
    out = {"prospects": len(g), "observed": len(observed)}
    if len(observed) >= 2 and observed.rate.nunique() > 1:
        out.update(
            rho=float(spearmanr(observed[signal], observed.rate).statistic),
            ndcg=float(
                ndcg_score([observed.rate.to_numpy()], [observed[signal].to_numpy()])
            ),
            ndcg_at_q=float(
                ndcg_score(
                    [observed.rate.to_numpy()], [observed[signal].to_numpy()], k=q
                )
            ),
        )
    for tag, rows in [("top", g.head(q)), ("bottom", g.tail(q))]:
        n = int(rows.n.sum())
        out[tag] = {
            "picks": rows.display_name.tolist(),
            "observed": int((rows.n > 0).sum()),
            "n": n,
            "k": int(rows.k.sum()),
            "rate": float(rows.k.sum() / n) if n else None,
            "epa_equivalent_500": float(500 * rows.value_times_k.sum() / n)
            if n
            else None,
        }
    return out


def main():
    acquire()
    db, dt, _, _, _ = study()
    f = attach(db, dt)
    g = plays(f, db, dt)
    all_players, annual = population()
    d = all_players[all_players.edge == 0]
    engine = Engine()
    boards = []
    chronological = {}
    result = {"value": value(collapse(g)), "folds": {}}
    for y in YEARS:
        train = d[(d.n >= 20) & (d.draft_year != y)]
        prospects = d.loc[
            d.draft_year == y, ["draft_year", *BASE[1:], *["pre_" + c for c in DRILL]]
        ]
        b, diag = prospect_fold(engine, train, prospects, annual, y)
        fold_value = value(collapse(g, y))
        b["epa_per_pressure"] = fold_value["epa"]["adjusted_prevented"]
        b["expected_opponent_epa_prevented_500"] = b.pb_500 * b.epa_per_pressure
        b["incremental_epa_vs_slot_500"] = (
            b.added_vs_projected_slot * b.epa_per_pressure
        )
        result["folds"][y] = {
            "train_players": len(train),
            "value": fold_value,
            "diagnostics": diag,
        }
        if y > 2023:
            old = annual[annual.season < y]
            history = (
                d[d.draft_year < y]
                .drop(columns=["n", "k"])
                .join(old.groupby("nfl_id")[["n", "k"]].sum())
                .query("n>=20")
            )
            back, check = prospect_fold(engine, history, prospects, old, y)
            early = value(collapse(g[g.reg_year < y]))
            back["expected_opponent_epa_prevented_500"] = (
                back.pb_500 * early["epa"]["adjusted_prevented"]
            )
            b = b.join(back.add_prefix("chronological_"))
            chronological[y] = {
                "training_n": len(history),
                "last_season": y - 1,
                "value": early,
                "diagnostics": check,
            }
        boards.append(b)
    board = pd.concat(boards).join(
        d[
            [
                "display_name",
                "draft_year",
                "force_N",
                "three_cone",
                "short_shuttle",
                "pick",
                "n",
                "k",
            ]
        ]
    )
    board["opt_out"] = board.three_cone.isna() | board.short_shuttle.isna()
    board["skipped_both"] = board.three_cone.isna() & board.short_shuttle.isna()
    board["rate"] = board.k / board.n.replace(0, np.nan)
    board["value_times_k"] = board.epa_per_pressure * board.k
    board["non_screen_n"] = (
        g.groupby("nfl_id").size().reindex(board.index, fill_value=0)
    )
    board["non_screen_k"] = (
        g.groupby("nfl_id").blocked.sum().reindex(board.index, fill_value=0)
    )
    board["observed_non_screen_epa_equivalent"] = (
        board.non_screen_k * board.epa_per_pressure
    )
    board["realized_pick_comparator_500"] = np.nan
    # Retrospective price comparison only. It cannot affect any rank or prediction.
    for year in YEARS:
        tr = d[(d.n >= 20) & (d.draft_year != year)]
        test = d[d.draft_year == year]
        p, _ = engine.fit(tr, annual, "slot")
        slot = 500 * predict(tr, test, annual, "slot", p).mean(0)
        board.loc[test.index, "realized_pick_comparator_500"] = np.where(
            test.pick.isna(), np.nan, slot
        )
    board["added_vs_actual_pick_retrospective"] = (
        board.pb_500 - board.realized_pick_comparator_500
    )
    result["chronological"] = chronological
    for year, entry in chronological.items():
        sample = board[board.draft_year == year].copy()
        sample["value_times_k"] = sample.k * entry["value"]["epa"]["adjusted_prevented"]
        entry["rankings"] = {
            key: evaluate(sample, "chronological_" + key)
            for key in ["pb_500", "baseline_500", "combine_only_500"]
        }
    result["rankings"] = {}
    for key in ["baseline_500", "combine_only_500", "pb_500"]:
        result["rankings"][key] = {}
        for cohort, chosen in [("all", board), ("opt_out", board[board.opt_out])]:
            report = {str(y): evaluate(z, key) for y, z in chosen.groupby("draft_year")}
            for tag in ["top", "bottom"]:
                r = chosen[
                    chosen.display_name.isin(
                        sum(
                            [
                                item[tag]["picks"]
                                for item in report.values()
                                if tag in item
                            ],
                            [],
                        )
                    )
                ]
                report["pooled_" + tag] = {
                    "players": len(r),
                    "observed": int((r.n > 0).sum()),
                    "n": int(r.n.sum()),
                    "k": int(r.k.sum()),
                    "rate": r.k.sum() / r.n.sum(),
                    "epa_equivalent_500": 500 * r.value_times_k.sum() / r.n.sum(),
                    "non_screen_epa_equivalent_500": 500
                    * r.observed_non_screen_epa_equivalent.sum()
                    / r.non_screen_n.sum(),
                }
            result["rankings"][key][cohort] = report
    result["scores"] = {}
    for minimum in [20, 100]:
        x = d[d.n >= minimum]
        ref = references(x)
        result["scores"][minimum] = {
            "reference": ref,
            **{
                key: score(x, board.loc[x.index, key].to_numpy() / 500, ref)
                for key in ["baseline_500", "combine_only_500", "pb_500", "slot_500"]
            },
        }
    result["opt_out_counts"] = (
        board.groupby("draft_year")[["opt_out", "skipped_both"]].sum().to_dict("index")
    )
    board.drop(columns="value_times_k").rename(
        columns={
            "pick": "actual_draft_pick",
            "n": "realized_interior_snaps",
            "k": "realized_blocked_pressures",
            "rate": "realized_rate",
            "force_N": "pb_force_an_N",
        }
    ).sort_values(["draft_year", "pb_500"], ascending=[True, False]).to_csv(
        "artifacts/tables/predraft_gm_board.csv"
    )
    save(result, "09_gm_decision_engine")


if __name__ == "__main__":
    main()
