"""Cause-specific Cox with Breslow ties, player sandwich variance, and discrete hazards."""

import numpy as np
import pandas as pd
from lifelines.utils import concordance_index
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from ..discovery import AN, BASE, FORCE
from ..study import score
from ..validation import transform
from .nested import YEARS, benchmark, metrics


def risk_terms(t, e):
    times, ix = np.unique(t, return_inverse=True)
    return ix, np.bincount(ix, weights=e, minlength=len(times))


def partial_ll(z, t, e):
    ix, events = risk_terms(t, e)
    risk = np.bincount(ix, weights=np.exp(z))[::-1].cumsum()[::-1]
    return e @ z - events @ np.log(risk)


def cox(x, t, e, ids, penalty=1.0):
    ix, events = risk_terms(t, e)

    def terms(b):
        z = x @ b
        w = np.exp(z)
        risk = np.bincount(ix, weights=w)[::-1].cumsum()[::-1]
        obs = e - w * np.cumsum(events / risk)[ix]
        return z, w, risk, obs

    def objective(b):
        z, w, risk, obs = terms(b)
        return events @ np.log(risk) - e @ z + 0.5 * penalty * (
            b @ b
        ), -x.T @ obs + penalty * b

    fit = minimize(
        objective, np.zeros(x.shape[1]), method="BFGS", jac=True, options={"gtol": 1e-6}
    )
    if abs(fit.jac).max() > 1e-3:
        raise ArithmeticError(fit.message)
    z, w, risk, obs = terms(fit.x)
    sums = np.zeros((len(risk), x.shape[1]))
    np.add.at(sums, ix, w[:, None] * x)
    means = sums[::-1].cumsum(0)[::-1] / risk[:, None]
    info = (
        x.T @ ((e - obs)[:, None] * x)
        - means.T @ (events[:, None] * means)
        + penalty * np.eye(x.shape[1])
    )
    # Integrate (x - risk-set mean) against each subject's martingale.
    scores = (
        obs[:, None] * x
        - e[:, None] * means[ix]
        + w[:, None] * np.cumsum((events / risk)[:, None] * means, axis=0)[ix]
    )
    groups, g = np.unique(ids, return_inverse=True)
    cluster = np.zeros((len(groups), x.shape[1]))
    np.add.at(cluster, g, scores)
    influences = cluster @ np.linalg.inv(info)
    return fit.x, np.sqrt((influences**2).sum(0) * len(groups) / (len(groups) - 1))


def bins(t, e):
    ms = np.rint(t * 1000).astype(int)
    starts = np.arange(600, 3600, 200)
    i, j = np.nonzero(
        (ms[:, None] > starts) | ((ms[:, None] == starts) & (e[:, None] == 1))
    )
    return i, j, ((ms[i] < starts[j] + 200) & (e[i] == 1)).astype(int)


def covariates(train, test, signal):
    cols = BASE + ["down", "yards_to_go"] + signal
    a, b = transform(train[cols], test[cols])
    f = pd.get_dummies(train.offense_formation, dtype=float)
    g = pd.get_dummies(test.offense_formation, dtype=float).reindex(
        columns=f.columns, fill_value=0.0
    )
    return np.column_stack([a, f.to_numpy()[:, 1:]]), np.column_stack(
        [b, g.to_numpy()[:, 1:]]
    )


def hazard(train, test, signal):
    x, y = covariates(train, test, signal)
    t = train["T"].to_numpy()
    e = train.blocked.to_numpy(int)
    b, se = cox(x, t, e, train.nfl_id)
    i, j, outcome = bins(t, e)
    design = np.column_stack((x[i], np.eye(15)[j] * 10))
    model = LogisticRegression(C=0.01, solver="lbfgs", max_iter=600, tol=1e-9).fit(
        design, outcome
    )
    alpha = model.intercept_[0] + 10 * model.coef_[0, -15:]
    eta = (y @ model.coef_[0, :-15])[:, None] + alpha
    # Training-only censor hazards approximate competing exits when predicting
    # unconditional pressure before 3.6 s. No held-out release time is used.
    exit_count = np.histogram(t[e == 0], bins=np.arange(600, 3800, 200) / 1000)[0]
    q = exit_count / np.maximum(
        1, np.bincount(j, minlength=15) - np.bincount(j, weights=outcome, minlength=15)
    )
    p = expit(eta)
    alive = np.column_stack(
        [np.ones(len(y)), np.cumprod((1 - p) * (1 - np.clip(q, 0, 1)), axis=1)[:, :-1]]
    )
    return y @ b, eta, (alive * p).sum(1), b, se, model.coef_[0]


def analyze(data):
    d = data.reset_index(drop=True)
    t = d["T"].to_numpy()
    e = d.blocked.to_numpy(int)
    result = {"snaps": len(d), "players": d.nfl_id.nunique(), "events": int(e.sum())}
    i, j, outcome = bins(t, e)
    rates = (
        d.drop_duplicates("nfl_id")
        .set_index("nfl_id")[["draft_year", *BASE, AN, FORCE]]
        .join(pd.Series(e * (t < 3.6)).groupby(d.nfl_id).agg(n="size", k="sum"))
    )
    ref = benchmark(rates, BASE, {"an": [AN], "force": [FORCE]})
    result["player_reference_3_6"] = ref
    result.update(person_bins=len(i), events_before_3_6=int(outcome.sum()))
    for key, signal in [("context", []), ("an", [AN]), ("force", [FORCE])]:
        z = np.zeros(len(d))
        logits = np.empty((len(d), 15))
        prob = np.empty(len(d))
        pll = 0.0
        direct = np.zeros(len(d))
        folds = {}
        for year in YEARS:
            te = (d.draft_year == year).to_numpy()
            z[te], logits[te], prob[te], b, se, coef = hazard(
                d.loc[~te], d.loc[te], signal
            )
            train_x, test_x = covariates(d.loc[~te], d.loc[te], signal)
            direct[te] = (
                LogisticRegression(C=0.01, tol=1e-9, max_iter=500)
                .fit(train_x, e[~te] * (t[~te] < 3.6))
                .predict_proba(test_x)[:, 1]
            )
            ll = partial_ll(z[te], t[te], e[te])
            pll += ll
            folds[str(year)] = {
                "partial_ll": ll,
                "c_index": concordance_index(t[te], -z[te], e[te]),
                "events": int(e[te].sum()),
            }
        r = {
            "c_index": concordance_index(t, -z, e),
            "partial_ll": pll,
            "folds": folds,
            "discrete": metrics(logits[i, j], outcome, np.ones(len(i))),
            "binary_3_6": metrics(
                np.log(prob / (1 - prob)), e * (t < 3.6), np.ones(len(e))
            ),
        }
        for key_metric in ["binary_3_6", "discrete"]:
            r[key_metric].pop("delta_vs_mean")
        for name, values in [("hazard", prob), ("binary_context", direct)]:
            pred = (
                pd.Series(values)
                .groupby(d.nfl_id)
                .mean()
                .reindex(rates.index)
                .to_numpy()
            )
            r[name + "_player_3_6"] = score(rates, pred, ref)
        r["direct_binary_nll"] = metrics(
            np.log(direct / (1 - direct)), e * (t < 3.6), np.ones(len(e))
        )["nll"]
        if signal:
            _, _, _, b, se, coef = hazard(d, d, signal)
            idx = len(BASE) + 2
            r.update(
                hr=np.exp(b[idx]),
                cluster_se=se[idx],
                ci95=np.exp(b[idx] + np.array([-1, 1]) * 1.96 * se[idx]).tolist(),
                discrete_odds_ratio=np.exp(coef[idx]),
                delta_partial_ll=pll - result["context"]["partial_ll"],
            )
            for name in ["discrete", "binary_3_6"]:
                r[name]["delta_vs_context"] = 1000 * (
                    result["context"][name]["nll"] - r[name]["nll"]
                )
        result[key] = r
    return result
