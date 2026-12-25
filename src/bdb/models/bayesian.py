"""A single compiled graph for nested models. Zeroed columns integrate out under the prior."""

import arviz as az
import numpy as np
import nutpie
import pymc as pm
import xarray as xr
from scipy.special import expit, logsumexp
from scipy.stats import betabinom

from ..study import score
from .nested import scale


def build(size, beta_scale=None):
    with pm.Model() as model:
        x = pm.Data("design", np.ones((size, 7)))
        y = pm.Data("year", np.zeros(size, dtype="int32"))
        n = pm.Data("n", np.ones(size, dtype="int32"))
        k = pm.Data("events", np.ones(size, dtype="int32"))
        use = pm.Data("use_year", np.array(1.0))
        a = pm.Normal("a", -2.6, 1)
        sigma = pm.HalfNormal("sigma", 0.25)
        u = pm.Normal("u", 0, 1, shape=3)
        if beta_scale is None:
            beta = pm.Normal("beta", 0, 0.35, shape=7)
        else:
            bscale = pm.Data(
                "beta_scale",
                np.array(
                    0.35 if isinstance(beta_scale, str) else float(beta_scale)
                ),
            )
            beta = pm.Normal("beta", 0, bscale, shape=7)
        phi = pm.LogNormal("phi", np.log(150), 1.25)
        mu = pm.math.sigmoid(a + use * sigma * u[y] + x @ beta)
        pm.BetaBinomial(
            "pressure", n=n, alpha=mu * phi, beta=(1 - mu) * phi, observed=k
        )
    return nutpie.compile_pymc_model(model)


def matrix(train, test, cols):
    if not cols:
        return np.zeros((len(test), 7))
    _, b = scale(train[cols].to_numpy(float)[None], test[cols].to_numpy(float)[None])
    return np.pad(b[0, :, 1:], ((0, 0), (0, 7 - len(cols))))


def distribution(trace, train, d, cols):
    p = trace.posterior
    x = matrix(train, d, cols)
    year = d.draft_year.to_numpy(int) - 2023
    eta = p.a.values[..., None] + p.beta.values @ x.T
    if cols:
        eta += p.sigma.values[..., None] * p.u.values[..., year]
    mu = expit(eta)
    return mu, p.phi.values[..., None]


def fit(compiled, train, cols, seed, beta_scale=None):
    data = {
        "design": matrix(train, train, cols),
        "year": train.draft_year.to_numpy(int) - 2023,
        "n": train.n.to_numpy(int),
        "events": train.k.to_numpy(int),
        "use_year": float(bool(cols)),
    }
    if beta_scale is not None:
        data["beta_scale"] = (
            float(0.35 / np.sqrt(max(1, len(cols))))
            if beta_scale == "sqrt_p"
            else float(beta_scale)
        )
    model = compiled.with_data(**data)
    for draws, accept in [(1600, 0.95), (2200, 0.99), (2800, 0.997)]:
        trace = nutpie.sample(
            model,
            chains=4,
            cores=3,
            draws=draws,
            tune=1200,
            seed=seed,
            target_accept=accept,
            progress_bar=False,
            save_warmup=False,
        )
        diag = {
            "rhat_max": float(az.rhat(trace).to_dataarray().max()),
            "ess_bulk_min": float(az.ess(trace).to_dataarray().min()),
            "ess_tail_min": float(az.ess(trace, method="tail").to_dataarray().min()),
            "divergences": int(trace.sample_stats.diverging.sum()),
            "draws": draws,
            "target_accept": accept,
        }
        if (
            diag["rhat_max"] < 1.01
            and min(diag["ess_bulk_min"], diag["ess_tail_min"]) > 400
            and not diag["divergences"]
        ):
            break
    return trace, diag


def likelihood(mu, phi, d):
    return betabinom.logpmf(
        d.k.to_numpy(int), d.n.to_numpy(int), mu * phi, (1 - mu) * phi
    )


def model_cv(graph, d, cols, ref, seed, beta_scale=None):
    rng = np.random.default_rng(seed)
    predictions = np.empty(len(d))
    diagnostics = {}
    forecasts = []
    for year in [2023, 2024, 2025, None]:
        mask = d.draft_year == year
        train = d.loc[~mask]
        trace, diag = fit(graph, train, cols, seed + (year or 0), beta_scale=beta_scale)
        diagnostics[str(year or "full")] = diag
        print(cols[-1:], year, diag, flush=True)
        if year is None:
            break
        test = d.loc[mask]
        mu, phi = distribution(trace, train, test, cols)
        predictions[mask] = mu.mean(axis=(0, 1))
        latent = rng.beta(mu * phi, (1 - mu) * phi)
        samples = rng.binomial(test.n.to_numpy(int), latent)
        lo, hi = np.quantile(samples, [0.05, 0.95], axis=(0, 1))
        logp = likelihood(mu, phi, test)
        for i, pid in enumerate(test.index):
            forecasts.append(
                {
                    "nfl_id": int(pid),
                    "year": year,
                    "n": int(test.n.iloc[i]),
                    "k": int(test.k.iloc[i]),
                    "expected": float(predictions[mask][i] * test.n.iloc[i]),
                    "q05": lo[i],
                    "q95": hi[i],
                    "log_probability": logsumexp(logp[:, :, i])
                    - np.log(logp.shape[0] * logp.shape[1]),
                }
            )
    mu, phi = distribution(trace, d, d, cols)
    ll = likelihood(mu, phi, d)
    trace.add_groups(
        {"log_likelihood": xr.Dataset({"pressure": (("chain", "draw", "player"), ll)})}
    )
    result = score(d, predictions, ref)
    result.update(
        diagnostics=diagnostics,
        forecasts=forecasts,
        pareto_k=az.loo(trace, pointwise=True).pareto_k.values.tolist(),
        median_phi=float(trace.posterior.phi.median()),
    )
    if len(cols) == 7:
        v = trace.posterior.beta.values[:, :, -1]
        result["beta"] = {
            "mean": v.mean(),
            "q05": np.quantile(v, 0.05),
            "q95": np.quantile(v, 0.95),
            "positive": (v > 0).mean(),
        }
    return trace, result


def scouting(d, train, main, slot, cols):
    rng = np.random.default_rng(241)
    mu, phi = distribution(main, train, d, cols)
    baseline, _ = distribution(slot, train, d, ["pick"])
    k, n = d.k.to_numpy(), d.n.to_numpy()
    rate = rng.beta(mu * phi + k, (1 - mu) * phi + n - k)
    board = d[["display_name", "draft_year", "pick", "pb_force_an_N", "n", "k"]].copy()
    board["expected_500"] = 500 * rate.mean(axis=(0, 1))
    board["q05_500"], board["q95_500"] = 500 * np.quantile(
        rate, [0.05, 0.95], axis=(0, 1)
    )
    board["slot_500"] = 500 * baseline.mean(axis=(0, 1))
    board["added_500"] = board.expected_500 - board.slot_500
    board["combine_projection_500"] = 500 * mu.mean(axis=(0, 1))
    return board.sort_values("expected_500", ascending=False)
