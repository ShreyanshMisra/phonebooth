"""Phase 2C hierarchical models. Only training players enter the likelihood."""

import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import arviz as az
import numpy as np
import nutpie
import pandas as pd
import pymc as pm
from scipy.special import expit

from .. import io, panel
from ..discovery import BASE, DRILLS, PB, setup
from ..models.nested import scale

DRILL = ["drill_" + name for name in PB]
YEARS = [2023, 2024, 2025]


def population():
    db, people, tracks, reps = setup()
    io.clean_snaps(db)
    names = db.table("players").df().set_index("nfl_id").display_name
    groups = []
    for edge, positions in enumerate([["DT", "NT"], ["DE", "OLB"]]):
        p = people[people.nfl_position.isin(positions)]
        groups.append(panel.standardize(p, reps, DRILLS, PB).assign(edge=edge))
    players = pd.concat(groups).join(names).sort_index()
    combo = panel.standardize(people[people.combine_position == "DL"], reps, DRILLS, PB)
    for col in DRILL:
        players["pre_" + col] = combo[col]
    players["force_N"] = (
        reps[reps.drill_name.isin(PB)]
        .groupby(["nfl_id", "drill_name"])
        .force_an_N.mean()
        .groupby(level=0)
        .mean()
    )
    annual = db.sql("""select nfl_id,reg_year season,count(*) n,sum(blocked) k from snaps join players using(nfl_id)
    where (nfl_position in ('DT','NT') and lined_up_position='INTERIOR_LINE')
    or (nfl_position in ('DE','OLB') and lined_up_position='EDGE')
    group by 1,2 order by 1,2""").df()
    d = players.join(annual.groupby("nfl_id")[["k", "n"]].sum())
    d[["k", "n"]] = d[["k", "n"]].fillna(0).astype(int)
    return d, annual


def build(kind):
    """The normal measurement block is factored as p(drills) p(theta | drills)."""
    latent = kind in ["latent", "panel", "pool", "pre"]
    with pm.Model() as model:

        def data(key, arr):
            return pm.Data(key, arr)

        X = data("X", np.zeros((4, 6)))
        y = data("year_idx", np.arange(4, dtype="int32") % 3)
        n = data("exposures", np.ones(4, dtype="int32"))
        k = data("events", np.ones(4, dtype="int32"))
        a = pm.Normal("alpha", -2.6, 0.85)
        gamma = pm.Normal("gamma", 0, 0.05 if kind == "tight" else 0.20, shape=6)
        sy = pm.HalfNormal("sy", 0.15)
        year = pm.Normal("year", 0, 1, shape=3) * sy
        phi = pm.LogNormal("phi", np.log(200), 1.1)
        eta = a + X @ gamma
        if latent:
            m = data("obs_mask", np.ones((4, 2)))
            z = data("obs", np.ones((4, 2)))
            tau = pm.LogNormal("tau", np.log(0.65), 0.4)
            sig = pm.LogNormal("sigma", np.log(0.75), 0.4, shape=2)
            prec = m / sig**2
            var = 1 / (1 / tau**2 + prec.sum(axis=1))
            mu = var * (z * prec).sum(axis=1)
            pm.Potential(
                "measurement",
                -0.5
                * (
                    (z * z * prec).sum()
                    - (mu**2 / var).sum()
                    + (m * pm.math.log(sig**2)).sum()
                    + pm.math.log(tau**2 / var).sum()
                ),
            )
            eps = pm.Normal("epsilon", 0, 1, shape=118)[: X.shape[0]]
            theta = mu + pm.math.sqrt(var) * eps
            beta = pm.Normal("beta", 0, 0.4)
            eta = eta + beta * theta
        if kind.startswith("pool"):
            edge = data("is_edge", np.ones(4))
            eta = eta + pm.Normal("edge_offset", 0, 0.5) * edge
            if latent:
                eta = eta + pm.Normal("slope_diff", 0, 0.35) * theta * edge
        if kind.startswith(("panel", "pool")):
            owner = data("owner", np.arange(4, dtype="int32"))
            player = pm.Normal("player", 0, 1, shape=118)[: X.shape[0]]
            eta = (eta + pm.HalfNormal("sp", 0.25) * player)[owner]
            if kind.startswith("panel"):
                exp = data("experience", np.arange(4, dtype="int32") % 3)
                coeff = pm.Normal("exp_effect", 0, 0.25, shape=2)
                eta = (
                    eta + coeff[0] * pm.math.eq(exp, 1) + coeff[1] * pm.math.eq(exp, 2)
                )
                if latent:
                    eta = eta + pm.Normal("breakout", 0, 0.25) * theta[
                        owner
                    ] * pm.math.gt(exp, 0)
        p = pm.math.sigmoid(eta + year[y])
        pm.BetaBinomial("outcome", n=n, alpha=p * phi, beta=(1 - p) * phi, observed=k)
    return nutpie.compile_pymc_model(model)


def design(train, d, kind):
    cols = {"slot": ["pick"], "pre": BASE[1:], "prebase": BASE[1:]}.get(kind, BASE)
    _, x = scale(train[cols].to_numpy(float)[None], d[cols].to_numpy(float)[None])
    return np.pad(x[0, :, 1:], ((0, 0), (0, 6 - len(cols))))


def measured(d, kind):
    return d[[("pre_" if kind == "pre" else "") + s for s in DRILL]].to_numpy(float)


def rows(d, annual, kind):
    if kind.startswith(("panel", "pool")):
        s = annual[annual.nfl_id.isin(d.index)]
        idx = d.index.get_indexer(s.nfl_id)
        year = s.season.to_numpy(int)
        return idx, year - 2023, year - d.draft_year.to_numpy()[idx], s
    return np.arange(len(d)), d.draft_year.to_numpy(int) - 2023, np.zeros(len(d)), d


def inputs(train, annual, kind):
    ix, y, xp, s = rows(train, annual, kind)
    args = {
        "X": design(train, train, kind),
        "year_idx": y,
        "events": s.k.to_numpy(int),
        "exposures": s.n.to_numpy(int),
    }
    if kind in ["latent", "panel", "pool", "pre"]:
        z = measured(train, kind)
        args.update(obs_mask=np.isfinite(z).astype(float), obs=np.nan_to_num(z))
    if kind.startswith(("panel", "pool")):
        args.update(owner=ix)
    if kind.startswith("pool"):
        args.update(is_edge=train.edge.to_numpy(float))
    if kind.startswith("panel"):
        args.update(experience=xp)
    return args


def summary(x):
    return {
        "mean": float(x.mean()),
        "q05": float(np.quantile(x, 0.05)),
        "q95": float(np.quantile(x, 0.95)),
        "positive": float((x > 0).mean()),
    }


class Engine:
    def __init__(self):
        self.graphs = {}
        # Freeze original input-specific seeds across source formatting changes.
        # Increment the cache version when changing a prior or the sampler.
        self.seeds = json.loads(Path("configs/phase2c_seeds.json").read_text())
        self.cache = Path("data/processed/nuts_draft4")
        self.cache.mkdir(exist_ok=True, parents=True)

    def fit(self, train, annual, kind):
        args = inputs(train, annual, kind)
        digest = hashlib.sha256(kind.encode())
        for k, v in args.items():
            digest.update(k.encode() + str(v.shape).encode() + v.tobytes())
        key = digest.hexdigest()
        seed = self.seeds.get(key, int(key[:7], 16))
        # The complete source covers prior constants, parameterization, gates and retry schedule.
        identity = {
            "design": key,
            "seed": seed,
            "kind": kind,
            "source": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "environment": hashlib.sha256(Path("uv.lock").read_bytes()).hexdigest(),
            "libraries": {
                lib: version(lib)
                for lib in ("pymc", "pytensor", "numpy", "nutpie", "arviz")
            },
        }
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        file = self.cache / (key + ".npz")
        if file.exists():
            with np.load(file) as f:
                return {k: f[k] for k in f if k != "diag"}, json.loads(str(f["diag"]))
        if kind not in self.graphs:
            self.graphs[kind] = build(kind)
        mod = self.graphs[kind].with_data(**args)
        for count, accept in [(1000, 0.965), (1800, 0.99), (3000, 0.997)]:
            trace = nutpie.sample(
                mod,
                chains=4,
                cores=3,
                draws=count,
                tune=1000,
                seed=seed,
                target_accept=accept,
                progress_bar=False,
                save_warmup=False,
            )
            diag = {
                "identity": identity,
                "posterior_key": key,
                "rhat": float(az.rhat(trace).to_dataarray().max()),
                "bulk": float(az.ess(trace).to_dataarray().min()),
                "tail": float(az.ess(trace, method="tail").to_dataarray().min()),
                "div": int(trace.sample_stats.diverging.sum()),
                "draws": count,
                "accept": accept,
            }
            print(kind, len(train), diag, flush=True)
            if (
                diag["rhat"] < 1.01
                and min(diag["bulk"], diag["tail"]) > 400
                and diag["div"] == 0
            ):
                break
        else:
            raise ValueError(diag)
        p = {
            k: v.values.reshape((-1, *v.values.shape[2:]))
            for k, v in trace.posterior.data_vars.items()
            if k not in ["epsilon", "player"]
        }
        np.savez(file, diag=json.dumps(diag), **p)
        return p, diag


def predict(train, test, annual, kind, p, seed=2027):
    rng = np.random.default_rng(seed)
    eta = p["alpha"][:, None] + p["gamma"] @ design(train, test, kind).T
    if "beta" in p:
        z = measured(test, kind)
        prec = np.isfinite(z)[None] / p["sigma"][:, None, :] ** 2
        var = 1 / (1 / p["tau"][:, None] ** 2 + prec.sum(2))
        theta = var * (prec * np.nan_to_num(z)).sum(2) + np.sqrt(var) * rng.normal(
            size=var.shape
        )
        eta += theta * p["beta"][:, None]
        if "slope_diff" in p:
            eta += theta * p["slope_diff"][:, None] * test.edge.to_numpy()
    if kind.startswith("pool"):
        eta += p["edge_offset"][:, None] * test.edge.to_numpy()
    idx, year, xp, s = rows(test, annual, kind)
    if "sp" in p:
        eta += p["sp"][:, None] * rng.normal(size=eta.shape)
    eta = eta[:, idx] + p["sy"][:, None] * p["year"][:, year]
    if "exp_effect" in p:
        eta += p["exp_effect"][:, [0]] * (xp == 1) + p["exp_effect"][:, [1]] * (xp == 2)
        if "breakout" in p:
            eta += theta[:, idx] * p["breakout"][:, None] * (xp > 0)
    mu = expit(eta)
    if kind.startswith(("panel", "pool")):
        return np.column_stack(
            [
                np.average(mu[:, idx == i], axis=1, weights=s.n.to_numpy()[idx == i])
                for i in range(len(test))
            ]
        )
    return mu


def folds(engine, pop, annual, kind):
    test_dts = pop[pop.edge == 0]
    predictions = pd.Series(index=test_dts.index, dtype=float)
    diagnostics = {}
    for year in YEARS:
        train = pop[pop.draft_year != year]
        test = test_dts[test_dts.draft_year == year]
        p, diagnostics[str(year)] = engine.fit(train, annual, kind)
        predictions.loc[test.index] = predict(
            train, test, annual, kind, p, seed=year
        ).mean(0)
    return predictions, diagnostics


def parameters(p):
    result = {
        k: summary(p[k])
        for k in ["beta", "breakout", "sy", "sp", "tau", "phi"]
        if k in p
    }
    if "sigma" in p:
        for i, key in enumerate(["four_bag", "body_control"]):
            error = p["sigma"][:, i]
            result[key] = {
                "sigma": summary(error),
                "reliability": summary(p["tau"] ** 2 / (p["tau"] ** 2 + error**2)),
            }
        result["beta_per_sd"] = summary(p["beta"] * p["tau"])
    if "exp_effect" in p:
        result["year2"] = summary(p["exp_effect"][:, 0])
        result["year3"] = summary(p["exp_effect"][:, 1])
    if "slope_diff" in p:
        result["beta_edge"] = summary(p["beta"] + p["slope_diff"])
        result["dt_minus_edge"] = summary(-p["slope_diff"])
    return result
