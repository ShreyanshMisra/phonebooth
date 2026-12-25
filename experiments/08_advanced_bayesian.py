"""Compare latent, longitudinal and pooled cohorts with held-out DT scoring only."""

from phonebooth.discovery import save
from phonebooth.models.hierarchical_advanced import (
    DRILL,
    Engine,
    folds,
    parameters,
    population,
)
from phonebooth.study import references, score


def run():
    d, s = population()
    engine = Engine()
    result = {}
    for cut in [20, 100]:
        x = d[(d.n >= cut) & (d.edge == 0)]
        refs = references(x)
        entries = {
            "reference": refs,
            "one_drill": int((x[DRILL].notna().sum(axis=1) == 1).sum()),
            "models": {},
        }
        for kind in [
            "base",
            "tight",
            "latent",
            "panelbase",
            "panel",
            "poolbase",
            "pool",
        ]:
            group = d[d.n >= cut] if kind.startswith("pool") else x
            y, diag = folds(engine, group, s, kind)
            p, diag["full"] = engine.fit(group, s, kind)
            model = score(x, y.loc[x.index].to_numpy(), refs)
            model.update(
                players=len(group),
                seasons=int(s.nfl_id.isin(group.index).sum()),
                diagnostics=diag,
                posterior=parameters(p),
                oof={str(i): v for i, v in y.items()},
            )
            entries["models"][kind] = model
            print(cut, kind, model["r2"], model["delta_vs_mean"], flush=True)
        result[str(cut)] = entries
    save(result, "08_advanced_bayesian")


if __name__ == "__main__":
    run()
