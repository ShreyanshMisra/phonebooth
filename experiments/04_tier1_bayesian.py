import arviz as az
from phonebooth.discovery import AN, BASE, FORCE, save
from phonebooth.models.bayesian import build, fit, model_cv, scouting
from phonebooth.study import references, study


def main():
    _, players, d, _, audit = study()
    ref = references(d)
    result = {"denominator": audit, "reference": ref, "models": {}}
    graph = build(len(d))
    traces = {}
    for j, (key, cols) in enumerate(
        {
            "intercept": [],
            "base": BASE,
            "an": BASE + [AN],
            "force": BASE + [FORCE],
        }.items()
    ):
        traces[key], result["models"][key] = model_cv(graph, d, cols, ref, 2027 + j)
    for ic in ["loo", "waic"]:
        comparison = az.compare(traces, ic=ic, method="stacking")
        result[ic] = comparison.drop(columns="scale", errors="ignore").to_dict("index")
    slot, result["slot_diagnostics"] = fit(graph, d, ["pick"], 214)
    scouting(players, d, traces["an"], slot, BASE + [AN]).to_csv(
        "artifacts/tables/bayesian_scouting_board.csv"
    )
    save(result, "04_bayesian")


if __name__ == "__main__":
    main()
