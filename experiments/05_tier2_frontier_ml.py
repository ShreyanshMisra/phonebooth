import json
from pathlib import Path

from phonebooth.discovery import AN, BASE, save
from phonebooth.models.foundation import compare, paths
from phonebooth.models.nested import loco
from phonebooth.study import references, score, study


def main():
    _, _, d, tracks, audit = study()
    d, clouds, series = paths(tracks, d)
    ref = references(d)
    result = {"denominator": audit, "reference": ref, "models": {}}
    for signal, cols in [
        ("levy", ["area"]),
        ("logsig", ["dx", "dy", "lie"]),
        ("signed_bracket", ["lie"]),
    ]:
        for label, ctrls in [("", BASE), ("_an", BASE + [AN]), ("_only", [])]:
            r = loco(d, ctrls + cols)[1]
            r["delta_vs_controls"] = 1000 * (ref["controls"]["nll"] - r["nll"])
            result["models"][signal + label] = r
    for name, pred in compare(d, clouds, series, ref).items():
        result["models"][name] = score(d, pred, ref)
    bayes = json.loads(Path("artifacts/metrics/04_bayesian.json").read_text())
    assert bayes["reference"]["exposure"] == ref["exposure"]
    keys = [
        "nll",
        "brier",
        "r2",
        "calibration_slope",
        "calibration_intercept",
        "delta_vs_mean",
        "delta_vs_controls",
    ]
    all_models = {
        **{k: ref[k] for k in ["mean", "controls", "an", "force"]},
        **{"bayes_" + k: v for k, v in bayes["models"].items()},
        **result["models"],
    }
    result["leaderboard"] = {
        k: {s: r[s] for s in keys}
        for k, r in sorted(all_models.items(), key=lambda kv: kv[1]["nll"])
    }
    save(result, "05_frontier_ml")


if __name__ == "__main__":
    main()
