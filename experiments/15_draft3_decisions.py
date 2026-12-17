"""Preserve availability, zero exposure and fixed list membership in paired comparisons."""

import runpy

import numpy as np
from phonebooth.discovery import save
from phonebooth.reconciliation import DL, rank_stats
from phonebooth.runchain import board


def interval(x):
    x = x[np.isfinite(x)]
    return {
        "valid": len(x),
        "ci95": np.quantile(x, [0.025, 0.975]) if len(x) else [None, None],
    }


def compare(g, prior=False, B=100000):
    g = g.sort_index()
    w = runpy.run_path("experiments/13_draft3_models.py")["weights"](g, B)
    prefix = "chronological_" if prior else ""
    out = {}
    samples = {}
    for tag, col in [
        ("base", prefix + "combine_only_500"),
        ("gm", prefix + "pb_500"),
        ("grade", DL),
        ("physical", "pb_phys_an_mps2"),
    ]:
        assert g[col].notna().all()
        out[tag] = rank_stats(g[g.n > 0], col)
        for side in ["top", "bottom"]:
            ids = []
            for _, z in g.groupby("draft_year"):
                ids.extend(
                    z.sort_values(col, ascending=side == "bottom", kind="stable")
                    .head(int(np.ceil(len(z) / 4)))
                    .index
                )
            sub = g.loc[ids]
            r = w[:, g.index.get_indexer(ids)]
            n = r @ sub.n.to_numpy(float)
            k = r @ sub.k.to_numpy(float)
            total = r.sum(1)
            with np.errstate(divide="ignore", invalid="ignore"):
                stats = {
                    "rate": k / n,
                    "availability": (r @ sub.n.gt(0).to_numpy(float)) / total,
                    "production": k / total,
                    "opportunity": n / total,
                }
            record = {
                "ids": ids,
                "selected": len(ids),
                "observed": int((sub.n > 0).sum()),
                "k": sub.k.sum(),
                "snaps": sub.n.sum(),
                "rate": sub.k.sum() / sub.n.sum() if sub.n.sum() else None,
                "production": sub.k.mean(),
                "opportunity": sub.n.mean(),
                "availability": (sub.n > 0).mean(),
                "intervals": {key: interval(v) for key, v in stats.items()},
            }
            if tag == "base":
                samples[side] = stats
            else:
                a = set(out["base"][side]["ids"])
                b = set(ids)
                record.update(
                    shared=sorted(a & b),
                    removed=sorted(a - b),
                    added=sorted(b - a),
                    jaccard=len(a & b) / len(a | b),
                    differences={
                        key: dict(
                            delta=record[key] - out["base"][side][key]
                            if None not in (record[key], out["base"][side][key])
                            else None,
                            **interval(v - samples[side][key]),
                        )
                        for key, v in stats.items()
                    },
                )
            out[tag][side] = record
    return out


def run():
    e = runpy.run_path("experiments/10_draft2_reconciliation.py")
    _, d, _, _, f, *_ = e["canonical"](board())
    rookie = (
        f.join(d.draft_year, on="nfl_id")
        .query("draft_year==reg_year")
        .groupby("nfl_id")
        .blocked.agg(n="size", k="sum")
    )
    out = {}
    for name, g in [("all", d), ("missing", d[d.missing_either])]:
        z = g.drop(columns=["n", "k"]).join(rookie).fillna({"k": 0, "n": 0})
        out[name] = {"loco": compare(g, B=100000), "rookie": compare(z), "years": {}}
        for year, h in g.groupby("draft_year"):
            r = z.loc[h.index]
            v = {"loco": compare(h), "rookie": compare(r)}
            if year > 2023:
                v.update(prior=compare(h, True), prior_rookie=compare(r, True))
            out[name]["years"][year] = v
    print(out["missing"]["loco"]["gm"]["top"])
    assert out["all"]["years"][2024]["prior"]["gm"]["top"]["jaccard"] == 1
    assert out["all"]["years"][2025]["prior"]["gm"]["top"]["k"] == 46
    save(e["clean"](out), "15_draft3_decisions")


if __name__ == "__main__":
    from phonebooth.runchain import stage

    stage(15, run)
