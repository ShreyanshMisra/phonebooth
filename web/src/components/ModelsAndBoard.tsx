import { countInterval } from "../utils/physics";
import { useState, type ReactNode } from "react";
import type { Player, WebBundle } from "../types/phonebooth";
import { Tabs, fmt, pct, SectionHeading } from "./shared";

function Grid({ heads, children }: { heads: string; children: ReactNode }) {
  return (
    <div className="table-scroll">
      <table>
        <thead>
          <tr>
            {heads.split("|").map((h) => (
              <th key={h}>{h}</th>
            ))}
          </tr>
        </thead>
        <tbody>{children}</tbody>
      </table>
    </div>
  );
}
const interval = (v: number[]) => " [" + v.map((n) => fmt(n)).join(", ") + "]";
export function ModelsAndBoard({
  data: d,
  load,
}: {
  data: WebBundle;
  load: (id: number, slot: 0 | 1) => void;
}) {
  const [q, search] = useState(""),
    [missing, filter] = useState(false),
    [year, choose] = useState("");
  const [sort, order] = useState<
    "movement_rank" | "pb_500" | "realized_blk_pr" | "pb_force_an_N"
  >("movement_rank");
  const scores = (p: Player) =>
    sort === "movement_rank" ? -p.movement_rank : (p[sort] ?? -1);
  const players = d.players
    .filter(
      (p) =>
        (!missing || p.missing_either) &&
        (!year || p.draft_year === +year) &&
        p.display_name.toLowerCase().includes(q.toLowerCase()),
    )
    .sort((a, b) => scores(b) - scores(a));
  const [cut, setCut] = useState<"20" | "100">("100");
  const [category, setCategory] = useState("all");
  const benchmark = d.benchmarks[cut];
  const models = Object.entries(benchmark.models);
  const scale = Math.max(...models.map(([, v]) => Math.abs(v.r2)));
  const categoryOf = (k: string) =>
    [
      "bayes",
      "pb",
      "traditional_pb",
      "pick_pb",
      "ngs_pb",
      "glm",
      "joint",
      "gm",
      "expanded_pb",
    ].includes(k)
      ? "pb"
      : [
            "mean",
            "controls",
            "traditional",
            "pick",
            "ngs",
            "combine",
            "expanded",
            "control_bayes",
          ].includes(k)
        ? "base"
        : "sensitivity";
  return (
    <section id="models" className="scroll-mt-14 matrices">
      <SectionHeading
        label="Figure 3 · Class-held-out predictions"
        title="Model Leaderboard"
      >
        Weighted R² against the held-out class average. Bars left of zero
        indicate larger errors than that reference.
      </SectionHeading>
      <div className="panel mb-10">
        <div className="flex flex-wrap justify-between gap-3">
          <Tabs
            label="Model category"
            options={[
              ["all", "All Models"],
              ["pb", "Physics (+PB)"],
              ["base", "Controls & Baselines"],
              ["sensitivity", "Sensitivity"],
            ]}
            value={category}
            onChange={setCategory}
          />
          <Tabs
            label="Model sample"
            options={[
              ["100", "≥100"],
              ["20", "≥20"],
            ]}
            value={cut}
            onChange={setCut}
          />
        </div>
        <p className="caption">
          {benchmark.players} tackles · {benchmark.snaps.toLocaleString()} snaps
          · DT and DL suffixes identify the peer group.
        </p>
        <div className="ranking">
          {models
            .filter(([k]) => category === "all" || categoryOf(k) === category)
            .sort((a, b) => b[1].r2 - a[1].r2)
            .map(([k, v]) => (
              <div key={k}>
                <span>
                  {labels[k] ?? k.replaceAll("_", " ").replace("DRILL", "")}
                </span>
                <span className="track">
                  <i
                    style={{
                      width: (Math.abs(v.r2) * 50) / scale + "%",
                      [v.r2 < 0 ? "right" : "left"]: "50%",
                      background: v.r2 < 0 ? "var(--rust)" : "var(--cobalt)",
                    }}
                  />
                </span>
                <b className="mono">
                  {v.r2 > 0 ? "+" : ""}
                  {fmt(v.r2, 3)}
                </b>
              </div>
            ))}
        </div>
      </div>
      <SectionHeading
        label="Table 1 · Full cohort"
        title="52-DT Movement & Scouting Board"
      >
        Percentiles compare measured Combine linemen within class. Global
        movement ranks stay fixed when sorted or filtered. Ties use the DL
        composite. Page has Four-Bag only. GM projections are conditional on 500
        interior opportunities with a 90% predictive interval. These
        class-held-out fits can use later seasons.
      </SectionHeading>
      <div className="filters">
        <input
          type="search"
          placeholder="Find a prospect"
          aria-label="Find a prospect"
          value={q}
          onChange={(e) => search(e.target.value)}
        />
        <select
          aria-label="Class"
          value={year}
          onChange={(e) => choose(e.target.value)}
        >
          <option value="">All classes</option>
          {Object.keys(d.rookie.years).map((k) => (
            <option key={k}>{k}</option>
          ))}
        </select>
        <label>
          <input
            type="checkbox"
            checked={missing}
            onChange={(e) => filter(e.target.checked)}
          />{" "}
          Missing a timed test
        </label>
        <select
          aria-label="Order"
          value={sort}
          onChange={(e) => order(e.target.value as typeof sort)}
        >
          <option value="movement_rank">Movement grade</option>
          <option value="pb_force_an_N">Force</option>
          <option value="pb_500">GM projection</option>
          <option value="realized_blk_pr">Interior rate</option>
        </select>
        {players.length} players
      </div>
      <Grid heads="Movement rank|Player|Class|Pick|Wt lb|PB pct|Mean m/s²|Force N|GM / 500 [90% PI]|Combine / 500|Interior k/n (%)|Replay">
        {players.map((p) => (
          <tr key={p.nfl_id}>
            <td>{p.movement_rank}</td>
            <th>{p.display_name}</th>
            <td>{p.draft_year}</td>
            <td>{p.draft_overall_pick ?? "UDFA"}</td>
            <td>{p.weight}</td>
            <td>{fmt(p.pb_movement_pct, 1)}</td>
            <td>{fmt(p.pb_phys_an_mps2)}</td>
            <td>{fmt(p.pb_force_an_N, 0)}</td>
            <td>
              {fmt(p.pb_500, 1)} [
              {countInterval(p.predictive_p05, p.predictive_p95)}]
            </td>
            <td>{fmt(p.combine_only_500, 1)}</td>
            <td>
              {p.clean_interior_snaps
                ? p.clean_interior_blk_pressures +
                  "/" +
                  p.clean_interior_snaps +
                  " (" +
                  pct(p.realized_blk_pr, 2) +
                  ")"
                : "— (0 opps)"}
            </td>
            <td>
              {([0, 1] as const).map((i) => (
                <button key={i} onClick={() => load(p.nfl_id, i)}>
                  Load {i ? "B" : "A"}
                </button>
              ))}
            </td>
          </tr>
        ))}
      </Grid>
    </section>
  );
}
const labels: Record<string, string> = {
  mean: "Training mean",
  pick: "Draft pick",
  traditional: "Traditional",
  ngs: "NGS",
  controls: "Six controls",
  pb: "PB alone · exploratory",
  dl_pb: "PB · all DL",
  force: "Force alone",
  traditional_pb: "Traditional + PB",
  ngs_pb: "NGS + PB",
  pick_pb: "Pick + PB",
  expanded: "Expanded",
  expanded_pb: "Expanded + PB",
  glm: "Controls + PB ridge",
  glm_force: "Controls + force",
  joint: "Controls + both",
  bayes: "Primary Bayesian + PB",
  gm: "GM forecast",
  combine: "GM Combine only",
};
export function ModelAudit({ data: d }: { data: WebBundle }) {
  const a = d.benchmarks["100"],
    g = d.gm,
    v = g.valuation;
  return (
    <>
      {" "}
      <h3>Core Benchmark Matrix</h3>
      <p>
        {a.players} players with at least 100 opportunities · {a.snaps} snaps.
        PB uses within-year DT/NT acceleration unless marked all DL. GM uses
        all-DL drills and five non-pick controls. The primary beta-binomial
        model uses six controls and random year intercepts. DT and DL denote
        annual tackle and Combine line references. Pre excludes pick. Slot
        assigns undrafted players pick 260. Logslot takes its logarithm.
        Indicator adds undrafted status. The original pick model fills blanks
        with training medians.
      </p>
      <Grid heads="Model|Baseline R²|Tackle PB|All-DL PB">
        {(
          [
            ["Traditional", "traditional", "traditional"],
            ["NGS", "ngs", "ngs"],
            ["Draft pick", "pick", "pick"],
            ["Six controls", "controls", "controls"],
            ["Bayesian", "control_bayes", "primary"],
            ["PB alone", "mean", "standalone"],
          ] as const
        ).map(([label, base, k]) => (
          <tr key={k}>
            <th>{label}</th>
            <td>{k === "standalone" ? "—" : fmt(a.models[base].r2, 3)}</td>
            <td>{fmt(a.peers[k].tackle, 3)}</td>
            <td>{fmt(a.peers[k].all_dl, 3)}</td>
          </tr>
        ))}
        <tr>
          <th>Traditional · 19 complete</th>
          {(["base", "dt", "dl"] as const).map((k) => (
            <td key={k}>{fmt(a.complete.traditional.r2[k], 3)}</td>
          ))}
        </tr>
      </Grid>
      <p>
        Conditional GM forecast R² {fmt(a.models.gm.r2, 3)} versus{" "}
        {fmt(a.models.combine.r2, 3)} without drills. Calibration slope{" "}
        {fmt(a.models.gm.calibration_slope)}. The 52 prospects match eventual
        NFL positions. All-DL grades use measured Combine linemen as peers.
      </p>
      <details>
        <summary>Full Historical &amp; Sensitivity Archive</summary>
        <h4 className="version">Draft 4 · matched sensitivity fits</h4>
        <Grid heads="Model|Weighted R²|Log loss|Brier|2023 R²|2024 R²|2025 R²|Predictors">
          {Object.entries(a.models)
            .filter(
              ([, m], i, all) =>
                all.findIndex(
                  ([, other]) =>
                    JSON.stringify(other.predictions) ===
                    JSON.stringify(m.predictions),
                ) === i,
            )
            .map(([k, m]) => (
              <tr key={k}>
                <th>{labels[k] ?? k.replaceAll("_", " ")}</th>
                <td>{fmt(m.r2, 3)}</td>
                <td>{fmt(m.nll, 5)}</td>
                <td>{fmt(m.brier, 5)}</td>
                {Object.entries(m.folds).map(([y, r]) => (
                  <td key={y}>{fmt(r.r2, 3)}</td>
                ))}
                <td>{m.predictors.join(", ")}</td>
              </tr>
            ))}
        </Grid>
        <h4 className="version">Draft 1 · frozen historical suite</h4>
        <Grid heads="Specification|Weighted R²|Log loss|Brier">
          {Object.entries(d.validation.suite).map(([k, m]) => (
            <tr key={k}>
              <th>{k}</th>
              <td>{fmt(m.r2, 3)}</td>
              <td>{fmt(m.nll, 5)}</td>
              <td>{fmt(m.brier, 5)}</td>
            </tr>
          ))}
        </Grid>
      </details>
      <h3>Figure 6 · Selecting a quarter of each class</h3>
      <Grid heads="Group|Model|Quarter|Selected / observed inside / snaps|Rate [95%]|Paired change (pp) [95%]|EPA / 500">
        {[g.all, g.missing].flatMap((pop, i) =>
          [pop.combine_only_500, pop.pb_500].flatMap((m, j) =>
            (["top", "bottom"] as const).map((k) => {
              const r = m[k];
              return (
                <tr key={i + "-" + j + k}>
                  <th>{i ? "Missing timed" : "All"}</th>
                  <td>{j ? "With PB" : "Combine"}</td>
                  <td>{k}</td>
                  <td>
                    {r.selected} / {r.observed} / {r.snaps}
                  </td>
                  <td>
                    {pct(r.rate, 2)} [{r.ci95.map((n) => pct(n, 2)).join(", ")}]
                  </td>
                  <td>
                    {j
                      ? fmt(100 * pop.pb_500[k].delta) +
                        interval(pop.pb_500[k].delta_ci95.map((n) => 100 * n))
                      : "—"}
                  </td>
                  <td>{fmt(r.epa500, 1)}</td>
                </tr>
              );
            }),
          ),
        )}
      </Grid>
      <p>
        All 100,000 paired draws hold forecasts fixed. Estimated EPA per 500 ={" "}
        {v.formula}. Across {v.plays} non-screen plays, {v.pressured} with
        pressure, adjusted offensive EPA was {fmt(v.epa.adjusted_prevented, 3)}{" "}
        lower. Applying this association to every opportunity is an
        extrapolation.
      </p>
      <Grid heads="Prior seasons only|Training n|Observed n|Years|GM ρ [95%]|Combine ρ">
        {Object.entries(g.chronological).map(([y, r]) => (
          <tr key={y}>
            <th>{y}</th>
            <td>{r.training}</td>
            <td>{r.rankings.pb_500.observed}</td>
            <td>{r.years}</td>
            <td>
              {fmt(r.rankings.pb_500.rho)}
              {interval(r.rankings.pb_500.ci95)}
            </td>
            <td>{fmt(r.rankings.combine_only_500.rho)}</td>
          </tr>
        ))}
      </Grid>
      <Grid heads="Rookie year|Observed ≥ 1|PB ρ [95%]|GM held-out ρ|Prior-only GM ρ">
        {Object.entries(d.rookie.years).map(([y, rows]) => {
          const r = rows["1"];
          return (
            <tr key={y}>
              <th>{y}</th>
              <td>{r.players}</td>
              <td>
                {fmt(r.pb.rho)}
                {interval(r.pb.ci95)}
              </td>
              <td>{fmt(r.gm_loco.rho)}</td>
              <td>{fmt(r.gm_prior?.rho)}</td>
            </tr>
          );
        })}
      </Grid>
      <h3>Can players repeat the turn?</h3>
      <p>
        Repeat events cover {d.repeats.fb.repeated}/{d.repeats.fb.players}{" "}
        Four-Bag and {d.repeats.bc.repeated}/{d.repeats.bc.players} Body Control
        participants. A pilot should standardize timing, rest and layout,
        randomize order and estimate test–retest reliability before changing the
        Combine.
      </p>
    </>
  );
}
