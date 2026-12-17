import { ModelAudit } from "./ModelsAndBoard";
import { HazardAudit } from "./SurvivalAndScheme";
import { useState } from "react";
import type { WebBundle } from "../types/phonebooth";
import { fmt, pct, SectionHeading, cobalt, rust } from "./shared";

export function Evidence({ data: d }: { data: WebBundle }) {
  const [frame, seek] = useState(14);
  const [sample, choose] = useState<"all" | "missing">("missing");
  const [side, quarter] = useState<"top" | "bottom">("top");
  const [cut, threshold] = useState<"20" | "100">("100");
  const c = d.transfer.case;
  const location = c.relative_m.map(([x, y]) => [25 + 90 * x, 28 - 90 * y]);
  const pop = d.decisions[sample];
  const names = (ids: number[]) =>
    ids
      .map((id) => d.players.find((p) => p.nfl_id === id)?.display_name)
      .join(", ") || "Unchanged";
  const z = d.benchmarks[cut];
  const delta = pop.loco.gm[side].differences;
  return (
    <details className="matrices" id="evidence">
      <summary>Technical &amp; Reproducibility Appendix</summary>
      <ModelAudit data={d} />
      <HazardAudit data={d} />
      <SectionHeading
        label="Technical appendix"
        title="What changes a selection?"
      >
        Compare fixed lists before filtering on playing time. Round each class
        quarter up before pooling (11 of 35 missing agility). Only the final two
        rows use prior seasons.
      </SectionHeading>
      <div className="filters">
        <select
          aria-label="Decision sample"
          value={sample}
          onChange={(e) => choose(e.target.value as typeof sample)}
        >
          <option value="all">All tackles</option>
          <option value="missing">Missing a timed test</option>
        </select>
        <select
          aria-label="Quarter"
          value={side}
          onChange={(e) => quarter(e.target.value as typeof side)}
        >
          <option value="top">Top quarter</option>
          <option value="bottom">Bottom quarter</option>
        </select>
      </div>
      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              {[
                "Window",
                "Baseline",
                "With drills",
                "DL grade alone",
                "Common picks",
                "Out",
                "In",
              ].map((k) => (
                <th key={k}>{k}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {[
              pop.loco,
              pop.rookie,
              pop.years[2023].loco,
              pop.years[2024].loco,
              pop.years[2025].loco,
              pop.years["2024"].prior,
              pop.years["2025"].prior,
            ].map((v, i) => (
              <tr key={i}>
                <th>
                  {
                    [
                      "All seasons",
                      "Rookies",
                      "2023 held out",
                      "2024 held out",
                      "2025 held out",
                      "2024 prior",
                      "2025 prior",
                    ][i]
                  }
                </th>
                {[v.base, v.gm, v.grade].map((a, j) => {
                  const r = a[side];
                  return (
                    <td key={j}>
                      <span>
                        {r.k}/{r.snaps} ({pct(r.rate, 2)})<br />
                        {r.observed}/{r.selected} observed inside
                      </span>
                    </td>
                  );
                })}
                <td>{v.gm[side].shared.length}</td>
                <td>{names(v.gm[side].removed)}</td>
                <td>{names(v.gm[side].added)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p>
        Pooled change with drills, 100,000 paired draws. Rate{" "}
        {fmt(delta.rate.delta * 100)} percentage points [
        {delta.rate.ci95.map((x) => fmt(100 * x)).join(", ")}] from{" "}
        {delta.rate.valid.toLocaleString("en-US")} valid draws. Pressures per
        selection {fmt(delta.production.delta)} [
        {delta.production.ci95.map((x) => fmt(x)).join(", ")}]. The rate
        excludes zero exposure. Production includes every selection.
      </p>
      <div className="two-up">
        <div className="panel">
          <h3>Murphy’s path from snap to pressure</h3>
          <svg
            viewBox="0 0 550 165"
            role="img"
            aria-label="Seattle versus Arizona, measured path in meters"
          >
            {location.map(([x, y], j) => (
              <circle
                key={j}
                cx={x}
                cy={y}
                r={j === frame ? 7 : 3}
                fill={j === frame ? rust : cobalt}
                opacity={j > frame ? 0.25 : 1}
              />
            ))}
          </svg>
          <label>
            Game clock from snap · {fmt(c.ms[frame] / 1000, 1)} s
            <input
              aria-label="Game time"
              type="range"
              min={0}
              max={c.ms.length - 1}
              value={frame}
              onChange={(e) => seek(+e.target.value)}
            />
          </label>
          <p>
            Displacement (x, y) in meters ·{" "}
            {c.relative_m[frame].map((x) => fmt(x)).join(", ")}. The tracking
            point gives no direct measure of contact or footwork.
          </p>
        </div>
        <div className="panel">
          <h3>Does movement carry over?</h3>
          <p>
            Tackle PB versus median NFL window p95. Require 20 usable windows
            per player. Stops or pressure before the endpoint disqualify a
            window. Longer windows select different rushes.
          </p>
          {Object.entries(d.transfer).map(([ms, v]) => {
            if (!("cuts" in v)) return null;
            const r = v.cuts["20"];
            return (
              <p key={ms}>
                <b>
                  {+ms / 1000} s · {r.players} tackles · {r.windows} windows
                </b>
                <br />ρ {fmt(r.pb_p95_an_dtz.rho)} [
                {r.pb_p95_an_dtz.ci95.map((x) => fmt(x)).join(", ")}] · adjusted
                for speed, weight and year {fmt(r.speed_adjusted.rho)}
              </p>
            );
          })}
        </div>
      </div>
      <details>
        <summary>Draft 4 · Movement and transfer checks</summary>
        <h4>At peak Four-Bag turning acceleration</h4>
        {d.movement.events
          .filter(
            (r) =>
              r.drill.startsWith("FOUR") && [57137, 57148].includes(r.nfl_id),
          )
          .map((r) => (
            <p key={r.nfl_id}>
              <strong>{names([r.nfl_id])}</strong> · {fmt(r.peak_speed)} m/s ·{" "}
              {fmt(r.omega)} rad/s · curvature {fmt(r.curvature)} m⁻¹.{" "}
              {r.upper_frames} frames reached p95. Clock starts{" "}
              {fmt(r.offset, 1)} s into the clip.
            </p>
          ))}
        <p>
          Held-out PB-only R² at 90th, 95th and 99th percentiles{" "}
          {[d.movement.grid.p90, d.movement.grid.p95, d.movement.grid.p99]
            .map((n) => fmt(n, 3))
            .join(" / ")}
          . Across 500 coordinate simulations at 0.02 yd SD the mean was{" "}
          {fmt(d.movement.noise.mean, 3)} (5th–95th{" "}
          {d.movement.noise.band90.map((v) => fmt(v, 3)).join(" to ")}).
        </p>
        {([1000, 1500, 2000] as const).map((ms) => (
          <div key={ms}>
            <h4>{ms / 1000} seconds · categorical year, weight and speed</h4>
            {(["original", "common", "min5"] as const).map((k, i) => {
              const r = d.transfer[ms].robustness[k];
              return (
                <p key={k}>
                  {["Original", "Common plays", "Five frames or more"][i]} ·{" "}
                  {r.windows} windows · ρ {fmt(r.categorical.rho)} [
                  {r.categorical.ci95.map((v) => fmt(v)).join(", ")}]
                </p>
              );
            })}
          </div>
        ))}
      </details>
      <details>
        <summary>Draft 4 · Prior-season forecast calibration</summary>
        <p>
          Expected rookie pressures condition on realized interior opportunities
          across all observed tackles.
        </p>
        {([2024, 2025] as const).map((y) => {
          const r = d.rookie.years[y][1].chronological_pb_500_calibration;
          return (
            <p key={y}>
              {y} · {fmt(r.expected, 1)} expected and {r.observed} recorded.
            </p>
          );
        })}
      </details>
      <h3>Drill and model sensitivity</h3>
      <label>
        Minimum opportunities{" "}
        <select
          value={cut}
          onChange={(e) => threshold(e.target.value as typeof cut)}
        >
          <option>100</option>
          <option>20</option>
        </select>
      </label>
      <p>
        {z.players} players. Partial ranks adjust for pick, forty, weight, arm
        length and NGS athleticism and final grade. Shrinkage adds 100
        opportunities at the pooled rate. The two lowest individual training
        losses can select a different pair from the best joint loss across all
        15 pairs.
      </p>
      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              <th>Drill</th>
              <th>Players</th>
              <th>Raw ρ</th>
              <th>Shrunk ρ</th>
            </tr>
          </thead>
          <tbody>
            {Object.entries(z.drills).map(([k, v]) => (
              <tr key={k}>
                <th>{k.toLowerCase().replaceAll("_", " ")}</th>
                <td>{v.rate.n}</td>
                <td>{fmt(v.rate.rho, 3)}</td>
                <td>{fmt(v.eb.rho, 3)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {Object.entries(z.pairs.folds).map(([y, v]) => (
        <p key={y}>
          {y} held out ·{" "}
          {v.selected.join(" + ").toLowerCase().replaceAll("_", " ")}
        </p>
      ))}
      <p>
        Bayesian R² {fmt(z.models.bayes.r2, 3)} weighted,{" "}
        {fmt(z.models.bayes.unweighted_r2, 3)} equal-player. Excluding the three
        busiest players gives {fmt(z.models.bayes.omit_three.r2, 3)} with
        forecasts fixed and {fmt(z.refit.bayes, 3)} after refitting.
      </p>
      <details>
        <summary>
          Draft 4 · Core paired comparisons · 10,000 draws within class
        </summary>
        <p>
          First minus second. Positive R² changes and negative loss changes
          favor the first model. Intervals hold predictions fixed.
        </p>
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th>Models</th>
                <th>Weighted ΔR² [95%]</th>
                <th>Equal ΔR²</th>
                <th>Δ log loss</th>
                <th>Δ Brier</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(z.paired)
                .filter(([key]) =>
                  [
                    "pb vs bayes",
                    "bayes vs glm",
                    "gm vs combine",
                    "traditional_pb vs traditional",
                    "ngs_pb vs ngs",
                    "pick_pb vs pick",
                    "dl_pb vs pb",
                    "bayes_dl vs bayes",
                  ].includes(key),
                )
                .map(([k, v]) => (
                  <tr key={k}>
                    <th>{k.replaceAll("_", " ")}</th>
                    <td>
                      {fmt(v.weighted.delta, 3)} [
                      {v.weighted.ci95.map((x) => fmt(x, 3)).join(", ")}]
                    </td>
                    <td>{fmt(v.equal.delta, 3)}</td>
                    <td>{fmt(v.weighted_loss.delta, 5)}</td>
                    <td>{fmt(v.weighted_brier.delta, 5)}</td>
                  </tr>
                ))}
            </tbody>
          </table>
        </div>
      </details>
      <p>
        Download the{" "}
        <a
          download="phonebooth-draft4.json"
          href={
            "data:application/json;charset=utf-8," +
            encodeURIComponent(JSON.stringify(d))
          }
        >
          full research bundle
        </a>{" "}
        for the complete sensitivity results and forecast diagnostics.
      </p>
    </details>
  );
}
