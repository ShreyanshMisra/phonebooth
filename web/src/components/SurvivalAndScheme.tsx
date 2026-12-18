import { useState } from "react";
import type { WebBundle } from "../types/phonebooth";
import { fmt, pct, SectionHeading, cobalt, rust, slate } from "./shared";
import { incidenceAt } from "../utils/physics";
export function SurvivalAndScheme({ data }: { data: WebBundle }) {
  const [time, setTime] = useState(3);
  const { survival: s, case: c } = data;
  const groups = Object.entries(s.curves),
    colors = [cobalt, slate, rust];
  const ceiling =
    Math.ceil(100 * Math.max(...groups.flatMap(([, v]) => v.high))) / 100;
  const x = (t: number) => 50 + t * 140,
    y = (v: number) => 260 - (240 * v) / ceiling;
  const rows = hazards(data);
  const [focus, select] = useState("Strict (4 s)");
  const [sd, setSd] = useState(1);
  const b = data.benchmarks[100],
    v = data.gm.valuation;
  const base = b.pressures / b.snaps,
    shift = b.models.bayes.beta.mean * sd;
  const rate = 1 / (1 + (Math.exp(-shift) * (1 - base)) / base),
    extra = 500 * (rate - base);
  const fits = Object.entries(rows).filter(
    ([key]) =>
      !["Rookie ≥ 40", "Draft indicators", "Season and experience"].includes(
        key,
      ),
  );
  const project = (hr: number) => 258 + Math.log2(hr) * 98;
  return (
    <section id="survival" className="scroll-mt-14">
      <SectionHeading title="How soon does pressure arrive?">
        Aalen-Johansen cumulative incidence by PB group among 42 observed
        tackles. Release and other recorded stops compete with pressure. Shading
        shows pointwise 95% player bootstrap intervals.
      </SectionHeading>
      <div className="two-up">
        <div className="panel">
          <svg
            viewBox="0 0 640 300"
            role="img"
            aria-label="Cumulative incidence from zero to four seconds"
          >
            {[0, 1, 2, 3, 4].map((i) => (
              <g key={i}>
                <path
                  d={"M50 " + y((i * ceiling) / 4) + "H610"}
                  stroke="#ddd"
                />
                <text x={x(i)} y={288}>
                  {i}s
                </text>
                <text x={2} y={y((i * ceiling) / 4) + 4}>
                  {pct((i * ceiling) / 4, 1)}
                </text>
              </g>
            ))}
            {groups.map(([k, c], i) => {
              const steps = (v: number[]) =>
                c.t.flatMap((t, j) => [
                  x(t) + "," + y(v[Math.max(0, j - 1)]),
                  x(t) + "," + y(v[j]),
                ]);
              return (
                <g key={k}>
                  <polygon
                    points={[...steps(c.low), ...steps(c.high).reverse()].join(
                      " ",
                    )}
                    fill={colors[i]}
                    opacity=".1"
                  />
                  <polyline
                    fill="none"
                    points={steps(c.cif).join(" ")}
                    stroke={colors[i]}
                    strokeWidth="3"
                  />
                </g>
              );
            })}
            <path d={"M" + x(time) + " 20V260"} stroke="black" />
          </svg>
          <p className="caption">
            Figure 4. Cumulative probability of pressure by turning score group.
          </p>
          <label>
            Time after snap ({fmt(time, 1)} s)
            <input
              type="range"
              min="0"
              max="4"
              step=".1"
              value={time}
              onChange={(e) => setTime(+e.target.value)}
            />
          </label>
          {groups.map(([k, c], i) => {
            const a = incidenceAt(c, time);
            return (
              <p key={k} style={{ color: colors[i] }}>
                <b>
                  {["Upper quarter", "Middle half", "Lower quarter"][i]},{" "}
                  {pct(a.value, 2)}
                </b>{" "}
                [{pct(a.low, 2)}, {pct(a.high, 2)}], {c.players} players /{" "}
                {c.snaps} snaps
              </p>
            );
          })}
          <p>
            <b>
              {c.team_abbr} vs {c.possession_team}, Q{c.quarter} {c.game_clock}
            </b>
            , {c.game_id} / {c.play_id}
          </p>
          <p>
            {c.display_name} aligned inside among {c.number_of_pass_rushers}{" "}
            rushers and earned pressure at {fmt(c.ttp, 1)} s.{" "}
            {c.play_description.replaceAll(";", ",")}
          </p>
        </div>
        <div className="min-w-0">
          <div className="panel">
            <h3>Adjusted Cox hazard ratios</h3>
            <svg
              className="w-full"
              viewBox="0 0 520 296"
              aria-label="Cox hazard ratios with 95% intervals"
            >
              {[0.5, 1, 2, 4].map((v) => (
                <g key={v}>
                  <path
                    d={"M" + project(v) + " 25V294"}
                    stroke={v === 1 ? slate : "#ddd"}
                  />
                  <text x={project(v)} y={17} textAnchor="middle">
                    {fmt(v)}
                  </text>
                </g>
              ))}
              {fits.map(([name, r], i) => {
                const color = name === "2024 rookies" ? rust : cobalt;
                return (
                  <g
                    key={name}
                    transform={"translate(0 " + (41 + i * 29) + ")"}
                    role="button"
                    tabIndex={0}
                    aria-pressed={focus === name}
                    onFocus={() => select(name)}
                    onClick={() => select(name)}
                    onMouseEnter={() => select(name)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" || e.key === " ") select(name);
                    }}
                    style={{ cursor: "pointer" }}
                  >
                    <rect
                      y={-14}
                      width={520}
                      height={28}
                      fill={focus === name ? "#1b4f7212" : "transparent"}
                    />
                    <text y={5} fill={color}>
                      {name}
                    </text>
                    <path
                      d={`M${project(r.ci95[0])} -5v10m0 -5H${project(r.ci95[1])}m0 -5v10`}
                      stroke={color}
                      strokeWidth={2}
                    />
                    <circle cx={project(r.hr)} r={5} fill={color} />
                    <text x={517} y={5} textAnchor="end">
                      {fmt(r.hr, 3)}
                    </text>
                  </g>
                );
              })}
            </svg>
            <p className="caption">
              Figure 5. {focus}, 95% CI{" "}
              {fits
                .find(([k]) => k === focus)![1]
                .ci95.map((x) => fmt(x, 3))
                .join("–")}
              . HR 1.00 means no change.
            </p>
          </div>
          <div className="panel mt-5">
            <h3>Front-Office EPA Impact Calculator</h3>
            <label className="block mt-4">
              Turning score (+{fmt(sd, 1)} SD)
              <input
                type="range"
                className="w-full"
                min="0"
                max="2"
                step=".1"
                value={sd}
                onChange={(e) => setSd(+e.target.value)}
              />
            </label>
            <dl className="kpis">
              {[
                ["Expected rate", pct(rate, 2)],
                ["Extra pressures / 500", fmt(extra, 1)],
                ["EPA prevented", fmt(extra * v.epa.adjusted_prevented, 2)],
                ["WPA prevented", pct(extra * v.wpa.adjusted_prevented, 1)],
              ].map(([k, v]) => (
                <div key={k}>
                  <dt>{k}</dt>
                  <dd>{v}</dd>
                </div>
              ))}
            </dl>
            <p className="caption">
              EPA per pressure (adjusted) {fmt(v.epa.adjusted_prevented, 3)}.
              Illustration from a {pct(base, 2)} baseline and a +{fmt(shift, 3)}{" "}
              posterior log-odds shift. Adjusted play associations are summed
              over extra pressures, not a causal forecast or a single-game win
              probability.
            </p>
          </div>
        </div>
      </div>
    </section>
  );
}
function hazards({ survival: s }: WebBundle) {
  const h = s.strict;
  return {
    "Stop wins ties": s.sensitivity.reverse,
    "Strict (4 s)": s.strict.all,
    "Rookie ≥ 40": h.rookie,
    "2023 rookies": s.rookie_years[2023].strict,
    "2024 rookies": s.rookie_years[2024].strict,
    "2025 rookies": s.rookie_years[2025].strict,
    "Omit 2024": s.sensitivity.omit2024,
    "Draft indicators": s.sensitivity.draft,
    "Season and experience": s.sensitivity.season_experience,
    "Four rushers": h.four,
    "Five or more": h.blitz,
    "5+ interaction": h.interaction,
  };
}
export function HazardAudit({ data }: { data: WebBundle }) {
  const rows = hazards(data),
    s = data.survival;
  return (
    <>
      {" "}
      <h3>Adjusted Cox hazard ratios</h3>
      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              <th>Fit</th>
              <th>Players / snaps / events</th>
              <th>HR [95% CI]</th>
            </tr>
          </thead>
          <tbody>
            {Object.entries(rows).map(([k, r]) => (
              <tr key={k}>
                <th>{k}</th>
                <td>
                  {r.players} / {r.n} / {r.k}
                </td>
                <td>
                  {fmt(r.hr, 3)} [{r.ci95.map((v) => fmt(v, 3)).join(", ")}]
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p>
        One common SD of turning acceleration, controlling for scouting and play
        context including throw time. Pressure wins millisecond ties through the
        earlier of the first stop and four seconds. The observed mean throw time
        is {fmt(s.throw_mean)} s. The 5+ interaction interval includes one. The
        PB Schoenfeld rank-time diagnostic gave p ={" "}
        {fmt(s.sensitivity.schoenfeld.p, 3)}.
      </p>
    </>
  );
}
