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
  const h = s.strict;
  const rows = {
    "Stop wins ties": s.sensitivity.reverse,
    "Strict · 4 s": s.strict.all,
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
  return (
    <section id="survival" className="scroll-mt-14">
      <SectionHeading
        label="Figure 4 · Individual pressure"
        title="How soon does pressure arrive?"
      >
        Aalen–Johansen cumulative incidence by PB group among 42 observed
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
          <label>
            Time after snap · {fmt(time, 1)} s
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
                  {["Upper quarter", "Middle half", "Lower quarter"][i]} ·{" "}
                  {pct(a.value, 2)}
                </b>{" "}
                [{pct(a.low, 2)}, {pct(a.high, 2)}] · {c.players} players /{" "}
                {c.snaps} snaps
              </p>
            );
          })}
        </div>
        <div className="panel">
          <h3>Adjusted pressure hazards</h3>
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
            One common SD of turning acceleration, controlling for scouting and
            play context including throw time. Pressure wins millisecond ties
            through the earlier of the first stop and four seconds. The observed
            mean throw time is {fmt(s.throw_mean)} s. The 5+ interaction
            interval includes one. The PB Schoenfeld rank-time diagnostic gave p
            = {fmt(s.sensitivity.schoenfeld.p, 3)}.
          </p>
          <p>
            <b>
              {c.team_abbr} vs {c.possession_team} · Q{c.quarter} {c.game_clock}
            </b>{" "}
            · {c.game_id} / {c.play_id}
          </p>
          <p>
            {c.display_name} aligned inside among {c.number_of_pass_rushers}{" "}
            rushers and earned pressure at {fmt(c.ttp, 1)} s.{" "}
            {c.play_description}
          </p>
        </div>
      </div>
    </section>
  );
}
