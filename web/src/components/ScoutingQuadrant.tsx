import { countInterval } from "../utils/physics";
import { useState } from "react";
import type { Player } from "../types/phonebooth";
import { computeAccelMps2, computeIsoForceCurve } from "../utils/physics";
import {
  Tabs,
  cobalt,
  Figure,
  fmt,
  grid,
  ochre,
  pct,
  SectionHeading,
} from "./shared";

const callouts = [
  "Byron Murphy II",
  "Ruke Orhorhoro",
  "T'Vondre Sweat",
  "Gervon Dexter",
  "Darius Robinson",
  "Alfred Collins",
  "Joshua Farmer",
];
export const playerAccel = (p: Player) =>
  p.pb_phys_an_mps2 ?? computeAccelMps2(p.pb_force_an_N, p.weight);
export function ScoutingQuadrant({
  players,
  load,
}: {
  players: Player[];
  load: (id: number, slot: 0 | 1) => void;
}) {
  const [year, setYear] = useState("all");
  const [cutoff, setCutoff] = useState(0);
  const [opt, setOpt] = useState(false);
  const [selected, setSelected] = useState(
    players.find((p) => p.display_name === "T'Vondre Sweat") ?? players[0],
  );
  const [metric, change] = useState("mean");
  const value = (p: Player) =>
    metric === "mean"
      ? playerAccel(p)
      : metric === "fb"
        ? p.fb_p95_an_mps2
        : p.bc_p95_an_mps2;
  const measured = players.filter((p) => value(p) != null);
  const accel = (p: Player) => value(p)!;
  const visible = measured.filter(
    (p) =>
      (year === "all" || p.draft_year === +year) &&
      p.clean_interior_snaps >= cutoff &&
      (!opt || p.missing_either),
  );
  const minW =
    Math.floor(Math.min(...players.map((p) => p.weight)) / 10) * 10 - 5;
  const maxW =
    Math.ceil(Math.max(...players.map((p) => p.weight)) / 10) * 10 + 5;
  const aMax = Math.ceil(
    Math.max(...measured.map(accel), computeAccelMps2(825, minW)) + 0.7,
  );
  const aMin = Math.floor(
    Math.min(...measured.map(accel), computeAccelMps2(550, maxW)) - 0.15,
  );
  const x = (w: number) => 53 + ((w - minW) / (maxW - minW)) * 623;
  const y = (a: number) => 327 - ((a - aMin) / (aMax - aMin)) * 299;
  const pointRadius = (p: Player) =>
    3 + Math.sqrt(p.clean_interior_snaps) * 0.16;
  const packed = new Map<number, { x: number; y: number; r: number }>();
  for (const p of [...visible].sort(
    (a, b) => b.clean_interior_snaps - a.clean_interior_snaps,
  )) {
    const r = pointRadius(p) + (p.missing_either ? 4 : 1);
    for (let i = 0; ; i++) {
      const px = x(p.weight) + Math.sqrt(i) * 2 * Math.cos(i * 2.4),
        py = y(accel(p)) + Math.sqrt(i) * 2 * Math.sin(i * 2.4);
      if (
        [...packed.values()].every(
          (v) => Math.hypot(v.x - px, v.y - py) > r + v.r,
        )
      ) {
        packed.set(p.nfl_id, { x: px, y: py, r });
        break;
      }
    }
  }
  const pos = (p: Player) => packed.get(p.nfl_id)!;
  const occupied: { x: number; y: number; width: number }[] = [];
  const labels = callouts.flatMap((name) => {
    const p = visible.find((player) => player.display_name === name);
    if (!p) return [];
    const px = pos(p).x,
      py = pos(p).y,
      width = name.length * 7.4;
    const spots = [
      -20, 30, -36, 46, -52, 62, -68, 78, -84, 94, -100, 110, -116, 126, -132,
      142,
    ].flatMap((dy) =>
      [
        px - width / 2,
        px - width * 0.25,
        px - width * 0.75,
        px + 11,
        px - width - 11,
        px + 32,
        px - width - 32,
        px + 62,
        px - width - 62,
      ].map((left) => ({
        x: Math.max(55, Math.min(622 - width, left)),
        y: py + dy,
        width,
      })),
    );
    spots.sort(
      (a, b) =>
        Math.hypot(a.x + width / 2 - px, a.y - py) -
        Math.hypot(b.x + width / 2 - px, b.y - py),
    );
    const findSpot = (avoidLeaders: boolean) =>
      spots.find(
        (s) =>
          s.y > 18 &&
          s.y < 322 &&
          occupied.every(
            (o) =>
              Math.abs(s.y - o.y) > 19 ||
              s.x > o.x + o.width + 4 ||
              o.x > s.x + s.width + 4,
          ) &&
          visible.every((other) => {
            const dx = s.x + width / 2 - px,
              dy = s.y - 5 - py;
            const dot = pos(other);
            const u = Math.min(
              1,
              Math.max(
                0,
                ((dot.x - px) * dx + (dot.y - py) * dy) / (dx * dx + dy * dy),
              ),
            );
            if (
              avoidLeaders &&
              other !== p &&
              Math.hypot(dot.x - px - u * dx, dot.y - py - u * dy) < dot.r + 1
            )
              return false;
            const ox = pos(other).x,
              oy = pos(other).y,
              r = pointRadius(other) + 4;
            return (
              ox + r < s.x ||
              ox - r > s.x + s.width ||
              oy + r < s.y - 15 ||
              oy - r > s.y + 6
            );
          }),
      );
    const spot = findSpot(true) ?? findSpot(false) ?? spots[0];
    occupied.push(spot);
    return [{ p, px, py, ...spot }];
  });
  return (
    <section id="scouting" className="scroll-mt-14">
      <SectionHeading title="Acceleration at Combine weight">
        Players on the same dashed contour generate the same estimated normal
        force. Select a prospect to compare the pre-draft forecast with their
        NFL results. Short leaders separate nearby points. The dossier keeps
        your last selection across filter changes.
      </SectionHeading>
      <div className="figure-dossier">
        <Figure title="Weight vs. Phone-Booth aₙ (m/s²)">
          <div className="filters">
            <Tabs
              label="Draft year"
              options={["all", "2023", "2024", "2025"].map((v) => [
                v,
                v === "all" ? "All years" : v,
              ])}
              value={year}
              onChange={setYear}
            />
            <Tabs
              label="Snap cutoff"
              options={[
                ["0", "All 52"],
                ["20", "≥20"],
                ["100", "≥100"],
              ]}
              value={String(cutoff)}
              onChange={(v) => setCutoff(+v)}
            />
            <Tabs
              label="Acceleration drill"
              options={[
                ["mean", "Two-drill mean"],
                ["fb", "Four-Bag"],
                ["bc", "Body Control Drill"],
              ]}
              value={metric}
              onChange={change}
            />
            <label>
              <input
                type="checkbox"
                checked={opt}
                onChange={(e) => setOpt(e.target.checked)}
              />{" "}
              Missing a timed test
            </label>
          </div>
          <svg
            className="chart"
            viewBox="0 0 700 385"
            role="group"
            aria-label="Prospect scatter plot"
          >
            {Array.from({ length: aMax - aMin + 1 }, (_, i) => aMin + i).map(
              (a) => (
                <g key={a}>
                  <path d={`M53 ${y(a)}H676`} stroke={grid} />
                  <text x="45" y={y(a) + 4} textAnchor="end">
                    {a}
                  </text>
                </g>
              ),
            )}
            {Array.from(
              { length: 1 + Math.floor((maxW - minW - 5) / 10) },
              (_, i) => minW + 5 + i * 10,
            ).map((w) => (
              <g key={w}>
                <path d={`M${x(w)} 28V327`} stroke={grid} />
                <text x={x(w)} y="348" textAnchor="middle">
                  {w}
                </text>
              </g>
            ))}
            <text x="365" y="374" textAnchor="middle">
              Combine weight (lb)
            </text>
            {[550, 650, 750, 825].map((f) => {
              const curve = computeIsoForceCurve(f, minW, maxW, 70);
              return (
                <g key={f}>
                  <polyline
                    points={curve
                      .map((p) => `${x(p.weight)},${y(p.accel)}`)
                      .join(" ")}
                    fill="none"
                    stroke={ochre}
                    strokeDasharray="5 4"
                  />
                  <text
                    x="674"
                    y={y(curve.at(-1)!.accel) - 4}
                    textAnchor="end"
                    style={{ fill: ochre }}
                  >
                    {f} N
                  </text>
                </g>
              );
            })}
            {visible.map((p) => (
              <g
                className="plot-point"
                key={p.nfl_id}
                tabIndex={0}
                role="button"
                aria-label={p.display_name}
                aria-pressed={p.nfl_id === selected.nfl_id}
                onClick={() => setSelected(p)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    setSelected(p);
                  }
                }}
              >
                <line
                  x1={x(p.weight)}
                  y1={y(accel(p))}
                  x2={pos(p).x}
                  y2={pos(p).y}
                  stroke="#555E6B"
                />
                {p.missing_either && (
                  <circle
                    cx={pos(p).x}
                    cy={pos(p).y}
                    r={pointRadius(p) + 3}
                    fill="none"
                    stroke={ochre}
                  />
                )}
                <circle
                  cx={pos(p).x}
                  cy={pos(p).y}
                  r={pointRadius(p)}
                  fill={p.clean_interior_snaps ? cobalt : "white"}
                  stroke={p.nfl_id === selected.nfl_id ? "#181B20" : cobalt}
                  strokeWidth={p.nfl_id === selected.nfl_id ? 2 : 1}
                />
                <title>
                  {p.display_name}, {fmt(accel(p))} m/s²,{" "}
                  {p.clean_interior_snaps} snaps
                </title>
              </g>
            ))}
            {labels.map((label) => (
              <g key={label.p.nfl_id} pointerEvents="none">
                <path
                  d={`M${label.px} ${label.py}L${label.x + label.width / 2} ${label.y - 5}`}
                  stroke="#A7B5BF"
                />
                <text
                  x={label.x}
                  y={label.y}
                  style={{
                    paintOrder: "stroke",
                    stroke: "#FFFFFF",
                    strokeWidth: 3.5,
                    fill: cobalt,
                  }}
                >
                  {label.p.display_name}
                </text>
              </g>
            ))}
          </svg>
          <figcaption className="caption">
            Figure 2. Point radius scales with clean interior NFL pass-rush
            snaps. Ochre rings mark players who skipped the 3-cone or short
            shuttle. Hollow dots have zero opportunities. Showing{" "}
            {visible.length} prospects.
          </figcaption>
        </Figure>
        <aside className="panel dossier">
          <span className="eyebrow">Prospect Dossier, {selected.nfl_id}</span>
          <h3>{selected.display_name}</h3>
          <p className="caption">
            {selected.college_name},{" "}
            <span className="mono">{selected.draft_year}</span>,{" "}
            {selected.nfl_position}
          </p>
          <label className="dossier-picker">
            Prospect{" "}
            <select
              value={selected.nfl_id}
              onChange={(e) =>
                setSelected(players.find((p) => p.nfl_id === +e.target.value)!)
              }
            >
              {[...players]
                .sort((a, b) => a.display_name.localeCompare(b.display_name))
                .map((p) => (
                  <option key={p.nfl_id} value={p.nfl_id}>
                    {p.display_name}
                  </option>
                ))}
            </select>
          </label>
          <dl className="dossier-facts">
            {[
              ["Weight", selected.weight + " lb"],
              ["Draft pick", fmt(selected.draft_overall_pick, 0)],
              [
                "40-yard dash",
                fmt(selected.forty, 2) + (selected.forty == null ? "" : " s"),
              ],
              [
                "3-cone",
                selected.three_cone == null
                  ? "Missing"
                  : fmt(selected.three_cone) + " s",
              ],
              [
                "Shuttle",
                selected.short_shuttle == null
                  ? "Missing"
                  : fmt(selected.short_shuttle) + " s",
              ],
              [
                "aₙ / Fₙ",
                fmt(playerAccel(selected)) +
                  " m/s² / " +
                  fmt(selected.pb_force_an_N, 0) +
                  " N",
              ],
            ].map(([label, value]) => (
              <div key={label}>
                <dt>{label}</dt>
                <dd>{value}</dd>
              </div>
            ))}
          </dl>
          <div className="comparison">
            <article>
              <h4>GM forecast</h4>
              <strong>{fmt(selected.pb_500, 1)}</strong>
              <small>Conditional on 500 interior opportunities</small>
              <p className="mono">
                {countInterval(
                  selected.predictive_p05,
                  selected.predictive_p95,
                )}{" "}
                <small>90% predictive interval</small>
              </p>
            </article>
            <article>
              <h4>Realized NFL</h4>
              <strong>{pct(selected.realized_blk_pr, 2)}</strong>
              <small>Pressure rate</small>
              <p className="mono">
                {selected.clean_interior_blk_pressures} <small>pressures</small>
              </p>
              <p className="mono">
                {selected.clean_interior_snaps} <small>snaps</small>
              </p>
            </article>
          </div>
          <div className="tabs">
            <button onClick={() => load(selected.nfl_id, 0)}>
              Load as Player A
            </button>
            <button onClick={() => load(selected.nfl_id, 1)}>
              Load as Player B
            </button>
          </div>
        </aside>
      </div>
    </section>
  );
}
