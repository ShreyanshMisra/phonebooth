import { useState } from "react";
import type { WebBundle } from "../types/phonebooth";
import { fmt, pct, Figure, Tabs, cobalt, rust, slate, grid } from "./shared";
export function HeroAndOptOut({ data: d }: { data: WebBundle }) {
  const [group, set] = useState("dt"),
    f = d.funnel,
    s = d.survival.strict,
    years = ["2023", "2024", "2025"] as const;
  const last = d.agility[2025].rates;
  const series = [
    ["three", "Three-cone", rust, 40],
    ["shuttle", "Shuttle", slate, 69],
    ["bc", "Body Control Drill", "#966012", 177],
    ["fb", "Four-Bag", cobalt, 205],
  ] as const;
  const y = (rate: number) => 200 - rate * 198;
  return (
    <section id="overview" className="hero grid lg:grid-cols-12 gap-8">
      <div className="hero-prose lg:col-span-6 min-w-0">
        <h1>Pass Rush in a Phone Booth</h1>
        <p className="authors">Shreyansh Misra and Benjamin Glaser</p>
        <p>
          Byron Murphy II and Darius Robinson both skipped the timed agility
          tests. Watch how Murphy carries speed around the bags while Robinson
          takes a tighter corner.
        </p>
        <p>
          Can that turn help scouts spot interior pressure? Follow {f.players}{" "}
          tackles from the Combine to the pocket, then test where the signal
          holds up across draft classes.
        </p>
        <dl className="kpis">
          {[
            [
              "Held-Out R²",
              "+" + fmt(d.benchmarks[100].models.bayes.r2, 3),
              "≥100 snaps",
            ],
            [
              "Cox Hazard",
              fmt(s.all.hr) + "×",
              fmt(s.interaction.hr, 3) + "× 5+ blitz",
            ],
            [
              "EPA per Pressure",
              fmt(d.gm.valuation.epa.adjusted_prevented, 3),
              "Adjusted",
            ],
            ["2025 Timed Opt-Out", pct(last.three), pct(last.fb) + " Four-Bag"],
          ].map(([title, value, note]) => (
            <div key={title}>
              <dt>{title}</dt>
              <dd>{value}</dd>
              <small>{note}</small>
            </div>
          ))}
        </dl>
      </div>
      <div className="lg:col-span-6 min-w-0">
        <Figure title="Which drills did prospects miss?">
          <Tabs
            label="Combine population"
            options={[
              ["dt", "DT / NT (n=" + d.players.length + ")"],
              ["dl", "All DL"],
            ]}
            value={group}
            onChange={set}
          />
          <svg
            viewBox="-4 -10 484 264"
            className="w-full mt-3"
            role="img"
            aria-label="Share missing a drill result"
          >
            {group === "dt" ? (
              <>
                {[0, 0.25, 0.5, 0.75, 1].map((v) => (
                  <g key={v}>
                    <path stroke={grid} d={"M46 " + y(v) + "H292"} />
                    <text x={40} y={y(v) + 6} textAnchor="end">
                      {pct(v, 0)}
                    </text>
                  </g>
                ))}
                {years.map((yr, i) => (
                  <text key={yr} x={56 + i * 114} y={229} textAnchor="middle">
                    {yr}
                  </text>
                ))}
                {series.map(([key, title, color, end]) => (
                  <g key={key} fill={color}>
                    <polyline
                      stroke={color}
                      strokeWidth={key === "bc" ? 4 : 2.5}
                      fill="none"
                      points={years
                        .map((yr, i) =>
                          [56 + i * 114, y(d.agility[yr].rates[key])].join(","),
                        )
                        .join(" ")}
                    />
                    {years.map((yr, i) => (
                      <circle
                        key={yr}
                        cx={56 + i * 114}
                        cy={y(d.agility[yr].rates[key])}
                        r={key === "bc" ? 6 : 4}
                      >
                        <title>
                          {yr}, {title} {pct(d.agility[yr].rates[key])}
                        </title>
                      </circle>
                    ))}
                    <path
                      fill="none"
                      stroke={color}
                      d={"M284 " + y(last[key]) + "L302 " + end}
                    />
                    <text x={306} y={end + 5}>
                      {title}
                    </text>
                    <text x={474} y={end + 5} textAnchor="end">
                      {pct(last[key])}
                    </text>
                  </g>
                ))}
              </>
            ) : (
              <>
                <text x={4} y={36}>
                  Missing results ({f.dl} linemen, 2023–25)
                </text>
                {(["fb", "bc"] as const).map((k, i) => {
                  const v = 1 - d.repeats[k].players / f.dl;
                  return (
                    <g key={k} transform={"translate(4 " + (85 + 85 * i) + ")"}>
                      <text>{i ? "Body Control Drill" : "Four-Bag"}</text>
                      <text x={462} textAnchor="end">
                        {pct(v)}
                      </text>
                      <rect y={12} width={460} height={16} fill={grid} />
                      <rect y={12} width={460 * v} height={16} fill={cobalt} />
                    </g>
                  );
                })}
              </>
            )}
          </svg>
          <figcaption className="caption">
            {group === "dt"
              ? "Figure 1. Share of prospects missing each Combine drill by draft class. A blank time cannot distinguish a scratch from an opt-out."
              : "Figure 1. All-DL timed and annual splits are unavailable. Bars show pooled missing shares on a 0–100% scale."}
          </figcaption>
        </Figure>
      </div>
    </section>
  );
}
