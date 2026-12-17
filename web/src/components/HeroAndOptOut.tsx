import type { WebBundle } from "../types/phonebooth";
import { fmt, pct, Figure } from "./shared";
export function HeroAndOptOut({ data: d }: { data: WebBundle }) {
  const f = d.funnel;
  return (
    <section id="overview" className="hero two-up">
      <div className="hero-prose">
        <div className="eyebrow">NFL Big Data Bowl · 2023–25</div>
        <h1>Pass Rush in a Phone Booth</h1>
        <p className="standfirst">
          Can a tackle redirect at speed when there’s little room to run?
        </p>
        {d.players
          .filter((p) => [57137, 57148].includes(p.nfl_id))
          .map((p) => (
            <p key={p.nfl_id}>
              <b>
                {p.display_name} · #{p.draft_overall_pick}
              </b>{" "}
              · {fmt(p.fb_p95_an_mps2)} m/s² Four-Bag p95 ·{" "}
              {p.clean_interior_blk_pressures}/{p.clean_interior_snaps} (
              {pct(p.realized_blk_pr, 2)}) interior
            </p>
          ))}
        <dl className="kpis">
          {Object.entries({
            Prospects: f.players,
            "Observed inside": f.observed,
            Snaps: f.snaps,
            Pressures: f.pressures,
          }).map(([label, n]) => (
            <div key={label}>
              <dt>{label}</dt>
              <dd>{n.toLocaleString("en-US")}</dd>
            </div>
          ))}
        </dl>
      </div>
      <Figure number={2} title="Which results are missing?">
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th>DT / NT</th>
                {Object.entries(d.agility).map(([y, a]) => (
                  <th key={y}>
                    {y} ({a.n})
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {Object.entries({
                three: "Three-cone",
                shuttle: "Shuttle",
                either: "At least one timed",
                both: "Both timed",
                bc: "Body Control",
                fb: "Four-Bag",
              }).map(([k, v]) => (
                <tr key={k}>
                  <th>{v}</th>
                  {Object.entries(d.agility).map(([y, a]) => (
                    <td key={y}>{pct(a.rates[k as keyof typeof a.rates])}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="caption">
          {f.both}/{f.players} have both positional drills. A missing time tells
          us nothing about the reason.
        </p>
      </Figure>
    </section>
  );
}
