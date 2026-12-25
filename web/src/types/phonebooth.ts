export type Drill = "BODY_CONTROL_DRILL" | "FOUR_BAG_AGILITY_DRILL";
export type OptOutDrill =
  "three_cone" | "short_shuttle" | "four_bag" | "body_control";
export interface OptOutRate {
  missing: number;
  n: number;
  rate: number;
}
export type OptOutRates = Record<string, Record<OptOutDrill, OptOutRate>>;

export type WebBundle = typeof import("../../public/data/web_bundle.json");
export type Player = WebBundle["players"][number];
export type Trajectory = WebBundle["drill_trajectories"][number];
export type Curve = WebBundle["survival"]["curves"]["top"];

export function validateBundle(d: WebBundle) {
  if (
    d.schema_version !== 4 ||
    d.players.length !== d.funnel.players ||
    new Set(d.players.map((p) => p.nfl_id)).size !== 52 ||
    d.players.some(
      (p) =>
        p.realized_blk_pr !==
        (p.clean_interior_snaps
          ? p.clean_interior_blk_pressures / p.clean_interior_snaps
          : null),
    ) ||
    d.drill_trajectories.length !==
      d.players.reduce((n, p) => n + p.pb_drill_count, 0) ||
    d.drill_trajectories.some(
      (t) =>
        [t.x, t.y, t.frame, t.segment, t.a_n, t.a_t, t.kappa, t.s].some(
          (a) => a.length !== t.t.length,
        ) || t.t.some((v, i) => v !== (t.frame[i] - t.frame[0]) / 10),
    ) ||
    d.survival.strict.all.k !==
      Object.values(d.survival.curves).reduce((n, c) => n + c.events, 0) ||
    !d.decisions.all.years["2025"].prior ||
    !d.transfer["1500"] ||
    !d.benchmarks["100"].pairs
  )
    throw Error("Invalid research bundle");
  function bounds(v: number[], min = -Infinity, max = Infinity) {
    if (
      !Array.isArray(v) ||
      v.length !== 2 ||
      !v.every(Number.isFinite) ||
      v[0] < min ||
      v[0] > v[1] ||
      v[1] > max
    )
      throw Error("Invalid uncertainty bounds");
  }
  for (const p of d.players)
    bounds([p.predictive_p05, p.predictive_p95], 0, 500);
  for (const pop of [d.decisions.all, d.decisions.missing]) {
    for (const row of [
      pop.loco,
      pop.rookie,
      ...([2023, 2024, 2025] as const).flatMap((y) => [
        pop.years[y].loco,
        pop.years[y].rookie,
      ]),
      pop.years[2024].prior,
      pop.years[2025].prior,
      pop.years[2024].prior_rookie,
      pop.years[2025].prior_rookie,
    ]) {
      for (const key of ["base", "gm", "grade", "physical"] as const) {
        for (const side of ["top", "bottom"] as const) {
          const v = row[key][side];
          if (!(
            v.selected >= v.observed &&
            v.observed > 0 &&
            v.ids.length === v.selected &&
            v.k / v.snaps === v.rate
          ))
            throw Error("Invalid selection");
          for (const metric of [
            "rate",
            "availability",
            "opportunity",
            "production",
          ] as const) {
            const limit =
              metric === "availability" || metric === "rate" ? 1 : Infinity;
            bounds(v.intervals[metric].ci95, 0, limit);
            if (key !== "base")
              bounds(row[key][side].differences[metric].ci95, -limit, limit);
          }
        }
      }
    }
  }
  for (const ms of [1000, 1500, 2000] as const) {
    for (const test of ["common", "min5", "original"] as const)
      for (const adj of ["linear", "categorical", "raw"] as const)
        bounds(d.transfer[ms].robustness[test][adj].ci95, -1, 1);
  }
  bounds(d.movement.noise.band90, -Infinity, 1);
  for (const y of [2023, 2024, 2025] as const)
    bounds(d.survival.rookie_years[y].strict.ci95, 0);
  for (const r of [
    ...Object.values(d.survival.strict),
    d.survival.sensitivity.omit2024,
    d.survival.sensitivity.draft,
    d.survival.sensitivity.season_experience,
  ])
    bounds(r.ci95, 0);
  for (const r of Object.values(d.survival.curves)) {
    if (r.t.length !== r.low.length || r.t.length !== r.high.length)
      throw Error("Incomplete bands");
    r.t.forEach((_, i) => bounds([r.low[i], r.high[i]], 0, 1));
  }
  for (const cut of [20, 100] as const) {
    const m = d.benchmarks[cut];
    for (const v of Object.values(m.paired)) bounds(v.weighted.ci95);
    if (Object.keys(m.models.gm.predictions).length !== m.players)
      throw Error("Incomplete forecasts");
  }
  return d;
}
