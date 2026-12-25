import type {
  Curve,
  OptOutRate,
  OptOutRates,
  Player,
  Trajectory,
} from "../types/phonebooth";

export const YARD_M = 0.9144;
export const MPS_TO_MPH = 2.236936;
const POUND_KG = 0.453592;

export const computeAccelMps2 = (forceN: number, weightLbs: number) =>
  forceN / (weightLbs * POUND_KG);

export function computeIsoForceCurve(
  forceN: number,
  minWeightLb: number,
  maxWeightLb: number,
  steps: number,
) {
  return Array.from({ length: steps }, (_, i) => {
    const weight =
      minWeightLb + ((maxWeightLb - minWeightLb) * i) / Math.max(1, steps - 1);
    return { weight, accel: computeAccelMps2(forceN, weight) };
  });
}

export function computeCovarianceEllipse(
  xs: number[],
  ys: number[],
  scale = 1,
) {
  const n = xs.length;
  if (n !== ys.length || n === 0) return null;
  const cx = xs.reduce((sum, x) => sum + x, 0) / n;
  const cy = ys.reduce((sum, y) => sum + y, 0) / n;
  let xx = 0,
    yy = 0,
    xy = 0;
  xs.forEach((x, i) => {
    const dx = x - cx,
      dy = ys[i] - cy;
    xx += dx * dx;
    yy += dy * dy;
    xy += dx * dy;
  });
  const divisor = Math.max(1, n - 1);
  const spread = Math.hypot(xx - yy, 2 * xy);
  const rx = Math.abs(scale) * Math.sqrt((xx + yy + spread) / (2 * divisor));
  const ry =
    Math.abs(scale) *
    Math.sqrt(Math.max(0, (xx + yy - spread) / (2 * divisor)));
  return {
    cx,
    cy,
    rx,
    ry,
    angleRad: Math.atan2(2 * xy, xx - yy) / 2,
    area: Math.PI * rx * ry,
  };
}

export function computeDtOptOutRates(
  players: Player[],
  trajectories: Trajectory[],
): OptOutRates {
  const recorded = new Set(
    trajectories.map((rep) => rep.nfl_id + ":" + rep.drill_name),
  );
  return Object.fromEntries(
    [2023, 2024, 2025].map((year) => {
      const cohort = players.filter(
        (p) => p.draft_year === year && ["DT", "NT"].includes(p.nfl_position),
      );
      const n = cohort.length;
      const rate = (missing: number): OptOutRate => ({
        missing,
        n,
        rate: n ? missing / n : 0,
      });
      return [
        year,
        {
          three_cone: rate(cohort.filter((p) => p.three_cone == null).length),
          short_shuttle: rate(
            cohort.filter((p) => p.short_shuttle == null).length,
          ),
          body_control: rate(
            cohort.filter(
              (p) => !recorded.has(p.nfl_id + ":BODY_CONTROL_DRILL"),
            ).length,
          ),
          four_bag: rate(
            cohort.filter(
              (p) => !recorded.has(p.nfl_id + ":FOUR_BAG_AGILITY_DRILL"),
            ).length,
          ),
        },
      ];
    }),
  );
}

export function findFrameAtTime(times: number[], t: number) {
  if (!times.length) return -1;
  let low = 0,
    high = times.length - 1;
  while (low < high) {
    const mid = Math.ceil((low + high) / 2);
    if (times[mid] <= t) low = mid;
    else high = mid - 1;
  }
  return low;
}

export function incidenceAt(curve: Curve, t: number) {
  const i = findFrameAtTime(curve.t, Math.max(0, Math.min(4, t)));
  return { value: curve.cif[i], low: curve.low[i], high: curve.high[i] };
}

export function buildGmBoardCsv(players: Player[]) {
  const boardColumns = (
    Object.keys(players[0] ?? {}) as (keyof Player)[]
  ).filter((key) => key !== "seasons");
  const escape = (value: unknown) => {
    const cell = String(value ?? "");
    return /[",\r\n]/.test(cell)
      ? '"' + cell.replaceAll('"', '""') + '"'
      : cell;
  };
  return (
    [
      boardColumns.join(","),
      ...[...players]
        .sort((a, b) => a.movement_rank - b.movement_rank)
        .map((p) => boardColumns.map((key) => escape(p[key])).join(",")),
    ].join("\r\n") + "\r\n"
  );
}

export function liveFrame(times: number[], t: number) {
  const tick = Math.floor(t * 10 + 1e-7) / 10;
  const i = findFrameAtTime(times, tick);
  return i >= 0 && times[i] === tick && t <= times[times.length - 1] ? i : -1;
}

export const countInterval = (lo: number, hi: number) =>
  Math.round(lo) + "–" + Math.round(hi);

/**
 * Visual-only Catmull-Rom interpolation across contiguous tracking samples.
 * Returns null inside gaps so playback never fabricates motion across missing frames.
 */
export function sampleCatmullRom(
  times: number[],
  values: number[],
  t: number,
  maxStep = 0.115,
  segments?: number[],
): number | null {
  const n = times.length;
  if (!n || values.length !== n) return null;
  if (t < times[0] - 1e-6 || t > times[n - 1] + 1e-6) return null;
  const i = findFrameAtTime(times, t);
  if (i < 0) return null;
  if (Math.abs(t - times[i]) < 1e-6) return values[i];
  if (i + 1 >= n) return null;
  const sameSeg = (a: number, b: number) =>
    segments ? segments[a] === segments[b] : times[b] - times[a] <= maxStep;
  if (!sameSeg(i, i + 1)) return null;
  const dt = times[i + 1] - times[i];
  if (dt <= 0) return values[i];
  const u = Math.max(0, Math.min(1, (t - times[i]) / dt));
  const p1 = values[i];
  const p2 = values[i + 1];
  const p0 = i > 0 && sameSeg(i - 1, i) ? values[i - 1] : p1 - (p2 - p1);
  const p3 =
    i + 2 < n && sameSeg(i + 1, i + 2) ? values[i + 2] : p2 + (p2 - p1);
  const u2 = u * u;
  const u3 = u2 * u;
  return (
    0.5 *
    (2 * p1 +
      (-p0 + p2) * u +
      (2 * p0 - 5 * p1 + 4 * p2 - p3) * u2 +
      (-p0 + 3 * p1 - 3 * p2 + p3) * u3)
  );
}

/** Pearson correlation coefficient for paired finite arrays. */
export function computePearson(xs: number[], ys: number[]): number | null {
  const n = xs.length;
  if (n < 3 || ys.length !== n) return null;
  const mx = xs.reduce((a, b) => a + b, 0) / n;
  const my = ys.reduce((a, b) => a + b, 0) / n;
  let num = 0,
    dx2 = 0,
    dy2 = 0;
  for (let i = 0; i < n; i++) {
    const dx = xs[i] - mx;
    const dy = ys[i] - my;
    num += dx * dy;
    dx2 += dx * dx;
    dy2 += dy * dy;
  }
  const denom = Math.sqrt(dx2 * dy2);
  return denom > 0 ? num / denom : null;
}

function averageRanks(values: number[]): number[] {
  const indexed = values
    .map((v, i) => ({ v, i }))
    .sort((a, b) => a.v - b.v);
  const ranks = new Array<number>(values.length);
  let i = 0;
  while (i < indexed.length) {
    let j = i;
    while (j + 1 < indexed.length && indexed[j + 1].v === indexed[i].v) j++;
    const avg = (i + j) / 2 + 1;
    for (let k = i; k <= j; k++) ranks[indexed[k].i] = avg;
    i = j + 1;
  }
  return ranks;
}

/** Spearman rank correlation coefficient with average-tie ranking. */
export function computeSpearman(xs: number[], ys: number[]): number | null {
  if (xs.length < 3 || ys.length !== xs.length) return null;
  return computePearson(averageRanks(xs), averageRanks(ys));
}

export type Archetype =
  | "Speed Bender"
  | "Power Bender"
  | "Balanced"
  | "Low-Bend Risk";

export function classifyArchetype(p: Player): Archetype {
  if (p.pb_phys_an_mps2 < 4.05 || p.heavy_movement_pct < 25) {
    return "Low-Bend Risk";
  }
  if (p.weight >= 310 && p.pb_force_an_N >= 650) {
    return "Power Bender";
  }
  if (p.weight < 310 && (p.pb_phys_an_mps2 >= 4.75 || p.heavy_movement_pct >= 75)) {
    return "Speed Bender";
  }
  return "Balanced";
}

export function timedAgilityLabel(p: Player): string {
  if (p.missing_both) return "Neither";
  if (p.three_cone == null) return "Shuttle only";
  if (p.short_shuttle == null) return "Cone only";
  return "Both";
}
