import type {
  Curve,
  OptOutRate,
  OptOutRates,
  Player,
  Trajectory,
} from "../types/phonebooth";

export const YARD_M = 0.9144;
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
