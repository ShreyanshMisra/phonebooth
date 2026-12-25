import { readFileSync } from "node:fs";
import assert from "node:assert/strict";
import test from "node:test";
import { validateBundle, type WebBundle } from "../types/phonebooth";
import {
  buildGmBoardCsv,
  classifyArchetype,
  computeAccelMps2,
  computeCovarianceEllipse,
  computeDtOptOutRates,
  computeIsoForceCurve,
  computePearson,
  computeSpearman,
  countInterval,
  findFrameAtTime,
  incidenceAt,
  liveFrame,
  YARD_M,
} from "./physics";

const data: WebBundle = JSON.parse(
  readFileSync(
    new URL("../../public/data/web_bundle.json", import.meta.url),
    "utf8",
  ),
);
function close(actual: number, expected: number, tolerance = 1e-9) {
  assert.ok(
    Math.abs(actual - expected) <= tolerance,
    `${actual} differs from ${expected}`,
  );
}

test("force divided by mass recovers recorded acceleration across the cohort", () => {
  for (const p of data.players)
    close(
      computeAccelMps2(p.pb_force_an_N, p.weight),
      p.pb_phys_an_mps2,
      0.001,
    );
});

test("iso-force samples preserve force and include both weight endpoints", () => {
  const weights = data.players.map((p) => p.weight);
  const lo = Math.min(...weights),
    hi = Math.max(...weights);
  const points = computeIsoForceCurve(825, lo, hi, 30);
  assert.equal(points.length, 30);
  assert.equal(points[0].weight, lo);
  assert.equal(points.at(-1)?.weight, hi);
  points.forEach((p) => close(p.accel * p.weight * 0.453592, 825));
});

test("ellipse axes reconstruct the sample covariance of a tracked rep in SI", () => {
  const rep = data.drill_trajectories[0];
  const xs = rep.a_t.map((a) => a * YARD_M),
    ys = rep.a_n.map((a) => a * YARD_M);
  const ellipse = computeCovarianceEllipse(xs, ys);
  assert.ok(ellipse);
  const { cx, cy, rx, ry, angleRad, area } = ellipse;
  const cov = (a: number[], b: number[], ca: number, cb: number) =>
    a.reduce((sum, value, i) => sum + (value - ca) * (b[i] - cb), 0) /
    (a.length - 1);
  const c = Math.cos(angleRad),
    s = Math.sin(angleRad);
  close(rx ** 2 * c ** 2 + ry ** 2 * s ** 2, cov(xs, xs, cx, cx));
  close(rx ** 2 * s ** 2 + ry ** 2 * c ** 2, cov(ys, ys, cy, cy));
  close((rx ** 2 - ry ** 2) * s * c, cov(xs, ys, cx, cy));
  close(area, Math.PI * rx * ry);
  close(computeCovarianceEllipse(xs, ys, 2)!.area, 4 * area);
  assert.equal(computeCovarianceEllipse([], []), null);
});

test("DT/NT opt-outs use cohort-specific denominators and tracked participation", () => {
  const rates = computeDtOptOutRates(data.players, data.drill_trajectories);
  assert.deepEqual(
    Object.values(rates).map((row) => row.three_cone.n),
    [11, 18, 23],
  );
  assert.deepEqual(
    Object.values(rates).map((row) => row.three_cone.missing),
    [4, 12, 17],
  );
  const row = rates[2025];
  close(row.three_cone.rate, 17 / 23);
  close(row.short_shuttle.rate, 16 / 23);
  close(row.body_control.rate, 1 / 23);
  assert.equal(row.four_bag.rate, 0);
});

test("incidence respects event steps and competing stops", () => {
  for (const c of Object.values(data.survival.curves)) {
    close(incidenceAt(c, 3).value, c.by3 / c.snaps);
    close(incidenceAt(c, -1).value, 0);
    close(incidenceAt(c, 5).value, c.events / c.snaps);
    c.t
      .slice(1)
      .forEach((t, i) =>
        close(incidenceAt(c, (t + c.t[i]) / 2).value, c.cif[i]),
      );
  }
  assert.equal(findFrameAtTime([0, 0.1, 0.4], 0.35), 1);
});
test("export follows grade order and preserves interior rates", () => {
  const rows = buildGmBoardCsv(data.players).trim().split("\r\n");
  assert.equal(rows.length, 53);
  assert.match(rows[1], /Byron Murphy II/);
  assert.match(rows[0], /predictive_p05/);
  for (const p of data.players)
    assert.equal(
      p.realized_blk_pr,
      p.clean_interior_snaps
        ? p.clean_interior_blk_pressures / p.clean_interior_snaps
        : null,
    );
});

test("Excluded and completed frames never retain a live value", () => {
  const t = data.drill_trajectories.find(
    (v) => v.nfl_id === 57137 && v.drill_name.startsWith("FOUR"),
  )!;
  assert.equal(liveFrame(t.t, 0.8), -1);
  assert.equal(t.t[liveFrame(t.t, 7.61)], 7.6);
  assert.equal(liveFrame(t.t, t.t.at(-1)! + 0.01), -1);
  for (const r of data.drill_trajectories) {
    r.t.forEach((v, i) => {
      assert.equal(liveFrame(r.t, v), i);
      if (i && r.segment[i] !== r.segment[i - 1])
        assert.equal(liveFrame(r.t, v - 0.1), -1);
    });
  }
});
test("Reject stale schemas and interior-rate changes", () => {
  assert.equal(validateBundle(data), data);
  assert.throws(() => validateBundle({ ...data, schema_version: 2 }));
  const tampered = structuredClone(data);
  tampered.players[0].realized_blk_pr = 1;
  assert.throws(() => validateBundle(tampered));
  assert.equal(data.survival.strict.all.k, 444);
  assert.deepEqual(
    data.decisions.all.years["2025"].prior.gm.top.added,
    [58857],
  );
});

test("Conditional predictive intervals show whole pressure counts", () => {
  assert.equal(countInterval(14.950000000000017, 49.04999999999973), "15–49");
  for (const p of data.players)
    assert.match(
      countInterval(p.predictive_p05, p.predictive_p95),
      /^\d+–\d+$/,
    );
});

test("Pearson and Spearman correlations match exact rank and linear formulas", () => {
  close(computePearson([1, 2, 3, 4], [2, 4, 6, 8])!, 1, 1e-12);
  close(computePearson([1, 2, 3, 4], [8, 6, 4, 2])!, -1, 1e-12);
  close(computeSpearman([1, 2, 3, 4], [1, 8, 27, 64])!, 1, 1e-12);
  assert.equal(computeSpearman([1, 2], [1, 2]), null);
  const murphy = data.players.find((p) => p.display_name === "Byron Murphy II")!;
  const sweat = data.players.find((p) => p.display_name === "T'Vondre Sweat")!;
  const robinson = data.players.find((p) => p.display_name === "Darius Robinson")!;
  assert.equal(classifyArchetype(murphy), "Speed Bender");
  assert.equal(classifyArchetype(sweat), "Power Bender");
  assert.equal(classifyArchetype(robinson), "Low-Bend Risk");
});
test("Nested decision groups and uncertainty bounds are required", () => {
  const copy = structuredClone(data);
  copy.decisions.missing.years["2024"].prior.gm.top.differences.rate.ci95 = [
    1, -1,
  ];
  assert.throws(() => validateBundle(copy));
  const missing = structuredClone(data);
  Reflect.deleteProperty(missing.decisions.missing.years, "2025");
  assert.throws(() => validateBundle(missing));
  const bad = structuredClone(data);
  bad.transfer["1500"].robustness.common.linear.ci95 = [];
  assert.throws(() => validateBundle(bad));
});
