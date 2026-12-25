import { useMemo, useState } from "react";
import type { Player, WebBundle } from "../types/phonebooth";
import {
  classifyArchetype,
  computeIsoForceCurve,
  computePearson,
  computeSpearman,
  timedAgilityLabel,
} from "../utils/physics";
import {
  AMBER,
  CRIMSON,
  GRID,
  INK,
  NAVY,
  SLATE,
  SPINE,
  TICK,
  fmt,
  pct,
  pickLabel,
} from "./shared";

type PocketPlayers = WebBundle["trench_pitch"]["pocket_collapse"]["players"];
type PocketMetrics = PocketPlayers[keyof PocketPlayers];

type AxisId =
  | "weight"
  | "pb_heavy"
  | "fb_p95"
  | "bc_p95"
  | "force_n"
  | "forty"
  | "ten_yd"
  | "arm"
  | "pick"
  | "ngs_final"
  | "pressure_rate"
  | "two_drill_an"
  | "early_bend"
  | "pocket_close";

interface AxisDef {
  id: AxisId;
  label: string;
  short: string;
  decimals: number;
  unit?: string;
  get: (p: Player, pocket?: PocketMetrics) => number | null;
}

const X_AXES: readonly AxisDef[] = [
  { id: "weight", label: "Combine Weight (lb)", short: "Weight (lb)", decimals: 0, get: (p) => p.weight },
  { id: "pb_heavy", label: "PBS (Pre-draft DL ≥ 280 lb)", short: "PBS (SD)", decimals: 2, get: (p) => p.pb_p95_an_heavyz },
  { id: "fb_p95", label: "Four-Bag p95 (m/s²)", short: "Four-Bag (m/s²)", decimals: 2, get: (p) => p.fb_p95_an_mps2 },
  { id: "bc_p95", label: "Body Control p95 (m/s²)", short: "Body Ctrl (m/s²)", decimals: 2, get: (p) => p.bc_p95_an_mps2 },
  { id: "force_n", label: "Turning Force (N)", short: "Force (N)", decimals: 0, get: (p) => p.pb_force_an_N },
  { id: "forty", label: "40-Yard Dash (s)", short: "40-Yd (s)", decimals: 2, get: (p) => p.forty },
  { id: "ten_yd", label: "10-Yd Split (s)", short: "10-Yd (s)", decimals: 2, get: (p) => p.ten_yd_split },
  { id: "arm", label: "Arm Length (in)", short: "Arm (in)", decimals: 2, get: (p) => p.arm_length },
  { id: "pick", label: "Draft Pick", short: "Pick", decimals: 0, get: (p) => p.draft_overall_pick },
  { id: "ngs_final", label: "NGS Overall", short: "NGS Overall", decimals: 0, get: (p) => p.ngs_final },
];

const Y_AXES: readonly AxisDef[] = [
  { id: "two_drill_an", label: "Two-Drill p95 Turning Accel (m/s²)", short: "Turn Accel (m/s²)", decimals: 2, get: (p) => p.pb_phys_an_mps2 },
  {
    id: "pressure_rate",
    label: "NFL Pressure Rate (%)",
    short: "Pressure Rate (%)",
    decimals: 1,
    unit: "%",
    get: (p) => (p.realized_blk_pr != null ? p.realized_blk_pr * 100 : null),
  },
  { id: "early_bend", label: "Early NFL Bend 0–1.5 s (m/s²)", short: "Early Bend (m/s²)", decimals: 2, get: (_p, pk) => pk?.an_p95_mps2 ?? null },
  { id: "pocket_close", label: "2.5 s QB Pocket Closure (m)", short: "Pocket Closure (m)", decimals: 2, get: (_p, pk) => pk?.pocket_close_25_m ?? null },
  { id: "force_n", label: "Turning Force (N)", short: "Force (N)", decimals: 0, get: (p) => p.pb_force_an_N },
  { id: "pb_heavy", label: "PBS (Pre-draft DL ≥ 280 lb)", short: "PBS (SD)", decimals: 2, get: (p) => p.pb_p95_an_heavyz },
];

type ColorBy = "tier" | "year" | "optout" | "archetype";
type OptOutFilter = "all" | "both" | "either" | "ran_both";

const CALLOUT_NAMES = new Set([
  "Byron Murphy II",
  "T'Vondre Sweat",
  "Darius Robinson",
  "Alfred Collins",
  "Joshua Farmer",
  "Ruke Orhorhoro",
  "Gervon Dexter",
  "Adetomiwa Adebawore",
]);

function niceTicks(min: number, max: number, count = 5): number[] {
  if (!Number.isFinite(min) || !Number.isFinite(max) || max <= min) return [min];
  const rawStep = (max - min) / Math.max(1, count);
  const mag = 10 ** Math.floor(Math.log10(rawStep));
  const norm = rawStep / mag;
  const niceNorm = norm <= 1.2 ? 1 : norm <= 2.5 ? 2 : norm <= 6 ? 5 : 10;
  const step = niceNorm * mag;
  const start = Math.ceil(min / step) * step;
  const out: number[] = [];
  for (let v = start; v <= max + step * 1e-6; v += step) {
    out.push(Number(v.toFixed(6)));
  }
  return out;
}

export function ScatterExplorer({
  data,
  onInspectPlayer,
}: {
  data: WebBundle;
  onInspectPlayer: (player: Player) => void;
}) {
  const [xId, setXId] = useState<AxisId>("weight");
  const [yId, setYId] = useState<AxisId>("two_drill_an");
  const [colorBy, setColorBy] = useState<ColorBy>("tier");
  const [showContours, setShowContours] = useState(true);
  const [years, setYears] = useState<Record<number, boolean>>({
    2023: true,
    2024: true,
    2025: true,
  });
  const [optFilter, setOptFilter] = useState<OptOutFilter>("all");
  const [minSnaps, setMinSnaps] = useState(0);
  const [minWeight, setMinWeight] = useState(280);
  const [hovered, setHovered] = useState<{
    player: Player;
    sx: number;
    sy: number;
  } | null>(null);

  const pocketPlayers = data.trench_pitch.pocket_collapse.players;
  const pocketOf = (id: number): PocketMetrics | undefined =>
    (pocketPlayers as Record<string, PocketMetrics | undefined>)[String(id)];

  const xAxis = X_AXES.find((a) => a.id === xId) ?? X_AXES[0];
  const yAxis = Y_AXES.find((a) => a.id === yId) ?? Y_AXES[0];

  const [rateLo, rateHi] = useMemo(() => {
    const rates = data.players
      .filter((p) => p.clean_interior_snaps > 0 && p.realized_blk_pr != null)
      .map((p) => p.realized_blk_pr!)
      .sort((a, b) => a - b);
    const q = (p: number) => {
      const idx = (rates.length - 1) * p;
      const lo = Math.floor(idx);
      const hi = Math.ceil(idx);
      return rates[lo] + (rates[hi] - rates[lo]) * (idx - lo);
    };
    return [q(1 / 3), q(2 / 3)];
  }, [data.players]);

  const points = useMemo(() => {
    return data.players
      .filter((p) => {
        if (!years[p.draft_year]) return false;
        if (p.clean_interior_snaps < minSnaps) return false;
        if (p.weight < minWeight) return false;
        if (optFilter === "both" && !p.missing_both) return false;
        if (optFilter === "either" && !p.missing_either) return false;
        if (optFilter === "ran_both" && p.missing_either) return false;
        return true;
      })
      .map((p) => {
        const pk = pocketOf(p.nfl_id);
        const xv = xAxis.get(p, pk);
        const yv = yAxis.get(p, pk);
        return { p, pk, xv, yv };
      })
      .filter(
        (d): d is { p: Player; pk: PocketMetrics | undefined; xv: number; yv: number } =>
          d.xv != null && d.yv != null && Number.isFinite(d.xv) && Number.isFinite(d.yv),
      );
  }, [data.players, years, minSnaps, minWeight, optFilter, xAxis, yAxis]);

  const stats = useMemo(() => {
    const xs = points.map((d) => d.xv);
    const ys = points.map((d) => d.yv);
    return {
      n: points.length,
      rho: computeSpearman(xs, ys),
      r: computePearson(xs, ys),
    };
  }, [points]);

  const canShowContours = xId === "weight" && yId === "two_drill_an";

  // SVG plot geometry
  const W = 860;
  const H = 450;
  const pad = { top: 24, right: 34, bottom: 52, left: 64 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const { xMin, xMax, yMin, yMax } = useMemo(() => {
    if (canShowContours) {
      return { xMin: 276, xMax: 376, yMin: 3.0, yMax: 5.85 };
    }
    if (points.length === 0) {
      return { xMin: 0, xMax: 1, yMin: 0, yMax: 1 };
    }
    const xs = points.map((d) => d.xv);
    const ys = points.map((d) => d.yv);
    const loX = Math.min(...xs);
    const hiX = Math.max(...xs);
    const loY = Math.min(...ys);
    const hiY = Math.max(...ys);
    const dx = Math.max(hiX - loX, 0.2) * 0.1;
    const dy = Math.max(hiY - loY, 0.2) * 0.12;
    return {
      xMin: loX - dx,
      xMax: hiX + dx,
      yMin: loY - dy,
      yMax: hiY + dy,
    };
  }, [canShowContours, points]);

  const sx = (v: number) => pad.left + ((v - xMin) / (xMax - xMin)) * plotW;
  const sy = (v: number) => pad.top + plotH - ((v - yMin) / (yMax - yMin)) * plotH;

  const xTicks = niceTicks(xMin, xMax, 6);
  const yTicks = niceTicks(yMin, yMax, 5);

  const colorOf = (p: Player): string => {
    if (colorBy === "tier") {
      if (!p.clean_interior_snaps || p.realized_blk_pr == null) return "#94A3B8";
      if (p.realized_blk_pr >= rateHi) return NAVY;
      if (p.realized_blk_pr <= rateLo) return CRIMSON;
      return SLATE;
    }
    if (colorBy === "year") {
      return p.draft_year === 2025
        ? NAVY
        : p.draft_year === 2024
          ? AMBER
          : SLATE;
    }
    if (colorBy === "optout") {
      if (p.missing_both) return CRIMSON;
      if (p.missing_either) return AMBER;
      return NAVY;
    }
    const arch = classifyArchetype(p);
    if (arch === "Speed Bender") return NAVY;
    if (arch === "Power Bender") return AMBER;
    if (arch === "Low-Bend Risk") return CRIMSON;
    return SLATE;
  };

  const legendItems: readonly { label: string; color: string; hollow?: boolean }[] =
    colorBy === "tier"
      ? [
          { label: `High PR (≥ ${pct(rateHi, 1)})`, color: NAVY },
          { label: "Mid PR", color: SLATE },
          { label: `Low PR (≤ ${pct(rateLo, 1)})`, color: CRIMSON },
          { label: "0 NFL snaps", color: "#94A3B8", hollow: true },
        ]
      : colorBy === "year"
        ? [
            { label: "2025 Class", color: NAVY },
            { label: "2024 Class", color: AMBER },
            { label: "2023 Class", color: SLATE },
          ]
        : colorBy === "optout"
          ? [
              { label: "Skipped Both", color: CRIMSON },
              { label: "Skipped One", color: AMBER },
              { label: "Ran Both", color: NAVY },
            ]
          : [
              { label: "Speed Bender", color: NAVY },
              { label: "Power Bender", color: AMBER },
              { label: "Balanced", color: SLATE },
              { label: "Low-Bend Risk", color: CRIMSON },
            ];

  // OLS trendline when not in equal-force contour mode and n >= 3
  const trendLine = useMemo(() => {
    if (canShowContours || points.length < 3) return null;
    const xs = points.map((d) => d.xv);
    const ys = points.map((d) => d.yv);
    const mx = xs.reduce((a, b) => a + b, 0) / xs.length;
    const my = ys.reduce((a, b) => a + b, 0) / ys.length;
    let num = 0,
      den = 0;
    for (let i = 0; i < xs.length; i++) {
      num += (xs[i] - mx) * (ys[i] - my);
      den += (xs[i] - mx) ** 2;
    }
    if (den === 0) return null;
    const slope = num / den;
    const intercept = my - slope * mx;
    const x1 = Math.min(...xs);
    const x2 = Math.max(...xs);
    return { x1, y1: slope * x1 + intercept, x2, y2: slope * x2 + intercept };
  }, [canShowContours, points]);

  const applyPreset = (
    px: AxisId,
    py: AxisId,
    pc: ColorBy,
    snaps: number,
    contours: boolean,
  ) => {
    setXId(px);
    setYId(py);
    setColorBy(pc);
    setMinSnaps(snaps);
    setShowContours(contours);
    setMinWeight(280);
    setOptFilter("all");
    setYears({ 2023: true, 2024: true, 2025: true });
  };

  return (
    <div className="space-y-4">
      {/* Quick Presets + Live Stats */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-slate-50/80 p-3.5">
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="mr-1 text-[11px] font-bold uppercase tracking-wider text-slate-400">
            Presets
          </span>
          {[
            {
              label: "Force Archetypes (Wt vs. Turn)",
              active: xId === "weight" && yId === "two_drill_an",
              run: () => applyPreset("weight", "two_drill_an", "tier", 0, true),
            },
            {
              label: "Combine → NFL Bend",
              active: xId === "pb_heavy" && yId === "early_bend",
              run: () => applyPreset("pb_heavy", "early_bend", "tier", 20, false),
            },
            {
              label: "Combine → Pocket Closure",
              active: xId === "pb_heavy" && yId === "pocket_close",
              run: () => applyPreset("pb_heavy", "pocket_close", "year", 20, false),
            },
            {
              label: "PBS vs. Pressure Rate",
              active: xId === "pb_heavy" && yId === "pressure_rate",
              run: () => applyPreset("pb_heavy", "pressure_rate", "tier", 100, false),
            },
          ].map((preset) => (
            <button
              key={preset.label}
              type="button"
              onClick={preset.run}
              className={`rounded-full border px-3 py-1 text-xs font-medium transition-colors ${
                preset.active
                  ? "border-[#16425B] bg-[#16425B] text-white font-semibold"
                  : "border-slate-200 bg-white text-slate-700 hover:border-slate-300"
              }`}
            >
              {preset.label}
            </button>
          ))}
        </div>

        {/* Dynamic correlation readout */}
        <div className="flex items-center gap-4 rounded-lg border border-slate-200 bg-white px-3.5 py-1.5 text-xs">
          <div>
            <span className="text-slate-500">n = </span>
            <strong className="font-mono text-slate-900">{stats.n}</strong>
          </div>
          <div className="h-3.5 w-px bg-slate-200" />
          <div>
            <span className="text-slate-500">Spearman ρ = </span>
            <strong
              className="font-mono"
              style={{
                color:
                  stats.rho != null && stats.rho >= 0.25
                    ? NAVY
                    : stats.rho != null && stats.rho <= -0.25
                      ? CRIMSON
                      : INK,
              }}
            >
              {stats.rho != null
                ? `${stats.rho >= 0 ? "+" : ""}${stats.rho.toFixed(2)}`
                : "—"}
            </strong>
          </div>
          <div className="h-3.5 w-px bg-slate-200" />
          <div>
            <span className="text-slate-500">Pearson r = </span>
            <strong className="font-mono text-slate-900">
              {stats.r != null
                ? `${stats.r >= 0 ? "+" : ""}${stats.r.toFixed(2)}`
                : "—"}
            </strong>
          </div>
        </div>
      </div>

      {/* Main Split: Controls + Interactive Scatter */}
      <div className="grid gap-4 lg:grid-cols-[270px_1fr]">
        {/* Left Filter & Axis Sidebar */}
        <div className="space-y-4 rounded-xl border border-slate-200 bg-slate-50/70 p-4 text-xs">
          <div className="space-y-3">
            <label className="block">
              <span className="mb-1 block text-[11px] font-bold uppercase tracking-wider text-slate-500">
                X-Axis
              </span>
              <select
                value={xId}
                onChange={(e) => setXId(e.target.value as AxisId)}
                className="w-full rounded-lg border border-slate-200 bg-white px-2.5 py-2 text-xs font-medium text-slate-900 focus:border-[#16425B] focus:outline-none"
              >
                {X_AXES.map((a) => (
                  <option key={a.id} value={a.id}>
                    {a.label}
                  </option>
                ))}
              </select>
            </label>

            <label className="block">
              <span className="mb-1 block text-[11px] font-bold uppercase tracking-wider text-slate-500">
                Y-Axis
              </span>
              <select
                value={yId}
                onChange={(e) => setYId(e.target.value as AxisId)}
                className="w-full rounded-lg border border-slate-200 bg-white px-2.5 py-2 text-xs font-medium text-slate-900 focus:border-[#16425B] focus:outline-none"
              >
                {Y_AXES.map((a) => (
                  <option key={a.id} value={a.id}>
                    {a.label}
                  </option>
                ))}
              </select>
            </label>

            <label className="block">
              <span className="mb-1 block text-[11px] font-bold uppercase tracking-wider text-slate-500">
                Color By
              </span>
              <select
                value={colorBy}
                onChange={(e) => setColorBy(e.target.value as ColorBy)}
                className="w-full rounded-lg border border-slate-200 bg-white px-2.5 py-2 text-xs font-medium text-slate-900 focus:border-[#16425B] focus:outline-none"
              >
                <option value="tier">NFL Pressure Tier</option>
                <option value="year">Draft Class (2023/24/25)</option>
                <option value="optout">Agility Opt-Out Status</option>
                <option value="archetype">Archetype</option>
              </select>
            </label>

            {canShowContours && (
              <label className="flex cursor-pointer items-center gap-2 rounded-lg border border-amber-200 bg-amber-50/70 px-2.5 py-2 font-medium text-amber-900">
                <input
                  type="checkbox"
                  checked={showContours}
                  onChange={(e) => setShowContours(e.target.checked)}
                  className="accent-[#B45309]"
                />
                <span>Iso-Force Contours (550–825 N)</span>
              </label>
            )}
          </div>

          <hr className="border-slate-200" />

          {/* Draft Class Checkboxes */}
          <div>
            <span className="mb-1.5 block text-[11px] font-bold uppercase tracking-wider text-slate-500">
              Draft Classes
            </span>
            <div className="flex items-center gap-3">
              {[2023, 2024, 2025].map((yr) => (
                <label
                  key={yr}
                  className="flex cursor-pointer items-center gap-1.5 font-medium text-slate-700"
                >
                  <input
                    type="checkbox"
                    checked={years[yr]}
                    onChange={(e) =>
                      setYears((prev) => ({ ...prev, [yr]: e.target.checked }))
                    }
                    className="accent-[#16425B]"
                  />
                  <span className="font-mono">{yr}</span>
                </label>
              ))}
            </div>
          </div>

          {/* Opt-Out Filter */}
          <label className="block">
            <span className="mb-1 block text-[11px] font-bold uppercase tracking-wider text-slate-500">
              Timed Agility Status
            </span>
            <select
              value={optFilter}
              onChange={(e) => setOptFilter(e.target.value as OptOutFilter)}
              className="w-full rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-900"
            >
              <option value="all">All Prospects</option>
              <option value="both">Skipped Both (3-Cone &amp; Shuttle)</option>
              <option value="either">Skipped Either</option>
              <option value="ran_both">Ran Both</option>
            </select>
          </label>

          {/* Min Snaps Slider */}
          <div>
            <div className="mb-1 flex items-center justify-between">
              <span className="text-[11px] font-bold uppercase tracking-wider text-slate-500">
                Min NFL Snaps
              </span>
              <span className="font-mono font-semibold text-slate-900">
                {minSnaps}
              </span>
            </div>
            <input
              type="range"
              min={0}
              max={200}
              step={10}
              value={minSnaps}
              onChange={(e) => setMinSnaps(Number(e.target.value))}
              className="h-1.5 w-full cursor-pointer accent-[#16425B]"
            />
          </div>

          {/* Min Weight Slider */}
          <div>
            <div className="mb-1 flex items-center justify-between">
              <span className="text-[11px] font-bold uppercase tracking-wider text-slate-500">
                Min Combine Weight
              </span>
              <span className="font-mono font-semibold text-slate-900">
                {minWeight} lb
              </span>
            </div>
            <input
              type="range"
              min={280}
              max={370}
              step={5}
              value={minWeight}
              onChange={(e) => setMinWeight(Number(e.target.value))}
              className="h-1.5 w-full cursor-pointer accent-[#16425B]"
            />
          </div>
        </div>

        {/* Right Interactive SVG Plot */}
        <div className="relative rounded-xl border border-slate-200 bg-white p-4">
          <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-xs">
            <div className="flex flex-wrap items-center gap-3">
              {legendItems.map((item) => (
                <span
                  key={item.label}
                  className="inline-flex items-center gap-1.5 font-medium text-slate-700"
                >
                  <span
                    className="inline-block h-2.5 w-2.5 rounded-full"
                    style={{
                      backgroundColor: item.hollow ? "#FFFFFF" : item.color,
                      border: `2px solid ${item.color}`,
                    }}
                  />
                  {item.label}
                </span>
              ))}
            </div>
            <span className="text-[11px] text-slate-500">
              Dot size = NFL snaps · Click any dot to open profile
            </span>
          </div>

          <svg
            viewBox={`0 0 ${W} ${H}`}
            className="h-auto w-full select-none"
            role="group"
            aria-label={`${xAxis.label} versus ${yAxis.label} scatter plot`}
          >
            {/* Gridlines */}
            {yTicks.map((t) => (
              <g key={`y-${t}`}>
                <line
                  x1={pad.left}
                  y1={sy(t)}
                  x2={W - pad.right}
                  y2={sy(t)}
                  stroke={GRID}
                  strokeWidth={1}
                />
                <text
                  x={pad.left - 10}
                  y={sy(t) + 4}
                  textAnchor="end"
                  fill={TICK}
                  fontSize={11}
                  fontFamily="ui-monospace, SFMono-Regular, Menlo, monospace"
                >
                  {t.toFixed(yAxis.decimals > 1 ? 1 : yAxis.decimals)}
                </text>
              </g>
            ))}
            {xTicks.map((t) => (
              <g key={`x-${t}`}>
                <line
                  x1={sx(t)}
                  y1={pad.top}
                  x2={sx(t)}
                  y2={H - pad.bottom}
                  stroke={GRID}
                  strokeWidth={1}
                />
                <text
                  x={sx(t)}
                  y={H - pad.bottom + 18}
                  textAnchor="middle"
                  fill={TICK}
                  fontSize={11}
                  fontFamily="ui-monospace, SFMono-Regular, Menlo, monospace"
                >
                  {t.toFixed(xAxis.decimals > 1 ? 1 : xAxis.decimals)}
                </text>
              </g>
            ))}

            {/* Axes spines */}
            <line
              x1={pad.left}
              y1={H - pad.bottom}
              x2={W - pad.right}
              y2={H - pad.bottom}
              stroke={SPINE}
              strokeWidth={1.2}
            />
            <line
              x1={pad.left}
              y1={pad.top}
              x2={pad.left}
              y2={H - pad.bottom}
              stroke={SPINE}
              strokeWidth={1.2}
            />

            {/* Axis Titles */}
            <text
              x={pad.left + plotW / 2}
              y={H - 12}
              textAnchor="middle"
              fill={INK}
              fontSize={12}
              fontWeight={600}
            >
              {xAxis.label}
            </text>
            <text
              x={16}
              y={pad.top + plotH / 2}
              textAnchor="middle"
              fill={INK}
              fontSize={12}
              fontWeight={600}
              transform={`rotate(-90 16 ${pad.top + plotH / 2})`}
            >
              {yAxis.label}
            </text>

            {/* Equal Turning-Force Contours (only in Wt vs Turn mode) */}
            {canShowContours && showContours && (
              <g>
                {[550, 650, 750, 825].map((forceN) => {
                  const curve = computeIsoForceCurve(forceN, 276, 370, 80).filter(
                    (pt) => pt.accel >= yMin && pt.accel <= yMax,
                  );
                  if (curve.length < 2) return null;
                  const last = curve[curve.length - 1];
                  return (
                    <g key={forceN}>
                      <polyline
                        points={curve
                          .map((pt) => `${sx(pt.weight)},${sy(pt.accel)}`)
                          .join(" ")}
                        fill="none"
                        stroke={AMBER}
                        strokeWidth={1.3}
                        strokeDasharray="5 4"
                        opacity={0.78}
                      />
                      <text
                        x={sx(last.weight) + 5}
                        y={sy(last.accel) + 3}
                        fill={AMBER}
                        fontSize={10.5}
                        fontWeight={700}
                      >
                        {forceN} N
                      </text>
                    </g>
                  );
                })}
              </g>
            )}

            {/* Linear trendline for non-contour views */}
            {trendLine && (
              <line
                x1={sx(trendLine.x1)}
                y1={sy(trendLine.y1)}
                x2={sx(trendLine.x2)}
                y2={sy(trendLine.y2)}
                stroke={SLATE}
                strokeWidth={1.6}
                strokeDasharray="6 4"
                opacity={0.75}
              />
            )}

            {/* Points */}
            {points.map(({ p, xv, yv }) => {
              const cx = sx(xv);
              const cy = sy(yv);
              const r = 4.8 + Math.sqrt(p.clean_interior_snaps) * 0.22;
              const col = colorOf(p);
              const isHovered = hovered?.player.nfl_id === p.nfl_id;
              const hollow = colorBy === "tier" && p.clean_interior_snaps === 0;
              return (
                <g
                  key={p.nfl_id}
                  className="cursor-pointer"
                  tabIndex={0}
                  role="button"
                  aria-label={`${p.display_name}: ${xAxis.short} ${fmt(xv, xAxis.decimals)}, ${yAxis.short} ${fmt(yv, yAxis.decimals)}`}
                  onMouseEnter={() => setHovered({ player: p, sx: cx, sy: cy })}
                  onMouseLeave={() => setHovered(null)}
                  onFocus={() => setHovered({ player: p, sx: cx, sy: cy })}
                  onBlur={() => setHovered(null)}
                  onClick={() => onInspectPlayer(p)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      onInspectPlayer(p);
                    }
                  }}
                >
                  <circle
                    cx={cx}
                    cy={cy}
                    r={isHovered ? r + 2.5 : r}
                    fill={hollow ? "#FFFFFF" : col}
                    fillOpacity={hollow ? 1 : 0.88}
                    stroke={isHovered ? INK : p.missing_either ? INK : "#FFFFFF"}
                    strokeWidth={isHovered ? 2.2 : p.missing_either ? 1.5 : 1.1}
                  />
                  {CALLOUT_NAMES.has(p.display_name) && !isHovered && (
                    <text
                      x={cx}
                      y={cy - r - 4}
                      textAnchor="middle"
                      fontSize={10}
                      fontWeight={600}
                      fill={col}
                      style={{
                        paintOrder: "stroke",
                        stroke: "#FFFFFF",
                        strokeWidth: 3,
                        pointerEvents: "none",
                      }}
                    >
                      {p.display_name.split(" ").slice(-1)[0]}
                    </text>
                  )}
                </g>
              );
            })}
          </svg>

          {/* Floating Rich Hover Card */}
          {hovered && (
            <div
              className="pointer-events-none absolute z-20 w-60 rounded-lg border border-slate-200 bg-white/98 p-3 text-xs shadow-lg"
              style={{
                left:
                  hovered.sx > W * 0.65
                    ? `${Math.max(4, (hovered.sx / W) * 100 - 30)}%`
                    : `${Math.min(70, (hovered.sx / W) * 100 + 2)}%`,
                top: `${Math.max(8, Math.min(62, (hovered.sy / H) * 100 - 8))}%`,
              }}
            >
              <div className="font-bold text-slate-900">
                {hovered.player.display_name}
              </div>
              <div className="text-[11px] text-slate-500">
                {hovered.player.college_name} · {hovered.player.draft_year} ·{" "}
                {pickLabel(hovered.player.draft_overall_pick)}
              </div>
              <dl className="mt-2 grid grid-cols-2 gap-x-3 gap-y-1 border-t border-slate-100 pt-2 text-[11px]">
                <div className="flex justify-between">
                  <dt className="text-slate-500">Wt</dt>
                  <dd className="font-mono font-semibold">
                    {hovered.player.weight} lb
                  </dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-slate-500">PBS</dt>
                  <dd className="font-mono font-semibold">
                    {hovered.player.pb_p95_an_heavyz >= 0 ? "+" : ""}
                    {fmt(hovered.player.pb_p95_an_heavyz)}
                  </dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-slate-500">Force</dt>
                  <dd className="font-mono font-semibold">
                    {fmt(hovered.player.pb_force_an_N, 0)} N
                  </dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-slate-500">Agility</dt>
                  <dd className="font-semibold">
                    {timedAgilityLabel(hovered.player)}
                  </dd>
                </div>
                <div className="col-span-2 flex justify-between border-t border-slate-100 pt-1">
                  <dt className="text-slate-500">NFL Interior</dt>
                  <dd className="font-mono font-semibold text-[#16425B]">
                    {hovered.player.clean_interior_snaps > 0
                      ? `${hovered.player.clean_interior_blk_pressures}/${hovered.player.clean_interior_snaps} (${pct(hovered.player.realized_blk_pr, 1)})`
                      : "0 snaps"}
                  </dd>
                </div>
              </dl>
              <div className="mt-1.5 text-[10px] font-medium text-slate-400">
                Click dot to open full profile &amp; replay
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
