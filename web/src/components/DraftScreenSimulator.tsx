import { useMemo, useState } from "react";
import type { Player, WebBundle } from "../types/phonebooth";
import { timedAgilityLabel } from "../utils/physics";
import { AMBER, CRIMSON, NAVY, fmt, pct, pickLabel } from "./shared";

type PocketPlayers = WebBundle["trench_pitch"]["pocket_collapse"]["players"];
type PocketMetrics = PocketPlayers[keyof PocketPlayers];

interface GroupStats {
  count: number;
  observed: number;
  snaps: number;
  pressures: number;
  pooledPr: number | null;
  meanBend: number | null;
  meanClosure: number | null;
}

function summarize(
  players: Player[],
  pocketOf: (id: number) => PocketMetrics | undefined,
): GroupStats {
  const snaps = players.reduce((s, p) => s + p.clean_interior_snaps, 0);
  const pressures = players.reduce(
    (s, p) => s + p.clean_interior_blk_pressures,
    0,
  );
  const observed = players.filter((p) => p.clean_interior_snaps > 0).length;
  const bends = players
    .map((p) => pocketOf(p.nfl_id)?.an_p95_mps2)
    .filter((v): v is number => v != null);
  const closures = players
    .map((p) => pocketOf(p.nfl_id)?.pocket_close_25_m)
    .filter((v): v is number => v != null);
  return {
    count: players.length,
    observed,
    snaps,
    pressures,
    pooledPr: snaps > 0 ? pressures / snaps : null,
    meanBend: bends.length
      ? bends.reduce((a, b) => a + b, 0) / bends.length
      : null,
    meanClosure: closures.length
      ? closures.reduce((a, b) => a + b, 0) / closures.length
      : null,
  };
}

export function DraftScreenSimulator({
  data,
  onInspectPlayer,
}: {
  data: WebBundle;
  onInspectPlayer: (player: Player) => void;
}) {
  const [minWeight, setMinWeight] = useState(290);
  const [minPct, setMinPct] = useState(75);
  const [minForce, setMinForce] = useState(660);
  const [optOutsOnly, setOptOutsOnly] = useState(true);
  const [years, setYears] = useState<Record<number, boolean>>({
    2023: true,
    2024: true,
    2025: true,
  });

  const pocketPlayers = data.trench_pitch.pocket_collapse.players;
  const pocketOf = (id: number): PocketMetrics | undefined =>
    (pocketPlayers as Record<string, PocketMetrics | undefined>)[String(id)];

  const { cohort, flagged, rest } = useMemo(() => {
    const activeCohort = data.players.filter((p) => years[p.draft_year]);
    const isFlagged = (p: Player) =>
      p.weight >= minWeight &&
      p.heavy_movement_pct >= minPct &&
      p.pb_force_an_N >= minForce &&
      (!optOutsOnly || p.missing_either);
    const fl = activeCohort
      .filter(isFlagged)
      .sort(
        (a, b) =>
          b.pb_p95_an_heavyz - a.pb_p95_an_heavyz ||
          b.pb_force_an_N - a.pb_force_an_N,
      );
    const rs = activeCohort.filter((p) => !isFlagged(p));
    return { cohort: activeCohort, flagged: fl, rest: rs };
  }, [data.players, years, minWeight, minPct, minForce, optOutsOnly]);

  const flaggedStats = useMemo(
    () => summarize(flagged, pocketOf),
    [flagged, pocketPlayers],
  );
  const restStats = useMemo(
    () => summarize(rest, pocketOf),
    [rest, pocketPlayers],
  );

  const prDeltaPp =
    flaggedStats.pooledPr != null && restStats.pooledPr != null
      ? (flaggedStats.pooledPr - restStats.pooledPr) * 100
      : null;

  return (
    <div className="space-y-5">
      {/* Quick Screen Presets */}
      <div className="flex flex-wrap items-center gap-2 rounded-xl border border-slate-200 bg-slate-50/80 p-3.5">
        <span className="mr-1 text-[11px] font-bold uppercase tracking-wider text-slate-400">
          Pre-Draft Screens
        </span>
        {[
          {
            label: "Opt-Out Film Triage (≥290 lb, ≥75th pct, ≥660 N)",
            run: () => {
              setMinWeight(290);
              setMinPct(75);
              setMinForce(660);
              setOptOutsOnly(true);
              setYears({ 2023: true, 2024: true, 2025: true });
            },
          },
          {
            label: "Heavy Power Benders (≥310 lb, ≥700 N)",
            run: () => {
              setMinWeight(310);
              setMinPct(50);
              setMinForce(700);
              setOptOutsOnly(false);
              setYears({ 2023: true, 2024: true, 2025: true });
            },
          },
          {
            label: "Elite Force All-Class (≥700 N)",
            run: () => {
              setMinWeight(280);
              setMinPct(0);
              setMinForce(700);
              setOptOutsOnly(false);
              setYears({ 2023: true, 2024: true, 2025: true });
            },
          },
          {
            label: "Reset Rules",
            run: () => {
              setMinWeight(280);
              setMinPct(0);
              setMinForce(400);
              setOptOutsOnly(false);
              setYears({ 2023: true, 2024: true, 2025: true });
            },
          },
        ].map((p) => (
          <button
            key={p.label}
            type="button"
            onClick={p.run}
            className="rounded-full border border-slate-200 bg-white px-3 py-1 text-xs font-medium text-slate-700 transition-colors hover:border-[#16425B] hover:text-[#16425B]"
          >
            {p.label}
          </button>
        ))}
      </div>

      {/* Main Split: Rule Sliders + Live Outcome Comparison */}
      <div className="grid gap-5 lg:grid-cols-[310px_1fr]">
        {/* Left Rule Controls */}
        <div className="space-y-5 rounded-xl border border-slate-200 bg-slate-50/70 p-4 text-xs">
          <div>
            <div className="mb-1.5 flex items-center justify-between">
              <span className="text-[11px] font-bold uppercase tracking-wider text-slate-600">
                Min Combine Weight
              </span>
              <span className="font-mono text-sm font-bold text-slate-900">
                {minWeight} lb
              </span>
            </div>
            <input
              type="range"
              min={280}
              max={360}
              step={2}
              value={minWeight}
              onChange={(e) => setMinWeight(Number(e.target.value))}
              className="h-1.5 w-full cursor-pointer accent-[#16425B]"
            />
            <div className="mt-1 flex justify-between font-mono text-[10px] text-slate-400">
              <span>280 lb</span>
              <span>360 lb</span>
            </div>
          </div>

          <div>
            <div className="mb-1.5 flex items-center justify-between">
              <span className="text-[11px] font-bold uppercase tracking-wider text-slate-600">
                Min Class Percentile
              </span>
              <span className="font-mono text-sm font-bold text-slate-900">
                {minPct}%
              </span>
            </div>
            <input
              type="range"
              min={0}
              max={95}
              step={5}
              value={minPct}
              onChange={(e) => setMinPct(Number(e.target.value))}
              className="h-1.5 w-full cursor-pointer accent-[#16425B]"
            />
            <div className="mt-1 flex justify-between font-mono text-[10px] text-slate-400">
              <span>0%</span>
              <span>95%</span>
            </div>
          </div>

          <div>
            <div className="mb-1.5 flex items-center justify-between">
              <span className="text-[11px] font-bold uppercase tracking-wider text-slate-600">
                Min Turning Force
              </span>
              <span className="font-mono text-sm font-bold text-slate-900">
                {minForce} N
              </span>
            </div>
            <input
              type="range"
              min={400}
              max={825}
              step={5}
              value={minForce}
              onChange={(e) => setMinForce(Number(e.target.value))}
              className="h-1.5 w-full cursor-pointer accent-[#B45309]"
            />
            <div className="mt-1 flex justify-between font-mono text-[10px] text-slate-400">
              <span>400 N</span>
              <span>825 N</span>
            </div>
          </div>

          <hr className="border-slate-200" />

          <label className="flex cursor-pointer items-center justify-between rounded-lg border border-slate-200 bg-white px-3 py-2.5 font-semibold text-slate-800">
            <span>Timed-Agility Opt-Outs Only</span>
            <input
              type="checkbox"
              checked={optOutsOnly}
              onChange={(e) => setOptOutsOnly(e.target.checked)}
              className="h-4 w-4 accent-[#16425B]"
            />
          </label>

          <div>
            <span className="mb-1.5 block text-[11px] font-bold uppercase tracking-wider text-slate-600">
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
        </div>

        {/* Right Comparison Dashboard & Flagged Prospects */}
        <div className="space-y-4">
          {/* Flagged vs. Rest KPI Comparison */}
          <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
            <ComparisonCard
              title="Flagged Tackles"
              primary={`${flaggedStats.count} of ${cohort.length}`}
              secondary={`${flaggedStats.observed} with NFL snaps · Rest: ${restStats.count}`}
              accent={NAVY}
            />
            <ComparisonCard
              title="Pooled NFL Pressure Rate"
              primary={
                flaggedStats.pooledPr != null
                  ? pct(flaggedStats.pooledPr, 2)
                  : "—"
              }
              secondary={`Flagged ${flaggedStats.pressures}/${flaggedStats.snaps.toLocaleString()} vs. Rest ${
                restStats.pooledPr != null ? pct(restStats.pooledPr, 2) : "—"
              }`}
              badge={
                prDeltaPp != null
                  ? `${prDeltaPp >= 0 ? "+" : ""}${prDeltaPp.toFixed(2)} pp`
                  : undefined
              }
              badgePositive={prDeltaPp != null && prDeltaPp >= 0}
              accent={NAVY}
            />
            <ComparisonCard
              title="Mean Early Bend (0–1.5 s)"
              primary={
                flaggedStats.meanBend != null
                  ? `${fmt(flaggedStats.meanBend)} m/s²`
                  : "—"
              }
              secondary={`Rest of cohort: ${
                restStats.meanBend != null
                  ? `${fmt(restStats.meanBend)} m/s²`
                  : "—"
              }`}
              accent={AMBER}
            />
            <ComparisonCard
              title="Mean 2.5 s Pocket Closure"
              primary={
                flaggedStats.meanClosure != null
                  ? `${fmt(flaggedStats.meanClosure)} m`
                  : "—"
              }
              secondary={`Rest of cohort: ${
                restStats.meanClosure != null
                  ? `${fmt(restStats.meanClosure)} m`
                  : "—"
              }`}
              accent={NAVY}
            />
          </div>

          {/* Live Flagged Prospects List */}
          <div className="overflow-hidden rounded-xl border border-slate-200 bg-white">
            <div className="flex items-center justify-between border-b border-slate-200 bg-slate-50 px-4 py-2.5">
              <h3 className="text-xs font-bold uppercase tracking-wider text-slate-700">
                Flagged Prospects ({flagged.length})
              </h3>
              <span className="text-[11px] text-slate-500">
                Hits, misses &amp; zero-snap flags shown transparently · Click
                any row to inspect
              </span>
            </div>

            {flagged.length === 0 ? (
              <div className="px-4 py-10 text-center text-xs text-slate-400">
                No prospects satisfy these screen thresholds. Loosen a slider to
                see matching tackles.
              </div>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-100 text-[11px] font-semibold text-slate-500">
                      <th className="px-4 py-2">Prospect</th>
                      <th className="px-3 py-2">Class / Pick</th>
                      <th className="px-3 py-2 text-right">Wt</th>
                      <th className="px-3 py-2">Agility</th>
                      <th className="px-3 py-2 text-right">Pct</th>
                      <th className="px-3 py-2 text-right">Force</th>
                      <th className="px-3 py-2 text-right">Early Bend</th>
                      <th className="px-3 py-2 text-right">2.5 s Close</th>
                      <th className="px-4 py-2 text-right">NFL Outcome</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {flagged.map((p) => {
                      const pk = pocketOf(p.nfl_id);
                      const pr = p.realized_blk_pr;
                      const outcomeTag =
                        p.clean_interior_snaps === 0
                          ? { label: "0 snaps", bg: "#F1F5F9", fg: "#64748B" }
                          : pr != null && pr >= 0.08
                            ? { label: "Hit", bg: "#E0F2FE", fg: NAVY }
                            : pr != null && pr <= 0.045
                              ? { label: "Miss / Flag", bg: "#FEE2E2", fg: CRIMSON }
                              : { label: "Mid", bg: "#F1F5F9", fg: "#374151" };
                      return (
                        <tr
                          key={p.nfl_id}
                          onClick={() => onInspectPlayer(p)}
                          className="cursor-pointer transition-colors hover:bg-slate-50"
                        >
                          <td className="whitespace-nowrap px-4 py-2.5 font-semibold text-slate-900">
                            {p.display_name}
                          </td>
                          <td className="whitespace-nowrap px-3 py-2.5 font-mono text-slate-600">
                            {p.draft_year} · {pickLabel(p.draft_overall_pick)}
                          </td>
                          <td className="px-3 py-2.5 text-right font-mono text-slate-800">
                            {p.weight}
                          </td>
                          <td className="whitespace-nowrap px-3 py-2.5 text-slate-600">
                            {timedAgilityLabel(p)}
                          </td>
                          <td className="px-3 py-2.5 text-right font-mono font-semibold text-slate-900">
                            {fmt(p.heavy_movement_pct, 1)}
                          </td>
                          <td className="px-3 py-2.5 text-right font-mono text-slate-900">
                            {fmt(p.pb_force_an_N, 0)} N
                          </td>
                          <td className="px-3 py-2.5 text-right font-mono text-slate-700">
                            {pk ? `${fmt(pk.an_p95_mps2)}` : "—"}
                          </td>
                          <td className="px-3 py-2.5 text-right font-mono text-slate-700">
                            {pk ? `${fmt(pk.pocket_close_25_m)} m` : "—"}
                          </td>
                          <td className="whitespace-nowrap px-4 py-2.5 text-right">
                            <span className="mr-2 font-mono font-semibold text-slate-900">
                              {p.clean_interior_snaps > 0
                                ? `${p.clean_interior_blk_pressures}/${p.clean_interior_snaps} (${pct(pr, 1)})`
                                : "0/0"}
                            </span>
                            <span
                              className="inline-flex rounded-full px-2 py-0.5 text-[10px] font-bold"
                              style={{
                                backgroundColor: outcomeTag.bg,
                                color: outcomeTag.fg,
                              }}
                            >
                              {outcomeTag.label}
                            </span>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}

function ComparisonCard({
  title,
  primary,
  secondary,
  badge,
  badgePositive,
  accent,
}: {
  title: string;
  primary: string;
  secondary: string;
  badge?: string;
  badgePositive?: boolean;
  accent: string;
}) {
  return (
    <div className="rounded-xl border border-slate-200 bg-white p-3.5">
      <div className="flex items-center justify-between gap-2">
        <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">
          {title}
        </span>
        {badge && (
          <span
            className="rounded-full px-2 py-0.5 font-mono text-[10.5px] font-bold"
            style={{
              backgroundColor: badgePositive ? "#DCFCE7" : "#FEE2E2",
              color: badgePositive ? "#166534" : CRIMSON,
            }}
          >
            {badge}
          </span>
        )}
      </div>
      <div
        className="mt-1 font-mono text-xl font-bold tracking-tight"
        style={{ color: accent }}
      >
        {primary}
      </div>
      <div className="mt-0.5 text-[11px] text-slate-500">{secondary}</div>
    </div>
  );
}
