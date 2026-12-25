import { useEffect } from "react";
import type { Player, WebBundle } from "../types/phonebooth";
import { classifyArchetype, timedAgilityLabel } from "../utils/physics";
import { AMBER, CRIMSON, NAVY, fmt, pct, pickLabel } from "./shared";

type PocketPlayers = WebBundle["trench_pitch"]["pocket_collapse"]["players"];
type PocketMetrics = PocketPlayers[keyof PocketPlayers];

export function PlayerDrawer({
  player,
  pocketPlayers,
  onClose,
  onLoadReplay,
}: {
  player: Player | null;
  pocketPlayers: PocketPlayers;
  onClose: () => void;
  onLoadReplay: (nflId: number, slot: 0 | 1) => void;
}) {
  useEffect(() => {
    if (!player) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [player, onClose]);

  if (!player) return null;

  const pocket = (
    pocketPlayers as Record<string, PocketMetrics | undefined>
  )[String(player.nfl_id)];
  const archetype = classifyArchetype(player);
  const archColor =
    archetype === "Low-Bend Risk"
      ? CRIMSON
      : archetype === "Power Bender"
        ? AMBER
        : NAVY;

  const seasonEntries = Object.entries(player.seasons).sort(([a], [b]) =>
    a.localeCompare(b),
  );

  return (
    <div
      className="fixed inset-0 z-50 flex justify-end bg-slate-900/30 backdrop-blur-[1px]"
      onClick={onClose}
      role="dialog"
      aria-modal="true"
      aria-label={`${player.display_name} profile`}
    >
      <aside
        className="flex h-full w-full max-w-[440px] flex-col overflow-y-auto border-l border-slate-200 bg-white shadow-xl"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="sticky top-0 z-10 flex items-start justify-between gap-3 border-b border-slate-200 bg-white px-5 py-4">
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <span
                className="inline-flex items-center rounded-full px-2.5 py-0.5 text-[11px] font-semibold text-white"
                style={{ backgroundColor: archColor }}
              >
                {archetype}
              </span>
              {player.pb_drill_count < 2 && (
                <span className="inline-flex items-center rounded-full bg-amber-100 px-2 py-0.5 text-[11px] font-semibold text-amber-900">
                  1-drill (Four-Bag only)
                </span>
              )}
            </div>
            <h2 className="mt-1.5 text-xl font-bold tracking-tight text-slate-900">
              {player.display_name}
            </h2>
            <p className="text-xs font-medium text-slate-600">
              {player.college_name} · {player.draft_year} ·{" "}
              {pickLabel(player.draft_overall_pick)} · {player.nfl_position}
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close profile drawer"
            className="rounded-md p-1.5 text-slate-400 hover:bg-slate-100 hover:text-slate-700"
          >
            <svg viewBox="0 0 20 20" className="h-5 w-5 fill-current">
              <path d="M6.28 5.22a.75.75 0 00-1.06 1.06L8.94 10l-3.72 3.72a.75.75 0 101.06 1.06L10 11.06l3.72 3.72a.75.75 0 101.06-1.06L11.06 10l3.72-3.72a.75.75 0 00-1.06-1.06L10 8.94 6.28 5.22z" />
            </svg>
          </button>
        </div>

        {/* Actions */}
        <div className="grid grid-cols-2 gap-2.5 border-b border-slate-100 bg-slate-50 px-5 py-3">
          <button
            type="button"
            onClick={() => onLoadReplay(player.nfl_id, 0)}
            className="rounded-md px-3 py-2 text-xs font-semibold text-white shadow-xs transition-opacity hover:opacity-90"
            style={{ backgroundColor: NAVY }}
          >
            Load in Replay Lab (A)
          </button>
          <button
            type="button"
            onClick={() => onLoadReplay(player.nfl_id, 1)}
            className="rounded-md px-3 py-2 text-xs font-semibold text-white shadow-xs transition-opacity hover:opacity-90"
            style={{ backgroundColor: CRIMSON }}
          >
            Load in Replay Lab (B)
          </button>
        </div>

        <div className="space-y-5 p-5">
          {/* Phone-Booth Physics Breakdown */}
          <section>
            <h3 className="text-[11px] font-bold uppercase tracking-wider text-slate-500">
              Combine Phone-Booth Physics
            </h3>
            <div className="mt-2.5 grid grid-cols-2 gap-2.5">
              <MetricCard
                label="PBS (DL ≥ 280 lb)"
                value={`${player.pb_p95_an_heavyz >= 0 ? "+" : ""}${fmt(player.pb_p95_an_heavyz)} SD`}
                sub={`${fmt(player.heavy_movement_pct, 1)} class pct`}
                accent={NAVY}
              />
              <MetricCard
                label="Turning Force"
                value={`${fmt(player.pb_force_an_N, 0)} N`}
                sub={`${fmt(player.pb_phys_an_mps2)} m/s² mean`}
                accent={AMBER}
              />
              <MetricCard
                label="Four-Bag p95 |aₙ|"
                value={
                  player.fb_p95_an_mps2 != null
                    ? `${fmt(player.fb_p95_an_mps2)} m/s²`
                    : "—"
                }
                sub={`${player.fb_rep_count} tracked rep${player.fb_rep_count === 1 ? "" : "s"}`}
              />
              <MetricCard
                label="Body Control p95 |aₙ|"
                value={
                  player.bc_p95_an_mps2 != null
                    ? `${fmt(player.bc_p95_an_mps2)} m/s²`
                    : "—"
                }
                sub={`${player.bc_rep_count} tracked rep${player.bc_rep_count === 1 ? "" : "s"}`}
              />
            </div>
          </section>

          {/* NFL Tracking Transfer & Pressure Outcomes */}
          <section>
            <h3 className="text-[11px] font-bold uppercase tracking-wider text-slate-500">
              NFL Interior Pass-Rush Transfer
            </h3>
            <div className="mt-2.5 grid grid-cols-3 gap-2">
              <MetricCard
                label="Pressure Rate"
                value={
                  player.clean_interior_snaps > 0
                    ? pct(player.realized_blk_pr, 1)
                    : "0 snaps"
                }
                sub={
                  player.clean_interior_snaps > 0
                    ? `${player.clean_interior_blk_pressures}/${player.clean_interior_snaps}`
                    : "Unobserved"
                }
                accent={
                  player.realized_blk_pr != null &&
                  player.realized_blk_pr >= 0.08
                    ? NAVY
                    : player.realized_blk_pr != null &&
                        player.realized_blk_pr <= 0.042
                      ? CRIMSON
                      : undefined
                }
              />
              <MetricCard
                label="Early Bend (0–1.5 s)"
                value={pocket ? `${fmt(pocket.an_p95_mps2)} m/s²` : "—"}
                sub={pocket ? `${pocket.snaps} tracked snaps` : "< 20 snaps"}
              />
              <MetricCard
                label="2.5 s Pocket Closure"
                value={pocket ? `${fmt(pocket.pocket_close_25_m)} m` : "—"}
                sub="toward QB spot"
              />
            </div>
            {seasonEntries.length > 0 && (
              <div className="mt-2.5 rounded-lg border border-slate-200 bg-slate-50 px-3 py-2">
                <div className="text-[11px] font-semibold text-slate-500">
                  Season-by-Season Interior Splits
                </div>
                <div className="mt-1.5 flex flex-wrap gap-3 text-xs font-mono text-slate-800">
                  {seasonEntries.map(([yr, s]) => (
                    <span key={yr}>
                      <strong className="font-sans text-slate-600">
                        {yr}:
                      </strong>{" "}
                      {s.k}/{s.n} ({s.n ? pct(s.k / s.n, 1) : "—"})
                    </span>
                  ))}
                </div>
              </div>
            )}
          </section>

          {/* Complete Combine Measurables */}
          <section>
            <h3 className="text-[11px] font-bold uppercase tracking-wider text-slate-500">
              Combine Measurables &amp; Grades
            </h3>
            <dl className="mt-2.5 grid grid-cols-2 gap-x-4 gap-y-2 rounded-lg border border-slate-200 bg-white p-3.5 text-xs">
              {[
                ["Weight", `${player.weight} lb`],
                ["Arm Length", player.arm_length != null ? `${fmt(player.arm_length, 2)}"` : "—"],
                ["40-Yard Dash", player.forty != null ? `${fmt(player.forty, 2)} s` : "—"],
                ["10-Yd Split", player.ten_yd_split != null ? `${fmt(player.ten_yd_split, 2)} s` : "—"],
                ["Vertical Jump", player.vertical_jump != null ? `${fmt(player.vertical_jump, 1)}"` : "—"],
                ["Broad Jump", player.broad_jump != null ? `${fmt(player.broad_jump, 0)}"` : "—"],
                ["3-Cone Drill", player.three_cone != null ? `${fmt(player.three_cone, 2)} s` : "Skipped"],
                ["Short Shuttle", player.short_shuttle != null ? `${fmt(player.short_shuttle, 2)} s` : "Skipped"],
                ["Timed Agility", timedAgilityLabel(player)],
                ["NGS Ath / Prod / Final", `${player.ngs_ath ?? "—"} / ${player.ngs_prod ?? "—"} / ${player.ngs_final ?? "—"}`],
                ["PBS (All DL)", `${player.pb_p95_an_dlz >= 0 ? "+" : ""}${fmt(player.pb_p95_an_dlz)} SD`],
                ["PBS (DT-only)", `${player.pb_p95_an_dtz >= 0 ? "+" : ""}${fmt(player.pb_p95_an_dtz)} SD`],
              ].map(([k, v]) => (
                <div key={k} className="flex items-baseline justify-between border-b border-slate-100 pb-1">
                  <dt className="text-slate-500">{k}</dt>
                  <dd className="font-mono font-semibold text-slate-900">{v}</dd>
                </div>
              ))}
            </dl>
          </section>
        </div>
      </aside>
    </div>
  );
}

function MetricCard({
  label,
  value,
  sub,
  accent,
}: {
  label: string;
  value: string;
  sub: string;
  accent?: string;
}) {
  return (
    <div className="rounded-lg border border-slate-200 bg-slate-50/70 p-2.5">
      <div className="text-[11px] font-medium text-slate-500">{label}</div>
      <div
        className="mt-0.5 font-mono text-base font-bold tracking-tight"
        style={{ color: accent ?? "#111827" }}
      >
        {value}
      </div>
      <div className="text-[11px] text-slate-500">{sub}</div>
    </div>
  );
}
