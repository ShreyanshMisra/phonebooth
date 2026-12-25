import { useMemo, useState } from "react";
import type { Player, WebBundle } from "../types/phonebooth";
import { buildGmBoardCsv, timedAgilityLabel } from "../utils/physics";
import { CRIMSON, NAVY, fmt, pct, pickLabel } from "./shared";

type PeerGroup = "heavy" | "all_dl" | "dt";
type OptOutFilter = "all" | "both" | "either" | "ran_both";
type SortCol =
  | "rank"
  | "name"
  | "year"
  | "pick"
  | "weight"
  | "agility"
  | "pct"
  | "pbs"
  | "force"
  | "snaps"
  | "pr";

export function ScoutingBoard({
  data,
  onInspectPlayer,
}: {
  data: WebBundle;
  onInspectPlayer: (player: Player) => void;
}) {
  const [query, setQuery] = useState("");
  const [yearFilter, setYearFilter] = useState<string>("all");
  const [optFilter, setOptFilter] = useState<OptOutFilter>("all");
  const [peerGroup, setPeerGroup] = useState<PeerGroup>("heavy");
  const [sortCol, setSortCol] = useState<SortCol>("rank");
  const [sortAsc, setSortAsc] = useState(true);

  const pbsOf = (p: Player) =>
    peerGroup === "heavy"
      ? p.pb_p95_an_heavyz
      : peerGroup === "all_dl"
        ? p.pb_p95_an_dlz
        : p.pb_p95_an_dtz;

  // Compute class percentile dynamically for DT-only; use persisted class percentiles for Heavy-DL and All-DL
  const pctMap = useMemo(() => {
    const map = new Map<number, number>();
    if (peerGroup === "heavy") {
      data.players.forEach((p) => map.set(p.nfl_id, p.heavy_movement_pct));
      return map;
    }
    if (peerGroup === "all_dl") {
      data.players.forEach((p) => map.set(p.nfl_id, p.pb_movement_pct));
      return map;
    }
    for (const yr of [2023, 2024, 2025]) {
      const group = data.players
        .filter((p) => p.draft_year === yr)
        .sort((a, b) => a.pb_p95_an_dtz - b.pb_p95_an_dtz);
      const denom = Math.max(1, group.length - 1);
      group.forEach((p, idx) => map.set(p.nfl_id, (idx / denom) * 100));
    }
    return map;
  }, [data.players, peerGroup]);

  const rankMap = useMemo(() => {
    const ordered = [...data.players].sort(
      (a, b) =>
        pbsOf(b) - pbsOf(a) ||
        (pctMap.get(b.nfl_id) ?? 0) - (pctMap.get(a.nfl_id) ?? 0),
    );
    return new Map(ordered.map((p, idx) => [p.nfl_id, idx + 1]));
  }, [data.players, peerGroup, pctMap]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return data.players.filter((p) => {
      if (yearFilter !== "all" && p.draft_year !== Number(yearFilter))
        return false;
      if (optFilter === "both" && !p.missing_both) return false;
      if (optFilter === "either" && !p.missing_either) return false;
      if (optFilter === "ran_both" && p.missing_either) return false;
      if (
        q &&
        !p.display_name.toLowerCase().includes(q) &&
        !p.college_name.toLowerCase().includes(q)
      )
        return false;
      return true;
    });
  }, [data.players, query, yearFilter, optFilter]);

  const sorted = useMemo(() => {
    const mult = sortAsc ? 1 : -1;
    return [...filtered].sort((a, b) => {
      switch (sortCol) {
        case "rank":
          return (
            ((rankMap.get(a.nfl_id) ?? 99) - (rankMap.get(b.nfl_id) ?? 99)) *
            mult
          );
        case "name":
          return a.display_name.localeCompare(b.display_name) * mult;
        case "year":
          return (a.draft_year - b.draft_year) * mult;
        case "pick":
          return (
            ((a.draft_overall_pick ?? 300) - (b.draft_overall_pick ?? 300)) *
            mult
          );
        case "weight":
          return (a.weight - b.weight) * mult;
        case "agility":
          return timedAgilityLabel(a).localeCompare(timedAgilityLabel(b)) * mult;
        case "pct":
          return (
            ((pctMap.get(a.nfl_id) ?? 0) - (pctMap.get(b.nfl_id) ?? 0)) * mult
          );
        case "pbs":
          return (pbsOf(a) - pbsOf(b)) * mult;
        case "force":
          return (a.pb_force_an_N - b.pb_force_an_N) * mult;
        case "snaps":
          return (a.clean_interior_snaps - b.clean_interior_snaps) * mult;
        case "pr":
          return ((a.realized_blk_pr ?? -1) - (b.realized_blk_pr ?? -1)) * mult;
      }
    });
  }, [filtered, sortCol, sortAsc, rankMap, pctMap, peerGroup]);

  const toggleSort = (col: SortCol) => {
    if (sortCol === col) {
      setSortAsc((v) => !v);
    } else {
      setSortCol(col);
      setSortAsc(col === "rank" || col === "name" || col === "pick");
    }
  };

  const handleExportCsv = () => {
    if (sorted.length === 0) return;
    const csv = buildGmBoardCsv(sorted);
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `phonebooth_scouting_board_${sorted.length}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const headers: readonly { id: SortCol; label: string; right?: boolean }[] = [
    { id: "rank", label: "Rank" },
    { id: "name", label: "Prospect" },
    { id: "year", label: "Class" },
    { id: "pick", label: "Pick" },
    { id: "weight", label: "Wt", right: true },
    { id: "agility", label: "Timed Agility" },
    { id: "pct", label: "Class Pct", right: true },
    { id: "pbs", label: "PBS", right: true },
    { id: "force", label: "Force (N)", right: true },
    { id: "snaps", label: "Snaps", right: true },
    { id: "pr", label: "Pressure %", right: true },
  ];

  return (
    <div className="space-y-4">
      {/* Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-slate-50/80 p-3.5">
        <div className="flex flex-wrap items-center gap-2.5">
          <input
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search player or college..."
            aria-label="Search player or college"
            className="w-56 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs text-slate-900 focus:border-[#16425B] focus:outline-none"
          />

          <select
            aria-label="Draft class"
            value={yearFilter}
            onChange={(e) => setYearFilter(e.target.value)}
            className="rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-800"
          >
            <option value="all">All Classes (2023–25)</option>
            <option value="2025">2025</option>
            <option value="2024">2024</option>
            <option value="2023">2023</option>
          </select>

          <select
            aria-label="Agility opt-out status"
            value={optFilter}
            onChange={(e) => setOptFilter(e.target.value as OptOutFilter)}
            className="rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-800"
          >
            <option value="all">All Agility Status</option>
            <option value="both">Skipped Both</option>
            <option value="either">Skipped Either</option>
            <option value="ran_both">Ran Both</option>
          </select>

          <div
            className="inline-flex rounded-lg border border-slate-200 bg-white p-0.5"
            role="group"
            aria-label="Peer group"
          >
            {(
              [
                ["heavy", "Pre-draft DL ≥ 280 lb"],
                ["all_dl", "All DL"],
                ["dt", "DT-only"],
              ] as const
            ).map(([id, label]) => (
              <button
                key={id}
                type="button"
                onClick={() => setPeerGroup(id)}
                className={`rounded-md px-2.5 py-1 text-[11px] font-semibold transition-colors ${
                  peerGroup === id
                    ? "bg-[#16425B] text-white"
                    : "text-slate-600 hover:text-slate-900"
                }`}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        <div className="flex items-center gap-3">
          <span className="font-mono text-xs font-medium text-slate-500">
            {sorted.length} / {data.players.length} tackles
          </span>
          <button
            type="button"
            onClick={handleExportCsv}
            disabled={sorted.length === 0}
            className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-800 shadow-2xs transition-colors hover:bg-slate-100 disabled:opacity-50"
          >
            Export Filtered CSV
          </button>
        </div>
      </div>

      {/* Table */}
      <div className="overflow-x-auto rounded-xl border border-slate-200 bg-white">
        <table className="w-full border-collapse text-left text-xs">
          <thead>
            <tr className="border-b border-slate-200 bg-slate-50 text-[11px] font-bold uppercase tracking-wider text-slate-600">
              {headers.map((h) => {
                const active = sortCol === h.id;
                return (
                  <th
                    key={h.id}
                    className={`whitespace-nowrap px-3.5 py-3 ${h.right ? "text-right" : "text-left"}`}
                  >
                    <button
                      type="button"
                      onClick={() => toggleSort(h.id)}
                      className={`inline-flex items-center gap-1 hover:text-[#16425B] ${
                        active ? "text-[#16425B]" : ""
                      }`}
                    >
                      <span>{h.label}</span>
                      <span className="text-[10px] opacity-70">
                        {active ? (sortAsc ? "▲" : "▼") : "⇅"}
                      </span>
                    </button>
                  </th>
                );
              })}
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {sorted.map((p) => {
              const rank = rankMap.get(p.nfl_id) ?? 0;
              const pbs = pbsOf(p);
              const classPct = pctMap.get(p.nfl_id) ?? 0;
              const pr = p.realized_blk_pr;
              return (
                <tr
                  key={p.nfl_id}
                  onClick={() => onInspectPlayer(p)}
                  className="cursor-pointer transition-colors hover:bg-slate-50/90"
                >
                  <td className="px-3.5 py-2.5 font-mono font-semibold text-slate-500">
                    {rank}
                  </td>
                  <td className="whitespace-nowrap px-3.5 py-2.5">
                    <div className="flex items-center gap-2">
                      <span className="font-semibold text-slate-900">
                        {p.display_name}
                      </span>
                      {p.pb_drill_count < 2 && (
                        <span className="rounded bg-amber-100 px-1.5 py-0.5 text-[10px] font-semibold text-amber-900">
                          1-drill
                        </span>
                      )}
                    </div>
                    <div className="text-[11px] text-slate-400">
                      {p.college_name}
                    </div>
                  </td>
                  <td className="px-3.5 py-2.5 font-mono text-slate-700">
                    {p.draft_year}
                  </td>
                  <td className="whitespace-nowrap px-3.5 py-2.5 font-mono text-slate-700">
                    {pickLabel(p.draft_overall_pick)}
                  </td>
                  <td className="px-3.5 py-2.5 text-right font-mono text-slate-800">
                    {p.weight}
                  </td>
                  <td className="whitespace-nowrap px-3.5 py-2.5">
                    <span
                      className={`inline-flex rounded-full px-2 py-0.5 text-[11px] font-medium ${
                        p.missing_both
                          ? "bg-red-50 text-[#B83227]"
                          : p.missing_either
                            ? "bg-amber-50 text-amber-800"
                            : "bg-slate-100 text-slate-700"
                      }`}
                    >
                      {timedAgilityLabel(p)}
                    </span>
                  </td>
                  <td className="px-3.5 py-2.5 text-right font-mono font-semibold text-slate-900">
                    {fmt(classPct, 1)}
                  </td>
                  <td
                    className="px-3.5 py-2.5 text-right font-mono font-semibold"
                    style={{
                      color: pbs >= 0.5 ? NAVY : pbs <= -0.5 ? CRIMSON : "#374151",
                    }}
                  >
                    {pbs >= 0 ? "+" : ""}
                    {fmt(pbs)}
                  </td>
                  <td className="px-3.5 py-2.5 text-right font-mono text-slate-900">
                    {fmt(p.pb_force_an_N, 0)}
                  </td>
                  <td className="px-3.5 py-2.5 text-right font-mono text-slate-600">
                    {p.clean_interior_snaps}
                  </td>
                  <td className="whitespace-nowrap px-3.5 py-2.5 text-right font-mono font-semibold">
                    {pr != null ? (
                      <span
                        style={{
                          color:
                            pr >= 0.08
                              ? NAVY
                              : pr <= 0.042
                                ? CRIMSON
                                : "#374151",
                        }}
                      >
                        {pct(pr, 1)}{" "}
                        <span className="font-normal text-slate-400">
                          ({p.clean_interior_blk_pressures})
                        </span>
                      </span>
                    ) : (
                      <span className="font-normal text-slate-400">—</span>
                    )}
                  </td>
                </tr>
              );
            })}
            {sorted.length === 0 && (
              <tr>
                <td
                  colSpan={headers.length}
                  className="px-4 py-8 text-center text-slate-400"
                >
                  No tackles match the active filters.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}
