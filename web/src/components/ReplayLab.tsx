import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import type { Drill, Player, WebBundle } from "../types/phonebooth";
import {
  MPS_TO_MPH,
  YARD_M,
  liveFrame,
  timedAgilityLabel,
} from "../utils/physics";
import { drawReplay, prepareRep, runnerColors } from "./replayCanvas";
import { AMBER, CRIMSON, NAVY, fmt, pct, pickLabel } from "./shared";

const DRILLS: readonly { id: Drill; label: string }[] = [
  { id: "FOUR_BAG_AGILITY_DRILL", label: "Four-Bag Agility" },
  { id: "BODY_CONTROL_DRILL", label: "Body Control" },
];

const PRESETS: readonly { label: string; a: string; b: string }[] = [
  { label: "Murphy vs. Robinson", a: "Byron Murphy II", b: "Darius Robinson" },
  { label: "Sweat vs. Collins", a: "T'Vondre Sweat", b: "Alfred Collins" },
  { label: "Orhorhoro vs. Farmer", a: "Ruke Orhorhoro", b: "Joshua Farmer" },
  { label: "Murphy vs. Tafuna", a: "Byron Murphy II", b: "Junior Tafuna" },
];

const SPEEDS = [0.25, 0.5, 1.0] as const;

type PocketPlayers = WebBundle["trench_pitch"]["pocket_collapse"]["players"];
type PocketMetrics = PocketPlayers[keyof PocketPlayers];

function SearchablePlayerPicker({
  label,
  accent,
  players,
  selectedId,
  onSelect,
}: {
  label: string;
  accent: string;
  players: Player[];
  selectedId: number;
  onSelect: (id: number) => void;
}) {
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const containerRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  const selected = players.find((p) => p.nfl_id === selectedId);
  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return players;
    return players.filter(
      (p) =>
        p.display_name.toLowerCase().includes(q) ||
        p.college_name.toLowerCase().includes(q) ||
        String(p.draft_year).includes(q),
    );
  }, [players, query]);

  useEffect(() => {
    if (!open) return;
    const onDocClick = (e: MouseEvent) => {
      if (!containerRef.current?.contains(e.target as Node)) {
        setOpen(false);
        setQuery("");
      }
    };
    document.addEventListener("mousedown", onDocClick);
    return () => document.removeEventListener("mousedown", onDocClick);
  }, [open]);

  return (
    <div ref={containerRef} className="relative flex-1 min-w-[230px]">
      <div className="mb-1 flex items-center gap-1.5">
        <span
          className="h-2.5 w-2.5 rounded-full"
          style={{ backgroundColor: accent }}
        />
        <span className="text-[11px] font-bold uppercase tracking-wider text-slate-500">
          {label}
        </span>
      </div>
      <button
        type="button"
        onClick={() => {
          setOpen((v) => !v);
          setTimeout(() => inputRef.current?.focus(), 0);
        }}
        className="flex w-full items-center justify-between gap-2 rounded-lg border border-slate-200 bg-white px-3 py-2 text-left text-sm font-semibold text-slate-900 shadow-2xs transition-colors hover:border-slate-300"
      >
        <span className="truncate">
          {selected
            ? `${selected.display_name} (${selected.draft_year}, ${selected.weight} lb)`
            : "Select player"}
        </span>
        <svg
          viewBox="0 0 20 20"
          className="h-4 w-4 shrink-0 text-slate-400"
          fill="currentColor"
        >
          <path
            fillRule="evenodd"
            d="M5.23 7.21a.75.75 0 011.06.02L10 11.168l3.71-3.938a.75.75 0 111.08 1.04l-4.25 4.5a.75.75 0 01-1.08 0l-4.25-4.5a.75.75 0 01.02-1.06z"
            clipRule="evenodd"
          />
        </svg>
      </button>

      {open && (
        <div className="absolute left-0 right-0 z-30 mt-1.5 overflow-hidden rounded-lg border border-slate-200 bg-white shadow-lg">
          <div className="border-b border-slate-100 p-2">
            <input
              ref={inputRef}
              type="search"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search name, college, or class..."
              className="w-full rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs text-slate-900 focus:border-[#16425B] focus:bg-white focus:outline-none"
            />
          </div>
          <ul className="max-h-60 overflow-y-auto py-1">
            {filtered.map((p) => {
              const active = p.nfl_id === selectedId;
              return (
                <li key={p.nfl_id}>
                  <button
                    type="button"
                    onClick={() => {
                      onSelect(p.nfl_id);
                      setOpen(false);
                      setQuery("");
                    }}
                    className={`flex w-full items-center justify-between px-3 py-1.5 text-left text-xs transition-colors ${
                      active
                        ? "bg-slate-100 font-semibold text-[#16425B]"
                        : "text-slate-700 hover:bg-slate-50"
                    }`}
                  >
                    <span className="truncate">
                      {p.display_name}{" "}
                      <span className="text-slate-400">
                        · {p.college_name}
                      </span>
                    </span>
                    <span className="ml-2 shrink-0 font-mono text-[11px] text-slate-500">
                      {p.draft_year} · {p.weight} lb
                    </span>
                  </button>
                </li>
              );
            })}
            {filtered.length === 0 && (
              <li className="px-3 py-3 text-center text-xs text-slate-400">
                No matching tackles
              </li>
            )}
          </ul>
        </div>
      )}
    </div>
  );
}

export function ReplayLab({
  data,
  pair,
  setPair,
  loadCount,
  onInspectPlayer,
}: {
  data: WebBundle;
  pair: [number, number];
  setPair: (pair: [number, number]) => void;
  loadCount: number;
  onInspectPlayer: (player: Player) => void;
}) {
  const [drill, setDrill] = useState<Drill>("FOUR_BAG_AGILITY_DRILL");
  const [time, setTime] = useState(7.6);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState<number>(0.5);
  const [showVectors, setShowVectors] = useState(true);
  const fieldRef = useRef<HTMLCanvasElement>(null);
  const polarRef = useRef<HTMLCanvasElement>(null);

  const sortedPlayers = useMemo(
    () =>
      [...data.players].sort((a, b) =>
        a.display_name.localeCompare(b.display_name),
      ),
    [data.players],
  );

  const reps = useMemo(
    () =>
      pair.map((id) =>
        prepareRep(
          data.drill_trajectories.find(
            (r) => r.nfl_id === id && r.drill_name === drill,
          ),
        ),
      ),
    [data.drill_trajectories, drill, pair],
  );

  const duration = Math.max(0, ...reps.map((r) => r?.rep.t.at(-1) ?? 0));

  useLayoutEffect(() => {
    const isMurphyRobinsonFourBag =
      pair[0] === 57137 &&
      pair[1] === 57148 &&
      drill === "FOUR_BAG_AGILITY_DRILL";
    const times = reps.flatMap((r) => r?.rep.t ?? []);
    const both = times.filter((t) =>
      reps.every((r) => !r || liveFrame(r.rep.t, t) >= 0),
    );
    const target = drill === "BODY_CONTROL_DRILL" ? 3.6 : duration * 0.7;
    setTime(
      isMurphyRobinsonFourBag
        ? 7.6
        : (both.length ? both : times).reduce(
            (a, b) => (Math.abs(b - target) < Math.abs(a - target) ? b : a),
            both[0] ?? times[0] ?? 0,
          ),
    );
    setPlaying(false);
  }, [reps, loadCount, drill, duration, pair]);

  useEffect(() => {
    if (!playing) return;
    let frame: number;
    let previous: number | undefined;
    let position = time;
    function tick(now: number) {
      position = Math.min(
        duration,
        position +
          (previous === undefined ? 0 : ((now - previous) / 1000) * speed),
      );
      setTime(position);
      previous = now;
      if (position >= duration) setPlaying(false);
      else frame = requestAnimationFrame(tick);
    }
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
    // Start playback from the current scrubber time.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [playing, duration, speed]);

  useLayoutEffect(() => {
    function render() {
      if (fieldRef.current)
        drawReplay(fieldRef.current, reps, time, false, showVectors);
      if (polarRef.current)
        drawReplay(polarRef.current, reps, time, true, showVectors);
    }
    render();
    const observer = new ResizeObserver(render);
    if (fieldRef.current) observer.observe(fieldRef.current);
    if (polarRef.current) observer.observe(polarRef.current);
    return () => observer.disconnect();
  }, [reps, time, showVectors]);

  const pocketPlayers = data.trench_pitch.pocket_collapse.players;
  const pocketOf = (id: number): PocketMetrics | undefined =>
    (pocketPlayers as Record<string, PocketMetrics | undefined>)[String(id)];

  const selectedPlayers = pair.map((id) =>
    data.players.find((p) => p.nfl_id === id),
  );

  return (
    <div className="space-y-5">
      {/* Control Bar */}
      <div className="rounded-xl border border-slate-200 bg-slate-50/80 p-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          {/* Drill toggle */}
          <div className="inline-flex rounded-lg border border-slate-200 bg-white p-0.5">
            {DRILLS.map((d) => {
              const active = drill === d.id;
              return (
                <button
                  key={d.id}
                  type="button"
                  onClick={() => setDrill(d.id)}
                  className={`rounded-md px-3 py-1.5 text-xs font-semibold transition-colors ${
                    active
                      ? "bg-[#16425B] text-white"
                      : "text-slate-600 hover:text-slate-900"
                  }`}
                >
                  {d.label}
                </button>
              );
            })}
          </div>

          {/* Preset chips */}
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="mr-1 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              Presets
            </span>
            {PRESETS.map((preset) => {
              const pa = data.players.find((p) => p.display_name === preset.a);
              const pb = data.players.find((p) => p.display_name === preset.b);
              const active =
                pa && pb && pair[0] === pa.nfl_id && pair[1] === pb.nfl_id;
              return (
                <button
                  key={preset.label}
                  type="button"
                  disabled={!pa || !pb}
                  onClick={() => {
                    if (pa && pb) setPair([pa.nfl_id, pb.nfl_id]);
                  }}
                  className={`rounded-full border px-3 py-1 text-xs font-medium transition-colors ${
                    active
                      ? "border-[#16425B] bg-[#16425B]/10 font-semibold text-[#16425B]"
                      : "border-slate-200 bg-white text-slate-600 hover:border-slate-300 hover:text-slate-900"
                  }`}
                >
                  {preset.label}
                </button>
              );
            })}
          </div>
        </div>

        {/* Searchable Player A / Player B selectors */}
        <div className="mt-4 flex flex-wrap items-end gap-3">
          <SearchablePlayerPicker
            label="Player A"
            accent={NAVY}
            players={sortedPlayers}
            selectedId={pair[0]}
            onSelect={(id) => setPair([id, pair[1]])}
          />
          <button
            type="button"
            onClick={() => setPair([pair[1], pair[0]])}
            title="Swap Player A and Player B"
            className="mb-0.5 rounded-lg border border-slate-200 bg-white px-2.5 py-2 text-xs font-semibold text-slate-600 hover:bg-slate-100 hover:text-slate-900"
          >
            ⇄ Swap
          </button>
          <SearchablePlayerPicker
            label="Player B"
            accent={CRIMSON}
            players={sortedPlayers}
            selectedId={pair[1]}
            onSelect={(id) => setPair([pair[0], id])}
          />
        </div>

        {/* Transport bar */}
        <div className="mt-4 flex flex-wrap items-center gap-3 border-t border-slate-200 pt-3.5">
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              disabled={!duration}
              onClick={() => {
                if (time >= duration) setTime(0);
                setPlaying((v) => !v);
              }}
              className="rounded-md px-3.5 py-1.5 text-xs font-semibold text-white transition-opacity hover:opacity-90 disabled:opacity-50"
              style={{ backgroundColor: NAVY }}
            >
              {playing ? "Pause" : "Play"}
            </button>
            <button
              type="button"
              onClick={() => {
                setPlaying(false);
                setTime(0);
              }}
              className="rounded-md border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-100"
            >
              Reset
            </button>
          </div>

          <div className="inline-flex rounded-md border border-slate-200 bg-white p-0.5">
            {SPEEDS.map((s) => (
              <button
                key={s}
                type="button"
                onClick={() => setSpeed(s)}
                className={`rounded px-2 py-1 font-mono text-[11px] font-semibold ${
                  speed === s
                    ? "bg-slate-900 text-white"
                    : "text-slate-600 hover:text-slate-900"
                }`}
              >
                {s.toFixed(s === 0.25 ? 2 : 1)}×
              </button>
            ))}
          </div>

          <div className="flex min-w-[180px] flex-1 items-center gap-2.5">
            <input
              type="range"
              aria-label="Replay timeline"
              min={0}
              max={duration}
              step={0.01}
              value={Math.min(time, duration)}
              disabled={!duration}
              onChange={(e) => {
                setPlaying(false);
                setTime(Number(e.target.value));
              }}
              className="h-1.5 flex-1 cursor-pointer accent-[#16425B]"
            />
            <output className="min-w-[60px] text-right font-mono text-xs font-semibold text-slate-900">
              {fmt(time)} s
            </output>
          </div>

          <label className="flex cursor-pointer items-center gap-1.5 rounded-md border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700">
            <input
              type="checkbox"
              checked={showVectors}
              onChange={(e) => setShowVectors(e.target.checked)}
              className="accent-[#16425B]"
            />
            <span>Vectors (aₙ, aₜ)</span>
          </label>
        </div>
      </div>

      {/* Synchronized Dual 60 fps Viewports */}
      <div className="grid gap-4 lg:grid-cols-[1.35fr_1fr]">
        <div className="rounded-xl border border-slate-200 bg-white p-4">
          <div className="mb-2 flex items-center justify-between">
            <h3 className="text-sm font-semibold text-slate-900">
              Overhead Tracking Path (60 fps replay)
            </h3>
            <div className="flex items-center gap-3 text-[11px] font-medium text-slate-500">
              <span className="flex items-center gap-1">
                <span
                  className="inline-block h-2 w-2 rounded-full"
                  style={{ backgroundColor: NAVY }}
                />
                aₙ (A)
              </span>
              <span className="flex items-center gap-1">
                <span
                  className="inline-block h-2 w-2 rounded-full"
                  style={{ backgroundColor: CRIMSON }}
                />
                aₙ (B)
              </span>
              <span className="flex items-center gap-1">
                <span
                  className="inline-block h-2 w-2 rounded-full"
                  style={{ backgroundColor: AMBER }}
                />
                aₜ
              </span>
            </div>
          </div>
          <canvas
            ref={fieldRef}
            className="h-[340px] w-full rounded-lg border border-slate-100"
            role="img"
            aria-label="Synchronized overhead drill tracking paths"
          />
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-4">
          <div className="mb-2 flex items-center justify-between">
            <h3 className="text-sm font-semibold text-slate-900">
              Acceleration Space (aₜ vs. aₙ)
            </h3>
            <span className="text-[11px] font-medium text-slate-500">
              1-SD ellipses · 0.5g / 1.0g rings
            </span>
          </div>
          <canvas
            ref={polarRef}
            className="h-[340px] w-full rounded-lg border border-slate-100"
            role="img"
            aria-label="Synchronized acceleration space polar plot"
          />
        </div>
      </div>

      {/* Live Telemetry + Compact Side-by-Side Comparison Strip */}
      <div className="grid gap-4 md:grid-cols-2">
        {selectedPlayers.map((player, idx) => {
          if (!player) return null;
          const color = runnerColors[idx];
          const rep = reps[idx]?.rep;
          const frame = rep ? liveFrame(rep.t, time) : -1;
          const liveAn =
            rep && frame >= 0 ? Math.abs(rep.a_n[frame]) * YARD_M : null;
          const liveSpeedMph =
            rep && frame >= 0 ? rep.s[frame] * YARD_M * MPS_TO_MPH : null;
          const pocket = pocketOf(player.nfl_id);

          return (
            <div
              key={`${player.nfl_id}-${idx}`}
              className="rounded-xl border border-slate-200 bg-white p-4"
              style={{ borderTopWidth: 3, borderTopColor: color }}
            >
              <div className="flex items-start justify-between gap-2">
                <div>
                  <button
                    type="button"
                    onClick={() => onInspectPlayer(player)}
                    className="text-left text-base font-bold hover:underline"
                    style={{ color }}
                  >
                    {player.display_name}
                  </button>
                  <div className="text-xs text-slate-500">
                    {player.college_name} · {player.draft_year} ·{" "}
                    {pickLabel(player.draft_overall_pick)}
                  </div>
                </div>
                <div className="flex items-center gap-3 text-right">
                  <div>
                    <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                      Live Speed
                    </div>
                    <div className="font-mono text-sm font-bold text-slate-900">
                      {liveSpeedMph != null ? `${fmt(liveSpeedMph, 1)} mph` : "—"}
                    </div>
                  </div>
                  <div>
                    <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                      Live |aₙ|
                    </div>
                    <div
                      className="font-mono text-sm font-bold"
                      style={{ color }}
                    >
                      {liveAn != null ? `${fmt(liveAn)} m/s²` : !rep ? "No rep" : "Gap"}
                    </div>
                  </div>
                </div>
              </div>

              <dl className="mt-3.5 grid grid-cols-4 gap-2 border-t border-slate-100 pt-3 text-xs">
                {[
                  ["Weight", `${player.weight} lb`],
                  ["Timed Agility", timedAgilityLabel(player)],
                  ["Class Pct", `${fmt(player.heavy_movement_pct, 1)}`],
                  [
                    "PBS (Heavy)",
                    `${player.pb_p95_an_heavyz >= 0 ? "+" : ""}${fmt(player.pb_p95_an_heavyz)}`,
                  ],
                  ["Force", `${fmt(player.pb_force_an_N, 0)} N`],
                  [
                    "Early Bend",
                    pocket ? `${fmt(pocket.an_p95_mps2)} m/s²` : "—",
                  ],
                  [
                    "2.5 s Closure",
                    pocket ? `${fmt(pocket.pocket_close_25_m)} m` : "—",
                  ],
                  [
                    "NFL PR",
                    player.clean_interior_snaps > 0
                      ? `${pct(player.realized_blk_pr, 1)}`
                      : "0 snaps",
                  ],
                ].map(([label, val]) => (
                  <div
                    key={label}
                    className="rounded-md bg-slate-50 px-2 py-1.5"
                  >
                    <dt className="text-[10px] font-medium text-slate-500">
                      {label}
                    </dt>
                    <dd className="mt-0.5 font-mono text-xs font-semibold text-slate-900">
                      {val}
                    </dd>
                  </div>
                ))}
              </dl>
            </div>
          );
        })}
      </div>
    </div>
  );
}
