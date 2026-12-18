import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import type { Drill, WebBundle } from "../types/phonebooth";
import { liveFrame, YARD_M } from "../utils/physics";
import { drawReplay, prepareRep, runnerColors } from "./replayCanvas";
import { fmt, SectionHeading, Tabs } from "./shared";

const drills = [
  ["BODY_CONTROL_DRILL", "Body Control Drill"],
  ["FOUR_BAG_AGILITY_DRILL", "Four-Bag Agility"],
] as const;
const matchups = [
  ["Byron Murphy II", "Darius Robinson"],
  ["T'Vondre Sweat", "Byron Murphy II"],
  ["Gervon Dexter", "Alfred Collins"],
  ["Ruke Orhorhoro", "Joshua Farmer"],
] as const;

export function DrillReplayLab({
  data,
  pair,
  setPair,
  loadCount,
}: {
  data: WebBundle;
  pair: [number, number];
  setPair: (pair: [number, number]) => void;
  loadCount: number;
}) {
  const [drill, setDrill] = useState<Drill>("BODY_CONTROL_DRILL");
  const [time, setTime] = useState(3.6);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const field = useRef<HTMLCanvasElement>(null);
  const circle = useRef<HTMLCanvasElement>(null);
  const sorted = useMemo(
    () =>
      [...data.players].sort((a, b) =>
        a.display_name.localeCompare(b.display_name),
      ),
    [data],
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
    [data, drill, pair],
  );
  const duration = Math.max(0, ...reps.map((r) => r?.rep.t.at(-1) ?? 0));

  useLayoutEffect(() => {
    const peak =
      pair[0] === 57137 &&
      pair[1] === 57148 &&
      drill === "FOUR_BAG_AGILITY_DRILL";
    const times = reps.flatMap((r) => r?.rep.t ?? []);
    const both = times.filter((t) =>
      reps.every((r) => !r || liveFrame(r.rep.t, t) >= 0),
    );
    const target = drill === "BODY_CONTROL_DRILL" ? 3.6 : duration * 0.55;
    setTime(
      peak
        ? 7.6
        : (both.length ? both : times).reduce(
            (a, b) => (Math.abs(b - target) < Math.abs(a - target) ? b : a),
            both[0] ?? times[0] ?? 0,
          ),
    );
    setPlaying(false);
  }, [reps, loadCount]);
  useEffect(() => {
    if (!playing) return;
    let frame: number, previous: number | undefined;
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
    // Start each playback run from the current scrubber position.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [playing, duration, speed]);

  useLayoutEffect(() => {
    function draw() {
      if (field.current) drawReplay(field.current, reps, time, false);
      if (circle.current) drawReplay(circle.current, reps, time, true);
    }
    draw();
    const watcher = new ResizeObserver(draw);
    if (field.current) watcher.observe(field.current);
    if (circle.current) watcher.observe(circle.current);
    return () => watcher.disconnect();
  }, [reps, time]);

  return (
    <section id="drill-lab" className="scroll-mt-14">
      <SectionHeading title="Drill Replay Lab">
        Compare two reps at the same instant. The overhead view shows where each
        player turns, and the acceleration plot separates acceleration along the
        path from acceleration across it. Each clock starts at the first
        retained frame. Dashes bridge Four-Bag gaps where live readings are
        unavailable. Murphy’s Four-Bag turn stands out at 7.5–7.8 s. Replays use
        the rep with most retained frames. Drill averages include all reps.
      </SectionHeading>
      <div className="panel lab">
        <div className="lab-top">
          <Tabs
            label="Drill"
            options={drills}
            value={drill}
            onChange={setDrill}
          />
          <div className="matchups tabs" aria-label="Curated matchups">
            {matchups.map(([a, b]) => {
              const first = data.players.find((p) => p.display_name === a),
                second = data.players.find((p) => p.display_name === b);
              return (
                <button
                  key={a}
                  aria-pressed={
                    pair[0] === first?.nfl_id && pair[1] === second?.nfl_id
                  }
                  disabled={!first || !second}
                  title={
                    !second
                      ? b + " is absent from the research bundle"
                      : undefined
                  }
                  onClick={() => {
                    if (first && second) setPair([first.nfl_id, second.nfl_id]);
                  }}
                >
                  {a} vs. {b}
                  {!second && " (unavailable)"}
                </button>
              );
            })}
          </div>
        </div>
        <div className="player-controls">
          {pair.map((id, i) => (
            <label key={i} style={{ color: runnerColors[i] }}>
              <span className="eyebrow">Player {i === 0 ? "A" : "B"}</span>
              <select
                value={id}
                onChange={(event) =>
                  setPair(
                    i === 0
                      ? [+event.target.value, pair[1]]
                      : [pair[0], +event.target.value],
                  )
                }
              >
                {sorted.map((p) => (
                  <option key={p.nfl_id} value={p.nfl_id}>
                    {p.display_name}
                  </option>
                ))}
              </select>
            </label>
          ))}
        </div>
        <div className="transport">
          <button
            className="primary play"
            disabled={!duration}
            onClick={() => {
              if (time >= duration) setTime(0);
              setPlaying(!playing);
            }}
          >
            {playing ? "Pause" : "Play"}
          </button>
          <button
            onClick={() => {
              setTime(0);
              setPlaying(false);
            }}
          >
            Reset
          </button>
          <Tabs
            label="Playback speed"
            options={[
              ["0.5", "0.5×"],
              ["1", "1×"],
              ["2", "2×"],
            ]}
            value={String(speed)}
            onChange={(v) => setSpeed(+v)}
          />
          <input
            aria-label="Replay time"
            type="range"
            min={0}
            max={duration}
            step={0.01}
            value={Math.min(time, duration)}
            disabled={!duration}
            onChange={(event) => {
              setPlaying(false);
              setTime(+event.target.value);
            }}
          />
          <output className="mono min-w-[82px] whitespace-nowrap">
            {fmt(time)} s
          </output>
        </div>
        <figure className="replay-figure">
          <div className="viewports">
            <div>
              <h3>Overhead drill path</h3>
              <canvas
                ref={field}
                role="img"
                aria-label="Overhead drill paths and live normal acceleration arrows"
              />
            </div>
            <div>
              <h3>2D Friction Circle (aₜ vs. aₙ)</h3>
              <canvas
                ref={circle}
                role="img"
                aria-label="Tangential and normal acceleration with reference rings and covariance ellipses"
              />
            </div>
          </div>
          <figcaption className="caption">
            Figure 2. The paths and friction circles share a 10 Hz clock.
            White-centered markers show live samples. Arrows perpendicular to
            each path show turning acceleration (aₙ). Dashed lines bridge
            excluded Four-Bag frames. Ellipses show one standard deviation.
          </figcaption>
        </figure>
        <div className="telemetry">
          {pair.map((id, i) => {
            const player = data.players.find((p) => p.nfl_id === id);
            const rep = reps[i]?.rep;
            const frame = rep ? liveFrame(rep.t, time) : -1;
            return (
              <div key={i}>
                <h4 style={{ color: runnerColors[i] }}>
                  {player?.display_name}
                </h4>
                {!rep && (
                  <p className="caption">No tracked rep for this drill.</p>
                )}
                {rep && (
                  <p className="caption">
                    {frame < 0
                      ? time > rep.t.at(-1)!
                        ? "Complete"
                        : "Excluded frame"
                      : "Sample at " + fmt(rep.t[frame], 1) + " s"}{" "}
                    ({rep.t.length} retained frames)
                  </p>
                )}
                <dl className="readouts">
                  {[
                    [
                      "Live |aₙ|",
                      rep && frame >= 0
                        ? fmt(Math.abs(rep.a_n[frame]) * YARD_M) + " m/s²"
                        : "N/A",
                    ],
                    ["Rep p95 |aₙ|", rep ? fmt(rep.p95_an) + " m/s²" : "N/A"],
                    [
                      "Drill p95 (m/s²)",
                      fmt(
                        drill === "FOUR_BAG_AGILITY_DRILL"
                          ? player?.fb_p95_an_mps2
                          : player?.bc_p95_an_mps2,
                      ),
                    ],
                    ["Two-drill mean", fmt(player?.pb_phys_an_mps2) + " m/s²"],
                    [
                      "Rep force Fₙ",
                      rep ? fmt(rep.force_an_N, 0) + " N" : "N/A",
                    ],
                    [
                      "Speed / κ",
                      rep && frame >= 0
                        ? fmt(rep.s[frame] * YARD_M) +
                          " m/s / " +
                          fmt(rep.kappa[frame] / YARD_M, 3) +
                          " m⁻¹"
                        : "N/A",
                    ],
                  ].map(([label, value]) => (
                    <div key={label}>
                      <dt>{label}</dt>
                      <dd>{value}</dd>
                    </div>
                  ))}
                </dl>
                <p className="caption mono">
                  3-cone{" "}
                  {player?.three_cone == null
                    ? "missing"
                    : fmt(player.three_cone) + " s"}{" "}
                  / Shuttle{" "}
                  {player?.short_shuttle == null
                    ? "missing"
                    : fmt(player.short_shuttle) + " s"}
                </p>
              </div>
            );
          })}
        </div>
      </div>
    </section>
  );
}
