import type { Trajectory } from "../types/phonebooth";
import {
  YARD_M,
  computeCovarianceEllipse,
  findFrameAtTime,
  liveFrame,
} from "../utils/physics";
import { cobalt, grid, rust, slate } from "./shared";

export const runnerColors = [cobalt, rust];
type Point = [number, number];
type Project = (x: number, y: number) => Point;

export function prepareRep(rep: Trajectory | undefined) {
  if (!rep) return undefined;
  const tangential = rep.a_t.map((a) => a * YARD_M);
  const normal = rep.a_n.map((a) => a * YARD_M);
  // Use only adjacent samples in the same retained segment for direction.
  const vectors = rep.t.map((_, i) => {
    const start = rep.segment[i - 1] === rep.segment[i] ? i - 1 : i;
    const end = rep.segment[i + 1] === rep.segment[i] ? i + 1 : i;
    const dx = rep.x[end] - rep.x[start],
      dy = rep.y[end] - rep.y[start];
    const length = Math.hypot(dx, dy) || 1;
    const turn =
      Math.sign(normal[i]) * Math.min(2.2, Math.abs(normal[i]) * 0.6);
    return [
      [rep.x[i] + (1.5 * dx) / length, rep.y[i] + (1.5 * dy) / length],
      [rep.x[i] - (dy * turn) / length, rep.y[i] + (dx * turn) / length],
    ] as [Point, Point];
  });
  return {
    rep,
    vectors,
    tangential,
    normal,
    ellipse: computeCovarianceEllipse(tangential, normal),
  };
}
type Replay = ReturnType<typeof prepareRep>;

function line(ctx: CanvasRenderingContext2D, a: Point, b: Point) {
  ctx.beginPath();
  ctx.moveTo(...a);
  ctx.lineTo(...b);
  ctx.stroke();
}
function arrow(ctx: CanvasRenderingContext2D, start: Point, end: Point) {
  const angle = Math.atan2(end[1] - start[1], end[0] - start[0]);
  if (Math.hypot(end[0] - start[0], end[1] - start[1]) < 3) return;
  line(ctx, start, end);
  for (const offset of [-0.5, 0.5])
    line(ctx, end, [
      end[0] - 7 * Math.cos(angle + offset),
      end[1] - 7 * Math.sin(angle + offset),
    ]);
}
function dot(ctx: CanvasRenderingContext2D, point: Point, radius: number) {
  ctx.beginPath();
  ctx.arc(...point, radius, 0, Math.PI * 2);
  ctx.fill();
}

export function drawReplay(
  canvas: HTMLCanvasElement,
  replays: Replay[],
  time: number,
  friction: boolean,
) {
  const { width, height } = canvas.getBoundingClientRect();
  if (width < 100 || height < 100) return;
  const ratio = window.devicePixelRatio || 1;
  const pixelsX = Math.round(width * ratio),
    pixelsY = Math.round(height * ratio);
  if (canvas.width !== pixelsX || canvas.height !== pixelsY) {
    canvas.width = pixelsX;
    canvas.height = pixelsY;
  }
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, width, height);
  ctx.font = '11px "IBM Plex Mono", monospace';
  ctx.fillStyle = "white";
  ctx.fillRect(0, 0, width, height);
  ctx.lineCap = "round";
  const bounds = (axis: "x" | "y") => {
    const dim = axis === "x" ? 0 : 1;
    const points = replays.flatMap((r) =>
      r
        ? [...r.rep[axis], ...r.vectors.flatMap(([v, n]) => [v[dim], n[dim]])]
        : [],
    );
    return [Math.min(0, ...points) - 1.5, Math.max(0, ...points) + 1.5];
  };
  const [minX, maxX] = bounds("x"),
    [minY, maxY] = bounds("y");
  ctx.lineWidth = 1;
  const maxAccel = Math.max(
    10,
    ...replays.flatMap((r) =>
      r ? [...r.tangential, ...r.normal].map(Math.abs) : [],
    ),
  );
  const scale = friction
    ? Math.min(width - 64, height - 52) / (2 * maxAccel)
    : Math.min((width - 78) / (maxX - minX), (height - 74) / (maxY - minY));
  const centerX = friction ? 0 : (minX + maxX) / 2;
  const centerY = friction ? 0 : (minY + maxY) / 2;
  const project: Project = (x, y) => [
    width / 2 + 14 + (x - centerX) * scale,
    height / 2 - 10 - (y - centerY) * scale,
  ];
  const step = friction ? 5 : scale < 7 ? 5 : scale < 14 ? 4 : 2;
  ctx.strokeStyle = grid;
  ctx.fillStyle = slate;
  ctx.textAlign = "center";
  for (
    let x = Math.ceil((centerX - (width / 2 - 30) / scale) / step) * step;
    project(x, 0)[0] <= width - 23;
    x += step
  ) {
    const [px] = project(x, 0);
    line(ctx, [px, 12], [px, height - 39]);
    ctx.fillText(String(x), px, height - 25);
  }
  ctx.textAlign = "right";
  for (
    let y = Math.ceil((centerY - (height / 2 - 37) / scale) / step) * step;
    project(0, y)[1] >= 12;
    y += step
  ) {
    const [, py] = project(0, y);
    line(ctx, [44, py], [width - 14, py]);
    ctx.fillText(String(y), 40, py + 4);
  }
  ctx.save();
  ctx.textAlign = "center";
  ctx.font = '12px "IBM Plex Sans",sans-serif';
  ctx.fillText(
    friction
      ? "Tangential acceleration aₜ (m/s²)"
      : "Relative X (yards from start)",
    width / 2,
    height - 6,
  );
  ctx.rotate(-Math.PI / 2);
  ctx.fillText(
    friction ? "Centripetal acceleration aₙ (m/s²)" : "Relative Y (yards)",
    -height / 2,
    13,
  );
  ctx.restore();
  const ring = (point: Point) => {
    ctx.fillStyle = "white";
    dot(ctx, point, 6);
    ctx.lineWidth = 3;
    ctx.stroke();
  };
  if (friction) {
    const origin = project(0, 0);
    ctx.strokeStyle = "#A4ADB8";
    ctx.setLineDash([4, 4]);
    for (const [r, label] of [
      [4.9, "0.5g"],
      [9.81, "1.0g"],
    ] as const) {
      ctx.beginPath();
      ctx.arc(...origin, r * scale, 0, 2 * Math.PI);
      ctx.stroke();
      ctx.textAlign = "center";
      ctx.fillText(label, origin[0], origin[1] - r * scale - 4);
    }
    ctx.setLineDash([]);
  }

  ctx.save();
  ctx.beginPath();
  ctx.rect(42, 4, width - 46, height - 42);
  ctx.clip();
  replays.forEach((replay, index) => {
    if (!replay) return;
    const { rep, ellipse, tangential, normal } = replay;
    const frame = findFrameAtTime(rep.t, time);
    const live = liveFrame(rep.t, time) >= 0;
    if (frame < 0) return;
    const color = runnerColors[index];
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    if (friction) {
      if (ellipse && ellipse.ry > 0) {
        ctx.globalAlpha = 0.45;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.ellipse(
          ...project(ellipse.cx, ellipse.cy),
          ellipse.rx * scale,
          ellipse.ry * scale,
          -ellipse.angleRad,
          0,
          Math.PI * 2,
        );
        ctx.stroke();
      }
      for (let i = 0; i <= frame; i++) {
        ctx.globalAlpha = 0.3 + (0.45 * i) / Math.max(1, frame);
        dot(ctx, project(tangential[i], normal[i]), 2.5);
      }
      ctx.globalAlpha = 1;
      if (!live) return;
      const current = project(tangential[frame], normal[frame]);
      ctx.lineWidth = 2;
      arrow(ctx, project(0, 0), current);
      ring(current);
    } else {
      for (let i = 1; i < rep.t.length; i++) {
        ctx.globalAlpha = i <= frame ? 1 : 0.25;
        ctx.lineWidth = i <= frame ? 3 : 1.5;
        const gap = rep.segment[i] !== rep.segment[i - 1];
        if (gap && rep.drill_name !== "FOUR_BAG_AGILITY_DRILL") continue;
        ctx.setLineDash(gap ? [3, 4] : []);
        if (gap) {
          ctx.globalAlpha = 0.28;
          ctx.lineWidth = 1.4;
        }
        line(
          ctx,
          project(rep.x[i - 1], rep.y[i - 1]),
          project(rep.x[i], rep.y[i]),
        );
      }
      ctx.setLineDash([]);
      ctx.globalAlpha = 1;
      if (!live) return;
      const current = project(rep.x[frame], rep.y[frame]);
      ctx.lineWidth = 2;
      const [travel, turn] = replay.vectors[frame];
      arrow(ctx, current, project(...travel));
      ctx.strokeStyle = index === 0 ? "#2563EB" : rust;
      ctx.lineWidth = 2.5;
      arrow(ctx, current, project(...turn));
      ctx.strokeStyle = color;
      ring(current);
    }
    ctx.globalAlpha = 1;
  });
  ctx.restore();
}
