import type { Trajectory } from "../types/phonebooth";
import {
  YARD_M,
  computeCovarianceEllipse,
  findFrameAtTime,
  sampleCatmullRom,
} from "../utils/physics";
import { AMBER, CRIMSON, GRID, NAVY, SPINE, TICK, WHITE } from "./shared";

export const runnerColors = [NAVY, CRIMSON] as const;
type Point = [number, number];
type Project = (x: number, y: number) => Point;

export function prepareRep(rep: Trajectory | undefined) {
  if (!rep) return undefined;
  const tangential = rep.a_t.map((a) => a * YARD_M);
  const normal = rep.a_n.map((a) => a * YARD_M);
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
export type Replay = ReturnType<typeof prepareRep>;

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
  for (const offset of [-0.48, 0.48]) {
    line(ctx, end, [
      end[0] - 7.5 * Math.cos(angle + offset),
      end[1] - 7.5 * Math.sin(angle + offset),
    ]);
  }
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
  showVectors = true,
) {
  const { width, height } = canvas.getBoundingClientRect();
  if (width < 100 || height < 100) return;
  const ratio = window.devicePixelRatio || 1;
  const pixelsX = Math.round(width * ratio);
  const pixelsY = Math.round(height * ratio);
  if (canvas.width !== pixelsX || canvas.height !== pixelsY) {
    canvas.width = pixelsX;
    canvas.height = pixelsY;
  }
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = WHITE;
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
  const [minX, maxX] = bounds("x");
  const [minY, maxY] = bounds("y");
  const maxAccel = Math.max(
    10.4,
    ...replays.flatMap((r) =>
      r ? [...r.tangential, ...r.normal].map(Math.abs) : [],
    ),
  );
  const scale = friction
    ? Math.min(width - 72, height - 60) / (2 * maxAccel)
    : Math.min((width - 80) / (maxX - minX), (height - 76) / (maxY - minY));
  const centerX = friction ? 0 : (minX + maxX) / 2;
  const centerY = friction ? 0 : (minY + maxY) / 2;
  const project: Project = (x, y) => [
    width / 2 + 14 + (x - centerX) * scale,
    height / 2 - 10 - (y - centerY) * scale,
  ];
  const step = friction ? 5 : scale < 7 ? 5 : scale < 14 ? 4 : 2;

  ctx.lineWidth = 1;
  ctx.strokeStyle = GRID;
  ctx.fillStyle = TICK;
  ctx.font = '11px ui-monospace, SFMono-Regular, Menlo, monospace';
  ctx.textAlign = "center";
  for (
    let x = Math.ceil((centerX - (width / 2 - 30) / scale) / step) * step;
    project(x, 0)[0] <= width - 20;
    x += step
  ) {
    const [px] = project(x, 0);
    line(ctx, [px, 14], [px, height - 39]);
    ctx.fillText(String(x), px, height - 24);
  }
  ctx.textAlign = "right";
  for (
    let y = Math.ceil((centerY - (height / 2 - 37) / scale) / step) * step;
    project(0, y)[1] >= 14;
    y += step
  ) {
    const [, py] = project(0, y);
    line(ctx, [44, py], [width - 14, py]);
    ctx.fillText(String(y), 39, py + 4);
  }

  ctx.save();
  ctx.textAlign = "center";
  ctx.fillStyle = TICK;
  ctx.font = '500 11.5px Inter, system-ui, -apple-system, sans-serif';
  ctx.fillText(
    friction
      ? "Tangential acceleration aₜ (m/s²)"
      : "Relative X (yards from start)",
    width / 2 + 12,
    height - 6,
  );
  ctx.rotate(-Math.PI / 2);
  ctx.fillText(
    friction ? "Turning acceleration aₙ (m/s²)" : "Relative Y (yards)",
    -(height / 2 - 10),
    13,
  );
  ctx.restore();

  const ring = (point: Point) => {
    ctx.fillStyle = WHITE;
    dot(ctx, point, 6.2);
    ctx.lineWidth = 3;
    ctx.stroke();
  };

  if (friction) {
    const origin = project(0, 0);
    // Clean crosshair axes
    ctx.strokeStyle = SPINE;
    ctx.lineWidth = 1;
    line(ctx, [44, origin[1]], [width - 14, origin[1]]);
    line(ctx, [origin[0], 14], [origin[0], height - 39]);

    // Clean 0.5g & 1.0g rings with non-overlapping labels at 45°
    ctx.strokeStyle = "#94A3B8";
    ctx.setLineDash([4, 4]);
    ctx.font = '600 10.5px Inter, system-ui, sans-serif';
    for (const [r, tag] of [
      [4.905, "0.5g"],
      [9.81, "1.0g"],
    ] as const) {
      ctx.beginPath();
      ctx.arc(...origin, r * scale, 0, 2 * Math.PI);
      ctx.stroke();
      const diag = r * scale * Math.SQRT1_2;
      const lx = origin[0] + diag + 4;
      const ly = origin[1] - diag - 3;
      ctx.save();
      ctx.setLineDash([]);
      const tw = ctx.measureText(tag).width;
      ctx.fillStyle = "rgba(255,255,255,0.92)";
      ctx.fillRect(lx - 2, ly - 10, tw + 4, 13);
      ctx.fillStyle = TICK;
      ctx.textAlign = "left";
      ctx.fillText(tag, lx, ly);
      ctx.restore();
    }
    ctx.setLineDash([]);
    ctx.save();
    ctx.font = '500 10.5px Inter, system-ui, sans-serif';
    ctx.fillStyle = TICK;
    ctx.textAlign = "left";
    ctx.fillText("← Braking", 48, origin[1] - 6);
    ctx.textAlign = "right";
    ctx.fillText("Bursting →", width - 18, origin[1] - 6);
    ctx.restore();
  }

  ctx.save();
  ctx.beginPath();
  ctx.rect(42, 4, width - 46, height - 42);
  ctx.clip();

  const isFourBag =
    !friction &&
    replays.some((r) => r?.rep.drill_name === "FOUR_BAG_AGILITY_DRILL");
  if (isFourBag) {
    const earlyXs = replays.flatMap((r) =>
      r
        ? r.rep.x.filter(
            (xv, i) => Math.abs(r.rep.y[i]) <= 3.0 && xv > -1.0,
          )
        : [],
    );
    earlyXs.sort((a, b) => a - b);
    const bagCenterX = earlyXs.length
      ? earlyXs[Math.floor(earlyXs.length / 2)]
      : 0.25;
    const halfW = 0.56;
    const halfH = 0.17;
    ctx.save();
    ctx.fillStyle = "#E2E8F0";
    ctx.strokeStyle = "#94A3B8";
    ctx.lineWidth = 1.1;
    ctx.globalAlpha = 0.92;
    for (const by of [-1.8, -0.6, 0.6, 1.8]) {
      const [x1, y1] = project(bagCenterX - halfW, by + halfH);
      const [x2, y2] = project(bagCenterX + halfW, by - halfH);
      const rw = Math.max(4, x2 - x1);
      const rh = Math.max(3, y2 - y1);
      ctx.beginPath();
      if (typeof ctx.roundRect === "function") {
        ctx.roundRect(x1, y1, rw, rh, 3);
      } else {
        ctx.rect(x1, y1, rw, rh);
      }
      ctx.fill();
      ctx.stroke();
    }
    const [lx, ly] = project(bagCenterX + halfW + 0.35, -1.8);
    ctx.fillStyle = TICK;
    ctx.font = '500 10px Inter, system-ui, sans-serif';
    ctx.textAlign = "left";
    ctx.fillText("4 agility bags", lx, ly + 3);
    ctx.restore();
  }

  replays.forEach((replay, index) => {
    if (!replay) return;
    const { rep, ellipse, tangential, normal } = replay;
    const frame = findFrameAtTime(rep.t, time);
    if (frame < 0) return;
    const interpX = sampleCatmullRom(rep.t, rep.x, time, 0.115, rep.segment);
    const interpY = sampleCatmullRom(rep.t, rep.y, time, 0.115, rep.segment);
    const interpAt = sampleCatmullRom(rep.t, tangential, time, 0.115, rep.segment);
    const interpAn = sampleCatmullRom(rep.t, normal, time, 0.115, rep.segment);
    const live =
      interpX !== null &&
      interpY !== null &&
      interpAt !== null &&
      interpAn !== null;
    const color = runnerColors[index];
    ctx.strokeStyle = color;
    ctx.fillStyle = color;

    if (friction) {
      if (ellipse && ellipse.ry > 0) {
        ctx.globalAlpha = 0.14;
        ctx.beginPath();
        ctx.ellipse(
          ...project(ellipse.cx, ellipse.cy),
          ellipse.rx * scale,
          ellipse.ry * scale,
          -ellipse.angleRad,
          0,
          Math.PI * 2,
        );
        ctx.fill();
        ctx.globalAlpha = 0.55;
        ctx.lineWidth = 1.5;
        ctx.stroke();
      }
      for (let i = 0; i <= frame; i++) {
        ctx.globalAlpha = 0.28 + (0.5 * i) / Math.max(1, frame);
        dot(ctx, project(tangential[i], normal[i]), 2.6);
      }
      ctx.globalAlpha = 1;
      if (!live) return;
      const current = project(interpAt, interpAn);
      if (showVectors) {
        ctx.lineWidth = 2.2;
        arrow(ctx, project(0, 0), current);
      }
      ring(current);
    } else {
      for (let i = 1; i < rep.t.length; i++) {
        ctx.globalAlpha = i <= frame ? 0.45 : 0.22;
        ctx.lineWidth = i <= frame ? 2.2 : 1.4;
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
      if (!live) {
        ctx.globalAlpha = 1;
        return;
      }
      // Smooth 0.5 s fading comet trail along active contiguous segment
      const trailSteps = 16;
      const trailPts: Point[] = [];
      for (let s = 0; s <= trailSteps; s++) {
        const ts = time - 0.5 * (1 - s / trailSteps);
        const sx = sampleCatmullRom(rep.t, rep.x, ts, 0.115, rep.segment);
        const sy = sampleCatmullRom(rep.t, rep.y, ts, 0.115, rep.segment);
        if (sx !== null && sy !== null) trailPts.push(project(sx, sy));
      }
      for (let s = 1; s < trailPts.length; s++) {
        ctx.globalAlpha = 0.15 + 0.85 * (s / trailPts.length);
        ctx.lineWidth = 2.6 + 1.5 * (s / trailPts.length);
        line(ctx, trailPts[s - 1], trailPts[s]);
      }
      ctx.globalAlpha = 1;
      const current = project(interpX, interpY);
      if (showVectors) {
        const eps = 0.025;
        const xPrev =
          sampleCatmullRom(rep.t, rep.x, time - eps, 0.115, rep.segment) ??
          interpX;
        const yPrev =
          sampleCatmullRom(rep.t, rep.y, time - eps, 0.115, rep.segment) ??
          interpY;
        const xNext =
          sampleCatmullRom(rep.t, rep.x, time + eps, 0.115, rep.segment) ??
          interpX;
        const yNext =
          sampleCatmullRom(rep.t, rep.y, time + eps, 0.115, rep.segment) ??
          interpY;
        const dx = xNext - xPrev;
        const dy = yNext - yPrev;
        const len = Math.hypot(dx, dy);
        if (len > 1e-5) {
          // Tangential acceleration vector (a_t) in amber
          const tang =
            Math.sign(interpAt) * Math.min(1.8, Math.abs(interpAt) * 0.42);
          if (Math.abs(tang) > 0.18) {
            ctx.strokeStyle = AMBER;
            ctx.lineWidth = 2.0;
            arrow(
              ctx,
              current,
              project(interpX + (dx * tang) / len, interpY + (dy * tang) / len),
            );
          }
          // Normal turning-acceleration vector (a_n) in player color
          const turn =
            Math.sign(interpAn) * Math.min(2.3, Math.abs(interpAn) * 0.58);
          ctx.strokeStyle = color;
          ctx.lineWidth = 2.7;
          arrow(
            ctx,
            current,
            project(interpX - (dy * turn) / len, interpY + (dx * turn) / len),
          );
        }
      }
      ctx.strokeStyle = color;
      ring(current);
    }
    ctx.globalAlpha = 1;
  });
  ctx.restore();
}
