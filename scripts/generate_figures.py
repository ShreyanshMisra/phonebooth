"""Render publication figures (2 GIFs + 6 PNGs + 16:9 cover card) and Markdown tables."""

import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, FancyBboxPatch, Rectangle
from matplotlib.text import Text
from matplotlib.ticker import NullFormatter, PercentFormatter
from phonebooth.style import MONO, apply_academic_style
from scipy.interpolate import PchipInterpolator

ROOT = Path("artifacts")
OUT = ROOT / "figures"
TAB = ROOT / "tables"
NAMES = [
    "",
    "hero_phonebooth",
    "opt_out_cliff",
    "nfl_trench_duel",
    "transfer_and_pocket_depth",
    "drills_and_benchmark",
    "survival_race",
    "scouting_quadrant",
]
WHITE = "#FFFFFF"
BLUE = "#16425B"
RUST = "#B83227"
GOLD = "#B45309"
INK = "#111827"
GRAY = "#374151"
TICK = "#4B5563"
SPINE = "#CBD5E1"
GRID = "#E5E7EB"
NEUTRAL = "#64748B"

_AVAILABLE_FONTS = {f.name for f in font_manager.fontManager.ttflist}
_PREFERRED_SANS = [
    "Inter",
    "Helvetica Neue",
    "IBM Plex Sans",
    "DejaVu Sans",
    "Liberation Sans",
]
SANS = [f for f in _PREFERRED_SANS if f in _AVAILABLE_FONTS] or ["DejaVu Sans"]
W = 10.5
REPORT = {}


def apply_editorial_style():
    """Apply pure-white, crisp sans-serif Kaggle-native figure styling."""
    apply_academic_style()
    matplotlib.rcParams.update(
        {
            "figure.facecolor": WHITE,
            "axes.facecolor": WHITE,
            "savefig.facecolor": WHITE,
            "axes.edgecolor": SPINE,
            "grid.color": GRID,
            "text.color": INK,
            "axes.labelcolor": GRAY,
            "xtick.color": TICK,
            "ytick.color": TICK,
            "font.family": "sans-serif",
            "font.sans-serif": SANS,
            "font.serif": SANS,
            "font.monospace": MONO,
        }
    )


def label(
    fig,
    x,
    y,
    s,
    size=12,
    c=INK,
    bold=False,
    mono=False,
    ha="left",
    weight=None,
    *,
    fontsize=None,
):
    fw = weight if weight is not None else ("bold" if bold else "normal")
    return fig.text(
        x,
        y,
        s,
        ha=ha,
        va="center",
        fontsize=size * 0.8 if fontsize is None else fontsize,
        color=c,
        fontweight=fw,
        fontfamily=MONO if mono else SANS,
    )


def page(title, subtitle, h=7.6, *, title_size=21, subtitle_size=11.6):
    fig = plt.figure(figsize=(W, h * 0.86), facecolor=WHITE)
    label(fig, 0.035, 0.923, title, title_size, INK, weight=700)
    label(fig, 0.035, 0.847, subtitle, subtitle_size, GRAY, weight=400)
    fig.add_artist(
        Line2D(
            [0.035, 0.965],
            [0.79, 0.79],
            transform=fig.transFigure,
            color=SPINE,
            lw=0.9,
        )
    )
    return fig


def panel(fig, x, title):
    label(fig, x, 0.735, title, 13.6, BLUE, weight=600)


def axes(f, box, lim, ylim, grid="x"):
    a = f.add_axes(box, facecolor=WHITE)
    a.set(xlim=lim, ylim=ylim, yticks=[])
    a.spines["left"].set_visible(False)
    a.spines["bottom"].set_color(SPINE)
    a.grid(False)
    if grid:
        a.grid(axis=grid, color=GRID, lw=0.7)
    a.tick_params(labelsize=8, length=0, pad=6, colors=TICK)
    return a


def verify(f, i, markers=None, ignore_marker_text=None):
    from matplotlib.transforms import Bbox

    f.canvas.draw()
    rend = f.canvas.get_renderer()
    items = []
    for text in f.findobj(Text):
        if not text.get_visible() or not text.get_text().strip():
            continue
        b = Text.get_window_extent(text, rend)
        if b.width <= 0 or b.height <= 0:
            continue
        if b.x0 < 0 or b.y0 < 0 or b.x1 > f.bbox.width or b.y1 > f.bbox.height:
            raise ValueError((i, "outside", text.get_text(), b))
        for t, q, _ in items:
            if b.overlaps(q):
                raise ValueError((i, "overlap", text.get_text(), t, b, q))
        items.append((text.get_text(), b, text))
    for title, box, _ in items:
        for ax in f.axes:
            for spine in ax.spines.values():
                if spine.get_visible() and spine.get_window_extent(rend).overlaps(box):
                    raise ValueError((i, "border", title))
    marker_hits = 0
    if markers:
        skip = ignore_marker_text or set()
        for mname, artist in markers:
            if not artist.get_visible():
                continue
            alpha = artist.get_alpha()
            if alpha is not None and alpha <= 0.01:
                continue
            xdata, ydata = artist.get_data()
            if len(xdata) == 0 or len(ydata) == 0:
                continue
            ax = artist.axes
            rad_px = artist.get_markersize() * f.dpi / 144.0
            for xm, ym in zip(xdata, ydata, strict=True):
                if not (np.isfinite(xm) and np.isfinite(ym)):
                    continue
                px, py = ax.transData.transform((float(xm), float(ym)))
                mbox = Bbox.from_extents(
                    px - rad_px, py - rad_px, px + rad_px, py + rad_px
                )
                for title, box, tobj in items:
                    if tobj.axes is not ax:
                        continue
                    if (mname, tobj) in skip:
                        continue
                    if mbox.overlaps(box):
                        marker_hits += 1
                        raise ValueError(
                            (i, "marker_overlap", mname, title, mbox, box)
                        )
    prev = REPORT.get(str(i), {})
    REPORT[str(i)] = {
        "labels_checked": max(len(items), prev.get("labels_checked", 0)),
        "frames_checked": prev.get("frames_checked", 0) + 1,
        "overlaps": 0,
        "marker_overlaps": marker_hits,
        "outside": 0,
        "border": 0,
    }


def save(f, i, stem=None):
    verify(f, i)
    fname = stem if stem is not None else f"fig{i}_{NAMES[i]}"
    f.savefig(OUT / f"{fname}.png", dpi=180, facecolor=WHITE)
    plt.close(f)


def track(b, p, drill):
    return next(
        t
        for t in b["drill_trajectories"]
        if t["nfl_id"] == p["nfl_id"] and t["drill_name"].startswith(drill)
    )


def coords(t):
    x, y = np.array(t["x"]), np.array(t["y"])
    return (y, -x) if t["drill_name"].startswith("FOUR") else (-x, -y)


def outcome(p, decimals=1):
    n = p["clean_interior_snaps"]
    return (
        f"{p['clean_interior_blk_pressures']}/{n} ({p['realized_blk_pr']:.{decimals}%})"
        if n
        else "N/A (0 opps)"
    )


def split_line(x, y, t):
    gaps = np.where(np.diff(t) > 0.11)[0] + 1
    return np.insert(x, gaps, np.nan), np.insert(y, gaps, np.nan)


class ContiguousSpline:
    """Visual-only PCHIP cubic interpolator strictly within contiguous 10 Hz segments."""

    def __init__(self, t, max_gap=0.115, **series):
        self.t = np.asarray(t, dtype=float)
        self.keys = list(series)
        self.series = {k: np.asarray(v, dtype=float) for k, v in series.items()}
        self.segments = []
        if not len(self.t):
            return
        cuts = np.where(np.diff(self.t) > max_gap)[0] + 1
        starts = np.concatenate([[0], cuts])
        ends = np.concatenate([cuts, [len(self.t)]])
        for s0, s1 in zip(starts, ends, strict=True):
            ts = self.t[s0:s1]
            interps = {}
            for k, arr in self.series.items():
                vals = arr[s0:s1]
                interps[k] = (
                    PchipInterpolator(ts, vals) if len(ts) >= 2 else float(vals[0])
                )
            self.segments.append((float(ts[0]), float(ts[-1]), s0, s1, interps))

    def eval(self, tm):
        for t0, t1, s0, s1, interps in self.segments:
            if t0 - 1e-6 <= tm <= t1 + 1e-6:
                tc = float(np.clip(tm, t0, t1))
                out = {}
                for k, fn in interps.items():
                    out[k] = float(fn(tc)) if callable(fn) else fn
                return True, out, (t0, t1, s0, s1, interps)
        return False, None, None

    def trail(self, tm, x_key="x", y_key="y", window=0.5, n_pts=20):
        live, _, seg = self.eval(tm)
        if not live or seg is None:
            return np.array([]), np.array([])
        t0, t1, _, _, interps = seg
        t_hi = min(tm, t1)
        t_lo = max(t0, t_hi - window)
        if t_hi - t_lo < 1e-4 or not callable(interps[x_key]):
            return np.array([]), np.array([])
        grid = np.linspace(t_lo, t_hi, n_pts)
        return np.asarray(interps[x_key](grid), dtype=float), np.asarray(
            interps[y_key](grid), dtype=float
        )

    def prefix(self, tm, x_key="x", y_key="y", step=0.04):
        xs_all, ys_all = [], []
        for t0, t1, _, _, interps in self.segments:
            if tm < t0 - 1e-6:
                break
            if xs_all:
                xs_all.append(np.nan)
                ys_all.append(np.nan)
            t_hi = min(tm, t1)
            if t_hi - t0 < 1e-4 or not callable(interps[x_key]):
                v_x = interps[x_key](t0) if callable(interps[x_key]) else interps[x_key]
                v_y = interps[y_key](t0) if callable(interps[y_key]) else interps[y_key]
                xs_all.append(float(v_x))
                ys_all.append(float(v_y))
            else:
                n_s = max(2, int(np.ceil((t_hi - t0) / step)) + 1)
                grid = np.linspace(t0, t_hi, n_s)
                xs_all.extend(np.asarray(interps[x_key](grid), dtype=float).tolist())
                ys_all.extend(np.asarray(interps[y_key](grid), dtype=float).tolist())
        return np.asarray(xs_all, dtype=float), np.asarray(ys_all, dtype=float)


def set_comet(lc, x_pts, y_pts, color_hex, alpha_lo=0.14, alpha_hi=0.96):
    if len(x_pts) < 2:
        lc.set_segments([])
        return
    pts = np.column_stack([x_pts, y_pts]).reshape(-1, 1, 2)
    segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
    r, g, b, _ = to_rgba(color_hex)
    alphas = np.linspace(alpha_lo, alpha_hi, len(segs))
    colors = np.column_stack(
        [np.full(len(segs), r), np.full(len(segs), g), np.full(len(segs), b), alphas]
    )
    lc.set_segments(segs)
    lc.set_color(colors)


def encode_gif_ffmpeg(frame_dir, out_path, fps=25, max_bytes=4_500_000):
    palette = frame_dir / "palette.png"
    pattern = str(frame_dir / "f_%04d.png")
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-framerate",
            str(fps),
            "-i",
            pattern,
            "-vf",
            "palettegen=stats_mode=diff",
            str(palette),
        ],
        check=True,
    )
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-framerate",
            str(fps),
            "-i",
            pattern,
            "-i",
            str(palette),
            "-lavfi",
            "paletteuse=dither=bayer:bayer_scale=3",
            str(out_path),
        ],
        check=True,
    )
    size = out_path.stat().st_size
    assert size <= max_bytes, f"{out_path.name} is {size:,} bytes (> {max_bytes:,})"
    return size


def hero(b, people):
    pair = [people[n] for n in ["Byron Murphy II", "Darius Robinson"]]
    tracks = [track(b, p, "FOUR") for p in pair]
    peaks = [
        next(
            r
            for r in b["movement"]["events"]
            if r["nfl_id"] == p["nfl_id"] and r["drill"].startswith("FOUR")
        )
        for p in pair
    ]
    m_mph = peaks[0]["peak_speed"] * 2.23694
    m_rad_ft = (1.0 / peaks[0]["curvature"]) * 3.28084
    r_mph = peaks[1]["peak_speed"] * 2.23694
    r_rad_ft = (1.0 / peaks[1]["curvature"]) * 3.28084
    limit = 10.2
    f = page(
        "Two first-round picks in the Four-Bag Agility Drill",
        f"At peak turn, Murphy carried {m_mph:.1f} mph ({m_rad_ft:.1f} ft radius) while Robinson slowed to {r_mph:.1f} mph ({r_rad_ft:.1f} ft radius). Dashed lines mark p95.",
        8,
    )
    box2_x, box2_w = 0.212, 0.252
    box3_x, box3_w = 0.502, 0.268
    box4_x, box4_w = 0.818, 0.146
    for x, title in [
        (0.032, "Prospect"),
        (box2_x, "Four-Bag path (yd)"),
        (box3_x, "Turning magnitude (m/s²)"),
        (box4_x, "Acceleration (m/s²)"),
    ]:
        label(f, x, 0.739, title, 12, BLUE, weight=600)
    states = []
    anim_markers = []
    for p, tr, c, y in zip(pair, tracks, [BLUE, RUST], [0.452, 0.148], strict=True):
        is_murphy = p == pair[0]
        label(f, 0.032, y + 0.194, p["display_name"], 14.5, c, weight=700)
        label(
            f,
            0.032,
            y + 0.143,
            f"{p['weight']:.0f} lb · Pick {p['draft_overall_pick']:.0f}",
            10.2,
            GRAY,
        )
        label(f, 0.032, y + 0.072, "Four-Bag p95", 9.0, GRAY)
        label(
            f,
            0.032,
            y + 0.030,
            f"{p['fb_p95_an_mps2']:.2f} m/s²",
            13.2,
            c,
            weight=700,
        )
        x, z = coords(tr)
        t = np.array(tr["t"], dtype=float)
        at, an = np.array(tr["a_t"]) * 0.9144, np.array(tr["a_n"]) * 0.9144
        stop = int(np.argmax(z)) + 3
        stop_t = float(t[min(stop - 1, len(t) - 1)])
        sp_path = ContiguousSpline(t[:stop], x=x[:stop], z=z[:stop], an=an[:stop])
        sp_full = ContiguousSpline(t, at=at, an=an)

        a = axes(f, [box2_x, y, box2_w, 0.218], [-3.2, 4.7], [-2.05, 4.15])
        a.set_aspect("equal")
        a.spines["left"].set_visible(True)
        a.spines["left"].set_color(SPINE)
        a.set_xticks([-2, 0, 2, 4])
        a.set_yticks([0, 2, 4])
        a.set_yticklabels(["0", "2", "4 yd"])
        a.tick_params(labelsize=7.4, length=2, pad=3, colors=TICK)
        a.axhline(0, color=GRID, ls="--", lw=0.8, zorder=0)

        bag_mask = (np.arange(len(t)) < stop) & (z < 1.0)
        bag_z_center = float(np.median(z[bag_mask])) if bag_mask.any() else -0.3
        for bx in (-1.8, -0.6, 0.6, 1.8):
            a.add_patch(
                FancyBboxPatch(
                    (bx - 0.17, bag_z_center - 0.56),
                    0.34,
                    1.12,
                    boxstyle="round,pad=0.04,rounding_size=0.10",
                    fc="#E2E8F0",
                    ec="#94A3B8",
                    lw=0.85,
                    alpha=0.92,
                    zorder=1,
                )
            )

        if is_murphy:
            a.text(
                0.0,
                -1.95,
                "4 agility bags",
                fontsize=7.0,
                color=GRAY,
                va="bottom",
                ha="center",
                bbox={"boxstyle": "round,pad=0.10", "fc": WHITE, "ec": "none", "alpha": 0.94},
                zorder=2,
            )
            a.annotate(
                "Exit turn (7.5–7.8 s)",
                xy=(2.75, 2.95),
                xytext=(-0.45, 3.65),
                fontsize=7.1,
                color=GOLD,
                fontweight="bold",
                ha="center",
                va="center",
                bbox={"boxstyle": "round,pad=0.14", "fc": WHITE, "ec": "none", "alpha": 0.95},
                arrowprops={"arrowstyle": "-|>", "color": GOLD, "lw": 0.95, "shrinkA": 2, "shrinkB": 5},
                zorder=4,
            )
        a.plot(
            x[:stop],
            z[:stop],
            color="#94A3B8",
            ls=(0, (0.6, 1.5)),
            lw=1.5,
            dash_capstyle="round",
            zorder=2,
        )
        (line,) = a.plot([], [], lw=1.7, c=c, alpha=0.38, solid_capstyle="round", zorder=3)
        comet = LineCollection([], linewidths=3.1, capstyle="round", zorder=4)
        a.add_collection(comet)
        (glow,) = a.plot([], [], "o", ms=17, mfc="none", mec=GOLD, mew=2.4, alpha=0.0, zorder=5)
        (dot,) = a.plot([], [], "o", ms=7.2, mec=c, mew=2, mfc=WHITE, zorder=6)
        vector = a.annotate(
            "",
            xy=(0, 0),
            xytext=(0, 0),
            arrowprops={
                "arrowstyle": "-|>",
                "color": c,
                "lw": 2.1,
                "shrinkA": 0,
                "shrinkB": 0,
            },
            zorder=5,
        )
        anim_markers.extend(
            [
                (f"{p['display_name']}_dot", dot),
                (f"{p['display_name']}_glow", glow),
            ]
        )

        s = axes(f, [box3_x, y, box3_w, 0.214], [0, 10.3], [0, 6.6])
        s.set(
            xticks=[0, 2, 4, 6, 8, 10],
            xticklabels=["0", "2", "4", "6", "8", "10 s"],
            yticks=[0, 2, 4, 6],
        )
        if is_murphy:
            window = t[abs(an) >= tr["p95_an"]]
            a.scatter(
                x[abs(an) >= tr["p95_an"]],
                z[abs(an) >= tr["p95_an"]],
                color=GOLD,
                s=34,
                zorder=3,
            )
            s.axvspan(window.min(), window.max(), color=GOLD, alpha=0.22, zorder=0)
            band_mid_x = box3_x + box3_w * (
                0.5 * (float(window.min()) + float(window.max())) / 10.3
            )
            label(
                f,
                band_mid_x,
                y + 0.236,
                f"{window.min():.1f}–{window.max():.1f} s",
                9.5,
                GOLD,
                bold=True,
                ha="center",
            )
        s.plot(*split_line(t, abs(an), t), color=c, lw=1.5, alpha=0.78)
        s.scatter(t, abs(an), s=5, c=c)
        s.axhline(tr["p95_an"], ls="--", c=c)
        pointer = s.axvline(0, color=NEUTRAL, lw=1)
        (tip,) = s.plot([], [], "o", ms=8, c=c, mec=WHITE, zorder=6)
        anim_markers.append((f"{p['display_name']}_tip", tip))

        r = axes(f, [box4_x, y, box4_w, 0.214], [-limit, limit], [-limit, limit], None)
        r.set_aspect("equal")
        r.set(xticks=[-10, 0, 10], yticks=[-10, 0, 10])
        r.axvline(0, c=GRID)
        r.axhline(0, c=GRID)
        r.set_ylabel("Turning ($a_n$)", fontsize=7.6, color=GRAY, labelpad=2)
        for radius, tag, tx, ty in [
            (4.905, "0.5g", 3.9, 3.9),
            (9.81, "1.0g", 7.4, 7.4),
        ]:
            r.add_patch(
                plt.Circle((0, 0), radius, fill=False, ls="--", lw=0.9, color=SPINE)
            )
            if is_murphy:
                r.text(
                    tx,
                    ty,
                    tag,
                    fontsize=6.6,
                    color=GRAY,
                    ha="center",
                    va="center",
                    bbox={"boxstyle": "round,pad=0.1", "fc": WHITE, "ec": "none", "alpha": 0.9},
                )
        vals, vec = np.linalg.eigh(np.cov([at, an]))
        r.add_patch(
            Ellipse(
                (at.mean(), an.mean()),
                *2 * np.sqrt(vals),
                angle=np.degrees(np.arctan2(*vec[::-1, 0])),
                fc=c,
                alpha=0.20,
            )
        )
        r.scatter(at, an, c=c, s=6, alpha=0.45)
        (md,) = r.plot([], [], "o", ms=9, c=c, mec=WHITE, zorder=6)
        readout = label(f, box3_x, y + 0.236, "", 9.6, c, mono=True, ha="left")
        states.append(
            (
                is_murphy,
                t,
                sp_path,
                sp_full,
                c,
                line,
                comet,
                glow,
                dot,
                pointer,
                tip,
                md,
                readout,
                stop_t,
                vector,
            )
        )

    label(f, box2_x, 0.701, "Arrow = turning accel ($a_n$)", fontsize=8.8, c=GRAY)
    label(f, box4_x + 0.002, 0.701, "← Braking", fontsize=7.8, c=GRAY, ha="left")
    label(f, box4_x + box4_w - 0.002, 0.701, "Bursting →", fontsize=7.8, c=GRAY, ha="right")
    label(
        f,
        0.032,
        0.058,
        "Gaps mark near-zero speed pauses (< 1.5 yd/s) between bag hops. 10 Hz interpolated to 25 fps; metrics on raw 10 Hz frames.",
        7.8,
        GRAY,
    )
    clock = label(f, 0.963, 0.058, "t = 00.0 s", 10.5, BLUE, True, True, ha="right")

    t_max = float(max(tr["t"][-1] for tr in tracks))
    timeline = np.concatenate(
        [
            np.zeros(12),
            np.linspace(0.0, 7.4, 96, endpoint=False),
            np.linspace(7.4, 7.9, 16, endpoint=False),
            np.linspace(7.9, t_max, 22, endpoint=True),
            np.full(44, t_max),
        ]
    )
    check_indices = {0, 38, 70, 96, 110, 116, 121, 132, len(timeline) - 1}
    REPORT.pop("1", None)

    with tempfile.TemporaryDirectory() as tmp:
        fdir = Path(tmp)
        for idx, tm in enumerate(timeline):
            tm = float(tm)
            clock.set_text(f"t = {tm:04.1f} s")
            for (
                is_murphy,
                t_raw,
                sp_path,
                sp_full,
                c,
                line,
                comet,
                glow,
                dot,
                pointer,
                tip,
                md,
                readout,
                stop_t,
                vector,
            ) in states:
                live_full, vals_full, _ = sp_full.eval(tm)
                readout.set_color(c if live_full else GRAY)
                readout.set_text(
                    f"Live {abs(vals_full['an']):.2f} m/s²"
                    if live_full
                    else "End"
                    if tm >= t_raw[-1] - 1e-4
                    else "Gap"
                )
                px_line, pz_line = sp_path.prefix(min(tm, stop_t), "x", "z")
                line.set_data(px_line, pz_line)

                live_path, vals_path, seg_path = sp_path.eval(tm)
                if live_path and tm <= stop_t + 1e-5:
                    cx, cz = sp_path.trail(tm, "x", "z", window=0.55, n_pts=18)
                    set_comet(comet, cx, cz, c)
                    xk, zk, ank = vals_path["x"], vals_path["z"], vals_path["an"]
                    t0, t1, _, _, interps = seg_path
                    if callable(interps["x"]):
                        dx = float(interps["x"].derivative()(np.clip(tm, t0, t1)))
                        dz = float(interps["z"].derivative()(np.clip(tm, t0, t1)))
                    else:
                        dx, dz = 0.0, 0.0
                    length = np.hypot(dx, dz)
                    vector.set_visible(length > 1e-4)
                    if length > 1e-4:
                        direction = np.sign(ank) * np.array([-dz, dx]) / length
                        origin = np.array([xk, zk])
                        reach = min(1.85, 0.32 * abs(ank))
                        bounds = (vector.axes.get_xlim(), vector.axes.get_ylim())
                        for pos, component, (lo, hi) in zip(
                            origin, direction, bounds, strict=True
                        ):
                            if component:
                                edge = hi - 0.22 if component > 0 else lo + 0.22
                                reach = min(reach, (edge - pos) / component)
                        vector.set_position(origin)
                        vector.xy = origin + direction * max(0.0, reach)
                    dot.set_data([xk], [zk])
                    dot.set_visible(True)
                    if is_murphy and 7.42 <= tm <= 7.88:
                        pulse = 1.0 - abs(tm - 7.65) / 0.25
                        glow.set_data([xk], [zk])
                        glow.set_markersize(14 + 7 * max(0.0, pulse))
                        glow.set_alpha(0.35 + 0.55 * max(0.0, pulse))
                        glow.set_visible(True)
                    else:
                        glow.set_visible(False)
                else:
                    set_comet(comet, [], [], c)
                    vector.set_visible(False)
                    dot.set_visible(False)
                    glow.set_visible(False)
                pointer.set_xdata([tm, tm])
                if live_full:
                    tip.set_data([tm], [abs(vals_full["an"])])
                    tip.set_visible(True)
                    md.set_data([vals_full["at"]], [vals_full["an"]])
                    md.set_visible(True)
                else:
                    tip.set_visible(False)
                    md.set_visible(False)
            if idx in check_indices:
                verify(f, 1, markers=anim_markers)
            f.savefig(fdir / f"f_{idx:04d}.png", dpi=135, facecolor=WHITE)
        path = OUT / "fig1_hero_phonebooth.gif"
        size = encode_gif_ffmpeg(fdir, path, fps=25, max_bytes=3_500_000)
        print(
            f"Fig 1 GIF: 25 fps, {len(timeline)} frames, {len(timeline) / 25:.2f} s, {size / 1e6:.2f} MB (ffmpeg two-pass)"
        )
    plt.close(f)


def availability(b, people):
    rates = b["agility"]
    yrs = sorted(set(rates) - {"pooled"})
    last = rates[yrs[-1]]["rates"]
    f = page(
        "Timed agility tests went missing. Mandatory drill tracking did not.",
        f"In 2025, {last['either']:.1%} missed a timed agility test and {last['both']:.1%} missed both. Every tackle ran tracked positional drills.",
    )
    panel(f, 0.035, "A    Timed-agility opt-out rate")
    panel(f, 0.445, "B    Phone-booth physics on two mandatory drills")

    a = axes(f, [0.088, 0.215, 0.246, 0.455], [-0.14, 2.95], [0, 1], "y")
    a.tick_params(axis="x", pad=10, colors=TICK)
    a.set(
        xticks=range(3),
        xticklabels=[f"{y}\n(n={rates[y]['n']})" for y in yrs],
        yticks=np.arange(6) / 5,
    )
    a.yaxis.set_major_formatter(PercentFormatter(1, 0))
    a.set_ylabel("Share of Combine DTs skipping drill", fontsize=8.5, color=GRAY, labelpad=4)
    for key, title, c, m, dy in [
        ("three", "3-cone", RUST, "o", 0.045),
        ("shuttle", "Shuttle", GOLD, "s", -0.045),
        ("bc", "Body Ctrl", "#1D4ED8", "o", 0.105),
        ("fb", "Four-Bag", BLUE, "^", 0.025),
    ]:
        values = [rates[y]["rates"][key] for y in yrs]
        a.plot(
            range(3),
            values,
            marker=m,
            color=c,
            lw=2.2,
            ls="--" if key == "bc" else "-",
            clip_on=False,
            ms=8.6 if key == "bc" else 6.8,
            mfc=WHITE if key == "bc" else c,
            zorder=4 if key == "fb" else 3,
        )
        if key == "bc":
            a.plot(
                [2.04, 2.09],
                [values[-1] + 0.015, values[-1] + dy],
                color=c,
                lw=0.85,
                zorder=2,
            )
        a.text(
            2.11,
            values[-1] + dy,
            f"{title} {values[-1]:.0%}" if key in ("three", "shuttle", "fb") else f"{title} {values[-1]:.1%}",
            c=c,
            va="center",
            fontsize=7.8,
            fontweight="bold",
        )
    label(
        f,
        0.042,
        0.105,
        "0% missed Four-Bag or Body Control in 2023–24.",
        9.4,
        GRAY,
    )

    f.add_artist(
        Line2D(
            [0.422, 0.422],
            [0.10, 0.75],
            transform=f.transFigure,
            color=SPINE,
            lw=0.9,
            ls=":",
        )
    )

    murphy = people["Byron Murphy II"]
    events_m = {
        r["drill"]: r
        for r in b["movement"]["events"]
        if r["nfl_id"] == murphy["nfl_id"]
    }
    for key, drill_id, title, bot in [
        ("FOUR", "FOUR_BAG_AGILITY_DRILL", "Four-Bag Agility", 0.455),
        ("BODY", "BODY_CONTROL_DRILL", "Body Control Drill", 0.165),
    ]:
        t = track(b, murphy, key)
        x, y = coords(t)
        q = f.add_axes([0.440, bot, 0.235, 0.242], facecolor=WHITE)
        q.axis("off")
        q.set_aspect("equal")

        if key == "FOUR":
            bag_mask = y < 1.0
            bag_z = float(np.median(y[bag_mask])) if bag_mask.any() else -0.45
            for bx in (-1.8, -0.6, 0.6, 1.8):
                q.add_patch(
                    FancyBboxPatch(
                        (bx - 0.17, bag_z - 0.52),
                        0.34,
                        1.04,
                        boxstyle="round,pad=0.04,rounding_size=0.08",
                        fc="#E2E8F0",
                        ec="#94A3B8",
                        lw=0.8,
                        alpha=0.92,
                        zorder=1,
                    )
                )
        else:
            for cx, cy in ((6.65, -0.45), (1.95, -3.80), (18.20, -5.85)):
                q.plot(
                    cx,
                    cy,
                    marker="^",
                    mfc="#FEF3C7",
                    mec=GOLD,
                    mew=1.0,
                    ms=7.0,
                    zorder=1,
                )

        q.plot(*split_line(x, y, t["t"]), c=BLUE, lw=2.1, zorder=3)
        q.scatter(x, y, c=BLUE, s=8, zorder=3)
        q.plot(x[0], y[0], "o", mfc=WHITE, mec=BLUE, mew=1.8, ms=8.5, zorder=5)
        q.plot(x[-1], y[-1], "s", c=BLUE, ms=6.0, zorder=5)
        j = int(np.argmax(np.abs(np.array(t["a_n"]))))
        j0, j1 = max(0, j - 1), min(len(x) - 1, j + 1)
        v = np.array([x[j1] - x[j0], y[j1] - y[j0]])
        v /= np.linalg.norm(v)
        normal = np.array([-v[1], v[0]]) * np.sign(t["a_n"][j])
        origin = np.array([x[j], y[j]])
        for vec, c in [
            (normal * 3.4, RUST),
            (v * 3.8, BLUE),
            (-v * 3.1, GOLD),
        ]:
            q.annotate(
                "",
                xy=origin + vec,
                xytext=origin,
                arrowprops={"arrowstyle": "-|>", "lw": 2.4, "color": c},
                annotation_clip=False,
            )
        q.set_xlim(min(min(x) - 1.0, origin[0] - 4.0), max(max(x) + 1.0, origin[0] + 4.0))
        q.set_ylim(min(min(y) - 1.2, origin[1] - 4.0), max(max(y) + 1.2, origin[1] + 4.0))

        ev = events_m[drill_id]
        label(f, 0.692, bot + 0.215, title, 12.6, INK, weight=600)
        if key == "FOUR":
            label(f, 0.692, bot + 0.165, "v    Direction of travel", 10.6, BLUE, True)
            label(f, 0.692, bot + 0.125, "$a_t$   Brake / burst along path", 10.6, GOLD, True)
            label(f, 0.692, bot + 0.085, "$a_n$   Redirect across path", 10.6, RUST, True)
            label(
                f,
                0.692,
                bot + 0.038,
                f"Murphy peak: {ev['peak_speed'] * 2.236936:.1f} mph, {3.28084 / ev['curvature']:.1f} ft radius → {ev['peak']:.2f} m/s²",
                9.0,
                GRAY,
            )
            label(
                f,
                0.692,
                bot + 0.004,
                f"Rep p95 = {ev['p95']:.2f} m/s²",
                9.0,
                BLUE,
                True,
            )
            f.legend(
                handles=[
                    Line2D([0], [0], marker="o", color="none", mfc=WHITE, mec=BLUE, mew=1.5, ms=5.8, label="start"),
                    Line2D([0], [0], marker="s", color="none", mfc=BLUE, mec=BLUE, ms=5.0, label="finish"),
                ],
                loc="center left",
                bbox_to_anchor=(0.820, bot + 0.004),
                ncol=2,
                frameon=False,
                handletextpad=0.25,
                columnspacing=0.8,
                prop={"family": SANS, "size": 7.2},
                labelcolor=GRAY,
            )
        else:
            label(
                f,
                0.692,
                bot + 0.172,
                f"Murphy peak: {ev['peak_speed'] * 2.236936:.1f} mph, {3.28084 / ev['curvature']:.1f} ft radius → {ev['peak']:.2f} m/s²",
                9.0,
                GRAY,
            )
            label(
                f,
                0.692,
                bot + 0.138,
                f"Rep p95 = {ev['p95']:.2f} m/s²  (two-drill mean {murphy['pb_phys_an_mps2']:.2f} m/s²)",
                9.0,
                BLUE,
                True,
            )
            label(
                f,
                0.695,
                0.068,
                "Turning acceleration = Speed² ÷ Turn radius",
                8.6,
                GRAY,
            )
    save(f, 2)


def models(b):
    """Figure 5 (STATIC): Drill Correlations & Pre-Draft Heavy-DL Log-Score Skill."""
    high = b["benchmarks"]["100"]
    low = b["benchmarks"]["20"]
    f = page(
        "Body Control and Four-Bag lead all Combine drills and fill the opt-out gap",
        "Partial correlations adjust for six controls. Model panel evaluates out-of-class log-score gain (millinats per snap) using pre-draft DL ≥ 280 lb peers.",
    )
    panel(f, 0.035, "A    Six drills vs. interior pressure rate")
    panel(f, 0.468, "B    Out-of-class predictive gain (+ pre-draft PBS)")
    lookup = {
        "BODY_CONTROL_DRILL": "Body Control Drill",
        "FOUR_BAG_AGILITY_DRILL": "Four-Bag Agility",
        "RUN_AND_CLUB_DRILL": "Run & Club",
        "PASS_RUSH_DRILL": "Pass Rush",
        "FRONT_START_WAVE_DRILL_AND_LATERAL_REACTION": "Front-Start Wave",
        "RUN_THE_HOOP_DRILL": "Run the Hoop",
    }
    assert set(lookup) == set(high["drills"])
    a = axes(f, [0.210, 0.255, 0.145, 0.375], [-0.08, 0.72], [-0.55, 5.55])
    a.set_xticks([0, 0.2, 0.4, 0.6])
    a.set_xlabel(
        "Partial Spearman ρ (adjusted for 6 controls)",
        fontsize=8.0,
        color=GRAY,
        labelpad=6,
        fontfamily=SANS,
    )
    chosen = [v["selected"] for v in high["nested"]["folds"].values()]
    ranking = sorted(lookup, key=lambda x: -high["drills"][x]["rate"]["rho"])
    recovered = sum(set(pair) == set(ranking[:2]) for pair in chosen)
    for i, key in enumerate(ranking):
        v = high["drills"][key]["rate"]["rho"]
        w = low["drills"][key]["rate"]["rho"]
        c = BLUE if all(key in pair for pair in chosen) else NEUTRAL
        y = 5 - i
        a.plot([w, v], [y, y], lw=2.1, c=c, clip_on=False)
        a.plot(w, y, "o", mfc=WHITE, mec=c, mew=2, ms=8.0, clip_on=False)
        a.plot(v, y, "o", c=c, ms=8.0, clip_on=False)
        a.text(
            -0.13,
            y,
            f"{lookup[key]}  {high['drills'][key]['rate']['n']}/{low['drills'][key]['rate']['n']}",
            ha="right",
            va="center",
            color=BLUE if c == BLUE else GRAY,
            fontsize=9.0,
            fontweight="bold" if c == BLUE else "normal",
        )
        a.text(
            0.76,
            y,
            f"{v:+.2f} {w:+.2f}",
            va="center",
            fontfamily=MONO,
            fontsize=8.8,
            color=BLUE if c == BLUE else GRAY,
        )
    a.plot(
        [-1.08, -1.11, -1.11, -1.08],
        [5.25, 5.25, 3.75, 3.75],
        clip_on=False,
        lw=2.0,
        c=BLUE,
    )
    a.text(
        -1.10,
        5.55,
        "Selected for PBS",
        ha="left",
        va="bottom",
        fontsize=7.6,
        color=BLUE,
        fontweight="bold",
        clip_on=False,
    )
    label(f, 0.052, 0.684, "Drill and n at 100+ / 20+", 9.6, GRAY)
    f.legend(
        handles=[
            Line2D([0], [0], marker="o", color="none", mfc=BLUE, mec=BLUE, ms=5.5, label="100+"),
            Line2D([0], [0], marker="o", color="none", mfc=WHITE, mec=BLUE, mew=1.5, ms=5.5, label="20+"),
        ],
        loc="center left",
        bbox_to_anchor=(0.342, 0.684),
        ncol=2,
        frameon=False,
        handletextpad=0.25,
        columnspacing=0.6,
        prop={"family": SANS, "size": 7.5},
        labelcolor=GRAY,
    )
    label(
        f,
        0.035,
        0.145,
        f"Top two individual drills recovered in {recovered}/{len(chosen)} folds.",
        10.0,
        BLUE,
        True,
    )
    label(
        f,
        0.035,
        0.102,
        f"Best of 15 pairs in {sum(set(z['selected']) == set(ranking[:2]) for z in high['pairs']['folds'].values())}/3 folds. Hoop replaced Four-Bag in 2024.",
        9.0,
        GRAY,
    )

    comp = high["complete"]["traditional"]["metrics"]
    m = high["models"]
    rows = [
        (
            "Traditional Combine (all 24)",
            m["traditional"]["delta_vs_mean"],
            m["traditional_heavy"]["delta_vs_mean"],
        ),
        (
            "Traditional Combine (19 complete)",
            comp["base"]["delta_vs_mean"],
            comp["heavy"]["delta_vs_mean"],
        ),
        (
            "NGS Draft Grades",
            m["ngs"]["delta_vs_mean"],
            m["ngs_heavy"]["delta_vs_mean"],
        ),
        (
            "Draft Pick",
            m["pick"]["delta_vs_mean"],
            m["pick_heavy"]["delta_vs_mean"],
        ),
        (
            "Hierarchical Bayesian (6 controls)",
            m["control_bayes_shrunk"]["delta_vs_mean"],
            m["bayes_heavy_shrunk"]["delta_vs_mean"],
        ),
    ]
    xmin, xmax = -2.2, 3.6
    q = axes(f, [0.648, 0.255, 0.168, 0.375], [xmin, xmax], [-0.55, 4.55])
    q.set_xticks([-2, 0, 2])
    q.set_xlabel("Log-score gain vs. mean (mnat)", fontsize=8.0, color=GRAY, labelpad=6)
    q.axvline(0.0, c=GOLD, lw=1.4, ls="--", zorder=1)
    f.legend(
        handles=[
            Line2D([0], [0], marker="o", color="none", mfc=NEUTRAL, mec=NEUTRAL, ms=6.0, label="Base (no PBS)"),
            Line2D([0], [0], marker="o", color="none", mfc=BLUE, mec=BLUE, ms=6.2, label="+ Pre-Draft PBS (DL ≥ 280 lb)"),
        ],
        loc="center left",
        bbox_to_anchor=(0.464, 0.686),
        ncol=2,
        frameon=False,
        handletextpad=0.3,
        columnspacing=0.9,
        prop={"family": SANS, "size": 7.6},
        labelcolor=INK,
    )
    cols = [
        (0.868, "Base", GRAY),
        (0.922, "+ PBS", BLUE),
        (0.974, "Δ", INK),
    ]
    for x, title, c in cols:
        label(f, x, 0.660, title, 8.8, c, True, ha="right")
    for i, (title, base_v, aug_v) in enumerate(rows):
        y = 4 - i
        h = 0.255 + 0.375 * (y + 0.55) / 5.10
        label(f, 0.468, h, title, fontsize=8.4, c=INK)
        delta_v = aug_v - base_v
        q.plot([base_v, aug_v], [y, y], lw=2.3, color=BLUE if delta_v > 0 else NEUTRAL, alpha=0.72, zorder=2)
        q.plot(base_v, y, "o", ms=6.2, c=NEUTRAL, zorder=3)
        q.plot(aug_v, y, "o", ms=6.8, c=BLUE, mec=WHITE, mew=0.8, zorder=4)
        label(f, cols[0][0], h, f"{base_v:+.2f}", c=GRAY, fontsize=8.4, mono=True, ha="right")
        label(f, cols[1][0], h, f"{aug_v:+.2f}", c=BLUE, fontsize=8.4, mono=True, ha="right")
        label(
            f,
            cols[2][0],
            h,
            f"{delta_v:+.2f}",
            c=BLUE if delta_v > 0 else GRAY,
            bold=delta_v > 0,
            fontsize=8.4,
            mono=True,
            ha="right",
        )
    label(
        f,
        0.468,
        0.145,
        "Amber dashed line = class-mean baseline (0.0 mnat). Higher = better calibrated.",
        8.8,
        GRAY,
    )
    label(
        f,
        0.468,
        0.102,
        "Bayesian model uses dimension-scaled shrinkage (0.35 / √p). Full R²/NLL table in Appendix.",
        8.6,
        GRAY,
    )
    save(f, 5)


def timing(b):
    """Figure 6 (STATIC): Streamlined 4 s Cumulative Incidence & 5-Row Core Cox Forest Plot."""
    s = b["survival"]
    f = page(
        "Higher Phone-Booth Scores translate to earlier interior pressure",
        "Quartiles span 42 observed DT/NTs (7,427 anchored snaps). Pressure wins tied stops; Cox models adjust for six Combine controls and play context.",
    )
    panel(f, 0.035, "A    Cumulative pressure through four seconds")
    panel(f, 0.482, "B    Adjusted Cox hazard ratio per SD of PBS")
    groups = [
        ("top", "Upper quarter", BLUE),
        ("middle", "Middle half", NEUTRAL),
        ("bottom", "Lower quarter", RUST),
    ]
    ymax = max(max(r["high"]) for r in s["curves"].values()) * 1.12
    a = axes(
        f,
        [0.075, 0.215, 0.365, 0.345],
        [0, 4],
        [0, ymax],
        "y",
    )
    a.yaxis.set_major_formatter(PercentFormatter(1, 0))
    a.set_yticks(np.arange(0, ymax, 0.02))
    a.tick_params(axis="x", pad=11, colors=TICK)
    a.set_xticks(range(5), [f"{j} s" for j in range(5)])
    a.axvline(s["throw_mean"], ls=":", lw=2, c=GOLD, zorder=2)
    a.axvline(3, lw=1.1, c="#94A3B8", zorder=2)
    a.text(
        s["throw_mean"] - 0.08,
        ymax * 0.94,
        f"Avg throw ({s['throw_mean']:.2f} s)",
        fontsize=8.0,
        color=GOLD,
        fontweight="bold",
        ha="right",
        va="top",
        bbox={"boxstyle": "round,pad=0.12", "fc": WHITE, "ec": "none", "alpha": 0.94},
        zorder=5,
    )
    a.text(
        3.07,
        ymax * 0.94,
        "3.0 s",
        fontsize=7.8,
        color=GRAY,
        ha="left",
        va="top",
        bbox={"boxstyle": "round,pad=0.10", "fc": WHITE, "ec": "none", "alpha": 0.94},
        zorder=5,
    )
    for j, (tag, title, c) in enumerate(groups):
        v = s["curves"][tag]
        a.step(v["t"], v["cif"], where="post", lw=2.2, c=c)
        a.fill_between(v["t"], v["low"], v["high"], step="post", alpha=0.13, color=c)
        a.plot(3, v["at3"], "o", mec=WHITE, c=c)
        y = 0.675 - 0.042 * j
        txt_c = GRAY if c == NEUTRAL else c
        label(f, 0.040, y, title, 10.4, txt_c, True)
        label(
            f, 0.155, y, f"{v['players']} players / {v['snaps']:,} snaps", 9.8, txt_c
        )
        label(f, 0.440, y, f"{v['at3']:.1%} at 3 s", 10.0, txt_c, True, ha="right")
    label(
        f,
        0.040,
        0.122,
        "Pointwise 95% player-bootstrap bands; vertical markers show mean throw and 3 s.",
        9.0,
        GRAY,
    )

    rows = [
        ("Overall (4 s window)", s["strict"]["all"]),
        ("Tie-break: throw wins", s["sensitivity"]["reverse"]),
        ("4-man pass rush", s["strict"]["four"]),
        ("5+ rushers (blitz)", s["strict"]["blitz"]),
        ("PBS × Blitz interaction", s["strict"]["interaction"]),
    ]
    q = axes(f, [0.665, 0.245, 0.178, 0.385], [0.75, 2.05], [-0.55, 4.55])
    q.set_xscale("log")
    q.set_xticks([0.8, 1.0, 1.25, 1.5, 2.0], ["0.8", "1.0", "1.25", "1.5", "2.0"])
    q.xaxis.set_minor_formatter(NullFormatter())
    q.tick_params(which="minor", length=0)
    q.axvline(1, c=NEUTRAL, ls="--", lw=1.1)
    q.set_xlabel("Hazard ratio (log scale)", fontsize=8.0, color=GRAY, labelpad=6)
    label(f, 0.482, 0.668, "Specification (players / snaps)", 9.2, GRAY)
    label(f, 0.974, 0.668, "HR [95% CI]", 9.2, GRAY, ha="right")
    for j, (title, v) in enumerate(rows):
        y = 0.245 + 0.385 * (4.55 - j) / 5.10
        lo, hi = v["ci95"]
        c = BLUE if lo > 1.0 else NEUTRAL
        txt_c = BLUE if lo > 1.0 else GRAY
        label(f, 0.482, y, title, 9.5, txt_c, True)
        label(
            f,
            0.654,
            y,
            f"{v['players']}/{v['n']:,}",
            8.4,
            GRAY,
            mono=True,
            ha="right",
        )
        q.plot([lo, hi], [4 - j] * 2, c=c, lw=2.3)
        q.plot(v["hr"], 4 - j, "o", c=c, ms=7.2)
        label(
            f,
            0.974,
            y,
            f"{v['hr']:.2f} [{lo:.2f}, {hi:.2f}]",
            8.8,
            txt_c,
            mono=True,
            ha="right",
        )
    label(
        f,
        0.482,
        0.122,
        "Class-by-class rookie sensitivity (2023–25, incl. 2024 peak HR 2.28) in Appendix Fig. A1.",
        8.6,
        GRAY,
    )
    save(f, 6)


def timing_appendix(b):
    """Appendix Figure A1 (STATIC): Full 10-Row Cox Hazard Ratio Sensitivity Forest Plot."""
    s = b["survival"]
    f = page(
        "Technical Appendix A1: Full Cox hazard-ratio sensitivity across classes",
        "Adjusted hazard ratios per SD of PBS across rush counts, tie-breaking rules, rookie classes (2023–25), and leaving out 2024.",
        7.8,
    )
    rows = [
        ("Overall (4 s window)", s["strict"]["all"]),
        ("Tie-break: throw wins", s["sensitivity"]["reverse"]),
        ("4-man pass rush", s["strict"]["four"]),
        ("5+ rushers (blitz)", s["strict"]["blitz"]),
        ("PBS × Blitz interaction", s["strict"]["interaction"]),
        ("Rookies ≥ 40 snaps", s["strict"]["rookie"]),
        *[(f"Rookies {y}", v["strict"]) for y, v in sorted(s["rookie_years"].items())],
        ("Omit 2024 class", s["sensitivity"]["omit2024"]),
    ]
    q = axes(f, [0.335, 0.195, 0.435, 0.515], [0.69, 3.5], [-0.55, 9.55])
    q.set_xscale("log")
    q.set_xticks([0.8, 1.0, 1.5, 2.0, 3.0], ["0.8", "1.0", "1.5", "2.0", "3.0"])
    q.xaxis.set_minor_formatter(NullFormatter())
    q.tick_params(which="minor", length=0)
    q.axvline(1, c=NEUTRAL, ls="--", lw=1.2)
    q.set_xlabel("Adjusted hazard ratio per SD of PBS (log scale)", fontsize=8.5, color=GRAY, labelpad=6)
    label(f, 0.045, 0.742, "Model specification", 10.0, BLUE, weight=600)
    label(f, 0.315, 0.742, "Players / snaps", 9.6, GRAY, ha="right")
    label(f, 0.955, 0.742, "HR [95% CI]", 10.0, BLUE, weight=600, ha="right")
    for j, (title, v) in enumerate(rows):
        y = 0.195 + 0.515 * (9.55 - j) / 10.1
        lo, hi = v["ci95"]
        assert 0.69 <= lo <= hi <= 3.5
        c = RUST if title == "Rookies 2024" else BLUE if lo > 1.0 else NEUTRAL
        txt_c = RUST if title == "Rookies 2024" else BLUE if lo > 1.0 else GRAY
        label(f, 0.045, y, title, 10.0, txt_c, True)
        label(
            f,
            0.315,
            y,
            f"{v['players']}/{v['n']:,}",
            9.2,
            GRAY,
            mono=True,
            ha="right",
        )
        q.plot([lo, hi], [9 - j] * 2, c=c, lw=2.3)
        q.plot(v["hr"], 9 - j, "o", c=c, ms=7.2)
        label(
            f,
            0.955,
            y,
            f"{v['hr']:.2f} [{lo:.2f}, {hi:.2f}]",
            9.6,
            txt_c,
            mono=True,
            ha="right",
        )
    label(
        f,
        0.045,
        0.085,
        "Navy = 95% CI excludes 1.0; slate = crosses 1.0; crimson = 2024 rookie class peak (HR 2.28).",
        9.2,
        GRAY,
    )
    save(f, "A1", stem="figA1_cox_sensitivity")


def quadrant(b, people):
    rows = [p for p in b["players"] if p["clean_interior_snaps"]]
    lo, hi = np.quantile([p["realized_blk_pr"] for p in rows], [1 / 3, 2 / 3])
    f = page(
        "Equal turning-force curves separate interior pass-rush archetypes",
        f"{len(rows)} observed tackles (size = interior snaps). Dashed curves mark equal turning force ($F_n = m \\cdot a_n$).",
        8.3,
    )
    label(f, 0.042, 0.740, "NFL interior pressure rate:", 9.4, INK, True)
    f.legend(
        handles=[
            Line2D([0], [0], marker="o", color="none", mfc=RUST, mec=WHITE, ms=6.8, label=f"Low (≤ {lo:.1%})"),
            Line2D([0], [0], marker="o", color="none", mfc=NEUTRAL, mec=WHITE, ms=6.8, label="Mid"),
            Line2D([0], [0], marker="o", color="none", mfc=BLUE, mec=WHITE, ms=6.8, label=f"High (≥ {hi:.1%})"),
            Line2D([0], [0], marker="o", color="none", mfc="#CBD5E1", mec=INK, mew=1.5, ms=6.8, label="Skipped timed agility"),
        ],
        loc="center left",
        bbox_to_anchor=(0.232, 0.740),
        ncol=4,
        frameon=False,
        handletextpad=0.3,
        columnspacing=0.9,
        prop={"family": SANS, "size": 7.8},
        labelcolor=INK,
    )

    def size(n):
        return 24 + 0.25 * n

    label(f, 0.715, 0.740, "Snaps:", 9.2, GRAY)
    for j, n in enumerate([100, 400, 800]):
        x = 0.778 + j * 0.062
        f.add_artist(
            Line2D(
                [x],
                [0.740],
                marker="o",
                ms=np.sqrt(size(n)),
                color=NEUTRAL,
                transform=f.transFigure,
            )
        )
        label(f, x + 0.015, 0.740, str(n), 9.2, GRAY)

    a = axes(f, [0.085, 0.175, 0.845, 0.515], [276, 378], [3.0, 5.85], "y")
    a.set_xticks(range(280, 377, 10))
    a.set_yticks([3.0, 3.5, 4.0, 4.5, 5.0, 5.5])
    a.set_ylabel("Two-drill p95 turning acceleration (m/s²)", fontsize=8.8, color=GRAY)
    label(f, 0.508, 0.095, "Combine weight (lb)", 10.6, GRAY, ha="center")
    for force in [550, 650, 750, 825]:
        x = np.linspace(276, 370, 120)
        y_curve = force / (x * 0.453592)
        mask = (y_curve >= 3.0) & (y_curve <= 5.85)
        a.plot(x[mask], y_curve[mask], color=GOLD, ls=(0, (4, 4)), lw=1.15, alpha=0.80, clip_on=True)
        y_lbl = force / (371.2 * 0.453592)
        if 3.02 <= y_lbl <= 5.82:
            a.text(
                371.2,
                y_lbl,
                f"{force} N",
                color=GOLD,
                va="center",
                fontsize=8.6,
                fontweight="bold",
            )

    for ztxt, zx, zy, zha in [
        ("SPEED BENDERS", 278.5, 5.78, "left"),
        ("POWER BENDERS", 367.5, 5.78, "right"),
        ("LOW-BEND RISKS", 367.5, 3.10, "right"),
    ]:
        a.text(
            zx,
            zy,
            ztxt,
            fontsize=8.2,
            fontweight="bold",
            color=NEUTRAL,
            alpha=0.85,
            ha=zha,
            va="center",
            bbox={"boxstyle": "round,pad=0.12", "fc": WHITE, "ec": "none", "alpha": 0.92},
            zorder=2,
        )

    marks = []
    anchors = [a.transData.transform((p["weight"], p["pb_phys_an_mps2"])) for p in rows]
    leaders = []

    def distance(u, v, p):
        vec = v - u
        return np.linalg.norm(
            p - u - vec * np.clip((p - u) @ vec / max(vec @ vec, 1e-9), 0, 1)
        )

    shown = {}
    for p in sorted(rows, key=lambda p: -p["clean_interior_snaps"]):
        center = a.transData.transform((p["weight"], p["pb_phys_an_mps2"]))
        radius = (np.sqrt(size(p["clean_interior_snaps"])) + 2) * f.dpi / 144
        for step in range(2000):
            angle = step * 2.399963
            pos = center + np.sqrt(step) * 1.4 * np.array(
                [np.cos(angle), np.sin(angle)]
            )
            if (
                all(np.linalg.norm(pos - other) > radius + r + 1 for other, r in marks)
                and all(
                    np.array_equal(center, t) or np.linalg.norm(pos - t) > radius + 2
                    for t in anchors
                )
                and all(distance(u, v, pos) > radius + 2 for u, v in leaders)
                and all(distance(center, pos, other) > r + 2 for other, r in marks)
            ):
                break
        else:
            raise ValueError("Marker overlap")
        marks.append((pos, radius))
        shown[p["display_name"]] = xy = a.transData.inverted().transform(pos)
        if step:
            leaders.append((center, pos))
            a.plot(
                [p["weight"], xy[0]],
                [p["pb_phys_an_mps2"], xy[1]],
                color=INK,
                lw=0.80,
                zorder=3,
            )
            a.scatter(p["weight"], p["pb_phys_an_mps2"], s=4.5, color=INK, zorder=3)
        c = (
            RUST
            if p["realized_blk_pr"] <= lo
            else BLUE
            if p["realized_blk_pr"] >= hi
            else NEUTRAL
        )
        small = p["clean_interior_snaps"] < 50
        a.scatter(
            *xy,
            s=size(p["clean_interior_snaps"]),
            c=c,
            alpha=0.88 if small else 0.92,
            edgecolor=INK if p["missing_either"] else WHITE,
            lw=1.0 if (small and p["missing_either"]) else (1.5 if p["missing_either"] else 1.0),
            zorder=4,
        )

    callouts = [
        ("Byron Murphy II", (315, 5.66), "left"),
        ("Ruke Orhorhoro", (278.5, 5.56), "left"),
        ("Adetomiwa Adebawore", (278.5, 4.96), "left"),
        ("T'Vondre Sweat", (356, 5.36), "center"),
        ("Joshua Farmer", (320, 5.26), "left"),
        ("Gervon Dexter", (321, 4.54), "left"),
        ("Alfred Collins", (341, 3.44), "left"),
        ("Darius Robinson", (293, 3.22), "left"),
    ]
    for name, txt_xy, ha in callouts:
        p = people[name]
        c = RUST if p["realized_blk_pr"] <= lo else BLUE
        a.annotate(
            f"{name}\n{p['pb_force_an_N']:.0f} N · {p['realized_blk_pr']:.1%}",
            xy=shown[name],
            xytext=txt_xy,
            ha=ha,
            va="center",
            fontsize=8.2,
            fontweight="bold",
            color=c,
            bbox={
                "boxstyle": "round,pad=0.22",
                "fc": WHITE,
                "ec": "none",
                "alpha": 0.96,
            },
            arrowprops={
                "arrowstyle": "-",
                "color": c,
                "lw": 1.0,
                "shrinkA": 2,
                "shrinkB": 5,
            },
            zorder=8,
        )
    save(f, 7)


def trench_duel(b):
    """Figure 3 (25 fps GIF): Side-by-side animated NFL Trench-Box Duel with editorial green turf."""
    cases = b["trench_pitch"]["all22_cases"]
    hero_c, contrast_c = cases[0], cases[1]
    turf_bg = "#EAF3EB"
    turf_border = "#C5DAC8"
    turf_text = "#2F5D3A"
    halo = [pe.withStroke(linewidth=3.5, foreground=WHITE)]

    f = page(
        "How Combine phone-booth bend translates into the NFL pocket",
        "Identical turf scale (LOS to +9 yd), synchronized 0.0–2.5 s clock. Murphy bends inside G Simpkins for a sack (−2.30 EPA); Robinson washes wide (+1.34 EPA).",
        8.2,
    )
    f.legend(
        handles=[
            Line2D([0], [0], marker="s", color="none", mfc="#FEF3C7", mec=GOLD, mew=1.4, ms=7.2, label="Tracked OL"),
            Line2D([0], [0], marker="o", color="none", mfc="#F1F5F9", mec="#475569", mew=1.4, ms=7.0, label="Tracked DL"),
        ],
        loc="center left",
        bbox_to_anchor=(0.028, 0.766),
        ncol=2,
        frameon=False,
        handletextpad=0.35,
        columnspacing=1.3,
        prop={"family": SANS, "size": 7.8},
        labelcolor=GRAY,
    )
    label(
        f,
        0.245,
        0.766,
        "Arrow = live turning acceleration ($a_n$)",
        9.4,
        GRAY,
    )
    epa_h = f"{hero_c['epa']:+.2f}".replace("-", "−")
    epa_c = f"{contrast_c['epa']:+.2f}".replace("-", "−")
    label(
        f,
        0.035,
        0.722,
        f"A    {hero_c['display_name']}: Sack ({hero_c['team_abbr']} vs. {hero_c['possession_team']}, {epa_h} EPA)",
        13.0,
        BLUE,
        weight=600,
    )
    label(
        f,
        0.520,
        0.722,
        f"B    {contrast_c['display_name']}: Washed wide ({contrast_c['team_abbr']} vs. {contrast_c['possession_team']}, {epa_c} EPA)",
        13.0,
        BLUE,
        weight=600,
    )

    label_offsets = {
        "Richards": (-0.15, 0.92, "center"),
        "Simpkins": (0.58, -0.58, "left"),
        "Banks": (-0.15, -0.98, "center"),
        "Booker": (0.50, 0.72, "left"),
        "Beebe": (-0.30, -0.88, "right"),
        "Stills": (0.42, 0.72, "left"),
        "Guyton": (0.48, 0.78, "left"),
    }

    specs = [
        (hero_c, 0.062, BLUE, "Sack (−6 yd)\n2.5 s", "Sack 2.5 s"),
        (contrast_c, 0.548, RUST, "+14 yd comp.\n2.5 s", "2.5 s (+14 yd)"),
    ]
    panel_states = []
    anim_markers = []
    skip_marker_text = set()
    for cs, x0, dt_color, end_tag, spark_end in specs:
        dt_tr = cs["dt_trace"]
        ms_dt = np.array(dt_tr["ms"], dtype=float) / 1000.0
        xs_dt = np.array(dt_tr["x_yd"], dtype=float)
        ys_dt = np.array(dt_tr["y_yd"], dtype=float)
        kin_ms = np.array(dt_tr["kin_ms"], dtype=float) / 1000.0
        an_arr = np.array(dt_tr["an_mps2"], dtype=float)
        abs_an = np.abs(an_arr)
        peak_ms = float(dt_tr["peak_ms"]) / 1000.0
        peak_an = float(dt_tr["peak_an_mps2"])
        comb_fb = float(cs["combine_fb_p95_mps2"])
        is_hero = cs["tag"] == "hero_win"

        a = axes(f, [x0, 0.354, 0.415, 0.332], [-0.8, 9.7], [-6.5, 7.2], grid=None)
        a.set_facecolor(turf_bg)
        for s_name in ("bottom", "left", "top", "right"):
            a.spines[s_name].set_visible(True)
            a.spines[s_name].set_color(turf_border)
            a.spines[s_name].set_linewidth(1.1)
        # Crisp white yard lines: every 1 yd light white, every 3 yd stronger white
        for xv in range(1, 10):
            if xv % 3 == 0:
                a.axvline(xv, color=WHITE, lw=1.6, alpha=0.96, zorder=0)
            else:
                a.axvline(xv, color=WHITE, lw=0.9, alpha=0.85, zorder=0)
        a.axvline(0, color=WHITE, lw=2.2, alpha=0.95, zorder=0)
        a.axvline(0, color=turf_text, lw=1.3, ls="--", alpha=0.85, zorder=1)
        # Subtle white/green hash ticks
        for hy in cs["hash_y_yd"]:
            if -6.2 <= hy <= 6.8:
                for hx in np.arange(0, 9.5, 1.0):
                    a.plot([hx - 0.16, hx + 0.16], [hy, hy], color=WHITE, lw=1.0, alpha=0.88, zorder=0)

        a.add_patch(
            plt.Rectangle(
                (5.5, -2.4),
                3.5,
                4.8,
                fc="#DCEBDD",
                ec="#8EB695",
                lw=1.0,
                ls="--",
                alpha=0.68,
                zorder=0,
            )
        )
        a.add_patch(
            plt.Circle(
                (7.25, -0.95),
                0.38,
                fill=False,
                ec=turf_text,
                lw=1.0,
                ls="--",
                alpha=0.72,
                zorder=1,
            )
        )
        a.text(
            8.88,
            1.48,
            "Est. QB pocket",
            fontsize=6.5,
            color=turf_text,
            fontweight="semibold",
            ha="right",
            va="center",
            bbox={"boxstyle": "round,pad=0.08", "fc": "#DCEBDD", "ec": "none", "alpha": 0.90},
            zorder=1,
        )
        a.set_xticks([0, 3, 6, 9])
        a.set_xticklabels(["LOS", "3 yd", "6 yd", "9 yd"])
        a.set_yticks([-4, 0, 4])
        a.tick_params(axis="x", labelsize=7.8, length=3, pad=3, colors=turf_text)
        a.tick_params(axis="y", labelsize=7.5, length=3, pad=3, colors=TICK)
        if is_hero:
            a.set_ylabel("Lateral (yd)", fontsize=8.0, color=GRAY, labelpad=3)
        a.text(
            0.18,
            6.35,
            f"{cs['down']}&{cs['yards_to_go']} · {cs['yardline']} · {cs['shade']}",
            fontsize=7.2,
            color=INK,
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.14", "fc": WHITE, "ec": turf_border, "lw": 0.6, "alpha": 0.92},
            zorder=4,
        )

        other_actors = []
        for pl in cs["players"]:
            if pl["role"] == "DT_FOCUS":
                continue
            p_t = np.array(pl["ms"], dtype=float) / 1000.0
            p_x = np.array(pl["x_yd"], dtype=float)
            p_y = np.array(pl["y_yd"], dtype=float)
            sp_o = ContiguousSpline(p_t, max_gap=0.15, x=p_x, y=p_y)
            is_off = pl["side"] == "offense"
            col = GOLD if is_off else "#475569"
            mfc = "#FEF3C7" if is_off else "#F1F5F9"
            marker_sym = "s" if is_off else "o"
            (p_past,) = a.plot([], [], color=col, lw=1.2, alpha=0.45, zorder=2)
            p_comet = LineCollection([], linewidths=2.1, capstyle="round", zorder=3)
            a.add_collection(p_comet)
            (p_chip,) = a.plot(
                [],
                [],
                marker_sym,
                mfc=mfc,
                mec=col,
                mew=1.4,
                ms=9.8 if is_off else 9.5,
                zorder=4,
                path_effects=[pe.withStroke(linewidth=2.8, foreground=WHITE)],
            )
            short_nm = pl["display_name"].split()[-1]
            p_pos = a.text(
                p_x[0],
                p_y[0],
                pl["position"][:2] if is_off else "DT",
                fontsize=5.9,
                fontweight="bold",
                color=col,
                ha="center",
                va="center",
                zorder=5,
            )
            dx_o, dy_o, ha_o = label_offsets.get(
                short_nm, (0.35, 0.72 if p_y[0] >= 0 else -0.78, "left")
            )
            p_lbl = a.text(
                p_x[0] + dx_o,
                p_y[0] + dy_o,
                short_nm,
                fontsize=6.4,
                fontweight="semibold",
                color=col,
                ha=ha_o,
                va="center",
                bbox={"boxstyle": "round,pad=0.07", "fc": turf_bg, "ec": "none", "alpha": 0.90},
                zorder=5,
            )
            mtag = f"{cs['tag']}_{short_nm}"
            anim_markers.append((mtag, p_chip))
            skip_marker_text.add((mtag, p_pos))
            other_actors.append(
                (sp_o, col, short_nm, p_past, p_comet, p_chip, p_pos, p_lbl)
            )

        sp_dt = ContiguousSpline(ms_dt, max_gap=0.15, x=xs_dt, y=ys_dt)
        sp_an = ContiguousSpline(kin_ms, max_gap=0.15, an=an_arr, abs_an=abs_an)
        a.plot(xs_dt, ys_dt, color="#6D8B74", ls=(0, (0.8, 1.8)), lw=1.3, zorder=2)
        (dt_past,) = a.plot(
            [], [], color=dt_color, lw=2.2, alpha=0.65, zorder=3, path_effects=halo
        )
        dt_comet = LineCollection(
            [], linewidths=3.3, capstyle="round", zorder=5, path_effects=halo
        )
        a.add_collection(dt_comet)
        (dt_glow,) = a.plot([], [], "o", ms=18, mfc="none", mec=GOLD, mew=2.4, alpha=0.0, zorder=6)
        (dt_dot,) = a.plot([], [], "o", mfc=dt_color, mec=WHITE, mew=1.8, ms=8.0, zorder=7)
        anim_markers.append((f"{cs['tag']}_dt_dot", dt_dot))
        anim_markers.append((f"{cs['tag']}_dt_glow", dt_glow))

        dt_vec = a.annotate(
            "",
            xy=(0, 0),
            xytext=(0, 0),
            arrowprops={
                "arrowstyle": "-|>",
                "color": BLUE if is_hero else RUST,
                "lw": 2.4,
                "shrinkA": 0,
                "shrinkB": 0,
            },
            zorder=6,
        )
        if is_hero:
            callout = a.annotate(
                f"1.8 s: Inside bend ({peak_an:.2f} m/s²)",
                xy=(4.22, 0.82),
                xytext=(1.80, 3.45),
                fontsize=6.8,
                fontweight="bold",
                color=BLUE,
                ha="center",
                va="center",
                bbox={"boxstyle": "round,pad=0.18", "fc": WHITE, "ec": BLUE, "lw": 0.9, "alpha": 0.96},
                arrowprops={"arrowstyle": "-|>", "color": BLUE, "lw": 1.0, "shrinkA": 2, "shrinkB": 6},
                zorder=8,
                visible=False,
            )
        else:
            callout = a.annotate(
                "Washed 5.5 yd outside pocket",
                xy=(5.25, 5.55),
                xytext=(7.35, 3.85),
                fontsize=6.8,
                fontweight="bold",
                color=RUST,
                ha="center",
                va="center",
                bbox={"boxstyle": "round,pad=0.18", "fc": WHITE, "ec": RUST, "lw": 0.9, "alpha": 0.96},
                arrowprops={"arrowstyle": "-|>", "color": RUST, "lw": 1.0, "shrinkA": 2, "shrinkB": 6},
                zorder=8,
                visible=False,
            )

        end_badge = a.text(
            9.30,
            5.85,
            end_tag,
            fontsize=7.3,
            fontweight="bold",
            color=GOLD if is_hero else RUST,
            ha="right",
            va="center",
            bbox={"boxstyle": "round,pad=0.20", "fc": WHITE, "ec": GOLD if is_hero else RUST, "lw": 0.95},
            zorder=8,
            visible=False,
        )

        # Bottom turning-acceleration line panel: pure #FFFFFF
        s = axes(f, [x0, 0.136, 0.415, 0.148], [0, 2.65], [0, 5.85], grid="y")
        s.spines["left"].set_visible(True)
        s.spines["left"].set_color(SPINE)
        s.spines["bottom"].set_visible(True)
        s.spines["bottom"].set_color(SPINE)
        s.set_xticks([0.5, 1.0, 1.5, 2.0, 2.5])
        s.set_xticklabels(["0.5 s", "1.0 s", "1.5 s", "2.0 s", "2.5 s"])
        s.set_yticks([0, 2.5, 5.0])
        s.tick_params(labelsize=7.5, length=3, pad=3, colors=TICK)
        if is_hero:
            s.set_ylabel("$|a_n|$ (m/s²)", fontsize=8.0, color=GRAY, labelpad=3, fontfamily=SANS)
        s.axvspan(0.5, 1.5, color=BLUE, alpha=0.08, zorder=0)
        s.text(
            1.0,
            5.62,
            "0.5–1.5 s early-rush",
            fontsize=6.6,
            color=BLUE,
            ha="center",
            va="top",
            bbox={"boxstyle": "round,pad=0.10", "fc": WHITE, "ec": "none", "alpha": 0.94},
            zorder=6,
        )
        s.plot(kin_ms, abs_an, lw=2.1, color=dt_color, zorder=3)
        s.plot([kin_ms[-1]], [abs_an[-1]], "o", mfc=dt_color, mec=WHITE, mew=0.9, ms=4.8, zorder=4)
        s.axhline(comb_fb, color=dt_color, lw=1.1, ls="--", alpha=0.75, zorder=2)
        s.text(
            0.06,
            comb_fb - 0.62 if is_hero else comb_fb + 0.34,
            f"Combine Four-Bag p95 ({comb_fb:.2f})",
            fontsize=6.7,
            color=dt_color,
            fontweight="bold",
            ha="left",
            va="center",
            bbox={"boxstyle": "round,pad=0.12", "fc": WHITE, "ec": "none", "alpha": 0.95},
            zorder=6,
        )
        s.axvline(2.5, color=GOLD if is_hero else RUST, lw=1.3, ls=":", zorder=2)
        s.text(
            2.45,
            0.55 if is_hero else 3.45,
            spark_end,
            fontsize=6.8,
            color=GOLD if is_hero else RUST,
            ha="right",
            va="center",
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.12", "fc": WHITE, "ec": "none", "alpha": 0.95},
            zorder=6,
        )
        s_cursor = s.axvline(0.0, color=INK, lw=1.0, zorder=4)
        (s_dot,) = s.plot([], [], "o", mfc=dt_color, mec=WHITE, ms=6.2, zorder=5)
        readout = label(f, x0 + 0.415, 0.298, "", 9.1, dt_color, bold=True, mono=True, ha="right")

        panel_states.append(
            (
                is_hero,
                dt_color,
                peak_ms,
                peak_an,
                sp_dt,
                sp_an,
                other_actors,
                dt_past,
                dt_comet,
                dt_glow,
                dt_dot,
                dt_vec,
                callout,
                end_badge,
                s_cursor,
                s_dot,
                readout,
            )
        )

    clock = label(f, 0.963, 0.056, "t = 0.0 s", 10.5, BLUE, True, True, ha="right")
    label(
        f,
        0.035,
        0.056,
        "Tracked 2023–25 Combine OL/DL (QB & veteran OL untracked in BDB 2027). Kinematic filter trims final 0.2 s edge frames.",
        7.8,
        GRAY,
    )

    timeline = np.concatenate(
        [
            np.zeros(13),
            np.linspace(0.0, 1.65, 55, endpoint=False),
            np.linspace(1.65, 1.95, 15, endpoint=False),
            np.linspace(1.95, 2.50, 18, endpoint=True),
            np.full(50, 2.50),
        ]
    )
    check_indices = {0, 28, 46, 62, 75, 83, 91, 97, len(timeline) - 1}
    REPORT.pop("3", None)

    with tempfile.TemporaryDirectory() as tmp:
        fdir = Path(tmp)
        for idx, tm in enumerate(timeline):
            tm = float(tm)
            clock.set_text(f"t = {tm:0.1f} s")
            for (
                is_hero,
                dt_color,
                peak_ms,
                peak_an,
                sp_dt,
                sp_an,
                other_actors,
                dt_past,
                dt_comet,
                dt_glow,
                dt_dot,
                dt_vec,
                callout,
                end_badge,
                s_cursor,
                s_dot,
                readout,
            ) in panel_states:
                for sp_o, col, short_nm, p_past, p_comet, p_chip, p_pos, p_lbl in other_actors:
                    px_p, py_p = sp_o.prefix(tm, "x", "y")
                    p_past.set_data(px_p, py_p)
                    cx, cy = sp_o.trail(tm, "x", "y", window=0.5, n_pts=14)
                    set_comet(p_comet, cx, cy, col, alpha_lo=0.10, alpha_hi=0.78)
                    ok, vals, _ = sp_o.eval(tm)
                    if ok:
                        ox, oy = vals["x"], vals["y"]
                        p_chip.set_data([ox], [oy])
                        p_pos.set_position((ox, oy))
                        dx_o, dy_o, _ = label_offsets.get(
                            short_nm, (0.35, 0.72 if oy >= 0 else -0.78, "left")
                        )
                        p_lbl.set_position(
                            (
                                float(np.clip(ox + dx_o, -0.30, 8.55)),
                                float(np.clip(oy + dy_o, -5.75, 6.15)),
                            )
                        )

                px_dt, py_dt = sp_dt.prefix(tm, "x", "y")
                dt_past.set_data(px_dt, py_dt)
                cx_dt, cy_dt = sp_dt.trail(tm, "x", "y", window=0.55, n_pts=18)
                set_comet(dt_comet, cx_dt, cy_dt, dt_color, alpha_lo=0.16, alpha_hi=0.98)
                ok_dt, v_dt, seg_dt = sp_dt.eval(tm)
                ok_an, v_an, _ = sp_an.eval(tm)
                if ok_dt:
                    xd, yd = v_dt["x"], v_dt["y"]
                    dt_dot.set_data([xd], [yd])
                    in_peak_pulse = is_hero and 1.65 <= tm <= 1.98
                    if ok_an and seg_dt is not None:
                        t0, t1, _, _, interps = seg_dt
                        dx = float(interps["x"].derivative()(np.clip(tm, t0, t1)))
                        dy = float(interps["y"].derivative()(np.clip(tm, t0, t1)))
                        nv = np.hypot(dx, dy)
                        if nv > 1e-4:
                            n_left = np.array([-dy / nv, dx / nv])
                            vec = n_left * np.clip(v_an["an"] * 0.42, -2.0, 2.0)
                            dt_vec.set_position((xd, yd))
                            dt_vec.xy = (xd + vec[0], yd + vec[1])
                            if is_hero:
                                vec_col = GOLD if in_peak_pulse else BLUE
                                dt_vec.arrow_patch.set_color(vec_col)
                            dt_vec.set_visible(True)
                        else:
                            dt_vec.set_visible(False)
                    else:
                        dt_vec.set_visible(False)
                    if in_peak_pulse:
                        pulse = 1.0 - abs(tm - peak_ms) / 0.20
                        dt_glow.set_data([xd], [yd])
                        dt_glow.set_markersize(14 + 8 * max(0.0, pulse))
                        dt_glow.set_alpha(0.35 + 0.55 * max(0.0, pulse))
                        dt_glow.set_visible(True)
                    else:
                        dt_glow.set_visible(False)

                if is_hero:
                    show_call = tm >= 1.70
                    callout.set_visible(show_call)
                    if show_call:
                        callout.set_alpha(min(1.0, (tm - 1.70) / 0.15))
                else:
                    show_call = tm >= 1.80
                    callout.set_visible(show_call)
                    if show_call:
                        callout.set_alpha(min(1.0, (tm - 1.80) / 0.15))

                end_badge.set_visible(tm >= 2.42)
                s_cursor.set_xdata([tm, tm])
                if ok_an:
                    s_dot.set_data([tm], [v_an["abs_an"]])
                    s_dot.set_visible(True)
                    readout.set_text(f"Live $|a_n|$ {v_an['abs_an']:.2f} m/s²  (peak {peak_an:.2f})")
                else:
                    s_dot.set_visible(False)
                    readout.set_text(
                        f"Peak $|a_n|$ {peak_an:.2f} m/s² at {peak_ms:.1f} s"
                        if tm >= 2.3
                        else "Pre-snap / burst"
                    )
            if idx in check_indices:
                verify(f, 3, markers=anim_markers, ignore_marker_text=skip_marker_text)
            f.savefig(fdir / f"f_{idx:04d}.png", dpi=135, facecolor=WHITE)
        path = OUT / "fig3_nfl_trench_duel.gif"
        size = encode_gif_ffmpeg(fdir, path, fps=25, max_bytes=3_500_000)
        print(
            f"Fig 3 GIF: 25 fps, {len(timeline)} frames, {len(timeline) / 25:.2f} s, {size / 1e6:.2f} MB (ffmpeg two-pass)"
        )
    plt.close(f)


def transfer_and_depth(b, people):
    """Figure 4 (STATIC): 2-Panel NFL Early-Rush Turning & 2.5 s Pocket Closure (Pre-Draft DL >= 280 lb)."""
    tp = b["trench_pitch"]
    pc = tp["pocket_collapse"]
    p_map = pc["players"]
    by_id = {str(p["nfl_id"]): p for p in b["players"]}

    all_an = pc["all_classes_ge20"]["early_an_heavy_pb"]
    all_cl = pc["all_classes_ge20"]["pocket_close_25_heavy_pb"]
    rk25_cl = pc["rookies_2025_ge20"]["pocket_close_25_heavy_pb"]

    f = page(
        "Higher Combine Phone-Booth Scores track sharper NFL bend and deeper pocket closure",
        "Tackles with higher Combine PBS turn harder early in the rush (left) and close more ground toward the quarterback within 2.5 seconds (right).",
        7.8,
        title_size=18.8,
    )
    panel(f, 0.035, "A    Combine PBS vs. NFL early-rush turning (n = 37)")
    panel(f, 0.520, "B    Combine PBS vs. 2.5 s QB pocket closure")

    rows = [(by_id[pid], rec) for pid, rec in p_map.items()]
    obs_rates = [p["realized_blk_pr"] for p in b["players"] if p["clean_interior_snaps"] > 0]
    lo, hi = np.quantile(obs_rates, [1 / 3, 2 / 3])

    qa = axes(f, [0.074, 0.165, 0.398, 0.490], [-2.05, 1.85], [1.04, 1.56], grid="y")
    for s_name in ("left", "bottom"):
        qa.spines[s_name].set_visible(True)
        qa.spines[s_name].set_color(SPINE)
    qa.set_xticks([-1.5, -0.5, 0.5, 1.5])
    qa.set_yticks([1.1, 1.2, 1.3, 1.4, 1.5])
    qa.tick_params(labelsize=8, length=3, pad=4, colors=TICK)
    qa.set_xlabel(
        "Combine Phone-Booth Score (within-class SD, DL ≥ 280 lb)",
        fontsize=8.0,
        color=GRAY,
        labelpad=5,
        fontfamily=SANS,
    )
    qa.set_ylabel("Median NFL turning p95, 0–1.5 s (m/s²)", fontsize=8.2, color=GRAY, labelpad=4)

    xs_a = np.array([p["pb_p95_an_heavyz"] for p, _ in rows])
    ys_a = np.array([r["an_p95_mps2"] for _, r in rows])
    gx = np.linspace(-1.85, 1.50, 50)
    qa.plot(gx, np.polyval(np.polyfit(xs_a, ys_a, 1), gx), ls="--", lw=1.4, color=NEUTRAL, alpha=0.88, zorder=1)

    def snap_sz(n):
        return 22 + np.sqrt(n) * 3.2

    for p, rec in rows:
        rate = p["realized_blk_pr"]
        c = BLUE if rate >= hi else RUST if rate <= lo else NEUTRAL
        qa.scatter(
            p["pb_p95_an_heavyz"],
            rec["an_p95_mps2"],
            s=snap_sz(rec["snaps"]),
            color=c,
            edgecolors=WHITE,
            linewidths=0.9,
            alpha=0.92,
            zorder=3,
        )

    highlights_a = [
        ("Byron Murphy II", "Murphy II", (1.42, 1.365), "center"),
        ("Ruke Orhorhoro", "Orhorhoro", (1.28, 1.455), "center"),
        ("Gervon Dexter", "Dexter", (0.72, 1.155), "center"),
        ("T'Vondre Sweat", "Sweat", (-0.12, 1.185), "right"),
        ("Joshua Farmer", "Farmer", (1.36, 1.225), "center"),
        ("Darius Robinson", "Robinson", (-1.45, 1.280), "center"),
        ("Alfred Collins", "Collins", (-1.78, 1.078), "left"),
    ]
    for full_name, short, txt_pos, ha in highlights_a:
        p = people[full_name]
        rec = p_map[str(p["nfl_id"])]
        pt = (p["pb_p95_an_heavyz"], rec["an_p95_mps2"])
        c = BLUE if p["realized_blk_pr"] >= hi else RUST if p["realized_blk_pr"] <= lo else INK
        qa.annotate(
            short,
            xy=pt,
            xytext=txt_pos,
            fontsize=8.0,
            fontweight="bold",
            color=c,
            ha=ha,
            va="center",
            bbox={"boxstyle": "round,pad=0.16", "fc": WHITE, "ec": "none", "alpha": 0.96},
            arrowprops={"arrowstyle": "-", "color": c, "lw": 0.95, "shrinkA": 2, "shrinkB": 4},
            zorder=6,
        )

    qa.text(
        -1.95,
        1.530,
        f"Rank corr. ρ = {all_an['rho']:+.2f} (p = {all_an['rho_p']:.3f})",
        fontsize=7.8,
        fontweight="bold",
        fontfamily=SANS,
        color=BLUE,
    )
    f.legend(
        handles=[
            Line2D([0], [0], marker="o", color="none", mfc=BLUE, mec=WHITE, ms=6.2, label="Top PR"),
            Line2D([0], [0], marker="o", color="none", mfc=NEUTRAL, mec=WHITE, ms=6.2, label="Mid"),
            Line2D([0], [0], marker="o", color="none", mfc=RUST, mec=WHITE, ms=6.2, label="Low PR"),
        ],
        loc="center left",
        bbox_to_anchor=(0.068, 0.692),
        ncol=3,
        frameon=False,
        handletextpad=0.2,
        columnspacing=0.65,
        prop={"family": SANS, "size": 7.3},
        labelcolor=GRAY,
    )
    label(f, 0.308, 0.692, "Snaps:", 8.0, GRAY)
    for j, n_ref in enumerate([50, 200, 600]):
        xr = 0.354 + j * 0.044
        f.add_artist(
            Line2D(
                [xr],
                [0.692],
                marker="o",
                ms=np.sqrt(snap_sz(n_ref)) * 0.72,
                color=NEUTRAL,
                transform=f.transFigure,
            )
        )
        label(f, xr + 0.011, 0.692, str(n_ref), 7.8, GRAY)

    qb = axes(f, [0.562, 0.165, 0.402, 0.490], [-2.05, 1.90], [2.75, 4.18], grid="y")
    for s_name in ("left", "bottom"):
        qb.spines[s_name].set_visible(True)
        qb.spines[s_name].set_color(SPINE)
    qb.set_xticks([-1.5, -0.5, 0.5, 1.5])
    qb.set_yticks([2.8, 3.1, 3.4, 3.7, 4.0])
    qb.tick_params(labelsize=8, length=3, pad=4, colors=TICK)
    qb.set_xlabel(
        "Combine Phone-Booth Score (within-class SD, DL ≥ 280 lb)",
        fontsize=8.0,
        color=GRAY,
        labelpad=5,
        fontfamily=SANS,
    )
    qb.set_ylabel("Median 2.5 s QB pocket closure (m)", fontsize=8.2, color=GRAY, labelpad=4)

    xs_all = np.array([p["pb_p95_an_heavyz"] for p, _ in rows])
    ys_all = np.array([r["pocket_close_25_m"] for _, r in rows])
    xs_25 = np.array([p["pb_p95_an_heavyz"] for p, r in rows if r["draft_year"] == 2025])
    ys_25 = np.array([r["pocket_close_25_m"] for _, r in rows if r["draft_year"] == 2025])
    qb.plot(gx, np.polyval(np.polyfit(xs_all, ys_all, 1), gx), ls="--", lw=1.4, color=NEUTRAL, alpha=0.85, zorder=1)
    gx25 = np.linspace(xs_25.min() - 0.1, xs_25.max() + 0.15, 40)
    qb.plot(gx25, np.polyval(np.polyfit(xs_25, ys_25, 1), gx25), ls="-", lw=2.1, color=BLUE, alpha=0.90, zorder=2)

    for p, rec in rows:
        is_25 = rec["draft_year"] == 2025
        qb.scatter(
            p["pb_p95_an_heavyz"],
            rec["pocket_close_25_m"],
            s=(42 + np.sqrt(rec["snaps"]) * 2.5) if is_25 else (26 + np.sqrt(rec["snaps"]) * 1.8),
            color=BLUE if is_25 else NEUTRAL,
            edgecolors=INK if is_25 else WHITE,
            linewidths=1.1 if is_25 else 0.8,
            alpha=0.94 if is_25 else 0.80,
            zorder=4 if is_25 else 3,
        )

    highlights_b = [
        ("Zeek Biggers", "Biggers '25", (0.85, 4.02), "left", BLUE),
        ("Ruke Orhorhoro", "Orhorhoro '24", (1.28, 3.84), "center", GRAY),
        ("Byron Murphy II", "Murphy II '24", (1.42, 3.63), "center", GRAY),
        ("Joshua Farmer", "Farmer '25", (1.35, 3.24), "center", BLUE),
        ("Alfred Collins", "Collins '25", (-1.52, 3.04), "center", BLUE),
        ("Deone Walker", "Walker '25", (-1.05, 2.94), "center", BLUE),
    ]
    for full_name, short, txt_pos, ha, col in highlights_b:
        p = people[full_name]
        rec = p_map[str(p["nfl_id"])]
        pt = (p["pb_p95_an_heavyz"], rec["pocket_close_25_m"])
        qb.annotate(
            short,
            xy=pt,
            xytext=txt_pos,
            fontsize=7.8,
            fontweight="bold",
            color=col,
            ha=ha,
            va="center",
            bbox={"boxstyle": "round,pad=0.14", "fc": WHITE, "ec": "none", "alpha": 0.96},
            arrowprops={"arrowstyle": "-", "color": col, "lw": 0.95, "shrinkA": 2, "shrinkB": 4},
            zorder=6,
        )

    qb.text(
        -1.95,
        4.10,
        f"2025 rookies (n={rk25_cl['n']}): ρ = {rk25_cl['rho']:+.2f} (p = {rk25_cl['rho_p']:.3f})",
        fontsize=7.8,
        fontweight="bold",
        fontfamily=SANS,
        color=BLUE,
    )
    qb.text(
        -1.95,
        3.99,
        f"All tackles (n={all_cl['n']}): ρ = {all_cl['rho']:+.2f} (p = {all_cl['rho_p']:.3f})",
        fontsize=7.5,
        fontfamily=SANS,
        color=GRAY,
    )
    f.legend(
        handles=[
            Line2D([0], [0], marker="o", color="none", mfc=BLUE, mec=INK, mew=1.2, ms=6.5, label="2025 rookies"),
            Line2D([0], [0], marker="o", color="none", mfc=NEUTRAL, mec=WHITE, mew=0.8, ms=6.0, label="2023–24 veterans"),
        ],
        loc="center left",
        bbox_to_anchor=(0.556, 0.692),
        ncol=2,
        frameon=False,
        handletextpad=0.3,
        columnspacing=1.0,
        prop={"family": SANS, "size": 7.6},
        labelcolor=INK,
    )
    save(f, 4)


def cover_card(b, people):
    """Generate 1600x900 (16:9) Kaggle Media Gallery cover card with generous safe margins."""
    f = plt.figure(figsize=(16, 9), dpi=100, facecolor=WHITE)
    # Thin top navy accent bar
    f.patches.append(
        Rectangle(
            (0.0, 0.982),
            1.0,
            0.018,
            transform=f.transFigure,
            fc=BLUE,
            ec="none",
            zorder=10,
        )
    )

    # Left side (~54%, safe margins >= 80 px all around: x >= 0.06, y in [0.10, 0.89])
    label(
        f,
        0.062,
        0.845,
        "NFL BIG DATA BOWL 2027",
        fontsize=12.5,
        c=BLUE,
        weight=700,
    )
    f.text(
        0.062,
        0.745,
        "Pass Rush in a\nPhone Booth",
        ha="left",
        va="top",
        fontsize=46,
        fontweight=700,
        fontfamily=SANS,
        color=INK,
        linespacing=1.06,
    )
    f.text(
        0.062,
        0.485,
        "Measuring interior defensive tackle agility from\nmandatory NFL Combine tracking",
        ha="left",
        va="top",
        fontsize=18.5,
        fontweight=400,
        fontfamily=SANS,
        color=GRAY,
        linespacing=1.35,
    )
    f.add_artist(
        Line2D(
            [0.062, 0.545],
            [0.365, 0.365],
            transform=f.transFigure,
            color=GRID,
            lw=1.5,
        )
    )

    # 3 clean stat callout cards
    stats = [
        ("73.9%", "skipped 3-cone", RUST),
        ("100%", "ran Four-Bag", BLUE),
        ("+29%", "pressure rate / SD", GOLD),
    ]
    card_w, card_h, gap = 0.150, 0.175, 0.016
    for idx, (val, desc, col) in enumerate(stats):
        cx = 0.062 + idx * (card_w + gap)
        cy = 0.145
        f.patches.append(
            FancyBboxPatch(
                (cx, cy),
                card_w,
                card_h,
                boxstyle="round,pad=0.004,rounding_size=0.012",
                transform=f.transFigure,
                fc="#F8FAFC",
                ec="#E2E8F0",
                lw=1.2,
                zorder=1,
            )
        )
        f.text(
            cx + 0.014,
            cy + 0.118,
            val,
            ha="left",
            va="center",
            fontsize=24,
            fontweight=700,
            fontfamily=SANS,
            color=col,
            zorder=2,
        )
        f.text(
            cx + 0.014,
            cy + 0.048,
            desc,
            ha="left",
            va="center",
            fontsize=11.5,
            fontweight=500,
            fontfamily=SANS,
            color=GRAY,
            zorder=2,
        )

    # Right side (~40%, framed Four-Bag exit-turn comparison)
    f.patches.append(
        FancyBboxPatch(
            (0.580, 0.115),
            0.358,
            0.765,
            boxstyle="round,pad=0.004,rounding_size=0.016",
            transform=f.transFigure,
            fc="#F8FAFC",
            ec="#E2E8F0",
            lw=1.3,
            zorder=0,
        )
    )
    f.text(
        0.602,
        0.842,
        "FOUR-BAG AGILITY EXIT TURN",
        ha="left",
        va="center",
        fontsize=11.5,
        fontweight=700,
        fontfamily=SANS,
        color=BLUE,
        zorder=3,
    )

    murphy = people["Byron Murphy II"]
    robinson = people["Darius Robinson"]
    tr_m = track(b, murphy, "FOUR")
    tr_r = track(b, robinson, "FOUR")

    ax = f.add_axes([0.602, 0.305, 0.314, 0.495], facecolor=WHITE, zorder=5)
    ax.set_xlim(-3.2, 4.7)
    ax.set_ylim(-2.1, 4.35)
    ax.set_aspect("equal")
    for sp_name in ("top", "right", "left", "bottom"):
        ax.spines[sp_name].set_visible(True)
        ax.spines[sp_name].set_color("#E2E8F0")
        ax.spines[sp_name].set_linewidth(1.0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    ax.axhline(0, color=GRID, ls="--", lw=1.0, zorder=0)

    xm, zm = coords(tr_m)
    xr, zr = coords(tr_r)
    stop_m = int(np.argmax(zm)) + 3
    stop_r = int(np.argmax(zr)) + 3
    an_m = np.array(tr_m["a_n"]) * 0.9144
    an_r = np.array(tr_r["a_n"]) * 0.9144

    bag_z = float(np.median(zm[:stop_m][zm[:stop_m] < 1.0]))
    for bx in (-1.8, -0.6, 0.6, 1.8):
        ax.add_patch(
            FancyBboxPatch(
                (bx - 0.18, bag_z - 0.56),
                0.36,
                1.12,
                boxstyle="round,pad=0.04,rounding_size=0.10",
                fc="#E2E8F0",
                ec="#94A3B8",
                lw=1.0,
                zorder=1,
            )
        )
    ax.text(
        0.0,
        -1.90,
        "4 agility bags",
        fontsize=9.5,
        color=GRAY,
        ha="center",
        va="bottom",
        fontfamily=SANS,
        zorder=2,
    )

    # Plot Robinson (crimson) and Murphy (navy) synchronized paths
    ax.plot(xr[:stop_r], zr[:stop_r], color=RUST, lw=2.8, alpha=0.90, solid_capstyle="round", zorder=3)
    ax.plot(xm[:stop_m], zm[:stop_m], color=BLUE, lw=3.4, alpha=0.96, solid_capstyle="round", zorder=4)

    # Peak turning markers & vectors
    for x_arr, z_arr, an_arr, stp, col in [
        (xr, zr, an_r, stop_r, RUST),
        (xm, zm, an_m, stop_m, BLUE),
    ]:
        j = int(np.argmax(np.abs(an_arr[:stp])))
        j0, j1 = max(0, j - 1), min(stp - 1, j + 1)
        v = np.array([x_arr[j1] - x_arr[j0], z_arr[j1] - z_arr[j0]])
        v_norm = np.linalg.norm(v)
        if v_norm > 1e-4:
            v = v / v_norm
            normal = np.array([-v[1], v[0]]) * np.sign(an_arr[j])
            reach = min(1.85, 0.34 * abs(an_arr[j]))
            ax.annotate(
                "",
                xy=(x_arr[j] + normal[0] * reach, z_arr[j] + normal[1] * reach),
                xytext=(x_arr[j], z_arr[j]),
                arrowprops={"arrowstyle": "-|>", "color": col, "lw": 2.6, "shrinkA": 0, "shrinkB": 0},
                zorder=6,
            )
        ax.plot(x_arr[j], z_arr[j], "o", ms=9.5, mfc=WHITE, mec=col, mew=2.5, zorder=7)
        if col == BLUE:
            ax.plot(x_arr[j], z_arr[j], "o", ms=17, mfc="none", mec=GOLD, mew=2.2, alpha=0.85, zorder=6)

    # Clean player comparison footer inside right card
    for y_row, name, metric_str, col in [
        (0.242, "Byron Murphy II", f"{murphy['fb_p95_an_mps2']:.2f} m/s²  ·  {murphy['realized_blk_pr']:.1%} PR", BLUE),
        (0.172, "Darius Robinson", f"{robinson['fb_p95_an_mps2']:.2f} m/s²  ·  {robinson['realized_blk_pr']:.1%} PR", RUST),
    ]:
        f.add_artist(
            Line2D(
                [0.604, 0.628],
                [y_row, y_row],
                transform=f.transFigure,
                color=col,
                lw=3.8,
                solid_capstyle="round",
                zorder=3,
            )
        )
        f.text(
            0.640,
            y_row,
            name,
            ha="left",
            va="center",
            fontsize=12.5,
            fontweight=700,
            fontfamily=SANS,
            color=col,
            zorder=3,
        )
        f.text(
            0.916,
            y_row,
            metric_str,
            ha="right",
            va="center",
            fontsize=11.5,
            fontweight=600,
            fontfamily=MONO,
            color=INK,
            zorder=3,
        )

    verify(f, "cover")
    with matplotlib.rc_context({"savefig.bbox": "standard"}):
        f.savefig(
            OUT / "cover_card.png",
            dpi=100,
            facecolor=WHITE,
        )
    plt.close(f)


def write_md_table(stem, title, cols, rows, note):
    lines = [
        "### " + title,
        "",
        "| " + " | ".join(cols) + " |",
        "|" + "---|" * len(cols),
    ]
    lines += ["| " + " | ".join(map(str, row)) + " |" for row in rows]
    markdown = "\n".join([*lines, "", "*" + note + "*", ""])
    path = TAB / (stem + ".md")
    if not path.exists() or path.read_text(encoding="utf-8") != markdown:
        path.write_text(markdown, encoding="utf-8")


def tables(b):
    two_drill = [p for p in b["players"] if p["pb_drill_count"] == 2]
    ordered = sorted(
        two_drill,
        key=lambda p: (-p["pb_p95_an_heavyz"], -p["heavy_movement_pct"]),
    )
    rank_of = {p["display_name"]: idx for idx, p in enumerate(ordered, 1)}
    by_name = {p["display_name"]: p for p in b["players"]}

    curated = [
        ("Byron Murphy II", "Prototype 3-Tech Bender"),
        ("Junior Tafuna", "High-bend UDFA (0 snaps)"),
        ("Ruke Orhorhoro", "Explosive Interior Bender"),
        ("Joshua Farmer", "Film Flag: High Bend, Low Pocket Finish"),
        ("Adetomiwa Adebawore", "Speed Bender (282 lb)"),
        ("Gervon Dexter", "Proven Power-Bender (823 snaps)"),
        ("T'Vondre Sweat", "Heavy Power-Bender (#1 Force)"),
        ("Darius Robinson", "Low-bend 1st-round miss"),
        ("Alfred Collins", "Low-bend 2nd-round rookie"),
        ("P.J. Mustipher", "Low-bend UDFA baseline"),
    ]
    rows = []
    for name, flag in curated:
        p = by_name[name]
        timed = (
            "Neither"
            if p["missing_both"]
            else "Shuttle only"
            if p["three_cone"] is None
            else "Cone only"
            if p["short_shuttle"] is None
            else "Both"
        )
        pk = (
            f"Pk {int(p['draft_overall_pick'])}"
            if p["draft_overall_pick"] is not None
            else "UDFA"
        )
        rows.append(
            [
                rank_of[name],
                f"{p['display_name']} ({p['draft_year']}, {pk})",
                int(p["weight"]),
                timed,
                f"{p['heavy_movement_pct']:.1f}",
                round(p["pb_force_an_N"]),
                flag,
                outcome(p, decimals=1),
            ]
        )
    write_md_table(
        "table1_scouting_board",
        "Table 1. Curated scouting and archetype board (51 two-drill tackles)",
        [
            "Rank",
            "Prospect",
            "Wt",
            "Agility",
            "Pct",
            "Force",
            "Archetype / Flag",
            "NFL",
        ],
        rows,
        "Ranks sort 51 two-drill tackles by pre-draft DL ≥ 280 lb PBS; Pct is within-class percentile; Force in Newtons.",
    )

    # Table A1: Pre-draft peers, GM backtest, and robustness audit
    pop = b["decisions"]["missing"]
    loco_b, loco_g = pop["loco"]["base"]["top"], pop["loco"]["gm"]["top"]
    loco_d = loco_g["differences"]
    p25_b = pop["years"]["2025"]["prior"]["base"]["top"]
    p25_g = pop["years"]["2025"]["prior"]["gm"]["top"]
    rk_b, rk_g = pop["rookie"]["base"]["top"], pop["rookie"]["gm"]["top"]

    val = b["validation"]
    pfr = val["pfr"]
    b100 = b["benchmarks"]["100"]
    sp = b100["skill_pairs"]
    z = b100["models"]["bayes"]
    heavy = b["sensitivity"]["heavy"]
    p13 = b["p13_robustness"]
    sw = p13["sustained_turning_estimators_r2"]
    yr1 = p13["rookie_apples_to_apples"]["100"]
    sds = p13["single_drill_shrinkage"]
    noise = b["movement"]["noise"]
    pc = b["trench_pitch"]["pocket_collapse"]

    def replay(y):
        return b["gm"]["chronological"][y]["rankings"]["pb_500"]["rho"]

    write_md_table(
        "tableA1_pre_draft_peers",
        "Table A1. Technical Appendix: Pre-draft peers, GM backtest, and robustness audit",
        ["Check", "Metric", "Result", "Context"],
        [
            [
                "Pre-draft Heavy-DL PBS",
                "ΔNLL (mnat) / R²",
                f"{sp['bayes_shrunk']['heavy']['delta_vs_controls']:+.2f} mnat / {b100['models']['heavy_pb']['r2']:+.3f} alone",
                f"DL ≥ 280 lb (58 peers); P(gain > 0) = {sp['bayes_shrunk']['heavy']['positive']:.3f} vs. shrunk Bayes controls",
            ],
            [
                "2.5 s QB pocket closure",
                "Spearman ρ (p)",
                f"{pc['all_classes_ge20']['pocket_close_25_heavy_pb']['rho']:+.2f} ({pc['all_classes_ge20']['pocket_close_25_heavy_pb']['rho_p']:.3f}) / {pc['rookies_2025_ge20']['pocket_close_25_heavy_pb']['rho']:+.2f} ({pc['rookies_2025_ge20']['pocket_close_25_heavy_pb']['rho_p']:.3f})",
                "All 37 tackles vs. 17 rookies in 2025 (meters closed toward QB)",
            ],
            [
                "GM pooled opt-outs",
                "Rate (gain)",
                f"{loco_b['rate']:.1%} → {loco_g['rate']:.1%} ({loco_d['rate']['delta'] * 100:+.2f} pp)",
                f"11/35 picked; CI {loco_d['rate']['ci95'][0] * 100:+.2f} to {loco_d['rate']['ci95'][1] * 100:+.2f}; {loco_d['production']['delta']:+.2f}/pick",
            ],
            [
                "GM 2025 prior-season",
                "Rate (pressures)",
                f"{p25_b['rate']:.1%} → {p25_g['rate']:.1%}",
                f"{p25_b['k']:.0f}/{p25_b['snaps']:,.0f} vs. {p25_g['k']:.0f}/{p25_g['snaps']:,.0f} (Tafuna replaced Collins)",
            ],
            [
                "GM rookie-only",
                "Year-1 rate",
                f"{rk_b['rate']:.1%} → {rk_g['rate']:.1%}",
                f"Rookie snaps ({rk_b['k']:.0f}/{rk_b['snaps']:,.0f} vs. {rk_g['k']:.0f}/{rk_g['snaps']:,.0f})",
            ],
            [
                "Drop top-3 snap leaders",
                "Weighted R²",
                f"{z['omit_three']['r2']:+.3f} / {b100['refit']['bayes']:+.3f} refit",
                "Excludes Benton, Dexter, Murphy (34% snaps)",
            ],
            [
                "Weight filter (≥ 280 lb)",
                "Weighted R²",
                f"{heavy['pb']['r2']:+.3f}",
                f"No position hindsight (n = {heavy['players']} DL, {heavy['exposure']:,} snaps)",
            ],
            [
                "Single-drill shrinkage",
                "EB factor / rank",
                f"{sds['shrinkage_factor']:.4f} (#{sds['payton_page_raw_rank']} → #{sds['payton_page_eb_rank']})",
                f"{sds['single_drill_player']} (Four-Bag only, {sds['payton_page_fb_p95_mps2']:.3f} m/s²)",
            ],
            [
                "Tracking noise Monte Carlo",
                "Mean R² [90% band]",
                f"{noise['mean']:+.3f} [{noise['band90'][0]:+.3f}, {noise['band90'][1]:+.3f}]",
                f"{noise['draws']}-draw ±{noise['sd_yd']:.2f} yd Gaussian perturbation (seed {noise['seed']})",
            ],
            [
                "Exclude 2024 class",
                "4 s Cox HR",
                f"{b['survival']['sensitivity']['omit2024']['hr']:.2f}",
                "Drops top rookie class (95% CI crosses 1)",
            ],
            [
                "0.5–0.8 s windows",
                "PB-alone R²",
                f"{min(sw['roll_500ms'], sw['roll_600ms'], sw['roll_800ms']):+.3f} to {max(sw['roll_500ms'], sw['roll_600ms'], sw['roll_800ms']):+.3f}",
                f"Top-10% trim {sw['trim_top10']:+.3f} vs. p95 +0.610",
            ],
            [
                "Year-1 rookie alignment",
                "Heavy PBS vs. ctrl ΔNLL",
                f"{yr1['delta_vs_controls_heavy_pb']:+.2f} mnat (R² {yr1['r2_heavy_pb_alone']:+.3f})",
                f"Year-1 only ({yr1['players']} tackles, ≥ 100 rookie snaps)",
            ],
            [
                "External PFR check",
                "Partial ρ / R²",
                f"{pfr['rho']:+.3f} / {pfr['r2']:+.3f}",
                f"{pfr['players']} tackles, {pfr['snaps']:,} snaps (p = {pfr['gain_p']:.3f})",
            ],
            [
                "Prior-season GM board",
                "Held-out ρ",
                f"{replay('2024'):+.2f} / {replay('2025'):+.2f}",
                f"2024 vs. 2025 replay (GM R² {b100['models']['gm']['r2']:+.3f})",
            ],
        ],
        "Technical Appendix Table A1. Sources: NFL BDB 2027, nflverse/FTN, Pro Football Reference.",
    )

    # Table A2: Pre-draft (DL >= 280 lb) vs. Tackle vs. All-DL model comparison
    sp100 = b["benchmarks"]["100"]["skill_pairs"]
    model_rows = []
    for label_name, key in [
        ("Traditional Combine (all 24)", "traditional"),
        ("Traditional (19 complete)", "traditional_complete_19"),
        ("NGS Draft Grades", "ngs"),
        ("Draft Pick", "pick"),
        ("Shrunk Bayes (6 controls, 0.35/√p)", "bayes_shrunk"),
        ("PBS Alone vs. Mean", "standalone"),
    ]:
        h_s = sp100[key]["heavy"]
        t_s = sp100[key]["tackle"]
        d_s = sp100[key]["all_dl"]
        model_rows.append(
            [
                label_name,
                f"{h_s['base_nll']:.5f} ({h_s['base_r2']:+.3f})",
                f"{h_s['delta_vs_controls']:+.2f} mnat ({h_s['aug_r2']:+.3f}, {h_s['positive']:.3f})",
                f"{t_s['delta_vs_controls']:+.2f} mnat ({t_s['aug_r2']:+.3f}, {t_s['positive']:.3f})",
                f"{d_s['delta_vs_controls']:+.2f} mnat ({d_s['aug_r2']:+.3f}, {d_s['positive']:.3f})",
            ]
        )
    write_md_table(
        "tableA2_model_comparison",
        "Table A2. Pre-draft (DL ≥ 280 lb) vs. Tackle vs. All-DL model comparison (n = 24, ≥ 100 snaps)",
        [
            "Model Family",
            "Base NLL (R²)",
            "+ Heavy-DL PBS ΔNLL (R², P>0)",
            "+ Tackle PBS ΔNLL (R², P>0)",
            "+ All-DL PBS ΔNLL (R², P>0)",
        ],
        model_rows,
        "Leave-one-class-out evaluation on 24 regulars (≥ 100 interior snaps); ΔNLL in millinats/snap.",
    )

    # Table A3: Zero-snap & High-PBS false-positive audit
    fp_audit = p13["false_positive_audit"]
    fp_rows = []
    for name in [
        "Junior Tafuna",
        "Joshua Farmer",
        "Fabien Lovett",
        "Keith Randolph",
        "Byron Murphy II",
        "T'Vondre Sweat",
        "Gervon Dexter",
        "Adetomiwa Adebawore",
        "Darius Robinson",
    ]:
        r = fp_audit[name]
        rd = f"Rd {r['draft_round']}" if r["draft_round"] is not None else "UDFA"
        arm = f"{r['arm_length']:.2f}\"" if r["arm_length"] is not None else "—"
        ath = f"{r['ngs_ath']:.0f}" if r["ngs_ath"] is not None else "—"
        prod = f"{r['ngs_prod']:.0f}" if r["ngs_prod"] is not None else "—"
        pr_str = (
            f"{r['clean_interior_blk_pressures']}/{r['clean_interior_snaps']} ({r['realized_blk_pr']:.1%})"
            if r["clean_interior_snaps"] > 0
            else "0 (unobserved)"
        )
        nfl_str = (
            f"{r['nfl_an_p95_mps2']:.2f} m/s² / {r['nfl_pocket_close_25_m']:.2f} m"
            if r["nfl_an_p95_mps2"] is not None
            else "N/A"
        )
        fp_rows.append(
            [
                name,
                f"{r['draft_year']} ({rd})",
                f"{r['weight']:.0f} lb / {arm}",
                f"{ath} / {prod}",
                f"{r['pb_p95_an_heavyz']:+.2f} ({r['heavy_movement_pct']:.1f})",
                f"{r['pb_force_an_N']:.0f}",
                pr_str,
                nfl_str,
            ]
        )
    write_md_table(
        "tableA3_false_positive_audit",
        "Table A3. Zero-snap & High-PBS false-positive audit",
        [
            "Prospect",
            "Class / Rd",
            "Wt / Arm",
            "NGS Ath / Prod",
            "Heavy-DL PBS (Pct)",
            "Force (N)",
            "Interior Snaps (PR)",
            "NFL 0–1.5 s Bend / 2.5 s Closure",
        ],
        fp_rows,
        "Audits zero-snap and high-PBS outliers against Combine length, NGS grades, and NFL tracking transfer.",
    )

    # Table A4: Physics vs. Frontier ML trajectory benchmarks (05_frontier_ml.json)
    ml = json.loads((ROOT / "metrics" / "05_frontier_ml.json").read_text(encoding="utf-8"))
    ml_rows = [
        [
            "Pre-draft Heavy-DL PBS alone (100+ snaps)",
            f"{b100['models']['heavy_pb']['nll']:.5f}",
            f"{b100['models']['heavy_pb']['delta_vs_mean']:+.2f}",
            f"{b100['models']['heavy_pb']['r2']:+.3f}",
        ],
        [
            "Shrunk Bayes + Heavy-DL PBS (6 controls)",
            f"{b100['models']['bayes_heavy_shrunk']['nll']:.5f}",
            f"{b100['models']['bayes_heavy_shrunk']['delta_vs_mean']:+.2f}",
            f"{b100['models']['bayes_heavy_shrunk']['r2']:+.3f}",
        ],
        [
            "6 Controls + Turning Accel aₙ (GLM)",
            f"{ml['reference']['an']['nll']:.5f}",
            f"{ml['reference']['an']['delta_vs_mean']:+.2f}",
            f"{ml['reference']['an']['r2']:+.3f}",
        ],
        [
            "6 Controls + Turning Force Fₙ (GLM)",
            f"{ml['reference']['force']['nll']:.5f}",
            f"{ml['reference']['force']['delta_vs_mean']:+.2f}",
            f"{ml['reference']['force']['r2']:+.3f}",
        ],
        [
            "TabPFN + Turning Accel aₙ",
            f"{ml['models']['pfn_an']['nll']:.5f}",
            f"{ml['models']['pfn_an']['delta_vs_mean']:+.2f}",
            f"{ml['models']['pfn_an']['r2']:+.3f}",
        ],
        [
            "ROCKET Ridge Convolutions (raw trajectory)",
            f"{ml['models']['rocket_ridge']['nll']:.5f}",
            f"{ml['models']['rocket_ridge']['delta_vs_mean']:+.2f}",
            f"{ml['models']['rocket_ridge']['r2']:+.3f}",
        ],
        [
            "TabPFN Base (6 controls)",
            f"{ml['models']['pfn_base']['nll']:.5f}",
            f"{ml['models']['pfn_base']['delta_vs_mean']:+.2f}",
            f"{ml['models']['pfn_base']['r2']:+.3f}",
        ],
        [
            "Lévy Area Signature (controls + path)",
            f"{ml['models']['levy']['nll']:.5f}",
            f"{ml['models']['levy']['delta_vs_mean']:+.2f}",
            f"{ml['models']['levy']['r2']:+.3f}",
        ],
        [
            "Optimal Transport (controls + path)",
            f"{ml['models']['ot']['nll']:.5f}",
            f"{ml['models']['ot']['delta_vs_mean']:+.2f}",
            f"{ml['models']['ot']['r2']:+.3f}",
        ],
        [
            "Path Log-Signatures (controls + path)",
            f"{ml['models']['logsig']['nll']:.5f}",
            f"{ml['models']['logsig']['delta_vs_mean']:+.2f}",
            f"{ml['models']['logsig']['r2']:+.3f}",
        ],
    ]
    write_md_table(
        "tableA4_frontier_ml_benchmarks",
        "Table A4. Physics vs. Frontier ML trajectory benchmarks (n = 24, ≥ 100 snaps)",
        ["Model", "Held-out NLL", "ΔNLL vs. Mean (mnat)", "Weighted R²"],
        ml_rows,
        "Source: artifacts/metrics/05_frontier_ml.json and leave-one-class-out benchmark (n = 24 regulars, 6,665 snaps).",
    )


def main():
    b = json.loads((ROOT / "web_bundle.json").read_text(encoding="utf-8"))
    people = {p["display_name"]: p for p in b["players"]}
    OUT.mkdir(exist_ok=True)
    TAB.mkdir(exist_ok=True)
    # Remove any legacy or SVG files from artifacts/figures/
    for stale in OUT.glob("*.svg"):
        stale.unlink()
    for stale in [
        "fig3_drills_and_benchmark.png",
        "fig4_survival_race.png",
        "fig5_nfl_trench_duel.gif",
        "fig5_combine_to_nfl_transfer.png",
        "fig6_transfer_and_pocket_depth.png",
        "fig6_scouting_quadrant.png",
        "fig7_gm_backtest.png",
    ]:
        p_stale = OUT / stale
        if p_stale.exists():
            p_stale.unlink()
    apply_editorial_style()
    tables(b)
    availability(b, people)
    models(b)
    timing(b)
    timing_appendix(b)
    trench_duel(b)
    transfer_and_depth(b, people)
    quadrant(b, people)
    hero(b, people)
    cover_card(b, people)

    for key in [*(str(i) for i in range(1, 8)), "A1", "cover"]:
        if key == "cover":
            files = [OUT / "cover_card.png"]
        else:
            files = sorted(OUT.glob(f"fig{key}_*"))
        REPORT[key]["sha256"] = {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files
        }
    (ROOT / "layout_checks.json").write_text(
        json.dumps(REPORT, indent=2) + "\n", encoding="utf-8"
    )
    print(
        "Verified 7 main figures, Appendix Figure A1, 16:9 cover card, and 5 Markdown tables."
    )


if __name__ == "__main__":
    main()
