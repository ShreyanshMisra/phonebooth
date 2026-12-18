"""Render the six publication figures and both tables from the verified bundle."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse
from matplotlib.text import Text
from matplotlib.ticker import NullFormatter, PercentFormatter
from phonebooth.style import MONO, PALETTE, SERIF, apply_academic_style
from PIL import Image

ROOT = Path("artifacts")
OUT = ROOT / "figures"
TAB = ROOT / "tables_kaggle"
NAMES = [
    "",
    "hero_phonebooth",
    "opt_out_cliff",
    "drills_and_benchmark",
    "survival_race",
    "scouting_quadrant",
    "gm_backtest",
]
BLUE, RUST, GOLD, GRAY, INK, GRID = [
    PALETTE[k] for k in ["cobalt", "rust", "ochre", "muted", "ink", "grid"]
]
W = 10.5
REPORT = {}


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
    serif=False,
    *,
    fontsize=None,
):
    return fig.text(
        x,
        y,
        s,
        ha=ha,
        va="center",
        fontsize=size * 0.8 if fontsize is None else fontsize,
        color=c,
        fontweight="bold" if bold else "normal",
        **(
            {"fontfamily": SERIF if serif else MONO}
            if serif or mono
            else {"fontfamily": ["IBM Plex Sans", "DejaVu Sans"]}
        ),
    )


def page(title, subtitle, h=7.6):
    fig = plt.figure(figsize=(W, h * 0.86))
    label(fig, 0.035, 0.923, title, 22, INK, True, serif=True)
    label(fig, 0.035, 0.847, subtitle, 12, GRAY)
    fig.add_artist(
        Line2D(
            [0.035, 0.965],
            [0.79, 0.79],
            transform=fig.transFigure,
            color="#CDCBC3",
            lw=0.8,
        )
    )
    return fig


def panel(fig, x, title):
    label(fig, x, 0.735, title, 14, BLUE, True)


def axes(f, box, lim, ylim, grid="x"):
    a = f.add_axes(box, facecolor=PALETTE["paper"])
    a.set(xlim=lim, ylim=ylim, yticks=[])
    a.spines["left"].set_visible(False)
    a.grid(False)
    if grid:
        a.grid(axis=grid, color=GRID)
    a.tick_params(labelsize=8, length=0, pad=6)
    return a


def verify(f, i):
    f.canvas.draw()
    rend = f.canvas.get_renderer()
    items = []
    for text in f.findobj(Text):
        if not text.get_visible() or not text.get_text().strip():
            continue
        b = text.get_window_extent(rend)
        if b.width <= 0 or b.height <= 0:
            continue
        if b.x0 < 0 or b.y0 < 0 or b.x1 > f.bbox.width or b.y1 > f.bbox.height:
            raise ValueError((i, "outside", text.get_text(), b))
        for t, q in items:
            if b.overlaps(q):
                raise ValueError((i, "overlap", text.get_text(), t, b, q))
        items.append((text.get_text(), b))
    for title, box in items:
        for ax in f.axes:
            for spine in ax.spines.values():
                if spine.get_visible() and spine.get_window_extent(rend).overlaps(box):
                    raise ValueError((i, "border", title))
    REPORT[str(i)] = {
        "labels_checked": len(items),
        "overlaps": 0,
        "outside": 0,
        "border": 0,
    }


def save(f, i):
    verify(f, i)
    for ext in ["png", "svg"]:
        f.savefig(
            OUT / f"fig{i}_{NAMES[i]}.{ext}",
            dpi=180,
            metadata={"Date": None} if ext == "svg" else None,
        )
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


def outcome(p):
    n = p["clean_interior_snaps"]
    return (
        f"{p['clean_interior_blk_pressures']}/{n} ({p['realized_blk_pr']:.2%})"
        if n
        else "— (0 opps)"
    )


def split_line(x, y, t):
    gaps = np.where(np.diff(t) > 0.11)[0] + 1
    return np.insert(x, gaps, np.nan), np.insert(y, gaps, np.nan)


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
    limit = np.ceil(
        max(
            abs(v) * 0.9144
            for p in pair
            for drill in ["FOUR", "BODY"]
            for k in ["a_t", "a_n"]
            for v in track(b, p, drill)[k]
        )
        + 0.6
    )
    f = page(
        "Two first-round picks in Four-Bag Agility",
        f"At peak acceleration Murphy carried {peaks[0]['peak_speed']:.2f} m/s. Robinson cut tighter ({peaks[1]['curvature']:.2f} m⁻¹) at {peaks[1]['peak_speed']:.2f} m/s. Dashed lines mark p95.",
        8,
    )
    for x, title in [
        (0.035, "Player   /   NFL pressure"),
        (0.267, "Four-Bag path (yd)"),
        (0.54, "Turning magnitude (m/s²)"),
        (0.801, "Acceleration (m/s²)"),
    ]:
        label(f, x, 0.737, title, 12, BLUE, True)
    states = []
    for p, tr, c, y in zip(pair, tracks, [BLUE, RUST], [0.45, 0.145], strict=True):
        label(f, 0.035, y + 0.19, p["display_name"], 16, c, True, serif=True)
        label(
            f,
            0.035,
            y + 0.137,
            f"{p['weight']:.0f} lb    /    Pick {p['draft_overall_pick']:.0f}",
            11,
            GRAY,
        )
        label(f, 0.035, y + 0.088, outcome(p), 13, INK, True)
        label(
            f,
            0.035,
            y + 0.035,
            f"Four-Bag p95   {p['fb_p95_an_mps2']:.2f} m/s²",
            10.6,
            c,
            True,
        )
        label(
            f,
            0.035,
            y - 0.007,
            f"Two-drill mean  {p['pb_phys_an_mps2']:.2f} m/s²",
            10.6,
        )
        x, z = coords(tr)
        t = np.array(tr["t"])
        at, an = np.array(tr["a_t"]) * 0.9144, np.array(tr["a_n"]) * 0.9144
        # Show the bag work through the apex, plus two samples of the exit.
        stop = int(np.argmax(z)) + 3
        a = axes(f, [0.255, y, 0.244, 0.215], [-4, 5.5], [-2.5, 4.5])
        a.set_aspect("equal")
        a.set_xticks([-2, 0, 2, 4])
        a.axhline(0, color=GRID, ls="--")
        a.plot(
            x[:stop],
            z[:stop],
            color="#8999a5",
            ls=(0, (0.6, 1.5)),
            lw=1.8,
            dash_capstyle="round",
        )
        (line,) = a.plot([], [], lw=2.5, c=c, solid_capstyle="round")
        (dot,) = a.plot([], [], "o", ms=7, mec=c, mew=2, mfc="white", zorder=6)
        vector = a.annotate(
            "",
            xy=(0, 0),
            xytext=(0, 0),
            arrowprops={
                "arrowstyle": "-|>",
                "color": c,
                "lw": 2,
                "shrinkA": 0,
                "shrinkB": 0,
            },
            zorder=5,
        )
        s = axes(f, [0.545, y, 0.214, 0.212], [0, 10.3], [0, 6.5])
        s.set(
            xticks=[0, 2, 4, 6, 8, 10],
            xticklabels=["0", "2", "4", "6", "8", "10 s"],
            yticks=[0, 2, 4, 6],
        )
        if p == pair[0]:
            window = t[abs(an) >= tr["p95_an"]]
            a.scatter(
                x[abs(an) >= tr["p95_an"]],
                z[abs(an) >= tr["p95_an"]],
                color=GOLD,
                s=32,
                zorder=2,
            )
            s.axvspan(window.min(), window.max(), color=GOLD, alpha=0.26)
            label(
                f,
                0.54,
                y + 0.238,
                f"{window.min():.1f}–{window.max():.1f} s",
                10,
                "#9A6315",
                True,
            )
        s.plot(*split_line(t, abs(an), t), color=c, lw=1.5, alpha=0.7)
        s.scatter(t, abs(an), s=6, c=c)
        s.axhline(tr["p95_an"], ls="--", c=c)
        pointer = s.axvline(0, color=GRAY, lw=1)
        (tip,) = s.plot([], [], "o", ms=8, c=c, mec="white")
        r = axes(f, [0.801, y, 0.155, 0.212], [-limit, limit], [-limit, limit], None)
        r.set_aspect("equal")
        r.set(xticks=[-limit, 0, limit], yticks=[-limit, 0, limit])
        r.axvline(0, c=GRID)
        r.axhline(0, c=GRID)
        r.set_ylabel("Normal", fontsize=8)
        r.add_patch(
            plt.Circle((0, 0), limit * 0.95, fill=False, ls="--", color="#C4C8CB")
        )
        vals, vec = np.linalg.eigh(np.cov([at, an]))
        r.add_patch(
            Ellipse(
                (at.mean(), an.mean()),
                *2 * np.sqrt(vals),
                angle=np.degrees(np.arctan2(*vec[::-1, 0])),
                fc=c,
                alpha=0.21,
            )
        )
        r.scatter(at, an, c=c, s=6, alpha=0.4)
        (md,) = r.plot([], [], "o", ms=9, c=c, mec="white")
        readout = label(f, 0.76, y + 0.238, "", 10, c, mono=True, ha="right")
        states.append(
            (t, x, z, at, an, line, dot, pointer, tip, md, readout, stop, vector)
        )

    label(f, 0.267, 0.693, "Arrow shows aₙ", 9, GRAY)
    label(f, 0.965, 0.693, "Horizontal = tangential", 9, GRAY, ha="right")
    clock = label(f, 0.76, 0.066, "t = 00.0 s", 11, BLUE, True, True, ha="right")
    frames = []
    for j in range(round(max(t["t"][-1] for t in tracks) * 10) + 1):
        tm = j / 10
        clock.set_text(f"t = {tm:04.1f} s")
        for (
            t,
            x,
            z,
            at,
            an,
            line,
            dot,
            pointer,
            tip,
            md,
            readout,
            stop,
            vector,
        ) in states:
            k = t.searchsorted(tm, side="right") - 1
            retained = abs(t[k] - tm) < 0.01
            readout.set_color(line.get_color() if retained else "#555E6B")
            readout.set_text(
                f"Live {abs(an[k]):.2f} m/s²"
                if retained
                else "End"
                if tm > t[-1]
                else "Gap"
            )
            end = min(k + 1, stop)
            line.set_data(*split_line(x[:end], z[:end], t[:end]))
            live = k < stop and retained
            left = k - 1 if k and t[k] - t[k - 1] < 0.11 else k
            right = k + 1 if k + 1 < len(t) and t[k + 1] - t[k] < 0.11 else k
            dx, dz = x[right] - x[left], z[right] - z[left]
            length = np.hypot(dx, dz)
            vector.set_visible(live and length > 0)
            if live and length:
                # Shorten the arrow along its normal at the padded plot edges.
                direction = np.sign(an[k]) * np.array([-dz, dx]) / length
                origin = np.array([x[k], z[k]])
                reach = 1.65
                bounds = (vector.axes.get_xlim(), vector.axes.get_ylim())
                for pos, component, (lo, hi) in zip(
                    origin, direction, bounds, strict=True
                ):
                    if component:
                        edge = hi - 0.25 if component > 0 else lo + 0.25
                        reach = min(reach, (edge - pos) / component)
                vector.set_position(origin)
                vector.xy = origin + direction * max(0, reach)
            dot.set_data([x[k]], [z[k]])
            dot.set_visible(live)
            pointer.set_xdata([tm, tm])
            for obj, u, v in [(tip, t, abs(an)), (md, at, an)]:
                obj.set_data([u[k]], [v[k]])
                obj.set_visible(abs(t[k] - tm) < 0.01)
        verify(f, 1)
        im = Image.fromarray(np.asarray(f.canvas.buffer_rgba())[:, :, :3])
        if not frames:
            palette = im.quantize(192)
        frames.append(im.quantize(palette=palette, dither=Image.Dither.NONE))
    path = OUT / "fig1_hero_phonebooth.gif"
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        duration=[100] * (len(frames) - 1) + [1800],
        loop=0,
        optimize=True,
    )
    assert path.stat().st_size < 5000000
    plt.close(f)


def availability(b, people):
    rates = b["agility"]
    yrs = sorted(set(rates) - {"pooled"})
    last = rates[yrs[-1]]["rates"]
    f = page(
        "Most 2025 tackles lacked a timed agility result",
        f"In 2025, {last['either']:.1%} missed at least one timed test and {last['both']:.1%} missed both. Every player had a tracked positional drill.",
    )
    panel(f, 0.035, "A    Missing results by Combine class")
    panel(f, 0.535, "B    Acceleration and direction")
    a = axes(f, [0.08, 0.20, 0.405, 0.465], [-0.12, 2.89], [0, 1], "y")
    a.tick_params(axis="x", pad=11)
    a.set(
        xticks=range(3),
        xticklabels=[f"{y}  (n={rates[y]['n']})" for y in yrs],
        yticks=np.arange(6) / 5,
    )
    a.yaxis.set_major_formatter(PercentFormatter(1, 0))
    for key, title, c, m, dy in [
        ("three", "Three-cone", RUST, "o", 0.05),
        ("shuttle", "Shuttle", "#855316", "s", -0.04),
        ("bc", "Body Control Drill", "#2758B8", "o", 0.058),
        ("fb", "Four-Bag", BLUE, "^", 0.029),
    ]:
        values = [rates[y]["rates"][key] for y in yrs]
        a.plot(
            range(3),
            values,
            marker=m,
            color=c,
            lw=2,
            ls="--" if key == "bc" else "-",
            clip_on=False,
            ms=12 if key == "bc" else 7,
            mfc="white" if key == "bc" else c,
            zorder=4 if key == "fb" else 3,
        )
        a.text(
            2.08,
            values[-1] + dy,
            f"{title} {values[-1]:.1%}",
            c=c,
            va="center",
            fontsize=8,
            fontweight="bold",
        )
    label(
        f,
        0.06,
        0.124,
        "Both positional drills had 0% missing in 2023 and 2024.",
        10,
        GRAY,
    )
    for key, title, bot in [
        ("FOUR", "Four-Bag Agility", 0.47),
        ("BODY", "Body Control Drill", 0.225),
    ]:
        t = track(b, people["Byron Murphy II"], key)
        x, y = coords(t)
        q = f.add_axes([0.512, bot - 0.016, 0.258, 0.239])
        q.axis("off")
        q.set_aspect("equal")
        q.plot(*split_line(x, y, t["t"]), c=BLUE, lw=2)
        q.scatter(x, y, c=BLUE, s=9)
        q.plot(x[0], y[0], "o", mfc="white", mec=BLUE, ms=9)
        q.plot(x[-1], y[-1], "s", c=BLUE)
        # Illustrate orthogonal directions at a recorded turn using local path tangent.
        j = np.argmax(abs(np.array(t["a_n"])))
        v = np.array([x[j + 1] - x[j - 1], y[j + 1] - y[j - 1]])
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
                arrowprops={"arrowstyle": "-|>", "lw": 2.5, "color": c},
                annotation_clip=False,
            )
        q.set_xlim(min(min(x) - 1, origin[0] - 4), max(max(x) + 1, origin[0] + 4))
        q.set_ylim(min(min(y) - 1.5, origin[1] - 4), max(max(y) + 1.5, origin[1] + 4))
        label(f, 0.777, bot + 0.166, title, 13, INK, True)
        if key == "BODY":
            continue
        label(f, 0.777, bot + 0.112, "v    Direction of travel", 11, BLUE, True)
        label(f, 0.777, bot + 0.067, "aₜ   Brake against travel", 11, "#9A6315", True)
        label(f, 0.777, bot + 0.022, "aₙ   Redirect  (v × ω)", 11, RUST, True)
    label(
        f,
        0.536,
        0.14,
        "Speed tells us how fast. Normal acceleration tells us how sharply",
        10,
        GRAY,
    )
    label(
        f,
        0.536,
        0.108,
        "the path bends at that speed. Circle = start, square = finish.",
        10,
        GRAY,
    )
    save(f, 2)


def models(b):
    high = b["benchmarks"]["100"]
    low = b["benchmarks"]["20"]
    f = page(
        "The scouting comparison changes with missing measurements",
        "Ranks adjust for six controls. Held-out R² weights interior opportunities. The complete group has all five traditional measurements.",
    )
    panel(f, 0.035, "A    Six drills and interior pressure rate")
    panel(f, 0.535, "B    Held-out weighted R²")
    lookup = {
        "BODY_CONTROL_DRILL": "Body Control Drill",
        "FOUR_BAG_AGILITY_DRILL": "Four-Bag Agility",
        "RUN_AND_CLUB_DRILL": "Run & Club",
        "PASS_RUSH_DRILL": "Pass Rush",
        "FRONT_START_WAVE_DRILL_AND_LATERAL_REACTION": "Front-Start Wave",
        "RUN_THE_HOOP_DRILL": "Run the Hoop",
    }
    assert set(lookup) == set(high["drills"])
    a = axes(f, [0.226, 0.24, 0.165, 0.39], [-0.08, 0.72], [-0.55, 5.55])
    a.set_xticks([0, 0.2, 0.4, 0.6])
    chosen = [v["selected"] for v in high["nested"]["folds"].values()]
    ranking = sorted(lookup, key=lambda x: -high["drills"][x]["rate"]["rho"])
    recovered = sum(set(pair) == set(ranking[:2]) for pair in chosen)
    for i, key in enumerate(ranking):
        v = high["drills"][key]["rate"]["rho"]
        w = low["drills"][key]["rate"]["rho"]
        c = BLUE if all(key in pair for pair in chosen) else GRAY
        y = 5 - i
        a.plot([w, v], [y, y], lw=2, c=c, clip_on=False)
        a.plot(w, y, "o", mfc="white", mec=c, mew=2, ms=9, clip_on=False)
        a.plot(v, y, "o", c=c, ms=9, clip_on=False)
        a.text(
            -0.13,
            y,
            f"{lookup[key]}   {high['drills'][key]['rate']['n']}/{low['drills'][key]['rate']['n']}",
            ha="right",
            va="center",
            color=c,
            fontsize=10.5,
            fontweight="bold" if c == BLUE else "normal",
        )
        a.text(
            0.75,
            y,
            f"{v:+.2f}  {w:+.2f}",
            va="center",
            fontfamily=MONO,
            fontsize=10.5,
            color=c,
        )
    a.plot(
        [-0.99, -1, -1, -0.99],
        [5.2, 5.2, 3.8, 3.8],
        clip_on=False,
        lw=2,
        c=BLUE,
    )
    label(f, 0.035, 0.663, "Drill and n at 100+ / 20+", 11, GRAY)
    label(f, 0.398, 0.663, "● 100+   ○ 20+", 10, GRAY)
    label(
        f,
        0.035,
        0.16,
        f"Top two individual drills recovered in {recovered}/{len(chosen)} folds.",
        11,
        BLUE,
        True,
    )
    label(
        f,
        0.035,
        0.117,
        f"Best of 15 pairs in {sum(set(z['selected']) == set(ranking[:2]) for z in high['pairs']['folds'].values())}/3 folds. Hoop replaced Four-Bag in 2024.",
        10,
        GRAY,
    )
    complete = high["complete"]["traditional"]
    m = high["models"]
    rows = [
        (
            "Traditional (24)",
            m["traditional"]["r2"],
            m["traditional_dt"]["r2"],
            m["traditional_dl"]["r2"],
        ),
        (
            "Traditional (19)",
            complete["r2"]["base"],
            complete["r2"]["dt"],
            complete["r2"]["dl"],
        ),
        ("NGS + PB", m["ngs"]["r2"], m["ngs_dt"]["r2"], m["ngs_dl"]["r2"]),
        ("Draft pick + PB", m["pick"]["r2"], m["pick_dt"]["r2"], m["pick_dl"]["r2"]),
        ("Bayesian + PB", None, m["bayes"]["r2"], m["bayes_dl"]["r2"]),
        ("PB alone¹", None, m["pb"]["r2"], m["dl_pb"]["r2"]),
    ]
    q = axes(f, [0.665, 0.215, 0.138, 0.42], [-0.72, 0.70], [-0.5, 5.5])
    q.set_xticks([-0.6, 0, 0.6])
    q.axvline(0, c=GRAY, lw=1)
    q.axvline(m["mean"]["r2"], c=GOLD, lw=1.5, ls="--")
    cols = [(0.857, "Base", GRAY), (0.912, "Tackle", BLUE), (0.969, "All DL", RUST)]
    label(f, 0.535, 0.664, "24 full   /   19 complete", 10, GRAY)
    for x, title, c in cols:
        label(f, x, 0.664, title, 10, c, True, ha="right")
    for i, (title, base, t, dl) in enumerate(rows):
        y = 5 - i
        h = 0.215 + 0.42 * (y + 0.5) / 6
        label(f, 0.535, h, title, fontsize=10.5)
        values = [v for v in (base, t, dl) if v is not None]
        q.plot([min(values), max(values)], [y, y], lw=1, color=GRAY)
        q.vlines([t, dl], [y, y - 0.12], [y + 0.12, y], lw=1, color=GRAY)
        for (x, _, c), v, marker in zip(
            cols, [base, t, dl], ["o", "o", "D"], strict=True
        ):
            if v is not None:
                # Keep close estimates distinct without shifting their R² coordinates.
                offset = {GRAY: 0, BLUE: 0.12, RUST: -0.12}[c]
                q.plot(v, y + offset, marker, ms=6, c=c)
                label(f, x, h, f"{v:+.3f}", c=c, fontsize=10.5, mono=True, ha="right")
    label(
        f,
        0.535,
        0.117,
        "¹ Exploratory. Gold line = training mean. Gray dots omit PB.",
        10,
        GRAY,
    )
    save(f, 3)


def timing(b):
    s = b["survival"]
    f = page(
        "Higher tackle PB scores go with earlier individual pressure",
        "Quartiles use 42 observed DT/NTs. Pressure wins tied stops. The rookie association was strongest in 2024.",
    )
    panel(f, 0.035, "A    Pressure through four seconds")
    panel(f, 0.518, "B    Hazard ratio per SD of PB")
    groups = [
        ("top", "Upper quarter", BLUE),
        ("middle", "Middle half", GRAY),
        ("bottom", "Lower quarter", RUST),
    ]
    a = axes(
        f,
        [0.082, 0.22, 0.39, 0.331],
        [0, 4],
        [0, max(max(r["high"]) for r in s["curves"].values()) * 1.06],
        "y",
    )
    a.yaxis.set_major_formatter(PercentFormatter(1, 0))
    a.set_yticks(np.arange(0, a.get_ylim()[1], 0.02))
    a.tick_params(axis="x", pad=11)
    a.set_xticks(range(5), [f"{j} s" for j in range(5)])
    a.axvline(s["throw_mean"], ls=":", lw=2, c=GOLD)
    a.axvline(3, lw=1, c="#A5ADB4")
    for j, (tag, title, c) in enumerate(groups):
        v = s["curves"][tag]
        a.step(v["t"], v["cif"], where="post", lw=2, c=c)
        a.fill_between(v["t"], v["low"], v["high"], step="post", alpha=0.13, color=c)
        a.plot(3, v["at3"], "o", mec="white", c=c)
        y = 0.671 - 0.044 * j
        label(f, 0.044, y, title, 11, c, True)
        label(
            f, 0.169, y, f"{v['players']} players   /   {v['snaps']:,} snaps", 10.8, c
        )
        label(f, 0.466, y, f"{v['at3']:.2%} at 3 s", 10.8, c, True, ha="right")
    label(
        f,
        0.044,
        0.127,
        f"Dotted line = mean observed throw time ({s['throw_mean']:.2f} s).",
        10,
        GRAY,
    )
    rows = [
        ("Strict (4 s)", s["strict"]["all"]),
        ("Stop wins ties", s["sensitivity"]["reverse"]),
        ("Four rushers", s["strict"]["four"]),
        ("Five or more", s["strict"]["blitz"]),
        ("Interaction", s["strict"]["interaction"]),
        ("Rookies ≥ 40", s["strict"]["rookie"]),
        *[(f"Rookies {y}", v["strict"]) for y, v in sorted(s["rookie_years"].items())],
        ("Omit 2024", s["sensitivity"]["omit2024"]),
    ]
    q = axes(f, [0.734, 0.218, 0.096, 0.426], [0.69, 3.5], [-0.55, 9.55])
    q.set_xscale("log")
    q.set_xticks([0.8, 1, 1.5, 2, 3], [".8", "1", "1.5", "2", "3"])
    q.xaxis.set_minor_formatter(NullFormatter())
    q.tick_params(which="minor", length=0)
    q.axvline(1, c=GRAY, ls="--")
    label(f, 0.518, 0.671, "Players / snaps / pressures", 10, GRAY)
    label(f, 0.965, 0.671, "HR [95% CI]", 10, GRAY, ha="right")
    for j, (title, v) in enumerate(rows):
        y = 0.218 + 0.426 * (9.55 - j) / 10.1
        c = RUST if j in [4, 7] else BLUE
        label(f, 0.518, y, title, 10.3, c, True)
        label(
            f,
            0.722,
            y,
            f"{v['players']} / {v['n']:,} / {v['k']}",
            9.8,
            GRAY,
            mono=True,
            ha="right",
        )
        lo, hi = v["ci95"]
        assert 0.69 <= lo <= hi <= 3.5
        q.plot([lo, hi], [9 - j] * 2, c=c, lw=2)
        q.plot(v["hr"], 9 - j, "o", c=c, ms=7)
        label(
            f,
            0.965,
            y,
            f"{v['hr']:.3f} [{lo:.2f}, {hi:.2f}]",
            10,
            c,
            mono=True,
            ha="right",
        )
    label(f, 0.518, 0.12, "Common snap SD and controls including throw time.", 10, GRAY)
    save(f, 4)


def quadrant(b, people):
    rows = [p for p in b["players"] if p["clean_interior_snaps"]]
    lo, hi = np.quantile([p["realized_blk_pr"] for p in rows], [1 / 3, 2 / 3])
    f = page(
        "A heavier tackle can generate more force at a lower acceleration",
        f"{len(rows)} observed, {len(people) - len(rows)} unobserved including No. 3 Junior Tafuna. Dashed curves show equal force. Black rings mark missing agility.",
        8.3,
    )
    label(f, 0.039, 0.731, f"Lower ≤ {lo:.2%}", 11, RUST, True)
    label(f, 0.166, 0.731, "Middle third", 11, GRAY, True)
    label(f, 0.272, 0.731, f"Upper ≥ {hi:.2%}", 11, BLUE, True)
    label(f, 0.42, 0.731, "Opportunities", 10, GRAY)

    def size(n):
        return 24 + 0.24 * n

    for j, n in enumerate([100, 400, 800]):
        x = 0.515 + j * 0.055
        f.add_artist(
            Line2D(
                [x],
                [0.731],
                marker="o",
                ms=np.sqrt(size(n)),
                color="#819499",
                transform=f.transFigure,
            )
        )
        label(f, x + 0.012, 0.731, str(n), 10)
    a = axes(f, [0.083, 0.196, 0.56, 0.484], [276, 377], [2.95, 5.95], "y")
    a.set_xticks(range(280, 377, 20))
    a.set_yticks([3, 3.5, 4, 4.5, 5, 5.5])
    a.set_ylabel("Turning acceleration (m/s²)")
    label(f, 0.356, 0.123, "Combine weight (lb)", 11, GRAY, ha="center")
    for force in [550, 650, 750, 825]:
        x = np.linspace(276, 368)
        a.plot(x, force / (x * 0.453592), color=GOLD, ls=(0, (4, 4)), lw=1, alpha=0.76)
        a.text(
            370,
            force / (370 * 0.453592),
            f"{force} N",
            color="#815119",
            va="center",
            fontsize=9,
        )
    # Pack markers in screen space. Preserve true positions with fine leaders.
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
                lw=0.85,
                zorder=3,
            )
            a.scatter(p["weight"], p["pb_phys_an_mps2"], s=5, color=INK, zorder=3)
        c = (
            RUST
            if p["realized_blk_pr"] <= lo
            else BLUE
            if p["realized_blk_pr"] >= hi
            else "#83929E"
        )
        a.scatter(
            *xy,
            s=size(p["clean_interior_snaps"]),
            c=c,
            alpha=0.86,
            edgecolor=INK if p["missing_either"] else "white",
            lw=1.5,
            zorder=4,
        )
    label(
        f,
        0.685,
        0.729,
        "Selected players   /   pressures per opportunity",
        11,
        BLUE,
        True,
    )
    for i, (name, offset) in enumerate(
        [
            ("Byron Murphy II", (20, 18)),
            ("T'Vondre Sweat", (-8, 22)),
            ("Ruke Orhorhoro", (-24, 16)),
            ("Gervon Dexter", (21, -21)),
            ("Joshua Farmer", (3, 26)),
            ("Alfred Collins", (21, -9)),
            ("Darius Robinson", (22, -12)),
        ]
    ):
        p = people[name]
        y = 0.658 - i * 0.078
        c = RUST if p["realized_blk_pr"] <= lo else BLUE
        start = a.transData.transform(shown[name])
        for angle in np.arange(0, 360, 10):
            rad = np.radians(angle)
            vector = (
                np.array([[np.cos(rad), -np.sin(rad)], [np.sin(rad), np.cos(rad)]])
                @ offset
            )
            end = start + vector * f.dpi / 72
            if (
                all(
                    np.linalg.norm(start - other) < 0.01
                    or (
                        distance(start, end, other) > r + 2
                        and np.linalg.norm(end - other) > r + 12 * f.dpi / 72
                    )
                    for other, r in marks
                )
                and all(distance(u, v, end) > 10 * f.dpi / 72 for u, v in leaders)
                and a.bbox.contains(*end)
            ):
                break
        else:
            raise ValueError(name)
        marks.append((end, 9 * f.dpi / 72))
        leaders.append((start, end))
        a.annotate(
            str(i + 1),
            shown[name],
            xytext=vector,
            textcoords="offset points",
            ha="center",
            va="center",
            fontsize=9,
            color="white",
            bbox={"boxstyle": "circle,pad=.28", "fc": c, "ec": "white"},
            arrowprops={"arrowstyle": "-", "color": c, "lw": 1.1},
        )
        label(f, 0.686, y, f"{i + 1}   {name}", fontsize=11.5, c=c, bold=True)
        label(
            f,
            0.692,
            y - 0.032,
            f"{p['weight']:.0f} lb / {p['pb_force_an_N']:.0f} N / {outcome(p)}",
            fontsize=11,
            mono=True,
        )
    p = people["Joshua Farmer"]
    label(
        f,
        0.686,
        0.112,
        f"Farmer turned at {p['pb_phys_an_mps2']:.2f} m/s² but finished in the lower third.",
        10,
        GRAY,
    )
    save(f, 5)


def backtest(b):
    pop = b["decisions"]["missing"]
    delta = pop["loco"]["gm"]["top"]["differences"]
    f = page(
        "Higher pressure rates can come with fewer pressures",
        f"Among players missing timed agility, 11 of 35 selected. Pooled gain {delta['rate']['delta'] * 100:+.2f} percentage points and {delta['production']['delta']:+.2f} pressures per selection.",
    )
    for x, title, records in [
        (
            0.035,
            "A    Class held out",
            [
                ("Pooled", pop["loco"]),
                *[(y, v["loco"]) for y, v in sorted(pop["years"].items())],
            ],
        ),
        (
            0.528,
            "B    Trained on earlier seasons",
            [(y, pop["years"][y]["prior"]) for y in ["2024", "2025"]],
        ),
    ]:
        panel(f, x, title)
        q = axes(f, [x + 0.235, 0.145, 0.205, 0.475], [0, 0.20], [0.145, 0.62])
        q.set_xticks([0, 0.05, 0.1, 0.15, 0.2], ["0%", "5%", "10%", "15%", "20%"])
        q.spines["bottom"].set_visible(True)
        q.tick_params(axis="x", length=4)
        label(f, x, 0.66, "Class", 10, GRAY)
        label(f, x + 0.146, 0.66, "Pressures / opps", 10, GRAY, ha="right")
        label(f, x + 0.22, 0.66, "Rate", 10, GRAY, ha="right")
        label(f, x + 0.336, 0.66, "Pressure rate (95% CI)", 10, GRAY, ha="center")
        if title.startswith("B"):
            records.append(("Rookie", pop["rookie"]))
            label(
                f, x, 0.35, "Same held-out lists, rookie outcomes only", 11, BLUE, True
            )
        for j, (year, rec) in enumerate(records):
            y = 0.59 - j * 0.12 - (0.065 if year == "Rookie" else 0)
            diff = rec["gm"]["top"]["k"] - rec["base"]["top"]["k"]
            label(f, x, y + 0.009, year, 11, INK, True)
            label(
                f, x, y - 0.028, f"{diff:+.0f} total" if diff else "Same four", 9, GRAY
            )
            for k, key in enumerate(["base", "gm"]):
                r = rec[key]["top"]
                c = GRAY if k == 0 else BLUE
                h = y - 0.038 * k
                label(f, x + 0.059, h, "Base" if not k else "+ PB", 9, c, True)
                label(
                    f,
                    x + 0.15,
                    h,
                    f"{r['k']:.0f}/{r['snaps']:,.0f}",
                    9,
                    c,
                    mono=True,
                    ha="right",
                )
                label(f, x + 0.218, h, f"{r['rate']:.2%}", 10, c, mono=True, ha="right")
                if k:
                    label(
                        f,
                        x + 0.059,
                        y - 0.073,
                        f"Observed {rec['base']['top']['observed']}/{r['selected']} base, {r['observed']}/{r['selected']} + PB",
                        8,
                        GRAY,
                    )
                lo, hi = r["intervals"]["rate"]["ci95"]
                assert 0 <= lo <= hi <= 0.2
                q.hlines(h, lo, hi, color=c, lw=1.7)
                q.vlines([lo, hi], h - 0.006, h + 0.006, color=c, lw=1)
                q.plot(r["rate"], h, "o", ms=6, c=c)
    save(f, 6)


def table(stem, title, cols, rows, note):
    df = pd.DataFrame(rows, columns=cols)
    df.to_csv(TAB / (stem + ".csv"), index=False)
    lines = [
        "### " + title,
        "",
        "| " + " | ".join(cols) + " |",
        "|" + "---|" * len(cols),
    ]
    lines += ["| " + " | ".join(map(str, row)) + " |" for row in rows]
    markdown = "\n".join([*lines, "", "*" + note + "*", ""])
    path = TAB / (stem + ".md")
    if stem == "table1_scouting_board" and path.exists():
        if path.read_text() != markdown:
            raise ValueError("Scouting board differs from the verified table")
        return
    if not path.exists() or path.read_text() != markdown:
        path.write_text(markdown)


def tables(b):
    ordered = sorted(b["players"], key=lambda p: p["movement_rank"])
    rows = []
    for p in ordered[:5] + ordered[-5:]:
        timed = (
            "Neither"
            if p["missing_both"]
            else "Shuttle only"
            if p["three_cone"] is None
            else "Cone only"
            if p["short_shuttle"] is None
            else "Both"
        )
        rows.append(
            [
                p["movement_rank"],
                f"{p['display_name']} ({p['draft_year']})",
                int(p["weight"]),
                timed,
                f"{p['pb_movement_pct']:.1f}",
                round(p["pb_force_an_N"]),
                outcome(p),
            ]
        )
    table(
        "table1_scouting_board",
        "Table 1 — Movement rank among 52 tackles",
        [
            "Rank",
            "Prospect (class)",
            "Wt (lb)",
            "Timed agility",
            "PB percentile",
            "Force (N)",
            "Realized interior",
        ],
        rows,
        "NFL Combine and regular season. Annual DL percentiles, then DL composite for ties. Page had Four-Bag only.",
    )
    val = b["validation"]
    p = val["pfr"]
    edge = val["edge"]
    z = b["benchmarks"]["100"]["models"]["bayes"]

    def boot(c, key):
        return f"{val['latent'][c]['bootstrap'][key]['positive']:.2%}"

    def stress(c):
        return val["latent"][c]["stress"]["beta_change"]

    def replay(y):
        return b["gm"]["chronological"][y]["rankings"]["pb_500"]["rho"]

    heavy = b["sensitivity"]["heavy"]
    table(
        "table2_validation_audit",
        "Table 2. Validation and limits",
        ["Check", "Metric", "Result", "Scope"],
        [
            [
                "Held-out Bayesian, ≥ 100",
                "Held-out weighted R²",
                f"{z['omit_three']['r2']:+.3f} frozen, {b['benchmarks']['100']['refit']['bayes']:+.3f} refit",
                "Benton, Dexter and Murphy removed",
            ],
            [
                "Interior DL ≥ 280 lb",
                "Held-out weighted R²",
                f"{heavy['pb']['r2']:+.3f}",
                f"Ridge plus PB, {heavy['players']} players, {heavy['exposure']:,} snaps",
            ],
            [
                "Omit 2024 class",
                "Cox HR",
                f"{b['survival']['sensitivity']['omit2024']['hr']:.2f}",
                "Strict four-second clock",
            ],
            [
                "PFR pressure",
                "Partial ρ / R²",
                f"{p['rho']:+.3f} / {p['r2']:+.3f}",
                f"{p['players']} players, {p['snaps']:,} all-role opportunities. Prediction-gain permutation p = {p['gain_p']:.3f}",
            ],
            [
                "DT slope exceeds edge",
                "Posterior P(DT > edge)",
                f"{edge['20']:.1%} / {edge['100']:.1%}",
                "Position specificity uncertain",
            ],
            [
                "Positive latent slope",
                "Posterior P(slope > 0)",
                f"{stress('20')['beta']['positive']:.2%} / {stress('100')['beta']['positive']:.2%}",
                "Dropped Robinson with Collins / Phillips",
            ],
            [
                "Latent vs training mean",
                "Bootstrap win %",
                f"{boot('20', 'mean')} / {boot('100', 'mean')}",
                "Fixed forecasts",
            ],
            [
                "Latent vs PB ridge",
                "Bootstrap win %",
                f"{boot('20', 'nested_pb')} / {boot('100', 'nested_pb')}",
                "Fixed forecasts",
            ],
            [
                "Prior-season GM rank",
                "Spearman ρ",
                f"{replay('2024'):+.2f} / {replay('2025'):+.2f}",
                "2024 / 2025",
            ],
        ],
        "Paired percentages use ≥ 20 / ≥ 100 snaps. Historical wins count log-score gains in 2,000 fixed-forecast resamples. Sources include NFL and Pro Football Reference.",
    )


def main():
    b = json.loads((ROOT / "web_bundle.json").read_text())
    people = {p["display_name"]: p for p in b["players"]}
    OUT.mkdir(exist_ok=True)
    TAB.mkdir(exist_ok=True)
    apply_academic_style()
    matplotlib.rcParams["svg.hashsalt"] = "phonebooth"
    tables(b)
    availability(b, people)
    models(b)
    timing(b)
    quadrant(b, people)
    backtest(b)
    hero(b, people)
    import hashlib

    for i in range(1, 7):
        REPORT[str(i)]["sha256"] = {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in OUT.glob(f"fig{i}_*")
        }
    (ROOT / "layout_checks.json").write_text(json.dumps(REPORT, indent=2) + "\n")
    print("Verified six figures and two tables.")


if __name__ == "__main__":
    main()
