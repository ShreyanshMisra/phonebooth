import re
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FIGS = ROOT / "artifacts" / "figures"
TABLES = ROOT / "artifacts" / "tables_kaggle"

STATIC = [
    "fig2_opt_out_cliff",
    "fig3_drills_and_benchmark",
    "fig4_survival_race",
    "fig5_scouting_quadrant",
    "fig6_gm_backtest",
]


def test_static_figures_exist():
    for name in STATIC:
        for ext in ("png", "svg"):
            f = FIGS / f"{name}.{ext}"
            assert f.exists() and f.stat().st_size > 1000, f"missing {f}"


def test_hero_gif():
    gif = FIGS / "fig1_hero_phonebooth.gif"
    assert gif.exists() and gif.stat().st_size > 0
    assert gif.stat().st_size < 5_000_000, "GIF too large"
    with Image.open(gif) as im:
        assert getattr(im, "n_frames", 1) >= 30, "GIF needs >= 30 frames"


def test_kaggle_tables():
    for name in ("table1_scouting_board", "table2_validation_audit"):
        for ext in ("md", "csv"):
            f = TABLES / f"{name}.{ext}"
            assert f.exists() and f.stat().st_size > 100, f"missing {f}"
        text = (TABLES / f"{name}.md").read_text()
        assert not re.search(r"\bnan\b", text, re.I), f"'nan' leaked into {name}.md"
        assert not re.search(r"\bNone\b", text), f"'None' leaked into {name}.md"
