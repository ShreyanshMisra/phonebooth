import json
import re
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FIGS = ROOT / "artifacts" / "figures"
TABLES = ROOT / "artifacts" / "tables"
LAYOUT = ROOT / "artifacts" / "layout_checks.json"

STATIC = [
    "fig2_opt_out_cliff.png",
    "fig4_transfer_and_pocket_depth.png",
    "fig5_drills_and_benchmark.png",
    "fig6_survival_race.png",
    "fig7_scouting_quadrant.png",
    "figA1_cox_sensitivity.png",
    "cover_card.png",
]
GIFS = [
    "fig1_hero_phonebooth.gif",
    "fig3_nfl_trench_duel.gif",
]
MD_TABLES = [
    "table1_scouting_board.md",
    "tableA1_pre_draft_peers.md",
    "tableA2_model_comparison.md",
    "tableA3_false_positive_audit.md",
    "tableA4_frontier_ml_benchmarks.md",
]


def test_figures_directory_clean():
    actual = sorted(p.name for p in FIGS.iterdir() if p.is_file())
    assert actual == sorted([*STATIC, *GIFS])
    assert list(FIGS.glob("*.svg")) == []
    for name in STATIC:
        f = FIGS / name
        assert f.exists() and f.stat().st_size > 1000, f"missing {f}"
    with Image.open(FIGS / "cover_card.png") as im:
        assert im.size == (1600, 900)


def test_animated_gifs():
    for name in GIFS:
        gif = FIGS / name
        assert gif.exists() and gif.stat().st_size > 0, f"missing {gif}"
        assert gif.stat().st_size <= 4_500_000, f"{name} exceeds 4.5 MB"
        with Image.open(gif) as im:
            assert getattr(im, "n_frames", 1) >= 60, f"{name} needs >= 60 frames"


def test_markdown_tables():
    for name in MD_TABLES:
        f = TABLES / name
        assert f.exists() and f.stat().st_size > 100, f"missing {f}"
        text = f.read_text(encoding="utf-8")
        assert not re.search(r"\bnan\b", text, re.I), f"'nan' leaked into {name}"
        assert not re.search(r"\bNone\b", text), f"'None' leaked into {name}"
    t1 = (TABLES / "table1_scouting_board.md").read_text(encoding="utf-8")
    assert "| Rank | Prospect | Wt | Agility | Pct | Force | Archetype / Flag | NFL |" in t1
    assert "Force in Newtons." in t1


def test_layout_checks_clean():
    checks = json.loads(LAYOUT.read_text(encoding="utf-8"))
    assert set(checks) == {*(str(i) for i in range(1, 8)), "A1", "cover"}
    for idx, entry in checks.items():
        assert entry["overlaps"] == 0, f"Figure {idx} has text overlaps"
        assert entry["marker_overlaps"] == 0, f"Figure {idx} has marker overlaps"
        assert entry["outside"] == 0, f"Figure {idx} has out-of-bounds text"
        assert entry["border"] == 0, f"Figure {idx} has border collisions"
