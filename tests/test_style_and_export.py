import json
from pathlib import Path

import matplotlib
from phonebooth import style

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "artifacts" / "web_bundle.json"
TOP_KEYS = set(
    "schema_version decisions transfer funnel players repeats agility movement sensitivity benchmarks rookie survival case gm validation provenance drill_trajectories p13_robustness trench_pitch".split()
)


def reject_constant(value):
    raise ValueError(f"non-RFC-8259 constant in JSON: {value}")


def test_palette_and_style():
    assert style.PALETTE["paper"] == "#FAF9F6"
    assert style.PALETTE["cobalt"] == "#1B4F72"
    assert style.PALETTE["rust"] == "#B93829"
    assert len(style.PALETTE) == 10
    style.apply_academic_style()
    assert matplotlib.rcParams["figure.facecolor"] == "#FAF9F6"
    assert matplotlib.rcParams["axes.facecolor"] == "#FFFFFF"
    assert matplotlib.rcParams["axes.spines.top"] is False
    assert matplotlib.rcParams["axes.spines.right"] is False
    assert matplotlib.rcParams["savefig.dpi"] == 300
    assert matplotlib.rcParams["savefig.bbox"] == "tight"

    fig = matplotlib.figure.Figure()
    style.add_editorial_header(fig, "Title", "Subtitle")
    style.add_source_footer(fig, "Source: nflverse")
    texts = [t.get_text() for t in fig.texts]
    assert "Title" in texts and "Subtitle" in texts and "Source: nflverse" in texts


def test_web_bundle_valid_and_complete():
    assert BUNDLE.exists(), "run scripts/export_web_bundle.py first"
    raw = BUNDLE.read_text()
    bundle = json.loads(raw, parse_constant=reject_constant)
    assert set(bundle) == TOP_KEYS
    assert len(bundle["players"]) == 52
    names = {p["display_name"] for p in bundle["players"]}
    assert {
        "Byron Murphy II",
        "T'Vondre Sweat",
        "Gervon Dexter",
        "Darius Robinson",
    } <= names
    traj_names = {
        p["display_name"]
        for p in bundle["players"]
        if any(t["nfl_id"] == p["nfl_id"] for t in bundle["drill_trajectories"])
    }
    assert {
        "Byron Murphy II",
        "T'Vondre Sweat",
        "Gervon Dexter",
        "Darius Robinson",
    } <= traj_names
    assert BUNDLE.stat().st_size < 2.5 * 1024 * 1024
