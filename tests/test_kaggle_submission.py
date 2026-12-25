import base64
import json
import re
import runpy
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
BUILDER = runpy.run_path(str(ROOT / "scripts/build_notebook.py"))
NOTEBOOK = BUILDER["NOTEBOOK"]
FIGURES_DIR = BUILDER["FIGURES_DIR"]
TABLES_DIR = BUILDER["TABLES_DIR"]
STATIC_FIGURES = BUILDER["STATIC_FIGURES"]
APPENDIX_FIGURE = BUILDER["APPENDIX_FIGURE"]


def test_root_executed_notebook():
    assert NOTEBOOK == ROOT / "phonebooth_bdb2027.ipynb"
    assert not (ROOT / "submission").exists()
    raw = NOTEBOOK.read_text(encoding="utf-8")
    assert json.loads(raw)["nbformat"] == 4
    notebook = nbformat.reads(raw, as_version=4)
    nbformat.validate(notebook)

    # Zero fragile relative markdown image paths or legacy download references
    all_md = "\n".join(c.source for c in notebook.cells if c.cell_type == "markdown")
    all_code = "\n".join(c.source for c in notebook.cells if c.cell_type == "code")
    assert "../artifacts/" not in all_md
    assert "source.zip" not in all_code and "companion.html" not in all_code
    assert "source.zip" not in all_md and "companion.html" not in all_md

    # Verify Technical Appendix coverage
    for marker in [
        "Table A1.",
        "Table A2.",
        "Table A3.",
        "Table A4.",
        "A5. Physics vs. Frontier ML Trajectory Benchmarks",
        "sensitivity.heavy",
        "9,035",
        "single_drill_shrinkage",
        "Payton Page",
        "0.7071",
        "500",
        "±0.02 yd",
    ]:
        assert marker in all_md, f"Missing appendix content in notebook: {marker}"

    # Every displayed figure is embedded inline as base64 HTML cell output
    code = [cell for cell in notebook.cells if cell.cell_type == "code"]
    fig_cells = [cell for cell in code if "figure" in cell.metadata]
    expected_assets = [asset for asset, _ in STATIC_FIGURES] + [APPENDIX_FIGURE[0]]
    assert [cell.metadata.figure for cell in fig_cells] == expected_assets
    for cell in fig_cells:
        name = cell.metadata.figure
        (output,) = cell.outputs
        content = output.data["text/html"]
        encoded = re.search(r'data:image/png;base64,([^"]+)', content)[1]
        assert base64.b64decode(encoded) == (FIGURES_DIR / name).read_bytes()

    # Table 1 + Tables A1–A4 match artifacts/tables/*.md exactly
    for cell_id, filename in [
        ("table-1", "table1_scouting_board.md"),
        ("appendix-table-a1", "tableA1_pre_draft_peers.md"),
        ("appendix-table-a2", "tableA2_model_comparison.md"),
        ("appendix-table-a3", "tableA3_false_positive_audit.md"),
        ("appendix-table-a4", "tableA4_frontier_ml_benchmarks.md"),
    ]:
        (cell,) = [c for c in notebook.cells if c.id == cell_id]
        assert cell.source == (TABLES_DIR / filename).read_text(encoding="utf-8").rstrip()

    assert NOTEBOOK.stat().st_size <= 4_500_000
    assert all(cell.execution_count for cell in code)
    assert all(
        output.output_type != "error" for cell in code for output in cell.outputs
    )

    elapsed = BUILDER["execute_notebook"](notebook)
    assert elapsed < 15
    assert all(
        output.output_type != "error" for cell in code for output in cell.outputs
    )


def test_vercel_redirects():
    cfg = json.loads((ROOT / "vercel.json").read_text(encoding="utf-8"))
    assert "submission" not in cfg.get("buildCommand", "")
    dests = {r["source"]: r["destination"] for r in cfg.get("redirects", [])}
    target = "https://kaggle.com/competitions/nfl-big-data-bowl-2027/writeups/phonebooth"
    assert dests.get("/submission") == target
    assert dests.get("/submission/:path*") == target
