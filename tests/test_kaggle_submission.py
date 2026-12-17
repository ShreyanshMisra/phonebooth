import base64
import json
import re
import runpy
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
BUILDER = runpy.run_path(str(ROOT / "scripts/build_kaggle_submission.py"))
DATASET = BUILDER["DATASET"]
NOTEBOOK = BUILDER["NOTEBOOK"]
PREVIEW = BUILDER["PREVIEW"]
FIGURES = BUILDER["FIGURES"]
TABLES = BUILDER["TABLES"]


def test_executed_notebook():
    raw = NOTEBOOK.read_text(encoding="utf-8")
    assert json.loads(raw)["nbformat"] == 4
    notebook = nbformat.reads(raw, as_version=4)
    nbformat.validate(notebook)

    code = [cell for cell in notebook.cells if cell.cell_type == "code"]
    assert all(cell.metadata["_kg_hide-input"] is True for cell in code)
    assert all(cell.metadata.jupyter.source_hidden is True for cell in code)
    assert [cell.id for cell in code if "figure" not in cell.metadata] == [
        "setup",
        "headline-check",
        "downloads",
    ]
    figures = [cell for cell in code if "figure" in cell.metadata]
    assert [cell.metadata.figure for cell in figures] == list(FIGURES)
    for cell in figures:
        name = cell.metadata.figure
        (output,) = cell.outputs
        content = output.data["text/html"]
        assert "<figcaption>Figure " in content
        encoded = re.search(r'data:image/(?:gif|png);base64,([^"]+)', content)[1]
        assert base64.b64decode(encoded) == (DATASET / "figures" / name).read_bytes()

    for number, stem in enumerate(TABLES, 1):
        (table,) = [
            cell for cell in notebook.cells if cell.metadata.get("table") == number
        ]
        assert (
            table.source
            == (DATASET / "tables_kaggle" / f"{stem}.md").read_text().rstrip()
        )
    assert 1750 < len(BUILDER["visible_text"]().split()) <= 1850
    assert all(cell.execution_count for cell in code)
    assert all(not c.outputs for c in code if c.id in {"setup", "headline-check"})
    links = code[-1].outputs[0].data["text/html"]
    for name, encoded in re.findall(
        r'download="([^"]+)" href="data:[^;]+;base64,([^"]+)"', links
    ):
        assert base64.b64decode(encoded) == (DATASET / name).read_bytes()
    assert links.count("download=") == 2
    assert all(
        output.output_type != "error" for cell in code for output in cell.outputs
    )
    elapsed = BUILDER["execute_notebook"](notebook)
    print(f"Notebook execution time: {elapsed:.3f} s")
    assert elapsed < 15
    assert all(
        output.output_type != "error" for cell in code for output in cell.outputs
    )


def test_offline_bundle_and_preview():
    source = ROOT / "src" / "bdb"
    expected = {
        "web_bundle.json",
        "source.zip",
        "companion.html",
        *(f"figures/{name}" for name in FIGURES),
        *(f"tables_kaggle/{stem}.{ext}" for stem in TABLES for ext in ("md", "csv")),
        *(
            str(Path("src/bdb") / path.relative_to(source))
            for path in source.rglob("*")
            if path.is_file()
            and "__pycache__" not in path.parts
            and path.suffix != ".pyc"
            and path.name != ".DS_Store"
        ),
    }
    assert {
        str(path.relative_to(DATASET)) for path in DATASET.rglob("*") if path.is_file()
    } == expected
    for relative in expected:
        original = (
            ROOT / relative
            if relative.startswith("src/")
            else ROOT / "artifacts" / relative
        )
        if relative in ("source.zip", "companion.html"):
            original = ROOT / "submission" / relative
        assert (DATASET / relative).read_bytes() == original.read_bytes()

    preview = PREVIEW.read_text(encoding="utf-8")
    embedded = re.findall(r'src="data:image/(?:gif|png);base64,([^"]+)"', preview)
    assert [base64.b64decode(value) for value in embedded] == [
        (DATASET / "figures" / name).read_bytes() for name in FIGURES
    ]
    assert "Table 1" in preview and "Table 2" in preview
    assert "import importlib" not in preview
