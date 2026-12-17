"""Build and execute the offline Kaggle notebook and render its HTML preview."""

import base64
import html
import os
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path
from time import perf_counter

import nbformat as nbf
from markdown_it import MarkdownIt
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
SUBMISSION = ROOT / "submission"
DATASET = SUBMISSION / "kaggle_dataset"
NOTEBOOK = SUBMISSION / "phonebooth_bdb2027.ipynb"
PREVIEW = SUBMISSION / "preview.html"
FIGURES = {
    "fig1_hero_phonebooth.gif": "Animated comparison of Murphy and Robinson",
    "fig2_opt_out_cliff.png": "Combine missing result rates by draft class",
    "fig3_drills_and_benchmark.png": "Drill correlations and held-out model performance",
    "fig4_survival_race.png": "Cumulative pressure incidence and Cox hazard ratios",
    "fig5_scouting_quadrant.png": "Scouting quadrant with turning force contours",
    "fig6_gm_backtest.png": "Pooled and chronological draft backtests",
}
TABLES = ("table1_scouting_board", "table2_validation_audit")

SETUP = """\
import importlib.util
import json
import sys
from pathlib import Path

from IPython.display import display

kaggle_input = Path("/kaggle/input")
candidates = [
    kaggle_input / "phonebooth-bdb2027",
    *(p.parent for p in sorted(kaggle_input.glob("*/web_bundle.json"))),
    *(p.parent for p in sorted(kaggle_input.glob("*/*/*/web_bundle.json"))),
    Path("kaggle_dataset"),
    Path("../artifacts"),
    Path("submission/kaggle_dataset"),
    Path("artifacts"),
]
asset_root = next((p.resolve() for p in candidates if (p / "web_bundle.json").is_file()), None)
if asset_root is None:
    raise FileNotFoundError("Attach the Phone Booth Kaggle dataset or run from the project checkout.")

# The checkout maps src/bdb to the installed import name phonebooth.
source_root = asset_root / "src" / "bdb"
if not source_root.is_dir():
    source_root = asset_root.parent / "src" / "bdb"
spec = importlib.util.spec_from_file_location(
    "phonebooth", source_root / "__init__.py", submodule_search_locations=[str(source_root)]
)
package = importlib.util.module_from_spec(spec)
sys.modules["phonebooth"] = package
spec.loader.exec_module(package)

kinematics = importlib.import_module("phonebooth.kinematics")

bundle = json.loads((asset_root / "web_bundle.json").read_text(encoding="utf-8"))
players = bundle["players"]
cohort = bundle["funnel"]
assert len(players) == cohort["players"] == 52
assert sum(p["clean_interior_snaps"] for p in players) == cohort["snaps"] == 7429
assert sum(p["clean_interior_blk_pressures"] for p in players) == cohort["pressures"] == 540

by_name = {p["display_name"]: p for p in players}
for name, expected in [("Byron Murphy II", 5.52), ("Darius Robinson", 3.41)]:
    player = by_name[name]
    mass_kg = player["weight"] * kinematics.LB
    acceleration = player["pb_force_an_N"] / mass_kg
    assert abs(acceleration - player["pb_phys_an_mps2"]) < 0.0001
    assert round(acceleration, 2) == expected
    n = player["clean_interior_snaps"]
    assert player["realized_blk_pr"] == player["clean_interior_blk_pressures"]/n
"""

VERIFY = """
from phonebooth.verify import reconcile

reconcile(bundle)
assert round(bundle["benchmarks"]["100"]["models"]["bayes"]["r2"], 3) == 0.475
assert round(bundle["gm"]["valuation"]["epa"]["adjusted_prevented"], 3) == 0.520
"""

CAPTIONS = [
    "Four-Bag clocks start 1.8 and 0.6 seconds into Murphy’s and Robinson’s clips. Dotted paths bridge excluded frames. Arrows show normal acceleration (aₙ). Ellipses show one standard deviation. Only the spatial view omits the exit run.",
    "Share missing each drill by draft class. Arrows illustrate travel, braking and turning on Murphy’s paths.",
    "Rings lower eligibility from 100 to 20 opportunities. Gray dots show held-out performance without PB.",
    "Shading gives pointwise 95% player bootstrap intervals. The dotted line marks mean throw time.",
    "Larger points indicate more clean interior NFL pass-rush snaps. Rings mark missing timed agility tests. Colors divide 42 observed rates into thirds.",
    "Among prospects missing timed agility, 100,000 paired draws hold selections fixed. Bars show 95% intervals.",
]


def extras():
    web = ROOT / "web"
    dist = web / "dist"
    raw = (ROOT / "artifacts/web_bundle.json").read_bytes()
    assert raw == (web / "public/data/web_bundle.json").read_bytes()
    subprocess.run(["npm", "run", "build"], cwd=web, check=True)
    assert raw == (dist / "data/web_bundle.json").read_bytes()
    assets = dist / "assets"
    js = next(assets.glob("*.js")).read_text().replace("</script", "<\\/script")
    css = next(assets.glob("*.css")).read_text()
    for font in assets.glob("*.ttf"):
        css = css.replace(
            "./" + font.name,
            "data:font/ttf;base64," + base64.b64encode(font.read_bytes()).decode(),
        )
    index = (dist / "index.html").read_text()
    data = raw.decode().replace("</", "<\\/")
    (SUBMISSION / "companion.html").write_text(
        index[: index.index("<script")]
        + f'<style>{css}</style></head><body><div id="root"></div><script id="bundle" type="application/json">{data}</script><script type="module">{js}</script></body></html>'
    )
    patterns = [
        "README.md",
        "pyproject.toml",
        ".python-version",
        "uv.lock",
        "src/bdb/**/*.py",
        "src/bdb/py.typed",
        "experiments/*.py",
        "tests/*.py",
        "configs/*",
        "assets/fonts/*.ttf",
        "scripts/download_data.py",
        "scripts/export_web_bundle.py",
        "scripts/check_draft3.cjs",
        "scripts/generate_figures.py",
        "scripts/build_kaggle_submission.py",
        "docs/claim_inventory.md",
        "docs/revision_decisions.md",
        "submission/article.md",
        "docs/distributed_inputs.sha256",
        "docs/experiment_log.md",
        "docs/draft3_analysis_specification.md",
        "artifacts/metrics/1*.json",
        "artifacts/metrics/run.json",
        "artifacts/web_bundle.json",
        "artifacts/claim_ledger.csv",
        "web/README.md",
        "artifacts/metrics/0*.json",
        "artifacts/tables/predraft_gm_board.csv",
        "web/src/**/*.ts",
        "web/src/**/*.tsx",
        "web/src/style.css",
        "web/*.json",
        "web/index.html",
        "web/vite.config.ts",
    ]
    with zipfile.ZipFile(SUBMISSION / "source.zip", "w") as archive:
        for pattern in patterns:
            for path in sorted(ROOT.glob(pattern)):
                if path.is_file():
                    archive.writestr(
                        zipfile.ZipInfo(str(path.relative_to(ROOT))),
                        path.read_bytes(),
                        compress_type=zipfile.ZIP_DEFLATED,
                    )


def stage_dataset():
    extras()
    artifacts = ROOT / "artifacts"
    with tempfile.TemporaryDirectory(dir=SUBMISSION) as temporary:
        staged = Path(temporary) / "kaggle_dataset"
        for directory in ("figures", "tables_kaggle"):
            (staged / directory).mkdir(parents=True)
        shutil.copyfile(artifacts / "web_bundle.json", staged / "web_bundle.json")
        for name in ["source.zip", "companion.html"]:
            shutil.copyfile(SUBMISSION / name, staged / name)
        for name in FIGURES:
            shutil.copyfile(artifacts / "figures" / name, staged / "figures" / name)
        for stem in TABLES:
            for extension in (".md", ".csv"):
                path = Path("tables_kaggle") / (stem + extension)
                shutil.copyfile(artifacts / path, staged / path)
        shutil.copytree(
            ROOT / "src" / "bdb",
            staged / "src" / "bdb",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store"),
        )
        if DATASET.exists():
            shutil.rmtree(DATASET)
        staged.rename(DATASET)


def hidden_code(source, cell_id, **metadata):
    return nbf.v4.new_code_cell(
        "# _kg_hide-input\n" + source.strip(),
        id=cell_id,
        metadata={
            "_kg_hide-input": True,
            "jupyter": {"source_hidden": True},
            **metadata,
        },
    )


def build_notebook():
    article = (SUBMISSION / "article.md").read_text(encoding="utf-8")
    first, links = article.rsplit("\n\n", 1)
    blocks = re.split(r"^\[(Figure|Table) (\d)\]$", first, flags=re.M)
    cells = []
    for index in range(0, len(blocks), 3):
        prose = blocks[index].strip()
        if prose:
            cells.append(nbf.v4.new_markdown_cell(prose, id=f"prose-{index // 3}"))
        if not index:
            cells.append(hidden_code(SETUP, "setup"))
        if index + 1 == len(blocks):
            break
        kind, number = blocks[index + 1 : index + 3]
        i = int(number) - 1
        if kind == "Figure":
            asset = list(FIGURES)[i]
            mime = "image/gif" if not i else "image/png"
            caption = f"Figure {number}. {CAPTIONS[i]}"
            template = f'<figure style="margin:1em auto;max-width:54rem"><img src="data:{mime};base64,ENCODED" alt="{FIGURES[asset]}" style="width:100%;max-width:100%;height:auto"><figcaption>{caption}</figcaption></figure>'
            source = (
                "import base64\n\nfrom IPython.display import HTML\n\n"
                f"image = (asset_root / 'figures' / {asset!r}).read_bytes()\n"
                f"display(HTML({template!r}.replace('ENCODED', base64.b64encode(image).decode())))"
            )
            cells.append(hidden_code(source, f"figure-{number}", figure=asset))
        else:
            table = DATASET / "tables_kaggle" / (TABLES[i] + ".md")
            cells.append(
                nbf.v4.new_markdown_cell(
                    table.read_text().rstrip(),
                    id=f"table-{number}",
                    metadata={"table": int(number)},
                )
            )
    cells.append(hidden_code(VERIFY, "headline-check"))
    rendered = MarkdownIt().render(links)
    source = (
        f"links={rendered!r}\n"
        + """
for name,mime in [('source.zip','application/zip'),('companion.html','text/html')]:
    encoded = base64.b64encode((asset_root/name).read_bytes()).decode()
    links = links.replace(f'href="{name}"', f'download="{name}" href="data:{mime};base64,{encoded}"')
display(HTML(links))
"""
    )
    cells.append(hidden_code(source, "downloads", links=rendered))
    return nbf.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python"},
        },
    )


def execute_notebook(notebook):
    started = perf_counter()
    NotebookClient(notebook, timeout=60, record_timing=False).execute(
        cwd=str(SUBMISSION),
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )
    return perf_counter() - started


def visible_text():
    main = PREVIEW.read_text().split("<main>")[1].split("</main>")[0]
    main = re.sub(r"</?(?:a|em|strong)\b[^>]*>", "", main)
    return " ".join(html.unescape(re.sub("<[^>]*>", " ", main)).split())


def render_preview(notebook):
    markdown = MarkdownIt("commonmark").enable("table")
    sections = []
    for cell in notebook.cells:
        if cell.cell_type == "markdown":
            rendered = markdown.render(cell.source)
            if cell.metadata.get("table"):
                rendered = rendered.replace("Table 1 —", "Table 1.").replace(
                    "— (0 opps)", "N/A (0 opps)"
                )
                rendered = f'<section class="table">{rendered}</section>'
            sections.append(rendered)
        elif cell.metadata.get("figure"):
            sections.append(cell.outputs[0].data["text/html"])
        elif cell.metadata.get("links"):
            sections.append(cell.metadata.links)
        else:
            assert not cell.outputs
    font = base64.b64encode(
        (ROOT / "assets/fonts/source-serif-4-v15-latin-regular.ttf").read_bytes()
    ).decode()
    PREVIEW.write_text(
        f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Pass Rush in a Phone Booth</title>
<style>
@font-face {{font-family: Source Serif; src: url(data:font/ttf;base64,{font});}}
:root {{background:#FAF9F6;color:#181B20;font: 19px/1.65 "Source Serif", Georgia, serif;}}
body {{margin:0;}}
main {{max-width:54rem;margin-inline:auto;padding:clamp(1rem,5vw,5rem) 1.25rem;}}
main > :is(p,ul,ol,blockquote,hr,h1,h2,h3,pre,figure,.table) {{max-width:54rem;margin-inline:auto;}}
h1 {{font-size:clamp(2rem,3.6vw,2.75rem);line-height:1.04;margin-block:0 .5em;}}
h1 + p {{font:600 min(1rem,4.15vw)/1.4 system-ui;color:#1B4F72;}}
h2 {{line-height:1.2;margin-top:2em;}}
blockquote {{box-sizing:border-box;border-left:3px solid #90632c;padding-left:1rem;}}
figure {{margin:2rem auto!important}} figcaption {{font: .9rem/1.5 system-ui;color:#1B4F72;max-width:54rem;margin:1em auto}} a {{color:#1B4F72}} @media(max-width:680px){{h1 {{font-size:min(2rem,6.55vw)}}}}
figure img {{display:block;width:100%;height:auto;}}
.table {{overflow-x:auto;margin:2rem auto;font: .83rem/1.45 system-ui,sans-serif;}}
.table h3 {{font-size:1.35rem;}}
table {{border-collapse:collapse;width:100%;text-align:left;}}
td,th {{padding:.5rem;border-bottom:1px solid #d6d2c9;vertical-align:top;}}
th {{background:#efebe2;}}
hr {{border:0;border-top:1px solid #d6d2c9;}}
</style>
</head>
<body><main>
{"".join(sections)}
</main></body>
</html>
""",
        encoding="utf-8",
    )


def main():
    stage_dataset()
    notebook = build_notebook()
    elapsed = execute_notebook(notebook)
    nbf.validate(notebook)
    nbf.write(notebook, NOTEBOOK)
    render_preview(notebook)
    dataset_size = sum(
        path.stat().st_size for path in DATASET.rglob("*") if path.is_file()
    )
    count = len(visible_text().split())
    print(f"Executed in {elapsed:.3f} s. Inclusive words {count:,}.")
    assert 1750 < count <= 1850
    for path, size in [
        (NOTEBOOK, NOTEBOOK.stat().st_size),
        (PREVIEW, PREVIEW.stat().st_size),
        (DATASET, dataset_size),
    ]:
        print(f"{path.relative_to(ROOT)}: {size:,} bytes")


if __name__ == "__main__":
    main()
