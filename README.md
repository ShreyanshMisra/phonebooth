# Pass Rush in a Phone Booth

Use locked Python 3.12 for the 2027 NFL Big Data Bowl. The source folder is `src/bdb`. Import it as `phonebooth` to avoid Python's debugger module.

## Draft 4
Run from the repository root with the nine authorized competition inputs in data/raw. Install uv and Node, then use the locked environment. The original source files, exported results from experiments 01–10 and the GM CSV are inputs. Do not overwrite historical metrics. Regenerate historical research only in a separate checkout following [the experiment log](docs/experiment_log.md). Run experiment 07 in that checkout or use phonebooth.enrichment.acquire() to populate data/external. Check hashes against docs/distributed_inputs.sha256. Raw inputs and local model caches are excluded.

```sh
uv sync --locked
uv run python -c 'from phonebooth.enrichment import acquire; acquire()'
shasum -c docs/distributed_inputs.sha256
for file in experiments/1[1-7]_draft3_*.py; do uv run python "$file" || exit 1; done
uv run python scripts/export_web_bundle.py
uv run python scripts/generate_figures.py
(cd web && npm ci && npm run sync-data && npm test && npx tsc --noEmit && npm run build)
uv run python scripts/build_kaggle_submission.py
uv run pytest -q -m distribution
uv run ruff check .
```

For an offline presentation rebuild from the source ZIP, run uv sync --locked, then (cd web && npm ci && npm run sync-data), the figure command, and the submission builder using the supplied bundle. Run pytest after generating the presentation. Distribution tests require the documented raw and external files. Install the locked Python and Node dependencies first. Raw-data tests and full analysis require the original files. For a cold run move data/processed/nuts_draft4 out of the checkout before experiment 11. Historical cache directories are never read. The source distribution uses the distribution marker. Full checkout pytest adds a private transformer trace check (private_data) and local archive verification (dev). Bayesian class fits in experiment 13 always refit. Run 11–17 in order after any analytical changes. The archived research metrics remain fixed. Do not run historical entry points against the working artifacts.

The companion and repository URLs are placeholders pending publication. Use submission/companion.html locally. No hosting or submission step is included. The presentation notebook displays precomputed assets and checks arithmetic. See [claim inventory](docs/claim_inventory.md) and [decisions](docs/revision_decisions.md) for evaluation contracts, training cuts, validation, limitations and precision.

## Population and opportunity

The 2023–25 competition files match 118 Combine DL to 52 NFL DT/NT (47 DT, 5 NT, 38 drafted, 14 undrafted). NFL position is retrospective. All 52 have at least one positional drill and 51 have both. Payton Page lacks Body Control. Of 42 with opportunities, 37 reached 20 and 24 reached 100. The latter supplied 506 pressures in 6,665 opportunities. Opportunity is a post-draft selection criterion, influenced by playing time, injuries and role. Zero opportunity gives an undefined rate.

Use regular season, no nullification by penalty, numeric get-off, recorded pass result (including sacks and scrambles) and INTERIOR_LINE. A numeric time to pressure counts unless explicitly unblocked. This measures individual credit, without verifying engagement or stunts. Ten flagged rows stay in the denominator. Excluding them leaves 540/7,419 and PB-only R² +0.611. The main 540/7,429 player observations cover 7,007 distinct plays with complete participation and FTN keys. Two missing anchors leave 7,427 timed observations. Independently, removing 524 screen rows from 7,429 leaves 6,905, collapsed to 6,514 unique plays including 519 with at least one study pressure.

| Year | N | Three-cone missing | Shuttle | Either | Both |
|---|---:|---:|---:|---:|---:|
| 2023 | 11 | 36.4% | 45.5% | 45.5% | 36.4% |
| 2024 | 18 | 66.7% | 55.6% | 72.2% | 50.0% |
| 2025 | 23 | 73.9% (17/23) | 69.6% (16/23) | 73.9% | 69.6% |
| Pooled | 52 | 63.5% | 59.6% | 67.3% | 55.8% |

Missingness does not establish choice. The 10-yard split is in seconds, available for 41/52. Weight and arm length cover 52, broad jump 44 and vertical 46. Only nine primary players recorded both agility tests. On their 2,426 opportunities, timed tests alone score −0.631, PB +0.006 and both −0.292. These exploratory fits cannot resolve equivalence.

## Attribution

Participation and charting for 2023–2025 are courtesy of [FTN Data](https://ftnfantasy.com/data) via [nflverse](https://github.com/nflverse/nflverse-data) under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Changes include filtering to regular-season plays, harmonizing IDs, matching competition player-snaps, recoding flags and aggregating summaries. FTN-derived adaptations are shared under the same license. See [participation](https://nflreadr.nflverse.com/reference/load_participation.html) and [charting](https://nflreadr.nflverse.com/reference/load_ftn_charting.html) documentation.

Season defensive statistics are from [Pro Football Reference](https://www.pro-football-reference.com/) via nflverse. Player IDs, weekly roster status and injury reports are from nflverse and NFL sources. See [nflverse licensing](https://github.com/nflverse#licensing) and [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). These inputs were joined, filtered, de-duplicated and aggregated. Competition inputs remain separate. No endorsement is implied.

## Exact public assets

- [pbp_participation_2023.parquet](https://github.com/nflverse/nflverse-data/releases/download/pbp_participation/pbp_participation_2023.parquet)
- [pbp_participation_2024.parquet](https://github.com/nflverse/nflverse-data/releases/download/pbp_participation/pbp_participation_2024.parquet)
- [pbp_participation_2025.parquet](https://github.com/nflverse/nflverse-data/releases/download/pbp_participation/pbp_participation_2025.parquet)
- [ftn_charting_2023.parquet](https://github.com/nflverse/nflverse-data/releases/download/ftn_charting/ftn_charting_2023.parquet)
- [ftn_charting_2024.parquet](https://github.com/nflverse/nflverse-data/releases/download/ftn_charting/ftn_charting_2024.parquet)
- [ftn_charting_2025.parquet](https://github.com/nflverse/nflverse-data/releases/download/ftn_charting/ftn_charting_2025.parquet)
- [injuries_2023.parquet](https://github.com/nflverse/nflverse-data/releases/download/injuries/injuries_2023.parquet)
- [injuries_2024.parquet](https://github.com/nflverse/nflverse-data/releases/download/injuries/injuries_2024.parquet)
- [injuries_2025.parquet](https://github.com/nflverse/nflverse-data/releases/download/injuries/injuries_2025.parquet)
- [roster_weekly_2023.parquet](https://github.com/nflverse/nflverse-data/releases/download/weekly_rosters/roster_weekly_2023.parquet)
- [roster_weekly_2024.parquet](https://github.com/nflverse/nflverse-data/releases/download/weekly_rosters/roster_weekly_2024.parquet)
- [roster_weekly_2025.parquet](https://github.com/nflverse/nflverse-data/releases/download/weekly_rosters/roster_weekly_2025.parquet)
- [advstats_season_def.parquet](https://github.com/nflverse/nflverse-data/releases/download/pfr_advstats/advstats_season_def.parquet)
- [players.parquet](https://github.com/nflverse/nflverse-data/releases/download/players/players.parquet)


## Local display verification

For optional browser QA, install Playwright 1.66 and Chrome locally. Convert the executed notebook with nbconvert and run the browser test with Playwright available on NODE_PATH.

```sh
uvx --from nbconvert jupyter-nbconvert --to html --no-input --output-dir /tmp --output phonebooth-executed submission/phonebooth_bdb2027.ipynb
node scripts/check_draft3.cjs /tmp/phonebooth-executed.html
```

The test blocks external requests. The local preview and notebook render the supplied charts and tables. Hosted rendering, downloads and public URLs remain unverified.
