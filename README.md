# Pass Rush in a Phone Booth

Evaluating interior defensive tackle pass-rush agility from mandatory NFL Combine tracking drills (2027 NFL Big Data Bowl).

- **Kaggle Writeup:** https://kaggle.com/competitions/nfl-big-data-bowl-2027/writeups/phonebooth
- **Interactive Explorer:** https://phoneboothnfl.vercel.app/
- **Technical Appendix Notebook:** [`phonebooth_bdb2027.ipynb`](./phonebooth_bdb2027.ipynb)

## Repository
- `phonebooth_bdb2027.ipynb` — Standalone Kaggle notebook with verification pipeline & Technical Appendix
- `artifacts/figures/` — Publication figures, 25 fps animations, and 16:9 Kaggle cover card
- `artifacts/tables/` — Scouting board and Technical Appendix Markdown tables
- `scripts/` — Figure/table generator, notebook builder, and data export scripts
- `web/` — Interactive React + TypeScript scouting & 60 fps drill replay explorer

## Reproduce
```sh
uv run python scripts/generate_figures.py && uv run python scripts/build_notebook.py
cd web && npm ci && npm run build
```
