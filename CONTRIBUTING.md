# Contributing

Thanks for your interest in CEFR Lexical Intelligence! This is a portfolio
project, but issues and pull requests are welcome.

## Getting started

```bash
git clone https://github.com/panteamkhh/cefr-lexical-intelligence.git
cd cefr-lexical-intelligence

python -m venv .venv
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## Running the pipeline

The whole pipeline runs in order and stops at the first failing phase:

```bash
python main.py
```

Each phase is also a standalone script and can be run on its own:

```bash
python src/data_cleaning.py      # Phase 1
python src/eda.py                # Phase 2
python src/ml_models.py          # Phase 3
python src/embeddings.py         # Phase 4
python src/clustering.py         # Phase 5
python src/cefr_analysis.py      # Phase 6
python src/search.py             # Phase 7 (demo, not a pipeline step)
python src/category_discovery.py # Phase 8
```

> Phases depend on the artifacts produced by earlier phases. Re-run the pipeline
> from Phase 1 after changing an early phase, otherwise later phases read stale
> data.

## Development

```bash
pip install -r requirements-dev.txt

ruff check .        # lint
black .             # format
pytest              # tests
pytest --cov=src    # tests with coverage
```

`requirements-dev.txt` is intentionally light: it installs only what the tests
and linters need, so CI does not have to download the heavy embedding stack.

## Project conventions

- One module per phase in `src/`, named after the phase.
- `src/` is a package; import it as `from src.data_cleaning import clean_dataset`.
- Phase scripts read from and write to `data/` and should be idempotent.
- Generated artifacts (embeddings, cluster labels, reports) are reproducible by
  re-running the pipeline.
- Keep the public helpers small and pure so they stay testable.

## Adding a phase

1. Add `src/<phase>.py` following the existing scripts.
2. Register it in `PIPELINE_PHASES` in `main.py` (unless it is interactive, like
   Phase 7).
3. Add a test under `tests/`.
4. Document it in `README.md` and add a `CHANGELOG.md` entry.

## Pull requests

- Keep changes focused and explain the "why" in the description.
- Ensure `ruff check .`, `black --check .` and `pytest` all pass.
- Regenerate any artifacts your change affects so the committed data stays
  consistent with the code.
