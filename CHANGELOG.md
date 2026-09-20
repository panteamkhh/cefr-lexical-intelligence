# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- MIT `LICENSE`, `CONTRIBUTING.md`, `SECURITY.md` and `CODE_OF_CONDUCT.md`.
- `pyproject.toml` with project metadata and ruff/black/pytest configuration.
- `requirements-dev.txt` with the lightweight test/lint stack.
- GitHub Actions CI (lint, format check and tests).
- pytest suite covering the data-cleaning pipeline and the pipeline wiring.
- `.gitattributes` and `.editorconfig` for consistent formatting.

### Changed

- `clean_dataset` now accepts both CSV and Excel inputs.
- Applied `ruff` and `black` across the codebase.
- Tidied `.gitignore` and stopped tracking a committed `__pycache__` artifact.

## [0.1.0]

### Added

- Phase 1 - data cleaning and de-duplication.
- Phase 2 - exploratory data analysis.
- Phase 3 - classical machine-learning baselines (TF-IDF + LogReg/SVM/RF).
- Phase 4 - sentence-embedding pipeline (`all-MiniLM-L6-v2`).
- Phase 5 - unsupervised clustering (KMeans, DBSCAN, hierarchical).
- Phase 6 - CEFR vs. cluster analysis.
- Phase 7 - semantic search with CEFR/category filters.
- Phase 8 - category discovery and taxonomy alignment metrics.
- `main.py` end-to-end pipeline runner and eight walkthrough notebooks.
