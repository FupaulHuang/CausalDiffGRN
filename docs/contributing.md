# Contributing to CausalDiffGRN

Thank you for your interest in contributing. This document describes the development workflow, code standards, and how to submit changes.

---

## Development setup

```bash
git clone https://github.com/<your-org>/CausalDiffGRN.git
cd CausalDiffGRN
pip install -e ".[dev]"
pre-commit install
```

---

## Branch conventions

| Branch | Purpose |
|---|---|
| `main` | Stable releases only |
| `dev` | Integration branch — all PRs target this |
| `feat/<name>` | New feature |
| `fix/<name>` | Bug fix |
| `exp/<name>` | Experiment (may not be merged) |

---

## Code standards

- **Formatting:** `ruff format` (line length 100)
- **Linting:** `ruff check` — all warnings must pass
- **Type hints:** Required for all public functions in `causaldiffgrn/`
- **Docstrings:** Google-style, required for all public classes and functions
- **Tests:** All new code must include unit tests in `tests/`

Run locally before pushing:
```bash
ruff check causaldiffgrn/ tests/
ruff format causaldiffgrn/ tests/
pytest tests/ -v
```

---

## Adding a new module

1. Place the module in the appropriate subpackage (`causaldiffgrn/models/`, `causaldiffgrn/layers/`, etc.)
2. Export it from the subpackage `__init__.py`
3. Add unit tests in `tests/test_<module_name>.py`
4. Document it in `docs/architecture.md` if it is a model component

---

## Submitting a pull request

1. Fork the repository
2. Create a feature branch from `dev`
3. Make your changes with passing tests and clean linting
4. Open a PR against `dev` with a clear title and description
5. Reference any related issues with `Fixes #<issue_number>`

---

## Reporting issues

Please include:
- Python and PyTorch versions (`python --version`, `python -c "import torch; print(torch.__version__)"`)
- Full error traceback
- Minimal reproducible example

---

## Experimental branches

Experiments that may not be merged (e.g., alternative architectures, dataset exploration) should use the `exp/` prefix and include a brief `README.md` in the branch describing the experiment goal and outcome.
