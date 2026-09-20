# rf-trace

UAV detection and identification from RF emissions of the control link:
IQ recording -> STFT frames -> signal detector -> tracker -> per-track type classifier -> transmitter
fingerprint. The research question is whether **deciding per track beats deciding per frame**,
especially with several overlapping emitters.

Two-person research project. Laptops have no GPU: **all training runs on Kaggle**, the laptop edits
code, runs tests on tiny fixtures and keeps the journal. How we work: [docs/workflow.md](docs/workflow.md).

## Layout

```
src/rftrace/        the chain, one package per stage (contracts, io, spectrogram, detect, track,
                    classify, fingerprint, scenes)
notebooks/          exploration by stage, py:percent scripts paired with .ipynb via jupytext
configs/            one YAML = one run
docs/experiments/   one YAML per run; docs/experiments.md is generated
kaggle/             kernel templates; a kernel installs rftrace at a git SHA and runs one stage
scripts/            journal.py, later kaggle_run/pull and make_fixtures
tests/              pytest on tests/fixtures (to come): one record pushed through every seam
```

## Quick start (laptop)

```bash
uv sync --extra cpu --extra dev
uv run pre-commit install
uv run pytest
```

## Status

Scaffold. Next: Phase 0 (preconditions, notebooks only), then the tracer-bullet chain — see
workflow.md §8.
