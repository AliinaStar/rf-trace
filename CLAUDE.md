# rftrace — agent notes

Research repo, two people, UAV detection from RF spectrograms. What and why:
[docs/one-pager.md](docs/one-pager.md); tasks and dates: [docs/roadmap.md](docs/roadmap.md). The rulebook is
[docs/workflow.md](docs/workflow.md); read it before touching structure, data folders or contracts.
This file only adds what an agent needs to act.

## Commands

```bash
uv sync --extra cpu --extra dev      # laptop env (CPU torch); --extra kaggle inside kernels
uv run pytest                        # fast, runs on tests/fixtures only
uv run ruff check . && uv run ruff format --check .
uv run pre-commit run --all-files
uv run python scripts/journal.py     # regenerate docs/experiments.md
uv run jupytext --sync notebooks/<stage>/<nb>.py
```

Gate before every commit: `ruff check`, `ruff format --check`, `pytest`.

## Where things go

| what | where | reviewed? |
|---|---|---|
| exploration | `notebooks/<stage>/NN_<initials>_<topic>.py` (py:percent; `.ipynb` ignored) | no |
| chain code | `src/rftrace/<stage>/` | yes |
| seam formats | `src/rftrace/contracts.py` + `docs/contracts.md` + `tests/fixtures/` | yes, both people |
| run configs | `configs/<stage>_<what>.yaml` | no |
| run records | `docs/experiments/<run_id>.yaml` (append-only) | no |
| paper's main table | `docs/results.md`, numbers copied from the journal only | yes, both people |
| Kaggle kernels | `kaggle/*.j2` -> `kaggle/_build/` (ignored) | — |
| data, weights | `data/`, `runs/` — git-ignored, live in Kaggle Datasets | — |
| frozen weights, demo record | GitHub Release `weights-<date>`; `scripts/pull_weights.py` | — |

Never write into `data/<stage folder>` from a notebook or ad-hoc script; only CLI stages do.

## Hard rules

- `src/` never imports from `notebooks/`.
- Stage core functions take and return `rftrace.contracts` models and do not touch disk.
- A seam format change is one PR: model + `docs/contracts.md` + regenerated fixtures + both approve.
- Do not create notebooks per run; a notebook answers one question.
- Kaggle is a runtime, not the source of truth — the git SHA is.
- Never start training on the laptop: training runs on Kaggle. A new training config gets a smoke
  run (1 epoch, a handful of records) before the full run.
- Tags like **(D2)** in docs mark text that depends on an open question listed in
  `docs/roadmap.md` "Decisions waiting on data". When a row there is answered, grep the repo
  for its tag and rewrite every hit in the same PR; never state a tagged assumption as decided.
- Evaluation code writes the stage's main metric **and** the required diagnostics listed in
  `docs/experiments/README.md`, not just one number.
- Journal entries must pass `scripts/journal.py` (initials `as`/`mh`, fixed statuses and metric
  names per stage, see `docs/experiments/README.md`).

## Git

- Branch `<issue-number>-<slug>` or `<stage>-<slug>`; PRs target `main`; no `dev`.
- Commit types: `feat`, `fix`, `docs`, `refactor`, `test` only. `type: summary`, bullets in the body.
- Ask before pushing, creating issues/PRs, or anything hard to reverse.
- Only the paper draft is on Drive and it is the humans' to move; do not copy it into the repo
  unasked.

## Promotion checklist (notebook -> src)

See workflow.md §7. Short form: contract types in the signature, no disk I/O in the core, a test on
fixtures, notebook imports it afterwards.
