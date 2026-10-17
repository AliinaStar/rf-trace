# Notebooks

Exploratory work. One notebook answers **one question** ("are recordings long enough for
tracks?", "greedy vs Kalman association?"), not one run. Runs are `configs/*.yaml` + an entry in
`docs/experiments/`.

## Layout

```
notebooks/
├── 00_preconditions/   one-pager section 6: things that must hold before the track hypothesis matters
├── 03_detect/          stage 3
├── 04_track/           stage 4
├── 05_classify/        stage 5
├── 06_fingerprint/     stage 6
└── scenes/             scene generator
```

Stages 1–2 (IQ reading, STFT) are thin and go straight to `src/`; open a notebook there only if a
question comes up.

## Naming

`NN_<initials>_<topic>.py`, e.g. `01_as_record_duration.py`. `NN` gives reading order inside a
stage, initials give the owner. **Two people never edit the same notebook** — copy it instead.

## Format

Notebooks are authored as `py:percent` scripts (see `_template.py`) and paired with `.ipynb` by
jupytext. Only the `.py` is committed; `.ipynb` is git-ignored.

```bash
uv run jupytext --sync notebooks/03_detect/01_as_baseline.py   # (re)generate the .ipynb
uv run jupyter lab                                              # edit either side, sync on save
```

The pre-commit hook keeps the pair in sync. If you edited a notebook in the Kaggle UI, pull it
with `kaggle kernels pull` **before** committing, then sync — Kaggle is a runtime, not the source of
truth.

## Results

A notebook's outputs are not in its `.py`. A run worth keeping leaves its **executed** notebook
in `docs/experiments/notebooks/<run_id>.ipynb`, next to its journal entry; open that file to see
the results without running anything. Heavy notebooks run on Kaggle through
`scripts/kaggle_notebook.py`, which returns the executed notebook
([kaggle/README.md](../kaggle/README.md)). To make a notebook fit the runner:

- find the repo root by `pyproject.toml` and read settings from `configs/`, not from constants;
- keep the full run behind `RFTRACE_RUN_REAL=1` (the runner sets it), so a local run stays
  quick;
- show figures with `plt.show()` when running under Jupyter (`"ipykernel" in sys.modules`), and
  write files to `runs/`.

## Rules

- Notebooks import from `src/rftrace`; `src/` never imports from notebooks.
- Notebooks **read** stage folders under `data/` and **write** only to `runs/` or scratch. Stage
  folders are written by the CLI only.
- When a notebook has answered its question, freeze it: mark `# STATUS: frozen` in the header cell
  and stop editing. Code that other notebooks or the pipeline need moves to `src/` (see
  `docs/workflow.md`, "Promoting code").
