# kaggle

Jinja2 templates (`*.j2`) for Kaggle kernels. A kernel is a thin runner: it installs `rftrace` from
a pinned git SHA, mounts the input datasets, runs one CLI stage with one config and leaves the
output as a dataset version. Rendered kernels go to `kaggle/_build/` (git-ignored).

Kaggle is a runtime, not an editor — see `docs/workflow.md`.
