# kaggle

Jinja2 templates (`*.j2`) for Kaggle kernels. A kernel is a thin runner: it installs `rftrace` from
a pinned git SHA, mounts the input datasets, runs one CLI stage with one config and leaves the
output as a dataset version. Rendered kernels go to `kaggle/_build/` (git-ignored).

Kaggle is a runtime, not an editor — see `docs/workflow.md`.

## Installing rftrace in a kernel

The repo is private, so each person needs her own token (Kaggle secrets are per account):

1. GitHub → Settings → Developer settings → Fine-grained tokens: repo `AliinaStar/rf-trace` only,
   Contents = read-only, expiry ≥ 3 months.
2. Kaggle notebook → Add-ons → Secrets → add it as `GITHUB_TOKEN`, attach it to the notebook.
3. Run [`smoke_install.py`](smoke_install.py) with `SHA` set to the commit: it installs `rftrace`
   with the token masked in the output and prints `rftrace 0.1.0` and `cuda True`.
