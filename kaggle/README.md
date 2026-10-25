# kaggle

Jinja2 templates (`*.j2`) for Kaggle kernels. A kernel is a thin runner: it installs `rftrace` from
a pinned git SHA, mounts the input datasets, runs one CLI stage with one config and leaves the
output as a dataset version. Rendered kernels go to `kaggle/_build/` (git-ignored).

Kaggle is a runtime, not an editor — see `docs/workflow.md`.

## Installing rftrace in a kernel

The repo is private, so the install needs a GitHub token. A fine-grained token can only reach repos
of its owner, so both accounts use one token created by the repo owner:

1. Owner: GitHub → Settings → Developer settings → Fine-grained tokens: repo `AliinaStar/rf-trace`
   only, Contents = read-only, expiry ≥ 3 months. Share it once via a one-time link (e.g.
   Bitwarden Send, max 1 access); never via chat or git. On expiry or leak: revoke, reissue, reshare.
2. Each account: Kaggle notebook → Add-ons → Secrets → add it as `GITHUB_TOKEN`, attach it to the
   notebook (Kaggle secrets are per account).
3. Run [`smoke_install.py`](smoke_install.py) with `SHA` set to the commit: it installs `rftrace`
   with the token masked in the output and prints `rftrace 0.1.0` and `cuda True`.

## Running a notebook

A notebook that needs Kaggle (big downloads, long runs) goes through
[`notebook_runner.py.j2`](notebook_runner.py.j2), never as a copy pasted into the Kaggle UI:

```bash
uv run python scripts/kaggle_notebook.py notebooks/<stage>/<nb>.py --run-id <run_id> \
    --user <kaggle user> --config configs/<config>.yaml --hf-dataset kitofrank/RFUAV
uv run kaggle kernels push -p kaggle/_build/rftrace-<nb>
uv run kaggle kernels status <kaggle user>/rftrace-<nb>
uv run kaggle kernels output <kaggle user>/rftrace-<nb> -p runs/<run_id>
```

- The notebook and its configs must be committed: the kernel records HEAD.
- No GitHub token is needed: the notebook, its configs and `pyproject.toml` are inlined into the
  kernel, so notebooks that do not import `rftrace` run as they are.
- On Kaggle the files live in `/tmp/repo` (big downloads stay out of the output), the official
  `7zz` is on PATH (Kaggle's own `7z` cannot read RAR), and `RFTRACE_RUN_REAL=1` is set: a
  notebook uses it to switch from a quick local mode to the full run.
- Output: `<run_id>.ipynb` (executed, figures as small jpegs), `runs/**`, files matched by
  `--collect`, and `manifest.json` (commit, dataset revisions, error cells, size, seconds).
  A failing cell does not stop the run; check `error_cells` in the manifest.
- One kernel per notebook, `rftrace-<notebook name>`; every push is a new version. The executed
  notebook goes into the repo with the journal entry (`docs/workflow.md` §5).
