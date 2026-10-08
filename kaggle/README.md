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
