# kaggle

Jinja2 templates (`*.j2`) for Kaggle kernels. A kernel is a thin runner: it installs `rftrace` from
a pinned git SHA, mounts the input datasets, runs one CLI stage with one config and leaves the
output as a dataset version. Rendered kernels go to `kaggle/_build/` (git-ignored).

Kaggle is a runtime, not an editor — see `docs/workflow.md`.

## Installing rftrace in a kernel

A stage kernel needs **no GitHub token**. Kaggle gives no secrets to a kernel pushed through the
API (`get_secret` fails with HTTP 400), and a batch kernel cannot attach a dataset itself
("New Datasets cannot be attached in non-interactive sessions"). So `kaggle_run.py`, before it
pushes the kernel:

1. builds the rftrace wheel of the commit (`git archive <commit>` + `uv build --wheel`, so the
   working tree does not leak in) and writes a `COMMIT` file next to it;
2. uploads both as a new version of the private dataset `<user>/rftrace-src` (created on first
   use) and waits until it is ready;
3. lists `<user>/rftrace-src` and every Kaggle input in `dataset_sources` of
   `kernel-metadata.json`, so Kaggle attaches them to the kernel.

The kernel installs `rftrace[kaggle]` from that wheel and stops unless its `COMMIT` is the
kernel's commit. The git SHA stays the source of truth: HEAD must still be pushed.

[`smoke_install.py`](smoke_install.py) still installs from GitHub with a `GITHUB_TOKEN` secret
(Add-ons → Secrets, attached to the notebook); it is for an interactive notebook only.

## Running a pipeline stage

One stage, one config, one kernel ([`stage.py.j2`](stage.py.j2)), then the journal entry:

```bash
uv run python scripts/kaggle_run.py --stage 4 --config configs/<config>.yaml [--user <kaggle user>]
uv run python scripts/kaggle_pull.py <run_id>
uv run python scripts/journal.py
```

A stage that reads raw IQ (stage 2, stage 6 with `fingerprint.backend: cnn1d`) also names the
stage 1 config that rebuilds it:
`--stage 2 --config configs/<stft>.yaml --raw-config configs/<read>.yaml` (see "Raw IQ" below).

`kaggle_run.py` validates the config (`rftrace.config.load_config`) and refuses unless HEAD is
pushed and `configs/`, `src/` and `pyproject.toml` are committed: the kernel installs `rftrace`
from that SHA (the wheel in `<user>/rftrace-src`, above). It renders `kaggle/_build/<run_id>/`
(`runner.py`, `kernel-metadata.json`, `run.json`), publishes the wheel and pushes the private
kernel `<user>/rftrace-<run_id>`; `--dry-run` renders only. `--user` defaults to the Kaggle API user;
a dry run without one renders for the placeholder `kaggle-user`, so it needs no `kaggle.json`.
The run_id must keep the kernel name within 50 characters.
`--accelerator NvidiaTeslaP100` (or `NvidiaTeslaT4`; GPU stages only) writes `machine_shape` into
`kernel-metadata.json`; without it Kaggle picks its default GPU (T4 x2). An account runs at most
2 GPU batch sessions at a time, queued ones included.
`--cpu` (stage 5 only, when every model is given as weights, i.e. the run only predicts) drops
the GPU, so the kernel skips the GPU queue; inference picks CPU itself. A config that trains is
refused.

Before it uploads anything, a real (not `--dry-run`, not `smoke: true`) run tags HEAD with the
annotated tag `run/<run_id>` and pushes it to origin. Run configs are not reviewed, so a run is
often pushed from a branch that is never merged; the tag keeps the commit the journal entry names
(`commit:`) reachable after that branch is deleted. Pushing the same run_id again at the same
commit leaves the tag alone. If the tag (local or on origin) points at another commit, the script
stops: a rerun of the same run_id after a fix (a new kernel version, `@v2`) passes `--retag`,
which moves the tag to HEAD and force-pushes it (the journal entry, written by `kaggle_pull.py`
from the last version's manifest, names the new commit too); anything else gets a new run_id.
Smoke runs are not logged, so they get no tag. The tag is pushed before the kernel, so a failed
`kaggle kernels push` leaves a tag without a run; harmless, a retry at the same commit passes.

The kernel:

1. installs `rftrace[kaggle]` at the commit (the `kaggle` extra adds ultralytics; torch ships in
   the image), puts the official `7zz` on PATH (Kaggle's own `7z` cannot
   read RAR; stage 1 unpacks RFUAV archives) and writes `configs/` to `/tmp/repo`;
2. fetches each Kaggle input `[owner/]rftrace-<folder>@v<N>` at exactly version N
   (`kagglehub`, owner defaults to the kernel's user) and links it as `/tmp/data/<folder>`.
   A dataset `rftrace-<folder>` holds the files of `data/<folder>/`. Inputs with another version
   (`kitofrank/RFUAV@<revision>`) are read by the stage itself;
3. runs `python -m <module> --config <config> --data-dir /tmp/data`, module per stage from
   `STAGES` in `src/rftrace/pipeline.py` (the local pipeline runs the same commands); a stage that
   reads raw IQ runs once per archive instead (below);
4. leaves in the output `data/<output folder>/**`, `metrics.json`, `diagnostics/**` and
   `manifest.json` (`rftrace.manifest.Manifest`: commit, config, inputs, metrics, diagnostics,
   seconds). A failed stage still writes the manifest and fails the kernel.

`kaggle_pull.py <run_id>` waits for the kernel, downloads only `manifest.json` into
`runs/<run_id>/` and writes `docs/experiments/<run_id>.yaml`: `done` if the kernel completed,
`failed` otherwise, `question` from the config, metrics from the manifest. Fill `baseline`,
`conclusion` and the kernel version in `artifacts`. On a laptop without the build folder pass
`--kernel <user>/rftrace-<run_id> --config configs/<config>.yaml`. Smoke runs (`smoke: true`)
are not logged: the manifest is pulled and checked, no entry is written.

**What a stage CLI must do** to plug in:

- accept `--config <file> --data-dir <dir>`, read `<dir>/<input folder>/`, write
  `<dir>/<output folder>/` (docs/contracts.md) and exit non-zero on failure;
- with `smoke: true`, process only `rftrace.runtime.smoke_records(record_ids, cfg.smoke)`
  (the first `SMOKE_RECORDS` record_ids, sorted) and train 1 epoch. A stage that trains and
  tests applies it per split, so every split is present (`rftrace.runtime.smoke_per_split`,
  used by stage 3 yolo and stage 5); training refuses CPU (`rftrace.runtime.train_on_cuda`);
- if it evaluates: `rftrace.runtime.write_metrics({...})` with the stage's metric names and the
  required diagnostics into `rftrace.runtime.diagnostics_dir()` (both no-ops off Kaggle).

**Raw IQ** ([roadmap D11](../docs/roadmap.md#decisions-waiting-on-data)). `raw/*.npy` (about
78 GB for the subset) is in no dataset, so a stage whose `StageCli` has `needs_iq` (stage 2, the
scene generator, and stage 6 with the `cnn1d` backend: `rftrace.pipeline.stage_cli`) rebuilds it
in the kernel. `--raw-config` names the stage 1 config whose subset and `read.threshold` to use;
its inputs (`kitofrank/RFUAV@<revision>`) must be in the run config's inputs, `rftrace-raw` must
not (the kernel writes `data/raw/` itself; the scene generator, below, is the exception), and the
manifest and the journal entry record it as `raw_config`. `kaggle_run.py` splits the subset by archive:
one stage 1 config and subset per archive, with the run's `smoke` (a smoke run rebuilds only the
archive of the subset's `smoke_records`). For each archive, in subset order, the kernel:

1. runs stage 1 (`python -m rftrace.io`, unchanged) on that archive's config into
   `/tmp/data/raw/`: download, unpack, `.npy` and `.json` per record;
2. runs its own stage on `/tmp/data`. It sees the `.json` of every archive so far but the
   `.npy` of this archive only, so it must skip a done record without opening its `.npy`.
   `metrics.json` is rewritten on every call, so a stage that evaluates must score all records
   each time (the last call counts). The kernel sets `RFTRACE_IQ_PENDING` to the number of
   archives still to come (`rftrace.runtime.iq_pending()`, 0 after the last one): stage 6
   `cnn1d` caches its IQ pieces in `data/fp_pieces/` on every call and trains, predicts and
   scores only when it is 0;
3. deletes `raw/*.npy`, then goes on with the next archive. A failure in either step stops the
   kernel (manifest still written).

The output also keeps `diagnostics/iq_cache.csv`: per archive the records, stage 1 and stage
seconds, the IQ written (GB), the peak disk growth during stage 1 (download + unpack + IQ) and the
free disk after it. On success it keeps `data/raw/*.json` too: save it as the `rftrace-raw`
dataset (meta and boxes for the stages that read no IQ). `seconds` in the manifest has `1` and
the stage (the stage only if it ran).

Kernel outputs are not dataset versions (`outputs` in the manifest stays empty). A result the
next stage reads is saved as a dataset version `rftrace-<folder>` by hand for now. A big output (the
frames of the whole subset, ~10 GB, 12 000+ files) is too slow to pull through a laptop
(`kaggle kernels output` fetches file by file), and the Kaggle UI's "New Dataset" from an output
offers only its first 500 files. So the next stage reads the kernel's output directly: list it
in the config's `inputs` as `[owner/]<kernel slug>@k<version>` (e.g.
`martahr/rftrace-2026-12-01-mh-2-stft-512@k1`). `kaggle_run.py` attaches it as a
`kernel_sources` entry, and the kernel links every `data/<folder>/` of that output that no
dataset input already gave (datasets win). A dataset made from a whole output is read too: it is
named `rftrace-<folder>-<suffix>` and the files are taken from `data/<folder>/` inside it.

**The scene generator** (`--stage scenes`, config with `stage: scenes`) reads raw IQ too, but a
scene mixes recordings of several archives, so it cannot finish a scene per archive. It runs
like stage 2 above, with `--raw-config`, and differs in three ways (`StageCli.plans_from_meta`):

```bash
uv run python scripts/kaggle_run.py --stage scenes --config configs/scenes_v0_smoke.yaml \
    --raw-config configs/read_rfuav_subset.yaml
```

- **Plan first.** Its inputs list `rftrace-raw@v<N>` as well (refused for stage 2): the `.json`
  of every record, so the generator plans all scenes from the seed before any IQ is there. The
  plan cannot depend on the archive order. Stage 1 rewrites the `.json` of each archive it
  rebuilds; if a later call plans other scenes (that `rftrace-raw` came from another subset,
  threshold or code), the generator fails.
- **Render when complete.** After each archive the generator writes every scene whose sources
  all have IQ. For a scene still waiting it keeps only the samples that scene reads of the
  sources here now (0.2 s per source, not the whole 1 s record), plus each source's mean power,
  in `/tmp/data/_scenes_cache/`, and drops them once no waiting scene needs them. The kernel sets
  `RFTRACE_IQ_PENDING` to the archives still to come; at 0 (the last), a scene that still waits
  is an error. The scenes are the same, bit for bit, as from one call on a whole `raw/` (tested).
- **Output.** `data/scenes/raw/` (written straight into `/kaggle/working`), `iq_cache.csv`, the
  manifest; no `data/raw/*.json` (they came from the input). Save the kernel output as a
  dataset `rftrace-scenes[-<suffix>]` in the Kaggle UI (too big to pass through a laptop);
  locally the stages read it with `--data-dir data/scenes`.

**Stages on scenes.** Any stage but the generator that lists a scenes dataset
(`rftrace-scenes[-<suffix>]@v<N>`) gets its `raw/` linked as `/tmp/data/raw`, read-only: a
scene is a recording in the raw format, `.npy` included, so stage 2 (or stage 6 `cnn1d`) reads
its IQ from there and takes no `--raw-config` (refused, as is `rftrace-raw` next to it and
`stft.noise`: scenes carry their own noise, D12). The manifest then has no `raw_config`.

```bash
uv run python scripts/kaggle_run.py --stage 2 --config configs/stft_512_scenes_smoke.yaml
```

Only a dataset is read this way: a raw kernel output of the generator still gives
`data/scenes/`, which no stage reads.

Cost, measured by planning `configs/scenes_v0.yaml` on the real subset (100 scenes of 0.2 s):
each archive is downloaded once, as for stage 2; the cache holds at most about 6 GB (keeping the
waiting sources' whole `.npy` instead: 14-19 GB); the scenes add up to 16 GB of output. The peak
is still stage 1 on the biggest archive (DJI AVATA2) plus that. With `smoke: true` and
`scenes.smoke_records` only the archives of those records are rebuilt
(`configs/scenes_v0_smoke.yaml`: YUNZHUO H16 and Herelink Hx4). `iq_cache.csv` also has
`stage_peak_gb` (disk growth while the stage ran) and `used_gb` (disk used since the loop began,
after the archive's IQ is deleted: cache plus output).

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
