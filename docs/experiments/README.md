# Experiment journal

One file per run, append-only. Never edit the numbers of an old entry or delete it. Copy
[_template.yaml](_template.yaml), rename it to the `run_id`, fill it in, then run:

```bash
uv run python scripts/journal.py
```

The script checks every entry and rebuilds [../experiments.md](../experiments.md), which has two
tables: **Current state** (the latest finished run per stage, so you can see where the project
is) and **All runs**. If an entry breaks a rule, the script stops with a message, and CI fails
for the same reason.

## Fields

| field | what it is | why we keep it |
|---|---|---|
| `run_id` | `YYYY-MM-DD-<who>-<stage>-<slug>`, same as the file name | unique without coordination |
| `date` | day of the run | |
| `who` | `as` (Alina) or `mh` (Marta), nothing else | |
| `stage` | `0` checks · `1`–`6` pipeline stage · `scenes` generator · `e2e` whole chain | decides which metric names are allowed |
| `question` | one plain line: what this run checks | the human description of the run |
| `commit` | git SHA the Kaggle kernel installed; tag `run/<run_id>` points at it | the exact code, reachable even after the run branch is deleted |
| `config` | path to the YAML with every setting (STFT size, backend, learning rate…) | the exact settings |
| `raw_config` | only for a stage that reads raw IQ: the stage 1 config its kernel rebuilt the IQ with (subset, threshold); written by `kaggle_pull.py`; absent when the IQ came from a scenes dataset input | the raw IQ is in no dataset (roadmap D11), so this names how it was made |
| `inputs` | exact data versions read, e.g. `rftrace-frames@v3` | the exact data. "RFUAV test" does not say which STFT made the frames; `@v3` does |
| `metrics` | numbers, with names from the table below | |
| `baseline` | `run_id` this run is compared against | without it a number means nothing |
| `artifacts` | where outputs live: the Kaggle kernel version (`kaggle:<user>/<kernel>@v<N>`), or a Kaggle dataset version for weights | big files stay on Kaggle (see below) |
| `status` | `planned` · `done` · `failed` · `discarded` | |
| `conclusion` | what we saw and what it means | may be filled a day later |

`commit`, `config` and `inputs` together are what make a run reproducible, so they are required
when `status: done`.

**Statuses.**
- `planned`: written before the run, so the idea is not lost.
- `done`: finished, and the number is trusted.
- `failed`: did not finish (crash, out of memory, Kaggle timeout), so there is no number.
  Still write down why.
- `discarded`: finished and gave a number, but later we found it cannot be trusted (a bug, test
  data leaked into training, wrong config). The entry stays, so nobody quotes that number by
  mistake.

**Artifacts stay on Kaggle.** Weights and predictions are large, and the next stage's kernel reads
them on Kaggle anyway. Downloading them to a laptop without a GPU gives nothing. Only
`manifest.json` (a small receipt of the run) is pulled into `runs/<run_id>/`. Working weights
stay in the kernel outputs that later kernels read. Frozen weights, the ones the journal, the
paper or the UI quote, go to a GitHub Release `weights-<YYYY-MM-DD>` and are fetched with
`scripts/pull_weights.py` ([workflow.md](../workflow.md) §4).

**Executed notebooks are the exception.** For a notebook run, the executed notebook is
committed as [notebooks/](notebooks/)`<run_id>.ipynb` with the entry, so its outputs and figures
can be read in the repo without re-running ([workflow.md](../workflow.md) §5). It must fit
1 MB.

## Metrics, plainly

One main number per stage goes into the journal: the one we compare runs by. Every evaluation
**also** computes the diagnostics below and saves them next to the run's outputs on Kaggle
(`diagnostics/` in the kernel output, listed in `manifest.json`). They are not optional: the
main number says *whether* a run is better, the diagnostics say *why*, and the paper needs them.

| stage | required diagnostics |
|---|---|
| 3 detector | precision, recall, mAP@0.5:0.95, mAP per class, number of missed and false boxes |
| 4 tracker | MOTA, ID switches, number of tracks per true transmitter, track length histogram |
| 5, 6 classifiers | confusion matrix, accuracy per class, macro-F1 |
| e2e | accuracy lost at each stage (oracle vs model, stage by stage) |
| all | each of the above per SNR level, where SNR is known |

`python -m rftrace.evaluate --stage 3|4|5 --data-dir <dir> [--split test]` (P2-4) computes them
(for stage 3 only precision, recall and the missed and false boxes at the written boxes;
`mAP@0.5:0.95` and mAP per class still come from the stage 3 yolo run) from a stage's output and the labelled boxes in `raw/`: each detection is matched to a true box
(IoU ≥ 0.5 per frame), which gives every track its true model and transmitter (D10). It writes
the journal metrics (`idf1`; `acc_frame`, `acc_vote`, `gain_pp`), the diagnostics with their
per-SNR split, and a plot over SNR. `--stage e2e` gives `acc_e2e`: each true drone takes the
track the IDF1 assignment pairs it with, and counts as right when that track's stage 5 answer is
its model (a drone no track found counts as wrong); with `--reference-dir <oracle chain>` it also
writes the e2e diagnostic "accuracy lost at each stage" (detection recall and precision, `idf1`,
`acc_vote`, with `--backend lstm` also `acc_lstm`, `acc_e2e`: reference, model, and the
difference). `--answer vote` scores an `lstm` run's results as its vote chain: each track's
answer is the majority of its `votes` (the same frame CNN), not the LSTM's `type_pred`. Where a dataset has no SNR level
(or too few), stage 2 with `stft.noise` writes noisy copies of its records at known levels
(configs/README.md); the chain then runs on those copies and the same script splits them per
level. A copy's level is nominal (D12, decided), not on RFUAV's own scale, so copies are scored apart
from the original records.

| name | stage | the question it answers | how it is computed | good is |
|---|---|---|---|---|
| `map50` | 3 detector | does the detector find the signals and draw the boxes in the right place? | standard YOLO score; a box counts as found if it overlaps the true box by ≥ 50% | close to 1 |
| `idf1` | 4 tracker | does the tracker keep each transmitter under one id without mixing them up? | share of detections that got the right track id | close to 1 |
| `acc_frame` | 5 | how often is one detection (one box), judged alone, given the right drone model? | correct detections / all detections, from `votes` (one vote per detection) | the baseline |
| `acc_vote` | 5 | how often is a whole track right, if frames vote? | correct tracks / all tracks, each named by the majority of its `votes` (so an `lstm` run reports it too) | > `acc_frame` |
| `acc_lstm` | 5 | how often is a whole track right, if the LSTM reads it? | correct tracks / all tracks, each named by `type_pred` of an `lstm` run; the LSTM learns on the frame CNN's features of **val** tracks, never the train crops the CNN fitted, and its entry says so (`lstm_history.json`: `features_from`, fit/select tracks) | > `acc_vote` |
| `gain_pp` | 5 | how much does deciding per track help? | best track accuracy − `acc_frame`, in percentage points | > 2 |
| `acc_fp` | 6 fingerprint | how often does the raw-signal model name the drone model right? | correct tracks / all tracks | reported |
| `acc_e2e` | e2e | from a raw recording, how often is the final answer right? | true drones whose assigned track (IDF1 assignment) names their model / true drones in the recordings | reported |

Any of these can also be given as a curve over noise level. Add `_by_snr` to the name and give a
map from SNR in dB to the value, e.g. `acc_vote_by_snr: {0: 0.71, 10: 0.93}`.
Stages `0`, `1`, `2` and `scenes` have no fixed names: write what the check measured.

## Merging: why the table can conflict and how to fix it

Each run is its own YAML file with a unique name. When Alina's branch adds one file and Marta's
branch adds another, git simply keeps both, and there is never a conflict there.

`experiments.md` is different: it is **one** file built from all YAMLs. If both branches added a
run, both rebuilt the same table and changed the same lines in different ways, and git cannot
choose. Do not fix the table by hand. After the merge all YAMLs are present, so rebuild it:

```bash
uv run python scripts/journal.py
git add docs/experiments.md
```

CI rebuilds the table and fails if the committed one differs, so a forgotten rebuild cannot slip
into `main`.

**Step by step**, when GitHub says the PR "has conflicts" in `docs/experiments.md` (the merge
button is grey):

```bash
git switch <your-branch>
git pull origin main               # git stops: CONFLICT in docs/experiments.md
uv run python scripts/journal.py   # overwrites the file with the right table from all YAMLs
git add docs/experiments.md
git commit --no-edit               # finishes the merge
git push
```

The PR becomes mergeable. If any other file is also in conflict, that one needs a real look; only
`experiments.md` can be fixed by rebuilding.
