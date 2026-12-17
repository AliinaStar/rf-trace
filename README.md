# rf-trace

Which drone is this, judged by its radio signal? rf-trace takes an open recording of the radio link
between a drone and its remote control and goes step by step from the raw signal to the name of the
drone model:

```
IQ recording -> spectrogram frames -> signal detector -> tracker -> track classifier -> drone model
                                                            └-> raw signal of the track -> fingerprint (second opinion)
```

The research question is whether **deciding once per track beats deciding per single box**. Published
systems we found judge one spectrogram frame; here the signal is followed through many frames first.

By Alina Starchenko and Marta Hrudzynska. The project in plain words, with a glossary:
[docs/one-pager.md](docs/one-pager.md).

## Results

All six stages run from recording to answer. Test split, 9 drone models of the open dataset
[RFUAV](https://huggingface.co/datasets/kitofrank/RFUAV). Every number has a journal entry with its
commit and config; the full table, its sources and the reading of it are in
[docs/results.md](docs/results.md).

Share of correct names on clean records, with the true boxes as input (403 tracks):

| one box | vote over the track | LSTM over the track |
|---|---|---|
| 0.709 | 0.829 | **0.864** |

Share of drones the whole chain names right (`acc_e2e`), vote / LSTM:

| data | true boxes | boxes from YOLO |
|---|---|---|
| clean records (37 drones) | 0.70 / 0.84 | 0.59 / **0.86** |
| the same records + noise, −10 to +10 dB | 0.28 / 0.34 | 0.25 / 0.28 |
| generated scenes with up to 3 drones (29 drones) | 0.14 / 0.14 | 0.21 / 0.31 |

- **The idea holds on clean records:** the track adds 12 pp (vote) and 15.5 pp (LSTM) over one box.
- **The 90 % target is not reached:** the best track accuracy is 0.864.
- **Noise and several drones at once are still hard.** Under noise the limit is the classifier, which
  was trained on clean records only; on scenes it is also the tracker, which merges drones.
- **Limits of the evidence:** one training run per configuration (one seed), and on scenes one drone
  is 3.4 pp.

## See it without installing anything

- [docs/results.md](docs/results.md): the main table and what it says
- [docs/experiments.md](docs/experiments.md): the journal, every run with its conclusion
- [docs/contracts.md](docs/contracts.md): the file formats between the stages
- `src/rftrace/`: the code, one package per stage

## Run it

You need [uv](https://docs.astral.sh/uv/); it installs Python 3.13 itself. No GPU is needed for this.

```bash
git clone https://github.com/AliinaStar/rf-trace.git
cd rf-trace
uv sync --extra cpu --extra dev
uv run pytest
```

### The demo

A web page that walks one real test record (YUNZHUO H16) through the chain.

1. Download
   [the demo record](https://github.com/AliinaStar/rf-trace/releases/download/weights-2026-12-07/demo-rfuav-yunzhuo-h16-s00047-pack2-01.zip)
   (238 MB) and unzip it into `data/demo/`, so that `data/demo/raw/` and `data/demo/frames/` exist.
2. Build the page data:

   ```bash
   uv run python scripts/ui_demo.py --data-dir data/demo --record rfuav-yunzhuo-h16-s00047-pack2-01
   ```

3. Open `ui/index.html` in a browser and press «Взяти приклад з RFUAV» (the page is in Ukrainian).

With the [GitHub CLI](https://cli.github.com/) logged in, `uv run python scripts/pull_weights.py`
replaces step 1 and also puts the model weights into `runs/`.

### Check the numbers

The release [`data-2026-12-17`](https://github.com/AliinaStar/rf-trace/releases/tag/data-2026-12-17)
has the labels and the outputs of 34 runs, and the commands that re-score a chain from them.

## Data

Data and weights are not in git:

| what | where |
|---|---|
| raw recordings (our subset is about 78 GB) | [RFUAV](https://huggingface.co/datasets/kitofrank/RFUAV), subset in `configs/data_rfuav_subset.yaml` |
| labels, detections, tracks, results | release [`data-2026-12-17`](https://github.com/AliinaStar/rf-trace/releases/tag/data-2026-12-17) |
| trained weights, demo record with its raw signal | release [`weights-2026-12-07`](https://github.com/AliinaStar/rf-trace/releases/tag/weights-2026-12-07) |
| spectrograms, raw signal of the scenes | not published; stages 1–2 and the scene generator rebuild them |

The outputs of nine runs, among them the LSTM runs on clean and noisy records, are not in the data
release yet; their numbers are in the journal.

Training and the full runs happen on Kaggle, because the laptops have no GPU:
[kaggle/README.md](kaggle/README.md).

## Layout

```
src/rftrace/        the chain: contracts.py (file formats) + one package per stage (io, spectrogram,
                    detect, track, classify, fingerprint), scenes (generator), evaluate (metrics)
configs/            one YAML = one run
docs/               the project, results, journal, contracts, roadmap, workflow
docs/experiments/   one YAML per run; docs/experiments.md is generated from them
notebooks/          exploration by stage, py:percent scripts
kaggle/             kernel templates; a kernel installs rftrace at a git SHA and runs one stage
scripts/            journal, Kaggle runner, weights and demo tools
tests/              pytest on small fixtures
ui/                 the demo page
```

How we work in the repo: [docs/workflow.md](docs/workflow.md).
