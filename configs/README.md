# configs

One YAML = one reproducible run. Name: `<stage>_<what>.yaml`, e.g. `det_yolov8n_base.yaml`,
`cls_track_majority.yaml`. A config is referenced from `docs/experiments/<run_id>.yaml`; a run
without a committed config cannot be reproduced and does not count.

Two kinds of files live here:

- **Run configs** for the pipeline stages (`stage` `1`–`6` or `e2e`) and the scene generator
  (`stage: scenes`). Their schema is
  `rftrace.config.RunConfig`; `rftrace.config.load_config(path)` reads one and says what is
  wrong, one line per problem. `example_<stage>.yaml` shows one per stage, and a test loads every
  one of them.
- **Settings of checks and the data subset** (`chk_*.yaml`, `data_rfuav_subset.yaml`). They are
  read by notebooks or by stage 1 and have no shared schema.

## Run config fields

Common block, in every run config:

| field | what it is |
|---|---|
| `run_id` | `YYYY-MM-DD-<as\|mh>-<slug>`, the same rule as the journal (`docs/experiments/README.md`) |
| `stage` | `1`–`6` for one stage, `scenes` for the scene generator, `e2e` for the whole chain |
| `inputs` | exact data versions read, `name@version`, at least one: `rftrace-frames@v3`, or `kitofrank/RFUAV@<revision>` for the raw dataset |
| `seed` | random seed, required (it changes results, so it has no default); for `scenes` it seeds every scene and is part of the scene id |
| `smoke` | `true` for the smoke run (1 epoch, a handful of records) that comes before a full run; default `false`. How many records is `rftrace.runtime.SMOKE_RECORDS`, not a config field |
| `question` | optional, one line: what this run checks; copied into the journal entry |

Then **exactly** the block of the stage: one block for a stage run (`scenes` for the generator), all six
pipeline blocks for `e2e`. A block the stage does not read is an error, so a config never carries
settings that do nothing.

| stage | block | fields |
|---|---|---|
| 1 read | `read` | `subset`: path to the subset config (`configs/data_rfuav_subset.yaml`) |
| 2 STFT | `stft` | `n_fft`, `hop_length` (≤ `n_fft`), `window: hann \| hamming \| blackman` (scipy names), `scale: dB`, `vmin`, `vmax` (dB of pixels 0 and 255, global, required; `vmax > vmin`), `frame_duration` (s, default 0.010), `frame_overlap` (s, default 0.002, shorter than the frame); optional `noise` (`snr_db`: list of levels, `splits`: default `[test]`): instead of the records, write noisy copies `<record_id>-snr<level>` of the records of those splits, white noise added as in the scene generator, nominal level (D12, decided) (P2-4) |
| 3 detector | `detect` | `backend: oracle \| yolo`; with `yolo` also a `yolo` block: `weights` (starting weights: an ultralytics name such as `yolov8n.pt`, or a path under the data dir, e.g. `weights/yolo.pt` of a stage 3 kernel output in `inputs`: a fine-tune), `epochs`, `imgsz`, `batch_size`, `conf` (0..1, confidence threshold), `iou` (0..1, NMS IoU threshold); optional, null keeps ultralytics' default: `scale` (0..1, zoom augmentation), `mosaic` (0..1, mosaic probability; no effect at ≤ 10 epochs, where ultralytics' `close_mosaic` turns it off from the start); optional `max_hours` (stop after the epoch past which another would not fit in these hours; never adds epochs, unlike ultralytics `time`); optional `trained` (under the data dir, like `weights`): `run` skips training (predict -> evaluate); optional `tiles` (`width`, `overlap` px, `merge_y_iou`): cut frames along time into tiles, join the boxes of a burst back across tiles; without it YOLO sees the whole frame |
| 4 tracker | `track` | `method: greedy \| features`; `max_df` (Hz; greedy: largest centre distance from a box to the nearest box of a track's last frame; features: the scale of the frequency term), `max_gap` (frames a track may miss); `features` (required with `features`, refused with `greedy`): `w_freq`, `w_bw`, `w_dur`, `w_period` (weights of the frequency, bandwidth, burst duration and period terms), `max_cost` (a detection joins the cheapest open track at or below it), `history` (recent detections a track's medians use); optional `max_gap_share` (any method: drop tracks whose missing frames / spanned frames is above it) |
| 5 track classifier | `classify` | `backend: vote \| lstm`; `cell: lstm \| gru` only with `lstm` (default `lstm`); `crop_size` (px); `cnn`: `arch: resnet18`, `pretrained`, `epochs`, `batch_size`, `lr`, and the v2 switches (#120, defaults keep the first CNN): `schedule: constant | cosine` (default `constant`; cosine from `lr` to 0 over the epochs), `class_weights` (default false; inverse class frequency of the train crops), `per_crop_norm` (default false; each crop over its own median and std, kept in the weights so predicting follows them), `noise_aug` (default null; `low_db`, `high_db`, `p` (default 0.5): white noise on that share of train crops in the dB domain, level uniform in the range, dB below the crop's mean power); `weights` (optional, under the data dir, e.g. `weights/frame_cnn.pt` of a stage 5 kernel output in `inputs`): `run` skips training the CNN and predicts with it; `lstm` (required with `backend: lstm`, refused with `vote`): `hidden`, `layers`, `max_len` (detections per window; a track is read as consecutive windows), `epochs`, `batch_size` (windows), `lr`, `select_share` (default 0.25: the LSTM learns on val tracks, this share of each val record's latest tracks picks its epoch), `weights` (optional, e.g. `weights/track_lstm.pt` of a stage 5 lstm kernel output: `run` skips training the LSTM) |
| 6 fingerprint | `fingerprint` | `backend: stub \| cnn1d` (`stub` copies `type_*` into `device_*`, reads no IQ; `cnn1d` classifies an IQ piece per detection and the pieces of a track vote); `level: model \| device`, default `model` (RFUAV has no device id; `cnn1d` refuses `device`); with `cnn1d` also a `cnn1d` block: `piece_len` (samples per piece), `fs_out` (Hz, the rate every piece is resampled to after the box band filter; a box wider than `fs_out` is cut to it), `width` (channels of the first conv layer), `epochs`, `batch_size` (≥ 2), `lr` |
| scene generator | `scenes` | `n_scenes` (`train`, `val`, `test`, all three); `duration_s` (s, scene length, at most the shortest source); `n_sources` (probability of 1, 2, 3 drones in a non-empty scene, sums to 1); `empty_share` (probability of a scene with no drone); `time_shift_s`, `freq_shift_hz`, `power_ratio_db` (`[min, max]`, drawn uniformly; `power_ratio_db` ≥ 0, below the reference source; `freq_shift_hz` comes on top of the centre difference of a source recorded at another centre); `edge_margin_hz` (Hz kept free at each edge of the scene band, which is centred on the first source); `snr_db` (list, one level drawn per scene, nominal (D12, decided)); optional `smoke_records` (with `smoke: true`, the records to mix; on Kaggle only their archives are rebuilt; default: the first `SMOKE_RECORDS` record ids of `raw/`) |

The backends are explained in [docs/contracts.md](../docs/contracts.md#two-versions-of-one-stage-backends).

**Tracker `max_df` per data source.** A starting point, not a tuned value; `idf1` on generator
scenes decides it later.

| data source | `max_df` | measured on | why |
|---|---|---|---|
| RFUAV, oracle boxes | about 15 MHz (`15000000`) | 3 YUNZHUO H16 records, `max_gap: 3` (review of #41) | H16 hops 2–14 MHz between bursts, so 2–5 MHz breaks one transmitter into 19–106 tracks; 30 MHz also joins the fixed thin lines at about 2406 and 2460 MHz to the chain. Other models are not checked yet |

**Which recordings share a scene** (P2-1b, #50). A scene is centred on its first source. Another
source joins when it has the same split, `sample_rate` and `receiver`, comes from another
session, its band overlaps the scene band, and some shift in `freq_shift_hz` keeps every one of
its boxes `edge_margin_hz` inside the scene band; it then sits at its true absolute frequency
plus that shift. The strip its shifted band wraps into is zeroed (`src/rftrace/scenes/core.py`).
With RFUAV at 100 MS/s this lets the 2.4 GHz models (the 2440 MHz remote controls, MINI4 PRO at
2450, MINI3 at 2470) share scenes, and the 5.8 GHz ones (AVATA2 5760, FPV COMBO 5765, MAVIC3 PRO
5800); 2.4 and 5.8 GHz never mix. Which pairs really fit depends on how wide their boxes are, so
how often each pair occurs is checked in the first scenes notebook.

**No hidden defaults.** Settings that change results (STFT size, tracker limits, training
settings) have no default and must be written out: the config is the record of the run, and a
default changed in code later would change what an old config means. Defaults exist only where
`docs/contracts.md` fixes the value (frame length and overlap, `cell`, `level`).

**Blocks grow with their stage.** The blocks of stages 1–3 hold only what is decided now; each
stage's issue adds its fields to `src/rftrace/config.py`, this table and its example config in the
same PR. Numbers in the example configs are placeholders, not tuned values.
