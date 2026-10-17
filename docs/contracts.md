# Contracts — file formats between stages

**Draft v0.1** · 2026-10-02 · ported from the Drive file `rftrace-contracts.docx` and extended.
This version is frozen in task P1-1 ([roadmap](roadmap.md)) and implemented as pydantic models in
`src/rftrace/contracts/`. Until then, fields marked *TBD* may still move.

A tag like **(D2)** marks text that depends on an open question in
[roadmap, "Decisions waiting on data"](roadmap.md#decisions-waiting-on-data). When that
question is answered, every place with its tag gets rewritten.

A *contract* (укр. «домовленість про формат») is the exact shape of the files one stage
writes and the next one reads. If both sides keep to it, Marta and Alina can build their halves
in parallel and plug them together without surprises.

## How to change a contract

One PR that changes all three together: the pydantic model, this file, and the regenerated
`tests/fixtures/`. Both people approve it. Never change a format silently, because the other
person's tests are what catch it. See [workflow.md](workflow.md) §3.

## Rules for every stage

- **Frequency** is always in Hz, absolute (2 437 000 000, not "+2 MHz from centre"). MHz is
  used only on screen.
- **Time** is always seconds from the start of the recording, as a float. Frame number is a
  helper field, not the main one.
- Frames are numbered from 0 within one recording.
- One recording = one `record_id`, unchanged through every stage.
- `split` is assigned per session, never per frame; see
  [Recording and session](#recording-and-session). The only exceptions, cut per recording in
  time with a gap, are listed in [Splitting RFUAV](#splitting-rfuav).
- STFT settings are written into the metadata of every product, otherwise pixels cannot be
  turned back into Hz and seconds.
- Each stage writes into folders named by `record_id`. Nothing is overwritten in place.

## Two versions of one stage (backends)

Stages 3, 5 and 6 each have two versions, and the run's config picks one. Both versions write
**the same file format**, so the next stage cannot tell which one ran. That property is the
point: either version can be swapped in without touching anything downstream.

| stage | config key | version A | version B | what we train | why both exist |
|---|---|---|---|---|---|
| 3 detector | `detect.backend` | `oracle`: copies the boxes from `labels`, no model; for RFUAV they are drawn by a threshold (seam 1 → 2) | `yolo`: trained detector | YOLO | `oracle` lets stage 4 be built before YOLO exists; oracle vs YOLO later measures what detector errors cost |
| 5 track classifier | `classify.backend` | `vote`: frames vote, majority wins | `lstm`: reads the frames in order (`classify.cell: lstm \| gru`, default `lstm`) | frame CNN (needed by both), then LSTM | both are rows of the main table: does counting help, and does order help beyond counting |
| 6 fingerprint | `fingerprint.level` | `model`: which drone model | `device`: which physical unit | `model` only | `device` needs ≥ 2 units of one model in the data, and RFUAV cannot tell units apart; the slot is kept so it can be added without a format change |

## Reviewing a seam: what to look for

You cannot judge a format in the abstract, so review it in P1-1 with the fixture files open
(`tests/fixtures/`, one real recording pushed through every seam). For each seam you produce or
read, ask:

1. **Do I have everything I need?** List what your stage uses and find each field.
   - Stage 4 needs time, frequency, confidence and frame number for each box (seam 3 → 4).
   - Stage 5 needs pixel boxes and the frame files to cut crops, plus frame order for the LSTM
     (seam 4 → 5 + `frames/`).
   - Stage 6 needs the track's time and frequency limits and the raw file (seam 1 → 2).
   - The generator needs IQ, `sample_rate`, `center_freq`, `split` and `labels.boxes`.
2. **Are the units right?** Hz, not MHz. Seconds from recording start, not frame numbers.
3. **Can I compute my metric from it?** `frame_votes` for frame accuracy, `gt_track_id` for
   IDF1.
4. **Is anything ambiguous?** If two people could fill a field differently, it needs one more
   sentence here.

Alina reviews seams 3 → 4, 4 → 5, 5 → 6 and the generator section. Marta reviews 1 → 2 and
2 → 3.

## Seam 1 → 2: the raw recording

*What it is:* the receiver's raw numbers for one recording, plus a description of it.

```
data/raw/<record_id>.npy     numpy complex64, shape (N,)
data/raw/<record_id>.json    metadata, below
```

| field | type | meaning |
|---|---|---|
| `record_id` | str | unique id, e.g. `rfuav-mini3-0007` |
| `source` | `rfuav` \| `dronedetect` \| `synthetic` | which dataset it came from |
| `receiver` | `usrp` \| `bladerf` \| `mixed` | which hardware recorded it; needed to catch a model learning the receiver instead of the drone |
| `sample_rate` | float, Hz | the dataset's own rate, not resampled |
| `center_freq` | float, Hz | centre of the recorded band |
| `duration` | float, s | |
| `snr_db` | float \| null | SNR if known (RFUAV gives it, or we add noise to a known level) |
| `interference` | `none` \| `bt` \| `wifi` \| `bt+wifi` \| null | DroneDetect file code `00/01/10/11` |
| `session_id` | str | the capture this recording was cut from, e.g. `rfuav-mini3-s02`; equals `record_id` when the dataset does not cut captures |
| `split` | `train` \| `val` \| `test` | assigned per session, never per frame; exceptions in [Splitting RFUAV](#splitting-rfuav) |
| `labels` | object | below |

`labels`:

```json
{
  "model": "DJI Mini 3",          // drone model for the whole recording; null for an empty scene
  "device": null,                 // physical unit id, if the dataset has one (check 3, Phase 0)
  "boxes": [                      // where the signal is; RFUAV ships none, so a threshold draws them (below)
    {"t_start": 0.120, "t_end": 0.124, "f_low": 2.4301e9, "f_high": 2.4321e9,
     "model": "DJI Mini 3", "source_record": "rfuav-mini3-0007", "gt_track_id": 0}
  ],
  "sources": ["rfuav-mini3-0007"] // generator only: which recordings were mixed in
}
```

`source_record` and `gt_track_id` (ground-truth track id) are what let us score the tracker on
generator scenes: they tell which box belongs to which drone. For a real single-drone recording,
every box has `gt_track_id = 0`.

The raw file is never deleted after the spectrogram is made, because stage 6 returns to it.

**Boxes for RFUAV.** RFUAV has no boxes for its raw recordings (ImageSet is `.jpg` only, and the
Roboflow detection set is drawn on its own images, with no link to our recordings). So
`labels.boxes` are drawn by a threshold: cells of 41 µs × 195 kHz that are 8 dB above the
per-bin noise floor, joined into connected areas, specks dropped, 3 MHz at each band edge
skipped. It works on drones and remote controls at 2.4 and 5.8 GHz
(`2026-10-17-as-0-threshold-boxes`). Known faults: two adjacent bursts can merge into one box,
and a weak burst can be covered only in part. The settings are those of
`notebooks/00_preconditions/05_as_threshold_boxes.py`.

### Recording and session

| term | what it is | field | role |
|---|---|---|---|
| recording | one IQ file as the dataset ships it (RFUAV: one 1 s slice of a capture) | `record_id` | unit of processing: every stage reads and writes per recording |
| session | one continuous capture that recordings were cut from (RFUAV: one pack, i.e. one xml and its slices, except the remote-control packs below) | `session_id` | unit of splitting: all recordings of a session share one `split` |

Neighbouring slices of one capture are the same drone in the same air a second apart. If one
lands in train and the next in test, test data leaks into training. So `split` is assigned per
session, and "at least 3 per model" in the subset rules counts sessions.

- DroneDetect ships whole captures, so there `session_id = record_id`.
- A generator scene is its own session (`session_id = record_id`) and inherits the split of
  its source sessions.
- RFUAV does not say whether its packs are separate captures. `SerialNumber` in the pack xml is
  a pack number, not a device id; the transmitters are cabled to the USRP, and the dataset's
  MATLAB script cuts one capture into equal pieces. So packs that look alike may be one capture.
  Until the continuity check below says otherwise, **packs of one model with the same
  `ReferenceSNRLevel` and the same xml settings are one session.** Packs of a drone with
  different SNR levels are treated as separate captures.

### Splitting RFUAV

Two ways to split a model, written per model in the subset config
(`configs/data_rfuav_subset.yaml`) as `split_mode`:

- **`by_session`** (the default). Every session goes whole into one split.
  - Models with ≥ 3 sessions (AVATA2, FPV COMBO): train, val and test are separate whole
    sessions.
  - Models with 2 sessions: train = one session, test = the other. Val = the last slices of
    the train session, with a gap of at least one slice (1 s) between train and val, so no frame
    overlaps both. **This val comes from the train session, so it is optimistic: do not tune
    hyperparameters hard against it.** The subset config says the same next to these models.
- **`in_session`**. A model whose packs are one session under the rule above (the
  remote controls) is not dropped. Its one session is cut in time, train | gap | val | gap |
  test, with the same gap as above (0.5 s for YUNZHUO H16, which has only 4 s). Its numbers go
  into the journal separately from the
  `by_session` models, and **the paper's main table uses `by_session` models only.**

Decided:
- **Test is the session with the highest serial number.** For the drones that is another video
  bandwidth (`VTSBW`) and another SNR than train (AVATA2's test is at 1 dB, MINI3's at 36 dB), so
  test difficulty differs between models; every conclusion says so instead of choosing test by
  SNR.
- **YUNZHUO H16 is cut with 0.5 s gaps** (train 2 s | 0.5 | val 0.5 s | 0.5 | test 0.5 s); a gap
  only has to be longer than the frame overlap. H12 and H30 are not used.
- Continuity check (`2026-10-15-as-0-pack-continuity`): the packs of H16 and Herelink Hx4 share
  the burst phase, so one recording; the other remote controls, FUTABA T14SG included, gave no
  verdict, so the rule above decides for them.

The subset itself (9 models, at most 6 slices per pack) is `configs/data_rfuav_subset.yaml`.

## Seam 2 → 3: spectrogram frames

*What it is:* the recording turned into pictures, cut into equal slices (frames).

```
data/frames/<record_id>/<frame_idx:06d>.png    uint8, H×W
data/frames/<record_id>/meta.json
```

`meta.json`: `n_fft`, `hop_length`, `window`, `scale` (`dB`), `vmin`, `vmax`, `freq_min`,
`freq_max` (Hz), `frame_duration` (s), `frame_overlap` (s), `n_frames`.

- **A frame** is a slice of `frame_duration` = **10 ms**, and frames overlap by `frame_overlap` =
  **2 ms** (a new frame every 8 ms). 10 ms carries signal in nearly every frame at 2.4 and 5.8 GHz.
  With 2 ms overlap most bursts lie whole in some frame (MAVIC3 PRO all, FPV COMBO 75 %: its bursts
  reach 5.1 ms); a burst cut by a frame edge is joined again by the tracker
  (`2026-10-17-as-0-frame-length`).
- `vmin`/`vmax` are global, the same for all recordings. If each frame were normalised on its
  own, weak signals would be stretched to look strong and the detector would learn the wrong
  thing.
- **Frames are not centred on the drone's frequency.** They stay in absolute Hz, because the
  pixel ↔ Hz link must hold and a scene has several drones at once. Models sit at different
  centre frequencies (DJI MINI3 at 2470 MHz, MINI4 PRO at 2450 MHz), so a model could learn the
  frequency instead of the signal. Against that, training applies a random frequency shift of at
  least ±20 MHz, **on train only**; the scene generator shifts frequency anyway. Stage 5 sees box
  crops only, so it has no absolute position to learn.
- Leak check (pending, in a `notebooks/00_preconditions/` notebook): a logistic regression on
  `CenterFrequency` and the box's centre frequency alone. If it tells MINI3 from MINI4 PRO
  clearly better than chance, the leak is real.

## Seam 3 → 4: detections

*What it is:* one row per box the detector found.

```
data/detections/<record_id>.csv
record_id, frame_idx, t_start, t_end, f_low, f_high, x, y, w, h, confidence, class_id
```

| field | meaning |
|---|---|
| `t_start`, `t_end` | seconds from recording start |
| `f_low`, `f_high` | Hz, absolute |
| `x, y, w, h` | pixels on the frame, for drawing only |
| `confidence` | 0..1; the `oracle` backend writes 1.0 |
| `class_id` | detector class; 0 = "a signal", if the detector does not name the type |

Both pixel and physical coordinates are stored. The tracker works in Hz and seconds, while
drawing works in pixels.

## Seam 4 → 5: tracks

*What it is:* detections grouped into chains, one chain per transmitter.

```
data/tracks/<record_id>.json
[ {"track_id": 0, "record_id": "...", "t_start": 0.12, "t_end": 1.87,
   "n_frames": 34, "gaps": 2, "detections": [ <rows from seam 3→4> ]}, ... ]
```

`gaps` is the number of frames missing inside the track. A track with big gaps may be two
transmitters glued together, so it is a candidate filter before stage 5.

Stage 5 reads **two** folders: `tracks/` for the chain and `frames/` to cut the picture crop of
each detection. The frame classifier looks at those crops.

**How stage 5 uses a track, step by step.**
1. Take the track's `detections`, sorted by `t_start`.
2. For each detection, open `frames/<record_id>/<frame_idx>.png` and cut the box `x, y, w, h`.
3. The frame CNN names a drone model for each crop. That is one vote.
4. `vote` counts the votes. `lstm` reads the CNN's feature vectors in time order.
5. Write one answer per track, and keep every single vote in `frame_votes`.

**Two things to settle in P1-1:**
- **Several boxes of one track in one frame (D9).** A hopping remote control may send several
  bursts within one frame, and YOLO may box each of them. Then "one vote per frame" is
  ambiguous. Proposed: one vote per **detection**, and the baseline becomes "each box judged
  alone". The field would then be renamed `votes`.
- **The true answer for a track (D10).** To score a track we must know which drone it really
  is. With `oracle`, every detection comes from `labels`, so it is known. With `yolo`, a box
  must first be matched to a true box (overlap ≥ 50%), and the track's true model is the
  majority of its matched boxes. Unmatched boxes count as false alarms. Proposed: the
  evaluation code (P2-4) does this matching, and the format stays unchanged.

## Seam 5 → 6 and 1 → 6: results

*What it is:* the final answer per track, plus the per-frame answers kept for the baseline.

```
data/results/<record_id>.json
[ {"track_id": 0,
   "type_pred": "DJI Mini 3", "type_conf": 0.93,             // stage 5
   "frame_votes": [ {"frame_idx": 12, "type_pred": "DJI Mini 3", "type_conf": 0.71}, ... ],
   "fingerprint_level": "model",                            // stage 6: model | device
   "device_pred": "DJI Mini 3", "device_conf": 0.64 }, ... ]
```

- `frame_votes` is mandatory. "Accuracy per frame", the baseline of the main experiment, is
  computed from it. Whether it holds one vote per frame or per detection is **(D9)**.
- Stage 6 works on raw IQ, not on pictures. For **each detection** of the track, it cuts that
  box's time and frequency window out of the seam 1→2 file, classifies the piece, and the
  pieces vote like in stage 5. It does not cut the whole track at once: a hopping track covers
  the whole band, so its overall frequency limits would include everything. Each piece is
  shifted to the centre of its signal before it is classified, so the absolute frequency does
  not leak into the answer.
- With `fingerprint_level = model`, `device_pred` holds a model name. RFUAV has no device id
  (`SerialNumber` is a pack number), so stage 6 stays at `model`. The field keeps its name, so
  that `device` can be added for a dataset with device ids without a format change.

## Scene generator

A separate module, not a stage. It reads several seam 1→2 recordings and writes **one**
recording in the same format, with `source = "synthetic"` and `receiver = "mixed"` when its
sources differ.

- 1–3 drones per scene. Scenes with one drone are kept on purpose, and scenes with no drone
  (`model: null`, no boxes) serve as negatives.
- Mixing parameters: time shift, frequency shift, power ratio, noise level. They are written into
  `labels`.
- Every box keeps `source_record` and `gt_track_id`.
- A scene inherits the split of its source sessions, and sessions from different splits are
  never mixed. Otherwise test data leaks into training.
- Resampling (e.g. DroneDetect 60 MS/s ↔ RFUAV 100 MS/s) happens only inside the generator.
