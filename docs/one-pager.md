# rftrace — the project on one page

Version 0.4 · 2026-10-19 · replaces the Drive file `rftrace-one-pager.docx`.
Start here. Then read [roadmap.md](roadmap.md) (who does what, by when) and
[workflow.md](workflow.md) (how we work in the repo). Words in *italics* are in the
[glossary](#11-glossary) at the end. Where the project is right now:
[experiments.md](experiments.md), table "Current state".

## 1. What we build

A drone talks to its remote control over radio. We take open recordings of that radio
traffic and build a program that answers, step by step: is a drone transmitting, where in the
recording is its signal, and which drone model is it? Topic No. 10 of the department requires
the whole chain, ending in an RF fingerprint classifier. The result is a scientific paper.
The department's requirement is accuracy above 90%.

We have no radio hardware and no GPU. All data comes from open datasets, and all training runs on
Kaggle.

## 2. The chain

```
recording ──1──> numbers ──2──> pictures ──3──> boxes ──4──> tracks ──5──> drone model
                    │                                                         │
                    └─────────────────────────────6───────────────────────────┴──> drone model, from raw signal
```

| # | stage | question it answers | in → out | owner |
|---|---|---|---|---|
| 1 | read | "what did the receiver record?" | dataset file → *IQ* array + metadata | Marta |
| 2 | *STFT* | "what does the air look like over time?" | IQ → *spectrogram* *frames* (PNG) | Marta |
| 3 | detector | "where in this picture is something transmitting?" | frame → boxes (*detections*) | Marta |
| 4 | tracker | "which boxes in different frames are the same transmitter?" | detections → *tracks* | Alina |
| 5 | track classifier | "which drone model is this track?" | track + its picture crops → model name | Alina |
| 6 | *fingerprint* | "which drone model, judged from the raw radio signal instead of the picture?" | IQ cut out by the track → model name | Alina |
| — | scene generator | "what if 2–3 drones fly at once?" | several recordings → one mixed recording | Alina |

Each stage reads the previous stage's folder and writes its own. The file formats between
stages are fixed in [contracts.md](contracts.md).

### Two versions of stages 3, 5 and 6

Each of these stages has two versions, and a switch in the config picks one. The output file
looks the same either way, so the next stage does not care which one ran.

| stage | version A | version B | what we train | why both versions exist |
|---|---|---|---|---|
| 3 | `oracle`: copies the right boxes from the dataset labels, no model | `yolo`: a real detector | YOLO | `oracle` lets Alina build the tracker before YOLO exists. Later, oracle vs YOLO shows how much the detector's mistakes cost |
| 5 | `vote`: the frames vote, the majority wins | `lstm`: a model reads the frames in order | the frame CNN (both need it), then the LSTM | `vote` is not a placeholder: it is a row in the main table. LSTM shows whether the *order* of frames adds anything beyond counting |
| 6 | `model`: which drone model | `device`: which physical drone | `model` only | `device` needs data with two or more units of the same model. RFUAV has no device ids, so it stays a slot, not built |

**Stage 6 in short.** For each box of a track, it cuts that piece of the raw radio signal out of
the stage 1 file. A small model (1D CNN) names the drone model from each piece, and the pieces
vote. Stage 5 looks at the picture; stage 6 looks at the raw signal, so it gives a second opinion
obtained another way. Only this `model` version is built: RFUAV has no device ids, so the
`device` version would need another dataset.

A tag like **(D2)** marks text that depends on a question we can only answer from the data. The
list of these questions, and of the places to rewrite once each is answered, is in
[roadmap.md, "Decisions waiting on data"](roadmap.md#decisions-waiting-on-data).

**Why LSTM and not GRU.** Both are recurrent networks that read a sequence step by step. GRU has
two gates and about a quarter fewer weights; LSTM has three gates and a separate memory cell.
On short sequences like ours (tens of frames), comparisons in the literature find no consistent
winner. GRU's saving does not matter here, because the LSTM reads small feature vectors, not
pictures: it trains in minutes, while hours go into the frame CNN. LSTM is the default because
it is the usual baseline in RF papers, which makes our numbers easier to compare. In PyTorch the
two are interchangeable, so `classify.cell: gru` is one config line if we want a single extra
run.

## 3. The idea we test

Published systems look at **one frame** and decide (as far as their papers say; for SMNet only
the abstract is available). We follow the signal over **many frames**
(a track) and decide once for the whole track. Our claim: the track decision is more accurate,
especially when several signals overlap.

Example. A track has 5 frames. The frame classifier says *Mini 3, Mini 3, Mavic, Mini 3, Mavic*.
- **Per frame**, 3 of 5 answers are right, so the accuracy is 60%. This is the baseline.
- **Vote over the track:** the answer is Mini 3. One answer for the whole track, and it is right.
- **LSTM over the track:** also sees the order, for example how the signal hops in frequency
  and how regular its bursts are, which no single frame shows.

All three come from the same frame classifier, so the baseline costs no extra training.
In our data one frame holds many boxes, so the "per frame" answer is really per box: the
baseline is the accuracy of single box votes.

### The gain, the main number

**Gain = track accuracy − frame accuracy**, measured on the same test tracks with the same model.
It is given in *p.p.*

> The test set has 1 000 frames, and 780 are named right on their own: frame accuracy 78%.
> Those frames form 50 tracks, and the vote gets 43 right: track accuracy 86%.
> Gain = 86 − 78 = **+8 p.p.**

Both numbers come from one file: frame accuracy from `votes` (one vote per detection), track
accuracy from
`type_pred` ([contracts](contracts.md#seam-5--6-and-1--6-results)). Gain ≥ 2 p.p., stable over
repeated runs, means the idea works.

The scene generator matters because open recordings contain one drone at a time. It
is a tool we need, not the headline: mixing recordings together (mixup) is already published
(SMNet), so the paper must say what ours does differently.

## 4. Data

- **RFUAV** is the main dataset: 37 drone models recorded on a USRP receiver, at noise levels
  from −20 to +20 dB. We use a subset of roughly 8–12 models. Marta picks them in Phase 0 by
  these rules:
  1. boxes can be drawn by a threshold (RFUAV ships none; stage 1 uses 8 dB above the noise
     floor);
  2. at least 2 sessions per model for the main table (`by_session`); a model whose packs are one
     recording is split in time (`in_session`) and reported apart
     ([contracts: splitting RFUAV](contracts.md#splitting-rfuav));
  3. one group of look-alikes from the same family (e.g. Mini 2 / Mini 3 / Mini 4 Pro), so the
     task is not trivial, plus 2–3 clearly different models.

  Why not all 37: to show whether the idea works, a subset is enough, and every extra model costs
  Kaggle disk and GPU hours. The subset is 9 models, about 78 GB
  (`configs/data_rfuav_subset.yaml`). All 37 are a "maximum" goal if time remains.
- **Generator scenes** contain 1–3 drones per scene, built from RFUAV recordings. Scenes with
  one drone are kept so that a single drone looks normal to the model. Scenes with no drone serve
  as negatives.
- **DroneDetect is not used.** It shares no drone model with RFUAV
  ([roadmap D5](roadmap.md#decisions-waiting-on-data)), so a classifier trained on RFUAV has no
  class for its recordings.
- **Later, if time is left:** real recordings with several signals at once (Mendeley 2.4 GHz
  set or Glüge 2026). These have drone + Wi-Fi + Bluetooth together with natural noise, but
  still one drone, and possibly only pictures without raw IQ. We know of no open recording with
  several *drones* at once, which is why the generator exists.

Each dataset is split into train/test on its own, by whole sessions: recordings and frames from
one session never land in both. Numbers are never averaged across datasets.

### What we train on, in which order

| when | what is trained | on what |
|---|---|---|
| Phase 1 | YOLO baseline, frame CNN | single-drone RFUAV recordings (frames, crops) |
| Phase 2, first | frame CNN + LSTM | **oracle tracks** from RFUAV, so they do not wait for YOLO |
| Phase 2, once the generator exists | YOLO fine-tuned; frame CNN + LSTM retrained | RFUAV + generator scenes (1–3 drones) |
| main experiment | nothing new: evaluation only | test recordings + test scenes, at two SNR levels |

## 5. What we measure

One main number per stage. Full definitions and names for the journal:
[experiments/README.md](experiments/README.md#metrics-plainly).

| metric | what it shows, plainly | stage | target |
|---|---|---|---|
| mAP | how well the detector draws boxes around signals (1 = perfect) | 3 | as high as we get |
| IDF1 | how rarely the tracker mixes up whose signal is whose (1 = never) | 4 | as high as we get |
| accuracy per frame | % of single frames where the model is named correctly | 5 | measured, it is the baseline |
| accuracy per track | % of tracks where the model is named correctly (vote, then LSTM) | 5 | **> 90%** |
| gain | track accuracy minus frame accuracy (§3) | 5 | **≥ 2 p.p., the main result** |
| accuracy vs SNR | the same accuracies, as a curve over noise level | 5 | shown, no target |
| fingerprint accuracy | % of tracks named correctly from the raw signal | 6 | shown, no target |
| end-to-end accuracy | accuracy of the whole chain, recording in, model name out | all | shown, no target |
| processing time | seconds per stage per second of recording, logged by every run | all | shown, no target |

**SNR level** means how much stronger the signal is than the noise, in dB. At +10 dB the signal
is clearly visible. At 0 dB signal and noise are equally strong. At −10 dB the signal is weaker
than the noise and barely visible. RFUAV has recordings from −20 to +20 dB in steps of 2 dB.
"At least two SNR levels" means every number is given, for example, at +10 dB (easy) and at
0 dB (hard).

Why the >90% goes on the track and not on the whole chain: errors multiply. Four stages at 92%
each give about 72% end to end. We report that number honestly, but separately.

### What others reported (checked against the papers in P0-3b)

All numbers are per frame (one spectrogram or one signal segment); none of these papers votes
or aggregates over frames. Where each number comes from, and what was read:
[04_as_literature.md](../notebooks/00_preconditions/04_as_literature.md#p0-3b-reference-numbers).

| paper | what | number | source |
|---|---|---|---|
| CV-CNN, Xin et al. (Sensors 26(2):620, 2026), DroneRFa, 25 classes, 50 ms segments | frame classification accuracy | 100.00% noise-free · 45.86% at −15 dB · 15.58% at −20 dB | Table 5 (noise-free); §4.4.2, Fig. 10b (−15, −20 dB); abstract |
| Li et al. (arXiv:2505.18167v2), DroneRFa + DroneRFb-DIR, AWGN −15…+15 dB | YOLOv7 detection, average over the test set | IoU 0.65 · recall 0.70 · precision 0.71; their TFD-YOLO: 0.72 / 0.77 / 0.77; no mAP | Table III (per SNR only as a plot, Fig. 12) |
| RFUAV (arXiv:2503.09033v2), 5 of 37 drones, AWGN −20…+20 dB | frame classification accuracy, best model (ViT-L-16) | 58.28% overall · 20.33% at SNR ≤ −10 dB · 56.00% at −8…+8 dB · 99.66% at ≥ 10 dB | Table 3 (STFT 256, Hot colormap); per SNR only as a plot, Fig. 6–7 |
| RFUAV, two-stage YOLO + ResNet | detection, end-to-end accuracy | not reported | §4.3 describes it, points to the repo |
| Glüge et al. (arXiv:2406.18624v3), 6 remotes + noise, 75 ms frames | frame classification, balanced accuracy | lab: ≥ 85% above −12 dB · 0.71 at −14 dB · "near chance" at −20 dB (no number); field: 0.79–0.81 | abstract and Fig. 6 (lab, plot only); Fig. 7 (−14 dB, one fold); Table VII (field) |
| Glüge et al. 2024 | flicker between consecutive frames | not reported | §I-B lengthens the input to 75 ms instead of pooling outputs |
| Glüge, Kraft et al. 2026 (Zenodo 10.5281/zenodo.21428081, NCTA 2026) | YOLOv8s detection on auto-labelled boxes | mAP50 ≈ 0.95 clean, ≈ 0.95 down to about −20 dB with noise-augmented training | dataset README only; the paper is not public |
| SMNet, Yu et al. (IEEE TCCN 2025) | multi-drone detection and classification | not reported (abstract only) | abstract: "similar precision and recall", no values |

No classifier above reaches 90% at −20 dB (15.58%, about 20% at ≤ −10 dB, near chance), so the
SNR threshold X in R1 mattered; our own curve has no level above 90 % (D8, decided in §6). The
one detection number at −20 dB (Glüge 2026, from a README, not a paper table) suggests finding
the signal holds up better than naming it.

## 6. Requirements

- **R1.** Track-level accuracy of the drone model > 90% on the clean records of the RFUAV subset;
  on added noise the aim is a usable level, shown as accuracy against SNR. Not met (D8, decided
  in P2-2): acc_vote 0.83 and acc_lstm 0.86 on the clean test records, no noise level above 0.9.
  The paper reports the curve and names training on noisy copies as the next step.
- **R2.** Gain of track over frame ≥ 2 p.p., stable across repeated runs. If it is lower or
  unstable, the hypothesis is rejected, and we still report it.
- **R3.** All numbers are given on mixed scenes and at least at two SNR levels.
- **R4.** All six stages run end to end, and the end-to-end number is reported.
- **R5.** Every number in the paper has a journal entry in `docs/experiments/` with a commit and a
  config.

## 7. Checks before we build (Phase 0)

If check 1 fails, the track idea does not make sense. Check 2 failing only makes the tracker
easier. Open decisions that depend on these checks are listed in
[roadmap.md, "Decisions waiting on data"](roadmap.md#decisions-waiting-on-data).

| # | check | passes if | status | who |
|---|---|---|---|---|
| 1 | Recordings are long enough to give tracks of many frames | in a typical (median) recording the signal is present in **≥ 10 frames** | **passes** for frames ≤ 20 ms: one 1 s recording holds 79 of 99 (YUNZHUO H16, a lower bound) and 99 of 99 (DJI MINI4 PRO) 10 ms frames with signal. One recording per model, 2 models. Frames are 10 ms; 100 ms frames would give only 9 per recording. Holds for the 5.8 GHz drones too | Marta |
| 2 | The signal moves in frequency within a recording | visible on hand-drawn spectrograms | **partly**: the H16 main band does not hop; MINI4 PRO sends narrow bursts on a few fixed frequencies besides its video band, and whether that is one transmitter switching channels is not established | Marta |
| 3 | RFUAV has more than one physical drone of the same model | ≥ 2 units for some model | **cannot be told**: `SerialNumber` is a pack number, not a device id, and there is no other source (roadmap D2, decided) | Marta |
| 4 | RFUAV has boxes (where the signal is) for our recordings | boxes exist, or a threshold draws them | **passes** by threshold: no boxes ship with the recordings, but 8 dB above the noise floor draws tight boxes on all four kinds of signal checked | Marta |
| 5 | SMNet does not already decide per track | stated after reading it fully | **from the abstract only**: per spectrogram; no open full text, no code. Re-check when the text arrives | Alina |
| 6 | Nobody has published a tracker on RF spectrograms | IEEE Xplore search finds none | **passes**: none found in IEEE Xplore, Semantic Scholar, arXiv and web search, 2023–2026 (`notebooks/00_preconditions/04_as_literature.md`) | Alina |

Why 10 frames: voting over 2–3 frames barely differs from one frame, while 10 is a real sample.
Frame length is 10 ms. Frames have a 2 ms overlap.

Check 1 passed, so the paper keeps the track claim of §3. The fallback below stays on record in
case later data (other models, the 5.8 GHz band) prove otherwise.

**Fallback, not used:** the chain is built anyway, because the topic requires it. Only the
paper's main claim changes, to "how much accuracy each stage of the chain loses". This is
measured by swapping each stage for its oracle version, and needs no new models.

## 8. What counts as success

- **Minimum:** all six stages run end to end, and the gain number exists, even if it is zero.
- **Normal:** gain ≥ 2 p.p., track accuracy > 90%, paper submitted.
- **Maximum:** the gain also holds on all 37 RFUAV models.

## 9. What we do not do

- No own hardware, no own recordings.
- No speed optimisation and no real-time claim. Processing time is logged, though (§5).
- No LSTM-vs-Mamba comparison. Stage 5 uses one sequence model, an LSTM.
- No unknown-drone detection (open-set).
- Stage 6 is not taken beyond a minimal, honestly labelled version.
- No claims about autonomous drones or drones on fibre-optic control, which have no radio link
  to catch.

## 10. Where things are

| what | where |
|---|---|
| tasks and dates | [roadmap.md](roadmap.md), GitHub milestones `phase-0`…`phase-3` |
| file formats between stages | [contracts.md](contracts.md) |
| results so far | [experiments.md](experiments.md) |
| how to log a run, metric names | [experiments/README.md](experiments/README.md) |
| how we work (branches, Kaggle, review) | [workflow.md](workflow.md) |
| paper draft | Google Docs (Drive) |

## 11. Glossary

| term | meaning |
|---|---|
| IQ | the raw output of a radio receiver: a long list of complex numbers, millions per second |
| sample rate | how many IQ numbers per second (RFUAV: 100 million) |
| STFT | the maths that turns IQ into a spectrogram |
| spectrogram | a picture of the air: x = time, y = frequency, brightness = power |
| recording | one IQ file, `record_id`; unit of processing ([contracts](contracts.md#recording-and-session)) |
| session | one continuous capture recordings were cut from, `session_id`; unit of splitting ([contracts](contracts.md#recording-and-session)) |
| device id | id of one physical drone or remote control (one unit of a model), `labels.device`; RFUAV has none, so stage 6 names the model, not the unit |
| frame | one fixed-length slice of the spectrogram, saved as one PNG and fed to the detector |
| burst | one short radio transmission, a bright spot on the spectrogram |
| FHSS | frequency hopping: the remote control jumps between frequencies many times a second |
| detection | one box on one frame: "something transmits here, at this time and frequency" |
| track | detections from several frames joined because they come from the same transmitter |
| SNR | signal-to-noise ratio in dB; 0 dB = signal as strong as the noise, negative = weaker |
| fingerprint | small hardware quirks in a transmitter's signal that identify it (укр. «радіовідбиток») |
| oracle | a fake stage that returns the right answer from labels; lets later stages start early |
| fixture | one tiny real example of every file format, committed to git, used by tests |
| seam / contract | the file format between two stages ([contracts.md](contracts.md)) |
| baseline | the simple method we compare against; here, the per-frame decision |
| LSTM / GRU | neural networks that read a sequence step by step and remember what came before |
| mAP | detector quality score from 0 to 1 |
| IDF1 | tracker quality score from 0 to 1 |
| p.p. | percentage points: 85% → 88% is +3 p.p. |
