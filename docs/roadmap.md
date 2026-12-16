# Roadmap

Who builds what, in which order, and by when. The *why* is in [one-pager.md](one-pager.md), file
formats are in [contracts.md](contracts.md), and how we work in the repo is in
[workflow.md](workflow.md). Current results: [experiments.md](experiments.md).

Every task is a GitHub issue under its milestone (`phase-0` … `phase-3`). Phase 0 and 1 issues
are complete (why, steps, output, acceptance criteria, blockers, due date), and below there is
only an index of them. Phase 2 tasks are still short cards here; they become full issues at the
Phase 1 meeting (P1-8). New issues use the template in `.github/ISSUE_TEMPLATE/task.md`.

## Dates

Each phase ends with two fixed days:
- **Meeting** (the second-to-last day): what got done, which decisions changed, the plan for the
  next phase. Work is due **before** the meeting.
- **Fix day** (the last day): fixes that come out of the meeting. Do not start new work then.

| phase | starts | meeting | fix day |
|---|---|---|---|
| 0 — checks before we build | Mon 5 Oct | Wed 7 Oct (= go / no-go) | Thu 8 Oct |
| 1 — tracer bullet: the whole chain, dumb but working | Fri 9 Oct | Mon 19 Oct | Tue 20 Oct |
| 2 — make each stage good | Wed 21 Oct | Mon 16 Nov | Tue 17 Nov |
| 3 — paper | Wed 18 Nov | Thu 26 Nov | Fri 27 Nov |
| supervisor's edits | — | — | until Fri 11 Dec |

There is one extra meeting on **Fri 30 Oct**: frame vs track on oracle tracks (P2-2). It is the
first real answer to the main question.

The schedule assumes coding with Claude Code. What it does not speed up: Kaggle GPU time
(about 30 h/week per account), training reruns, and reading papers.

## Scope

**In:** RFUAV subset (≈ 8–12 models) · scene generator, 1–3 drones · detector (YOLO) · tracker ·
track classifier: frame CNN + vote, then LSTM · stage 6 minimal (`model` level).

**Out:** LSTM vs Mamba comparison · unknown-drone detection (open-set) · training stage 6 at
`device` level · DroneDetect (no model shared with RFUAV, D5) · DroneRFa / DroneRF /
DroneRFb-DIR beyond related work · own hardware · speed optimisation.

**Later, only if time is left:** real multi-signal test set (Mendeley 2.4 GHz or Glüge 2026) ·
`device`-level fingerprint, on a dataset with device ids (RFUAV has none) · all 37 RFUAV
models · Mamba instead of LSTM · venue comparison table (Alina).

## Owners

| | Marta | Alina |
|---|---|---|
| Phase 0 | Kaggle setup, data checks in RFUAV, RFUAV on Kaggle | Kaggle setup, literature checks |
| Phase 1 | fixtures, stages 1–3 | Kaggle loop, dumb stages 4–6, pipeline, then generator v0 |
| Phase 2 | YOLO on RFUAV + scenes, SNR evaluation | generator, tracker v2, LSTM, stage 6 |

Marta has more work in Phase 1, Alina in Phase 2. Marta's YOLO-on-scenes waits for the
generator, so Alina starts generator v0 as soon as the dumb stages 4–6 are merged.

## Decisions waiting on data

These are things we cannot decide yet. In the docs, every sentence that depends on one of them
carries its tag, e.g. **(D2)**. When a row is answered:

1. write the answer into the "status" column;
2. search the repo for the tag (`D2`) and rewrite every hit, starting with the places listed
   under "rewrite";
3. remove the tag from the rewritten text.

The meeting at the end of each phase goes through this table. Nothing is lost as long as every
row ends in "decided".

| # | open question | answered by | what changes when we know | rewrite | status |
|---|---|---|---|---|---|
| D1 | Are recordings long enough (≥ 10 frames with signal)? | P0-1 | go with the track claim, or switch to the fallback | one-pager §3, §7 (fallback); roadmap P0-4 | decided: yes, for frames ≤ 20 ms. One 1 s recording holds 79 of 99 (H16, a lower bound) and 99 of 99 (MINI4 PRO) 10 ms frames with signal (2026-10-12-mh-0-rfuav-records), so the track claim stays. 100 ms frames would give 9; frame length is D4 |
| D2 | Does RFUAV have ≥ 2 physical units of one model? | P0-1b | stage 6 stays `model`, or `device` moves from Later into Phase 2 | one-pager §2 (stage 6); contracts "Two versions", results; roadmap Scope, P2-7 | decided: RFUAV has no device id. `SerialNumber` is a pack number, and there is no other source (#26), so stage 6 stays at `model` |
| D3 | Do our recordings have boxes, or can a threshold draw them? | P0-1b | whether the `oracle` backend works; which models go into the subset | one-pager §4 rule 1; contracts `labels.boxes`, `oracle`; roadmap P1-4 | decided: a threshold draws them. RFUAV has no boxes for our recordings (ImageSet is .jpg only; the Roboflow set is not linked to them); 8 dB above the noise floor gives tight boxes on 2.4 / 5.8 GHz drones and remotes (2026-10-17-as-0-threshold-boxes); adjacent bursts can merge |
| D4 | Frame length and overlap? | P0-1 | frame length is fixed in contracts before P1-1 | contracts seam 2 → 3 (`frame_duration`, `frame_overlap`); one-pager §7 | decided: 10 ms frames, 2 ms overlap. 10 ms holds at 2.4 and 5.8 GHz; FPV COMBO bursts reach 5.1 ms, 75 % stay whole, the tracker joins the rest (2026-10-17-as-0-frame-length) |
| D5 | Which RFUAV models does DroneDetect also have? | P0-1b | subset choice; whether P2-9 is possible at all | one-pager §4 rule 4; roadmap P2-9 | decided: none. DroneDetect has DJI Mavic 2 Air S, Mavic Pro, Mavic Pro 2, Inspire 2, Mavic Mini, Phantom 4 and Parrot Disco (IEEE DataPort, DOI 10.21227/5jjj-1m32); RFUAV has none of them, so P2-9 cannot test the same classes |
| D6 | Kaggle dataset size limit vs subset size? | P0-2 | how many models / recordings fit | one-pager §4; `configs/data_rfuav_subset.yaml` | decided: fits. Kaggle allows 200 GB per dataset and 200 GB for all private datasets, 20 GB of notebook output; the subset (9 models, ≤ 6 slices per pack) is about 78 GB. Raw slices are not copied to Kaggle: stage 1 reads them from Hugging Face at a pinned revision |
| D7 | Does SMNet already decide per track? Is there code for it? | P0-3 | novelty wording; SMNet as a third baseline | one-pager §3 (claim, generator); paper draft "Related work" | answered from the abstract only: SMNet detects and classifies per spectrogram, with mixup for multi-drone scenes; no open full text and no code (`notebooks/00_preconditions/04_as_literature.md`), so no SMNet baseline. Re-check if the full text arrives |
| D8 | SNR threshold X for requirement R1 | P2-2 | the exact wording of R1 | one-pager §6 R1 | decided (#14): no X; R1 is reported as not met. No SNR level of the noisy copies reaches 0.9, and neither do the clean test records (acc_vote 0.83, acc_lstm 0.86; 2026-12-04-mh-5-frame-cnn-vote-noise, 2026-12-06-as-5-frame-cnn-lstm), so the paper gives the accuracy-vs-SNR curve instead of a threshold. 90 % is the aim on clean records only; on noisy copies the aim is a usable level, not 90 %. Training on noisy copies is the next step, not part of this paper's numbers |
| D9 | Can one track have several boxes in one frame? Then: one vote per frame or per box? | P0-1 (look), P1-1 (decide) | what `votes` holds and what "accuracy per frame" means | contracts seam 4 → 5, results (`votes`); one-pager §3; experiments README `acc_frame` | decided: one vote per detection (votes, with det_idx) |
| D10 | How does a YOLO track get its true answer (box matching)? | P1-1 | how track accuracy is scored on YOLO detections | contracts seam 4 → 5; roadmap P2-4 | decided: the evaluation code (P2-4) matches YOLO boxes to true boxes; the format does not change |
| D11 | Where does the raw IQ (stage 1 output, about 78 GB for the subset) live on Kaggle? | P1-7 (review of #45) | which kernels download from Hugging Face; what stage 1 keeps | workflow §2; `configs/data_rfuav_subset.yaml`; inputs `rftrace-raw@v1` in `configs/example_stft.yaml`, `configs/example_fingerprint.yaml` (in P1-7, with the runner change) | decided: nowhere, the raw IQ is a cache. 78 GB does not fit the 20 GB of kernel output, and a raw dataset would need four or more kernels merged by hand. Every kernel that needs IQ (stage 2, the generator, stage 6) runs stage 1 into `/tmp` for the archives it needs, one archive at a time, and deletes the IQ after use. The Hugging Face revision is pinned and the boxes come from the code at the commit, so the IQ is the same every time. Kept as the `rftrace-raw` dataset: `raw/*.json` only (meta and boxes). Cost: the download in every such run; download time and `/tmp` space are measured in the first smoke run (P1-7). Stage 1's skip check (P1-7): a record is done only when both `.json` and `.npy` exist (the `.json` is still written last), so a folder with `raw/*.json` from `rftrace-raw` still gets its IQ |
| D12 | What is the SNR of a generator scene? | P2-2 (first oracle run on scenes) | which level a scene is filed under in `*_by_snr`; the scene SNR levels of R3 | `src/rftrace/scenes/core.py` docstring; `configs/README.md` `scenes` row; `configs/scenes_v0.yaml`; noisy copies: `src/rftrace/spectrogram/noise.py`, `configs/README.md` `stft` row, `configs/stft_512_noise*.yaml`, experiments README | decided (#14): the level is nominal: added white noise relative to the mean power of the reference source (source 0) over its whole recording, its own noise floor included. The sources' own noise adds to it, and the reference need not hold the strongest drone signal. The paper states this limit. In scenes v0 the level also follows the class mix (all FUTABA frames at 0 dB, MINI3, MINI4 and SIYI at 10 dB), so the 0 vs 10 dB split of scene numbers is not read as an effect of noise |
| D13 | Which labelled scene boxes count as truth when they are not visible in the scene? | #123 (`notebooks/scenes/01_as_box_visibility.py`) | detection recall, tracker and e2e scores on scenes; which crops the CNN trains on from scenes | `rftrace.evaluate` truth on scenes; `docs/experiments/README.md` scene diagnostics; `docs/results.md` scene rows | open, proposed in #123: on the 15 test scenes 70 % of box pieces have a median under 3 dB above the floor around them (60 % by top decile; clean RFUAV 1-8 %), at both levels and for references too, so the mix, not the added noise, hides them. Proposal: evaluation treats a piece under 3 dB top-decile contrast as ignored (neither a miss nor a false detection) and reports every scene number both ways; the generator and the contract do not change here. Both people decide |

---

## Phase 0 — checks before we build (5–7 Oct)

Notebooks only, nothing in `src/`. Outcome: the check statuses in
[one-pager §7](one-pager.md#7-checks-before-we-build-phase-0) and rows D1–D7 above are filled,
plus a go / no-go. **Every task's steps, output and acceptance criteria are in its issue**; this
table is the index.

| code | issue | task | owner | due | blocked by |
|---|---|---|---|---|---|
| P0-0 | [#23](https://github.com/AliinaStar/rf-trace/issues/23) | Kaggle access for both | both | Mon 5 Oct | — |
| P0-0b | [#25](https://github.com/AliinaStar/rf-trace/issues/25) | Install rftrace on Kaggle from the private repo | Alina | Tue 6 Oct | P0-0 |
| P0-1 | [#2](https://github.com/AliinaStar/rf-trace/issues/2) | RFUAV recordings: how the signal looks | Marta | Tue 6 Oct | — |
| P0-1b | [#26](https://github.com/AliinaStar/rf-trace/issues/26) | RFUAV inventory and the subset | Marta | Tue 6 Oct | — |
| P0-2 | [#3](https://github.com/AliinaStar/rf-trace/issues/3) | RFUAV subset: Kaggle limits and download from Hugging Face | Marta | Wed 7 Oct | P0-0, P0-1b |
| P0-3 | [#4](https://github.com/AliinaStar/rf-trace/issues/4) | SMNet: is our main claim new? (D7) | Alina | Tue 6 Oct | — |
| P0-3b | [#27](https://github.com/AliinaStar/rf-trace/issues/27) | Literature: trackers on RF, reference numbers | Alina | Wed 7 Oct | — |
| P0-4 | [#5](https://github.com/AliinaStar/rf-trace/issues/5) | Phase 0 meeting: go / no-go | both | Wed 7 Oct | all above |

---

## Phase 1 — tracer bullet (9–19 Oct)

Goal: every stage exists, every seam has a fixture, and one run goes end to end on Kaggle. The
numbers are meaningless; what matters is that the measuring machine works. Tag `phase1-tracer`.

**Every new training config starts with a smoke run**: 1 epoch on a handful of recordings, to see
that it runs end to end and writes a valid `manifest.json`. Only then comes the full run. A
smoke run is not logged in the journal.

| code | issue | task | owner | due | blocked by |
|---|---|---|---|---|---|
| P1-1 | [#6](https://github.com/AliinaStar/rf-trace/issues/6) | Freeze the contracts | Marta writes, Alina approves | Fri 9 Oct | P0-4 |
| P1-1b | [#28](https://github.com/AliinaStar/rf-trace/issues/28) | Config and manifest schemas | Alina, Marta reviews | Mon 12 Oct | P1-1 |
| P1-2 | [#7](https://github.com/AliinaStar/rf-trace/issues/7) | Fixtures: one recording through every seam | Marta | Tue 13 Oct | P1-1 |
| P1-3 | [#8](https://github.com/AliinaStar/rf-trace/issues/8) | Stage 1: RFUAV reader + CLI | Marta | Tue 13 Oct | P1-1, P1-1b, P0-2 |
| P1-6 | [#11](https://github.com/AliinaStar/rf-trace/issues/11) | Kaggle loop: one command per stage | Alina | Tue 13 Oct | P0-0b, P1-1b |
| P1-3b | [#29](https://github.com/AliinaStar/rf-trace/issues/29) | Stage 2: STFT frames + CLI | Marta | Wed 14 Oct | P1-3 |
| P1-5a | [#31](https://github.com/AliinaStar/rf-trace/issues/31) | Stage 4: greedy tracker | Alina | Wed 14 Oct | P1-1, P1-2 |
| P1-4 | [#9](https://github.com/AliinaStar/rf-trace/issues/9) | Stage 3: oracle backend | Marta | Thu 15 Oct | P1-3b |
| P1-5 | [#10](https://github.com/AliinaStar/rf-trace/issues/10) | Stage 5: frame CNN + vote | Alina | Thu 15 Oct | P1-5a, P1-2, P1-6 |
| P1-4b | [#30](https://github.com/AliinaStar/rf-trace/issues/30) | Stage 3: YOLO baseline | Marta | Fri 16 Oct | P1-4, P1-6, P0-2 |
| P1-5c | [#32](https://github.com/AliinaStar/rf-trace/issues/32) | Stage 6 stub + pipeline on fixtures | Alina | Fri 16 Oct | P1-5, P1-4 |
| P1-7 | [#12](https://github.com/AliinaStar/rf-trace/issues/12) | First end-to-end run on Kaggle | both | Mon 19 Oct | P1-5c, P1-4b |
| P1-8 | [#33](https://github.com/AliinaStar/rf-trace/issues/33) | Phase 1 meeting: decisions and Phase 2 issues | both | Mon 19 Oct | P1-7 |

Alina may start the scene generator (P2-1) as soon as P1-5c is merged.

---

## Phase 2 — make each stage good (21 Oct – 16 Nov)

One issue per study, one notebook per question. Code moves to `src/` by the
[workflow §7](workflow.md#7-promoting-code-from-a-notebook-to-src) checklist. Stages 5–6 train on
**oracle tracks** first, so they do not wait for the detector.

### P2-1 · Scene generator v0 · Alina · start after P1-5c, due Tue 27 Oct
- **In:** mix 1–3 recordings of the same split, with time shift, frequency shift, power ratio and
  noise. Add empty scenes as negatives. Write `labels` with `source_record` and `gt_track_id` per
  box ([contracts](contracts.md#scene-generator)).
- **Done when:** a scenes dataset is on Kaggle and Marta can train on it.

### P2-1b · Scene generator: mix different centre frequencies · Alina · before the scenes dataset ([#50](https://github.com/AliinaStar/rf-trace/issues/50))
- **Why:** with one centre frequency per scene only AVATA2 + FPV COMBO (5760/5765 MHz) make a
  scene of two real drones; stage 4 (`idf1`) and stage 5 need such scenes far more often.
- **In:** a source recorded at another centre is put on the scene's axis by Δfc =
  `source.center_freq − scene.center_freq`, so its boxes keep their absolute frequencies; bands
  must overlap (2.4 and 5.8 GHz never mix). The strip that circular mixing wraps is zeroed, and a
  source joins only when its boxes fit `edge_margin_hz` inside the scene band (option 3 of #50,
  both approve in the PR).
- **Done when:** merged, with tests on synthetic tones; the first scenes notebook checks the
  wrapped strip and which pairs occur.

### P2-2 · Frame vs track on oracle tracks · both · meeting Fri 30 Oct
- **In:** stage 3 `oracle` → stage 4 → stage 5 (`vote`) on RFUAV test + scenes; `acc_frame` vs
  `acc_vote` at several SNR levels.
- **Output:** journal entries, and the accuracy-vs-SNR curve for requirement R1 (D8: no X, R1 not met).
- **Done when:** we know whether the gain exists. If it is ≈ 0, we discuss the fallback in that
  meeting.

### P2-3 · YOLO on RFUAV + scenes · Marta
- **In:** fine-tune the detector on the subset + generator scenes, and compare with the P1-4
  baseline.
- **Done when:** a journal entry holds `map50` on real test recordings and on scenes.

### P2-4 · SNR evaluation · Marta
- **In:** one evaluation script for all stages, which gives accuracy as `{snr_db: value}`
  (`*_by_snr` in the journal) plus a plot, **and** the required diagnostics per stage
  ([experiments README](experiments/README.md#metrics-plainly)). Where the dataset has no SNR
  level, it adds noise to a known one. It matches YOLO boxes to true boxes to give each track its
  true answer.
- **Done when:** the P2-2 and P2-8 numbers come out of this script, not out of notebooks.

### P2-5 · Tracker v2 · Alina
- **In:** association by signal features (bandwidth, burst length, period), not only by
  frequency distance, because hopping signals jump. A filter on `gaps`. `idf1` on scenes.
- **Done when:** `idf1` is better than the greedy tracker, as recorded in the journal.

### P2-6 · LSTM over tracks · Alina
- **In:** the `lstm` backend for stage 5 over the frame CNN's per-frame features. It is trained
  on oracle tracks, then checked on tracker output.
- **Done when:** `acc_lstm` sits next to `acc_frame` and `acc_vote` in the journal.

### P2-7 · Stage 6 minimal · Alina
- **In:** a small 1D CNN on raw IQ pieces cut out for each detection of the track, and the pieces
  vote (`fingerprint_level: model`). Each piece is shifted to the centre of its signal first. The
  `device` level stays a documented slot: RFUAV has no device ids.
- **Done when:** one journal entry with `acc_fp`, honestly labelled "model-level fingerprint
  baseline".

### P2-8 · Main experiment · both · by the meeting on Mon 16 Nov
- **In:** frame / vote / LSTM on YOLO detections + tracker v2, on scenes at ≥ 2 SNR levels, plus
  `acc_e2e`. Together with P2-2 (oracle) this is the paper's main table. The gap between oracle
  and YOLO shows how much the cascade loses.
- **Done when:** the table is in the journal and both agree it is final.

### P2-9 · DroneDetect · dropped
- **Dropped:** DroneDetect shares no model with RFUAV (see the D5 row), so a classifier trained on
  RFUAV has no class for its recordings. Not planned in any phase.

---

## Phase 3 — paper (18–26 Nov)

### P3-1 · Freeze results and write the paper · both
- Freeze results with tag `paper-v1`. Every number in the text comes from the journal.
- The draft lives in Google Docs (Drive).
- After 27 Nov: supervisor's edits until 11 Dec.

## Risks

| risk | what we do |
|---|---|
| a task slips to the meeting day | there is no spare day any more (meeting + fix day). Say it in chat as soon as it is clear, not on the day |
| recordings too short for tracks | check 1 passed on 5 models at 2.4 and 5.8 GHz (D1 decided); if other models or 5.8 GHz prove otherwise, the fallback claim is accuracy lost per stage ([one-pager §7](one-pager.md#7-checks-before-we-build-phase-0)) |
| Kaggle GPU quota runs out | each person has her own quota; smoke run before every full run; small models first; never train on the laptop |
| generator late → Marta blocked | generator v0 starts in Phase 1 and is the simplest possible sum of 2 recordings |
| generator checked only on its own scenes | say so in the paper; real multi-signal test is in "Later" |
| model learns the receiver, not the drone | `receiver` field in metadata; never mix datasets into one pool |
| test frames leak into training | split by whole session; generator scenes inherit the split; `in_session` models reported apart ([contracts](contracts.md#splitting-rfuav)) |
| model learns the centre frequency, not the drone | random frequency shift ≥ ±20 MHz on train; leak check with a logistic regression on frequency alone ([contracts](contracts.md#seam-2--3-spectrogram-frames)) |

## Open

- Venue, chosen once results exist (the comparison table is in "Later").
