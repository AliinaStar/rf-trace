# Main results

The paper's main table (P2-2 #14 + P2-8 #20). Every number is copied from a journal entry in
[`docs/experiments/`](experiments/), named under the table. Test split. This page is written by
hand: when a number changes, a new journal entry comes first, then this page.

## The table

| data | chain | detection | tracker idf1 | `acc_frame` | `acc_vote` | `acc_lstm` | `acc_e2e` |
|---|---|---|---|---|---|---|---|
| **RFUAV, clean** | oracle + vote | 1 (by construction) | 0.63 | 0.709 | 0.829 | — | 0.70 |
| | oracle + LSTM | 1 | 0.63 | 0.709 | 0.829 | **0.864** | **0.84** |
| | YOLO, full frames + vote | map50 0.518, recall 0.49 | 0.38 | 0.663¹ | 0.786¹ | — | 0.59 |
| | YOLO + LSTM² | same tracks | 0.38 | 0.768 | 0.780 | **0.811** | **0.86** |
| **RFUAV + noise** (−10…+10 dB) | oracle + vote | 1 | 0.63 | 0.294 | 0.317 | — | 0.28 |
| | oracle + LSTM | 1 | 0.63 | 0.294 | 0.317 | **0.369** | **0.34** |
| | YOLO, tiles + vote | map50 0.095 | 0.114 | 0.240 | 0.416³ | — | 0.25 |
| | YOLO, tiles + LSTM | same tracks | 0.114 | 0.240 | 0.416³ | **0.434** | **0.28** |
| **Scenes v0** (15 test scenes, 29 drones, 0 and 10 dB) | oracle + vote | 1 | 0.577 (purity 0.62) | 0.157 | **0.333** | — | 0.138 |
| | oracle + LSTM | 1 | 0.577 | 0.157 | 0.333 | 0.310 | 0.138 |
| | YOLO, tiles fine-tuned on scenes⁴ + vote | map50 0.098, recall 0.233 | 0.202 (purity 0.76) | 0.125 | 0.322 | — | 0.207 |
| | YOLO, tiles fine-tuned on scenes⁴ + LSTM | same tracks | 0.202 | 0.125 | 0.322 | 0.356 | 0.241 |
| | YOLO, tiles (RFUAV only) + vote | map50 0.066, recall 0.105 | 0.115 (purity 0.87) | 0.144 | 0.295 | — | 0.207 |
| | YOLO, tiles (RFUAV only) + LSTM | same tracks | 0.115 | 0.144 | 0.295 | **0.409** | **0.310** |

Next to it:

- **Stage 6, fingerprint on RFUAV:** `acc_fp` 0.695, against `acc_vote` 0.829 on the same tracks.
- **Tracker v2 (`features`):** below `greedy` everywhere (idf1 0.213 on RFUAV, 0.201 on scenes):
  a negative result (#17).
- **Greedy tuning (#122):** no `max_df` x `max_gap` point beats 15 MHz / 3 frames on val
  without merging more: on scenes idf1 rises only as purity falls, so the test rows keep it.

¹ CNN retrained on YOLO crops, not the P1-7 CNN.
² P1-7 CNN and LSTM trained on oracle tracks, predicting on the YOLO tracks of 2026-12-02.
³ Above oracle because only the tracks YOLO finds are scored; `acc_e2e` is the fair number.
⁴ The RFUAV tiled YOLOv8n fine-tuned 30 epochs on the 70 train scenes. It forgets the clean
records: on RFUAV test map50 0.239 and recall 0.45, against 0.538 and 0.57 before. At conf 0.1
(the lower value picked on the val scenes) every number is lower: idf1 0.184, `acc_vote` 0.281,
`acc_lstm` 0.316, `acc_e2e` 0.172 (vote) and 0.207 (LSTM).

## Where each row comes from

| row | journal entries |
|---|---|
| RFUAV clean, oracle + vote | `2026-12-01-mh-3-oracle`, `2026-12-01-mh-4-greedy` (idf1 in its conclusion), `2026-12-01-mh-5-frame-cnn-vote`; `acc_e2e` in the conclusion of `2026-12-02-mh-5-frame-cnn-vote-yolo` |
| RFUAV clean, oracle + LSTM | `2026-12-06-as-5-frame-cnn-lstm`, `2026-12-14-mh-e2e-oracle-lstm-rfuav` |
| RFUAV clean, YOLO + vote | `2026-12-02-mh-3-yolov8n-base`, `2026-12-02-mh-4-greedy-yolo` (idf1 in its conclusion), `2026-12-02-mh-5-frame-cnn-vote-yolo` (`acc_e2e` in its conclusion) |
| RFUAV clean, YOLO + LSTM | `2026-12-06-as-5-frame-cnn-lstm-yolo`, `2026-12-14-mh-e2e-yolo-lstm-rfuav` |
| RFUAV + noise, oracle + vote | `2026-12-04-mh-3-oracle-noise`, `2026-12-04-mh-4-greedy-noise`, `2026-12-04-mh-5-frame-cnn-vote-noise`; `acc_e2e` in the conclusion of `2026-12-04-mh-5-cnn-vote-yolo-noise` |
| RFUAV + noise, oracle + LSTM | `2026-12-07-as-5-cnn-lstm-noise`, `2026-12-14-mh-e2e-oracle-lstm-noise` |
| RFUAV + noise, YOLO + vote | `2026-12-04-mh-3-yolov8n-tiles-noise`, `2026-12-04-mh-4-greedy-yolo-noise`, `2026-12-04-mh-5-cnn-vote-yolo-noise` |
| RFUAV + noise, YOLO + LSTM | `2026-12-07-as-5-cnn-lstm-yolo-noise`, `2026-12-14-mh-e2e-yolo-lstm-noise` |
| scenes, oracle | `2026-12-06-as-3-oracle-scenes`, `2026-12-06-as-4-greedy-scenes`, `2026-12-06-as-5-cnn-vote-scenes`, `2026-12-06-as-5-cnn-lstm-scenes`, `2026-12-07-as-e2e-oracle-vote-scenes`, `2026-12-07-as-e2e-oracle-lstm-scenes` |
| scenes, YOLO fine-tuned | `2026-12-13-as-3-yolo-tiles-scenes-ft`, `2026-12-13-as-4-greedy-yolo-ft-scenes` (idf1, purity in its conclusion), `2026-12-13-as-5-cnn-vote-yolo-ft-scenes`, `2026-12-13-as-5-cnn-lstm-yolo-ft-scenes`, `2026-12-14-as-e2e-yolo-ft-vote-scenes`, `2026-12-14-as-e2e-yolo-ft-lstm-scenes`; RFUAV test of the same weights `2026-12-13-as-3-yolo-scenes-ft-rfuav`; conf 0.1: `2026-12-13-as-3-yolo-scenes-ft-c05`, `2026-12-13-as-3-yolo-scenes-ft-c10` (the val pick), `2026-12-13-as-4-greedy-yolo-ft-c10-scenes`, `2026-12-13-as-5-vote-yolo-ft-c10-scenes`, `2026-12-13-as-5-lstm-yolo-ft-c10-scenes`, `2026-12-14-as-e2e-yolo-ft-c10-vote-scenes`, `2026-12-14-as-e2e-yolo-ft-c10-lstm-scenes` |
| scenes, YOLO (RFUAV only) | `2026-12-06-as-3-yolov8n-tiles-scenes`, `2026-12-06-as-4-greedy-yolo-scenes`, `2026-12-06-as-5-cnn-vote-yolo-scenes`, `2026-12-06-as-5-cnn-lstm-yolo-scenes`, `2026-12-07-as-e2e-yolo-vote-scenes`, `2026-12-07-as-e2e-yolo-lstm-scenes` |
| fingerprint | `2026-12-06-as-6-fp-cnn1d` |
| tracker v2 | `2026-12-06-as-4-features`, `2026-12-06-as-4-features-scenes` |
| greedy tuning | `2026-12-13-as-4-greedy-grid-val` |

## What it says

1. **Track beats frame on RFUAV.** Voting adds 12 pp over one box, the LSTM 15.5 pp; the LSTM
   is ahead of voting on oracle tracks and on YOLO tracks.
2. **On clean records the loss from YOLO boxes depends on the classifier.** Against the oracle
   chain, `acc_e2e` falls 0.70 → 0.59 with voting (26 → 22 of 37 drones) but not with the LSTM
   (0.84 → 0.86, 31 → 32 of 37; one drone, so a tie, not a gain). Under noise and on scenes
   detection collapses (map50 0.066–0.098 against 0.52–0.54 on clean records), but it is not what
   limits `acc_e2e`. Under noise the CNN trained on clean records is: on oracle boxes `acc_e2e`
   already drops to 0.28 (vote) and 0.34 (LSTM), and YOLO boxes take only 3–7 pp more. For scenes
   see point 3.
3. **On scenes the oracle chain scores below the YOLO chain** (0.138 vs 0.207). On oracle boxes
   greedy merges the drones of a scene (purity 0.62) and a merged track carries one name; on YOLO
   boxes the tracks are purer (0.87). So on scenes better boxes alone do not raise `acc_e2e`
   (point 6 shows the same for the fine-tuned YOLO): the limits are merging in the tracker and
   the CNN, which names few scene boxes right even when the boxes are perfect (`acc_frame` 0.157).
4. **Scene rows are weak evidence:** 42–65 tracks and 29 drones (one drone ≈ 3.4 pp), and the
   CNN calls most scene tracks FUTABA.
5. **idf1 misleads on scenes:** one track per scene scores 0.59, above greedy, so idf1 is read
   next to purity.
6. **Fine-tuning YOLO on scenes finds the drones but does not name more of them.** Recall on
   test scenes doubles (0.105 → 0.233), map50 0.066 → 0.098, and 28 of 29 drones get a track
   (22 before), yet `acc_e2e` stays at 0.207 (vote) and falls to 0.241 (LSTM, from 0.310): with
   more boxes greedy mixes a scene's drones more (purity 0.87 → 0.76). The fine-tuned detector
   also forgets clean RFUAV (map50 0.538 → 0.239), so a detector for both needs both in training.

## Requirements

- **R1 not met (D8).** No configuration reaches 90 %, even on clean records (0.83 vote, 0.86
  LSTM); the paper gives the accuracy-vs-SNR curve. Training on noisy copies is the next step.
- **Scene SNR levels are nominal (D12).** In scenes v0 the level follows the class mix, so the
  0 vs 10 dB split is not read as an effect of noise.
