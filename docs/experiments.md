# Experiments

Generated from `docs/experiments/*.yaml` by `scripts/journal.py`; do not edit by hand.

## Current state

Latest finished (`done`) run per stage.

| stage | latest run | who | metrics |
|---|---|---|---|
| checks | 2026-10-17-as-0-rfuav-records | as | h16_main_burst_ms=3.0, h16_main_period_ms=5.0, h16_frames_with_signal_10ms=79, h16_frames_10ms=99, mini4_video_burst_ms_median=0.48, mini4_video_period_ms=2.5, mini4_blobs_per_10ms_frame_mean=17.2, mini4_frames_with_signal_10ms=99 |
| read | not started |  |  |
| STFT | not started |  |  |
| detector | not started |  |  |
| tracker | not started |  |  |
| track classifier | not started |  |  |
| fingerprint | not started |  |  |
| scene generator | not started |  |  |
| whole chain | not started |  |  |

## All runs

| run_id | stage | who | question | metrics | baseline | status | conclusion |
|---|---|---|---|---|---|---|---|
| 2026-10-12-mh-0-rfuav-records | 0 | mh | how long are bursts and how often do they repeat in RFUAV recordings, and what frame length fits? | h16_main_burst_ms=3.0, h16_main_period_ms=5.0, h16_frames_with_signal_10ms=79, h16_frames_10ms=99, mini4_video_burst_ms_median=0.48, mini4_video_period_ms=2.5, mini4_blobs_per_10ms_frame_mean=17.2, mini4_frames_with_signal_10ms=99, inventory_archives=37, inventory_packs=53, models_with_2plus_packs=12 |  | done | One 1 s slice per model (H16 remote control, MINI4 PRO drone), thresholds are our own choices. Frame 10 ms holds at least one whole burst of both; many boxes per frame (D9); 10 ms not yet checked on a 5.8 GHz drone (D4 proposal). h16_frames_with_signal_10ms is a lower bound: the H16 in-band level falls by about 17 dB over the slice, and at noise + 10 dB 125 of about 200 main bursts are found. Figures are in runs/p0-1_records/ (git-ignored). |
| 2026-10-15-as-0-pack-continuity | 0 | as | are the packs of one RFUAV remote control one continuous capture? | models=8, models_within_pack_control_passes=2, within_pack_continuous=4, within_pack_break=3, within_pack_no_period=10, between_packs_continuous=3, between_packs_break=3, between_packs_no_period=14 |  | done | The test gives a verdict only where the within-pack control passes: YUNZHUO H16 and Herelink Hx4 (bursts every 5.000 ms). On both, the start of one pack sits in the burst phase of the end of the other (lag 0.00), so their packs come from one recording or at least one recording clock; chance alignment of two unrelated captures is a few percent. Adjacency cannot be told: 1 s holds almost exactly 200 periods, so a gap of whole seconds looks the same as no gap. H12, H30, SIYI MK15, MK32: no clear burst period, no verdict. FUTABA T14SG (SNR 24 vs 25): the within-pack control fails, no verdict. Negative control DJI MAVIC3 PRO fails within a pack too, so this run never showed a break on real data (only on synthetic). Noise floor changes < 1 dB at every boundary; the xml differs only in IQFileName and, for T14SG and MAVIC3, ReferenceSNRLevel. The "one session" rule in docs/contracts.md stands. The HF revision was not logged by the kernel; d91868143eb1 is the dataset head, unchanged since 2026-07-27. Kernel v1 failed (Kaggle's p7zip has no RAR codec) and is not a separate run. |
| 2026-10-17-as-0-pack-continuity-rerun | 0 | as | does the pack continuity check give the same verdicts when run through the notebook runner? | models=8, models_within_pack_control_passes=2, within_pack_continuous=4, within_pack_break=3, within_pack_no_period=10, between_packs_continuous=3, between_packs_break=3, between_packs_no_period=14, boundaries_same_as_baseline=37 | 2026-10-15-as-0-pack-continuity | done | Same code path, now executed as a notebook by scripts/kaggle_notebook.py. All 37 boundaries give the same verdict and lag as the baseline, so the conclusions there stand unchanged. The executed notebook with every figure is docs/experiments/notebooks/<run_id>.ipynb. |
| 2026-10-17-as-0-rfuav-inventory | 0 | as | how many packs, slices and seconds does each RFUAV archive have? | inventory_archives=37, inventory_packs=53, models_with_2plus_packs=12, pack_seconds_median=7, unpacked_gb_models_with_2plus_packs=136.5 |  | done | Marta's notebook 02, run in full on Kaggle (it downloads every archive, lists it, keeps the xml and deletes the archive). It reproduces the inventory Marta reported in #26 and PR #36: 37 archives, 53 packs, 12 models with at least 2 packs (about 137 GB unpacked), median pack 7 s. sessions.csv and models.csv are in the kernel output (collected/). The notebook has no config file of its own, so `config` points at the notebook. The executed notebook is docs/experiments/notebooks/<run_id>.ipynb. |
| 2026-10-17-as-0-rfuav-records | 0 | as | do Marta's burst and frame numbers for RFUAV come out the same on Kaggle? | h16_main_burst_ms=3.0, h16_main_period_ms=5.0, h16_frames_with_signal_10ms=79, h16_frames_10ms=99, mini4_video_burst_ms_median=0.48, mini4_video_period_ms=2.5, mini4_blobs_per_10ms_frame_mean=17.2, mini4_frames_with_signal_10ms=99 | 2026-10-12-mh-0-rfuav-records | done | Rerun of Marta's notebook 01 on Kaggle, after the changes that read settings from the config and let it run on Linux. Every number matches the baseline, so those changes did not move the results. The inventory numbers of the baseline are not repeated here; they come from notebook 02 (2026-10-17-as-0-rfuav-inventory). The executed notebook with the spectrograms is docs/experiments/notebooks/<run_id>.ipynb. |
