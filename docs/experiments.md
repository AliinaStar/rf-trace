# Experiments

Generated from `docs/experiments/*.yaml` by `scripts/journal.py`; do not edit by hand.

## Current state

Latest finished (`done`) run per stage.

| stage | latest run | who | metrics |
|---|---|---|---|
| checks | 2026-10-12-mh-0-rfuav-records | mh | h16_main_burst_ms=3.0, h16_main_period_ms=5.0, h16_frames_with_signal_10ms=79, h16_frames_10ms=99, mini4_video_burst_ms_median=0.48, mini4_video_period_ms=2.5, mini4_blobs_per_10ms_frame_mean=17.2, mini4_frames_with_signal_10ms=99, inventory_archives=37, inventory_packs=53, models_with_2plus_packs=12 |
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
