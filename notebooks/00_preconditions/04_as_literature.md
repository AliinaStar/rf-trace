# P0-3 / P0-3b: literature checks (check 6, D7)

Search done 2026-10-17 by Alina (with Claude Code). Scope: is there published work that
**tracks** drone signals across spectrogram frames and decides per track (check 6, #27), and
does SMNet already do that (D7, #4). The reference-number table of #27 is not part of this
log.

## Check 6: a tracker on RF spectrograms

Queries from #27, years 2023–2026.

| source | query | results | relevant |
|---|---|---|---|
| IEEE Xplore | drone RF spectrogram tracking | 1 | none (signal enhancement filter) |
| IEEE Xplore | time-frequency signal tracking UAV | 19 | none (radar micro-Doppler, ISAC trajectory sensing, beam tracking) |
| IEEE Xplore | multi-object tracking spectrogram | 1 | none (traffic radar micro-Doppler) |
| IEEE Xplore | (drone OR UAV) AND spectrogram AND tracking AND RF | 2 | none |
| Semantic Scholar | drone RF spectrogram tracking | 93 (top 40 read) | none track signals across frames; "tracking" means position (DoA, Remote ID, sensor fusion) |
| Semantic Scholar | drone RF signal track association spectrogram classification | 32 | none |
| Semantic Scholar | the other three queries | — | not answered: the API returned HTTP 429 (rate limit) repeatedly |
| arXiv | the three queries | 0 / 15 / 1 | none (UAV localisation, path planning, audio) |
| web search (extended) | tracking drone RF emissions across spectrogram frames, track-level classification | — | none; closest below |
| web search (extended) | multi-object tracking of signals in time-frequency spectrogram, Kalman, YOLO | — | none for RF spectrograms; MOT only in video / sonar |

Closest work, none of which tracks signals over frames or decides per track:

- **CageDroneRF** (Rostami et al., arXiv:2601.03302, 2026): a benchmark for classification,
  open-set recognition and detection. It annotates a whole burst as one box ("whole-signal
  policy"), which is an annotation choice, not tracking.
- **RFUAV** (arXiv:2503.09033): two stages, YOLO detection then ResNet classification, per image.
- **Signal-duration-based drone classification using YOLO on spectrograms** (SPIE 14072,
  140720N): uses the duration of one detected box as a feature, per detection.
- **Glüge et al. 2024** (arXiv:2406.18624, IEEE JRFID vol. 8): CNNs per spectrogram; the
  abstract states no aggregation over time.
- **Drone Detection and Tracking Using RF Identification Signals** (Sensors 2023,
  10.3390/s23177650): tracks the drone's position from decoded Remote ID, not signals in a
  spectrogram.

**Result:** no published tracker of drone signals across RF spectrogram frames found, and no
track-level decision. Limits: IEEE Xplore was searched by its own search (abstracts and
metadata, not full text); three Semantic Scholar queries were not answered; Google Scholar was
not queried directly. So the status is "none found in this search", not proof of absence.

## D7: does SMNet decide per track?

**SMNet: Multi-Drone Detection and Classification via Monitoring Flight Control Signals on
Spectrograms**, Yu, Wu, Zhou, Shi, Chen, IEEE TCCN, 2025, DOI 10.1109/TCCN.2025.3537100.

- Full text: **not available.** Semantic Scholar marks it closed access (no open PDF);
  ResearchGate has no full text; no preprint found. The full text requested via ResearchGate
  (see #4) has not arrived.
- Code: **none found** (GitHub and web search by title and authors).
- From the abstract (20 citations so far): a network that detects and classifies flight control
  signals **on a spectrogram** (edge, corner, texture and position features; TF- and PF-aware
  mechanisms) and uses **mixup** to build multi-drone pseudo-spectrograms. The abstract says
  nothing about aggregating decisions over several spectrograms or over time.
- The same authors published DroneRFb-Spectra (IEEE DataPort): spectrograms of 50 ms each,
  classified one at a time. This fits a per-spectrogram design but is not proof about SMNet.

**Result:** the evidence available says SMNet decides per spectrogram; whether it aggregates
over time cannot be confirmed without the full text.
