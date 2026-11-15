# P0-3 / P0-3b: literature checks (check 6, D7)

Search done 2026-10-17 by Alina (with Claude Code). Scope: is there published work that
**tracks** drone signals across spectrogram frames and decides per track (check 6, #27), and
does SMNet already do that (D7, #4). The reference numbers for one-pager §5 (#27) were
checked on 2026-11-15, see [P0-3b: reference numbers](#p0-3b-reference-numbers) at the end.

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

## P0-3b: reference numbers

Read 2026-11-15 by Alina (with Claude Code) for the table "What others reported" in
[one-pager §5](../../docs/one-pager.md#5-what-we-measure). Rule: a number goes into the table only
if it was read in the source itself (full text, or the abstract where stated); a number shown
only in a plot is not read off by eye.

| source | what was read | reachable? |
|---|---|---|
| CV-CNN, Sensors 26(2):620 | full text (PMC12846147; MDPI shows the abstract only to scripts) | yes |
| Li et al., arXiv:2505.18167 | full text, v2 (HTML) | yes |
| RFUAV, arXiv:2503.09033 | full text, v2 (HTML) | yes |
| Glüge et al., arXiv:2406.18624 | full text, v3 (HTML); figure values not readable | yes |
| Glüge, Kraft et al. 2026, Zenodo 10.5281/zenodo.21428081 | record, README, code repo (`juliankraft/LocalisingDroneRFEmissionsInSpectrograms`) | paper **no**: not attached or linked anywhere (NCTA 2026) |
| SMNet, 10.1109/TCCN.2025.3537100 | abstract (Semantic Scholar) | full text **no** (closed access, see D7 above) |
| review, arXiv:2504.11967 | abstract, v4 | full text not read |

### CV-CNN (Sensors 2026)

Xin, Mu, Jing, Liu, "Radio Frequency Signal Recognition of Unmanned Aerial Vehicle Based on
Complex-Valued Convolutional Neural Network", Sensors 26(2):620, 2026, DOI 10.3390/s26020620.

- Input: DroneRFa, 25 classes, IQ cut into non-overlapping 50 ms segments (5 M samples at
  100 MHz), STFT with a 1024-point Hann window and 50% overlap; the complex input is log PSD
  (real) + Sobel edges (imaginary). Split 0.7 / 0.15 / 0.15, random.
- Noise-free: CV-CNN (4L, 5K, Reduced) **100.00%** (Table 5; ResNet18 and EfficientNet-B0 also
  100.00%).
- Low SNR, §4.4.2, Fig. 10b (the text gives the values): **45.86%** at −15 dB and **15.58%**
  at −20 dB, against 14.03% and 2.20% for a dual-channel RV-CNN with the same input. The same
  numbers are in the abstract. SNR range tested: −20 to +20 dB.
- Per segment; no aggregation over segments.
- The old one-pager row (100% · 45.9% · 15.6%) was right, rounded; now given exactly.

### Li et al. (arXiv:2505.18167)

"Dim and Small Target Detection for Drone Broadcast Frames Based on Time-Frequency Analysis",
v2 (22 Jun 2025).

- Data: DroneRFa (7 drone types used) and DroneRFb-DIR (4 types); AWGN, Rayleigh, Gamma and
  impulse noise; SNR −15 to +15 dB in 2 dB steps (§V-A), split 8:1:1.
- Detector: YOLOv7. Table III, "average evaluation metrics" (average over the test set; the
  paper does not break it down by SNR in numbers): plain YOLO IoU **0.6528**, precision
  **0.7111**, recall **0.6995**; their TFD-YOLO 0.7197 / 0.7672 / 0.7661. No mAP. Per-SNR
  values only in Fig. 12 (plot).
- The old one-pager row (IoU ≈ 0.65, recall ≈ 0.70) was right: it is plain YOLO, Table III.
- The task is detecting Remote ID broadcast frames, not classifying the drone model; the only
  "accuracy" (97.30%) is RID decoding success, 36 of 37 frames (§V-B).

### RFUAV (arXiv:2503.09033)

v2 (18 Mar 2025).

- 37 drone types, 100 MHz sampling; recordings are high SNR (Table 4: 10 to 48 dB per type);
  the benchmark adds AWGN from −20 to +20 dB in 2 dB steps and trains on the 20 dB data (§5.1).
- Classification on a 5-drone subset (AVATA2, FPV COMBO, MAVIC3 PRO, MINI3, MINI4 PRO), per
  spectrogram. SNR is reported in buckets only: OA(SNR ≤ −10), OA(−8…+8), OA(SNR ≥ 10).
  Per-SNR curves only in Fig. 6–7 (plots); no value at exactly 0 or −20 dB.
- Table 1 (model choice): best ViT-L-16, 56.44% overall (20.08 / 52.60 / 98.55 by bucket);
  ResNet18 54.78% (22.39 / 46.28 / 99.93).
- Best overall: Table 3, ViT-L-16, Hot colormap, STFT 256: **58.28%** overall, **20.33%** at
  ≤ −10 dB, **56.00%** at −8…+8 dB, **99.66%** at ≥ 10 dB. Used in the one-pager.
- The two-stage YOLO + ResNet pipeline is described in §4.3 only; **no detection or end-to-end
  numbers** are reported (the paper points to its repo). No aggregation over spectrograms.
- Minor inconsistencies in the paper: Table 2 vs Table 3 for the same setting (99.70 vs 99.66
  at ≥ 10 dB); window lengths in App. 0.A. Not used.

### Glüge et al. 2024 (arXiv:2406.18624)

"Robust Low-Cost Drone Detection and Classification Using Convolutional Neural Networks in Low
SNR Environments", v3 (7 Nov 2024), IEEE JRFID vol. 8.

- Lab data: remotes recorded in an anechoic chamber, noise mixed in afterwards; 6 remotes
  (DJI, FutabaT14, FutabaT7, Graupner, Taranis, Turnigy) + a noise class. Frames are 2^20
  samples, about 75 ms at 14 MHz (§II-C). SNR −20 to +30 dB, evaluated at −20 to −4 dB;
  above −4 dB results saturate at 100% balanced accuracy (§IV-A).
- Lab, balanced accuracy over all SNR (Table VI, 5-fold): 0.932 (VGG11_BN) to 0.939
  (VGG19_BN). Over SNR (Fig. 6, plot only): abstract "≥ 85% at SNR > −12 dB"; §IV-A
  "near chance level at −20 dB" (no number); Fig. 7 caption: **0.71** at −14 dB (VGG11_BN,
  one fold).
- Field (lake shore, 110 to 670 m, 5 remotes): balanced accuracy **0.792 to 0.811** over the
  four VGGs (Table VII); binary drone / no drone 0.847 to 0.958 by direction (Table VIII).
- Flicker between consecutive frames: **not reported**. The paper does not compare predictions
  of neighbouring frames, vote or smooth. §I-B names the need (a layer "to pool the classifier
  outputs") and answers it with a longer input (75 ms) instead; the live demo classifies
  one-second batches with no smoothing described (§II-D).

### Glüge, Kraft et al. 2026 (Zenodo)

Dataset record "Drone RF Emissions in Spectrograms", DOI 10.5281/zenodo.21428081 (v1,
published 2026-07-18, CC BY 4.0), for the paper "Localising Drone RF Emissions in Spectrograms:
Automatic Annotation and Noise-Robust Object Detection" (NCTA 2026). Author order differs
between the record (Kraft first) and its own citation text (Glüge first).

- Same lab recordings as Glüge 2024 (six remotes, anechoic chamber); 640×640 log-power PNGs;
  AWGN at 26 levels, −30 to +20 dB in 2 dB steps.
- **How the boxes are made:** README: one YOLO box per signal burst, from "an energy-based
  segmentation procedure (no manual labelling)". No threshold, merging rule or noise-floor
  estimate is given, and the annotation code is not in the repo (it holds training and
  evaluation only). Sample rate, segment length and FFT size are not stated.
- **Overlap with our generator labels:** the idea is the same as ours (D3: boxes drawn by an
  energy threshold, 8 dB above the noise floor, per burst, no manual labels), so automatic
  energy-based boxes are already published and are not a contribution of ours. The details
  cannot be compared without the paper. They box single-remote recordings; we also compose
  multi-drone scenes, and the record says nothing about mixing recordings or tracking.
- Numbers, from the README only (not a paper table): YOLOv8s **mAP50 ≈ 0.95** on clean data,
  and **≈ 0.95 down to about −20 dB** when trained with noise added step by step. No
  mAP50-95, precision or recall. No tracking or aggregation over spectrograms.

### SMNet (IEEE TCCN 2025)

- Abstract (Semantic Scholar; the IEEE page did not load): the method "outperforms the
  compared methods in terms of robustness against six typical types of noise while
  maintaining similar precision and recall". **No numbers** in the abstract. Full text still
  closed (see D7 above). One-pager cell: "not reported (abstract only)".

### Review for related work: arXiv:2504.11967

Dong et al., "Securing the Skies: A Comprehensive Survey on Anti-UAV Methods, Benchmarking,
and Future Directions", v4 (29 Mar 2026), CVPR 2025 Anti-UAV Workshop. A survey of anti-UAV
classification, detection and tracking over RGB, infrared, audio, radar and RF. The abstract
does not mention spectrograms or aggregation of decisions over time; the full text was not
read here. Use it as the general survey citation in related work; check its RF section before
citing it for anything specific.

### Result

- Filled with a number and a source: CV-CNN, Li et al., RFUAV (classification), Glüge 2024
  (classification, lab and field), Glüge 2026 (detection, README only).
- "Not reported": RFUAV two-stage detection / end-to-end; Glüge 2024 flicker; SMNet (abstract
  only).
- Not reachable: the Glüge 2026 paper (not public), the SMNet full text.
- None of the six sources aggregates decisions over frames, which agrees with check 6 above.
