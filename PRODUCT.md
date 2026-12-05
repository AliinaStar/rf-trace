# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

Static HTML/CSS/JS, one page, no build step (user's choice, 2026-12-05). Runs locally by opening
the file. Data is synthetic for now; a local backend (FastAPI over the `rftrace` stage cores) is
an open later step and must be able to fill the same page.

## Users

The department commission and a wide non-specialist audience watching or trying the project:
they know roughly what radio and drones are, not what a spectrogram, detector or track is. Not an
analysis tool for the two authors.

## Product Purpose

rftrace takes an open radio recording of drone traffic and answers, step by step: is a drone
transmitting, where in the recording is its signal, and which drone model is it. This surface is
the walkthrough: drop a recording, watch it pass through the chain, get the answer, and see why.

## Positioning

Published systems judge a single spectrogram frame. rftrace follows the signal across many frames
(a track) and decides once for the whole track, and gets a second opinion from the raw signal
(fingerprint). The walkthrough has to make that "many frames, one decision" visible.

## Operating Context

Shown on a laptop or a projector at a defence/presentation, and opened locally by the authors.
The chain (docs/one-pager.md): 1 read (recording -> IQ numbers), 2 STFT (numbers -> spectrogram
frames), 3 detector (frames -> boxes; oracle or YOLO), 4 tracker (boxes -> tracks), 5 track
classifier (track + crops -> drone model; vote or LSTM), 6 fingerprint (raw IQ cut by the track ->
drone model, a second opinion). Dataset: RFUAV.

## Capabilities and Constraints

- Input: one RFUAV recording slice. Output: per track, the drone model, a confidence and the
  frame votes behind it.
- Current accuracy is low (track vote ~32% on noisy data, YOLO mAP50 0.54); stage 6 is a stub.
  The page must show uncertainty honestly and never imply a verified answer.
- Undecided: which drone classes the final model covers; whether LSTM or vote is the headline.

## Brand Commitments

None. Project name: rftrace. UI copy in Ukrainian (audience), code in English.

## Evidence on Hand

Real stage definitions, metrics in docs/experiments.md. No real recordings or weights in the
local checkout: every frame, box and vote on the page is synthetic and must be labelled so.

## Product Principles

- Show the mechanism, not a claim: each stage visibly transforms the previous stage's output.
- One recording flows through the whole page; nothing appears that did not come from it.
- Honest answers: confidence and disagreement are part of the result.
- A non-specialist should be able to retell the chain after one pass.
