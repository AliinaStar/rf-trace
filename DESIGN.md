---
name: rftrace walkthrough
description: A film cutting bench flattened into a page; the recording is threaded onto one perforated rail.
colors:
  bench: "#000000"
  charred: "#141210"
  steel: "#262320"
  orange: "#ff6a13"
  orange-deep: "#d9500a"
  ink: "#0d0b09"
  punched: "#f7f6f1"
  edge: "#9a958d"
  grease: "#ebe7de"
typography:
  display:
    fontFamily: "Fira XC, Arial Narrow, sans-serif"
    fontSize: "6rem"
    fontWeight: 800
    lineHeight: 0.9
    letterSpacing: "-0.01em"
  step-title:
    fontFamily: "Fira XC, Arial Narrow, sans-serif"
    fontSize: "3.25rem"
    fontWeight: 800
    lineHeight: 0.95
  label:
    fontFamily: "Fira XC, Arial Narrow, sans-serif"
    fontSize: "1.0625rem"
    fontWeight: 600
    letterSpacing: "0.06em"
  body:
    fontFamily: "Fira XC, Arial Narrow, sans-serif"
    fontSize: "1.1875rem"
    fontWeight: 400
    lineHeight: 1.45
rounded:
  edge: "2px"
  tape: "3px"
spacing:
  gap: "8px"
  pad: "clamp(1rem, 4vw, 3.5rem)"
components:
  button-primary:
    backgroundColor: "{colors.orange}"
    textColor: "{colors.ink}"
    typography: "{typography.label}"
    rounded: "{rounded.tape}"
    padding: "9px 34px"
    height: "48px"
  button:
    backgroundColor: "transparent"
    textColor: "{colors.orange}"
    typography: "{typography.label}"
    rounded: "{rounded.tape}"
    padding: "9px 34px"
    height: "48px"
  window:
    backgroundColor: "{colors.punched}"
    textColor: "{colors.ink}"
    typography: "{typography.body}"
    rounded: "{rounded.edge}"
    padding: "24px 24px 20px 38px"
  frame:
    backgroundColor: "#1b1815"
    rounded: "{rounded.edge}"
---

# Design System: rftrace walkthrough

## Overview

The spectrogram is film, so the page is a cutting bench. One recording is threaded onto a
perforated orange rail; every section shows the same strip with that stage's marks on it. The
audience is a defence commission and a wide audience, on a projector or a laptop: true black
bench, high-contrast orange, big condensed type that reads from the back of a room.

## Colors

### Primary
- **Grain orange** `#ff6a13`: the rail field, about a third of any screen; primary buttons; the
  committed mark (tape band, sure detection box, winning votes). Always carries the grain texture
  when it is a field.

### Neutral
- **Bench** `#000000`: the ground. True black, not a tinted near-black.
- **Punched white** `#f7f6f1`: running copy lives only in punched white windows.
- **Ink** `#0d0b09`: text on orange and on white; frame borders on the rail.
- **Edge grey** `#9a958d`: captions, ticks, secondary text on black (7:1 on bench).
- **Grease** `#ebe7de`: rejected and minority marks (grease crosses, weak boxes, losing votes).

### Named Rules
- **State is a mark, not a hue.** Grease cross = rejected, tape band = committed, folded orange
  flag = where you are, trims hanging on pins = set aside, punched corner = unavailable.
- **One hot colour.** Orange means "this is the signal / the answer". Never decorative.

## Typography

One family, Fira Sans Extra Condensed (self-hosted as `Fira XC`, Cyrillic + Latin, OFL), at few
sizes. Rank comes from span and weight, not from many sizes.

### Hierarchy
- Display 800, uppercase, up to 6rem, line-height .9.
- Step titles 800, uppercase, 2.25–3.25rem, with an orange edge-number chip.
- Labels and buttons 600, uppercase, tracked .05–.06em.
- Body 400, 1.1875rem / 1.45, measure under 38em; numerals tabular.

## Layout

Long single scroll. Opening: headline left, lede right, full-bleed rail under them, stage tapes
below. Each step: a 4/12 sticky punched window (copy and facts) beside an 8/12 visualisation
column. A fixed mini rail appears once the opening rail scrolls away; its strip pans with scroll,
snapping by frame pitch, and its flag names the stage and frame. Under 860px everything stacks and
the window stops being sticky.

The autoplay page (`ui/play.html`) is the same bench as a flatbed viewer, one screen, no page
scroll: stage tapes on top fill like progress bars; the punched window sits beside a gate where
each stage is one frame of film; changing stage advances the film sideways (pull-down easing, a
short blur at mid-travel). The full rail of all 124 frames runs along the bottom and is the
playhead for every scene. One clock drives every wait and tween, so pause freezes everything.

Both pages show a real RFUAV record when `ui/data/demo.js` exists (`scripts/ui_demo.py`):
frames, boxes and tracks from stages 1–4, steps 5–7 quoted from the Kaggle journal and said to be
so. Without the file they fall back to the synthetic recording and say that instead.

## Elevation & Depth

Flat, like a bench. The only shadows: pins and the answer sheet (offset, soft). No glows.

## Shapes

Near-square: 2px edges, 3px on tape buttons. Perforations are rounded rectangles; pins are
circles. The punched corner is a 45° cut.

## Components

### Buttons
Tape strips: 2px orange border, perforated dots inside both ends, uppercase label. Primary is
filled orange with ink text; secondary is outline. Disabled at 45% opacity.

### Frames
4:3 film cells with an ink border and a frame number bottom-left. On the rail they sit between
sprocket rows. Selectable frames are buttons with `aria-selected`.

### Punched window
White copy panel with a column of perforations down its left edge. Sticky on desktop.

### Rail (signature)
Orange field with grain, sprocket rows top and bottom, a frame-number ruler. Used in the opening,
in every step that shows frames, behind the answer sheet, and as the fixed mini rail.

## Do's and Don'ts

### Do:
- Thread everything through the one recording; every visual comes from it.
- Show doubt: counts, percentages, runner-up, and what is not built yet.
- Label synthetic data as synthetic.

### Don't:
- Don't add cards, gradients, glows or a second accent colour.
- Don't use a system display face; keep `Fira XC` self-hosted.
- Don't make orange decorative or put running copy directly on orange.
