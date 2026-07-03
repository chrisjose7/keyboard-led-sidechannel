# Keyboard LED Side-Channel Detector

A proof-of-concept that recovers the **ON/OFF blink pattern of a status LED**
(e.g. a keyboard's Caps Lock or Num Lock light) from ordinary video. Status
LEDs change state in response to user input, so their blink timeline is an
**unintended information side channel** — the motivation for treating LED state
as a security-relevant signal.

This repo is a small research/learning project, not a production tool. It is
built to be understood and defended end to end, and it ships with a synthetic
demo so it runs with **no camera or hardware required**.

## What it does

```
frame  ->  grayscale  ->  ROI crop  ->  mean brightness  ->  adaptive threshold
       ->  per-frame ON/OFF state  ->  transition timeline (CSV + plot)
```

- Reads a video, crops a region of interest (ROI) around the LED, and tracks
  mean brightness per frame.
- Derives the ON/OFF cutoff from the clip itself using **Otsu's method** rather
  than a hardcoded brightness value, so it adapts to different cameras,
  exposures, and LED colors.
- Debounces short flickers so a single noisy frame doesn't register as a blink.
- Outputs a per-frame brightness CSV, a list of ON/OFF transitions with
  timestamps, and a labeled brightness plot.

## Quick start (with the built-in demo)

```bash
pip install -r requirements.txt

# 1. make a synthetic blinking-LED clip with a known ground-truth pattern
python generate_demo.py

# 2. run the detector on it, pointing at the LED region
python led_sidechannel.py samples/demo.mp4 --roi 150 90 18 18
```

On the demo clip the detector recovers all five blink windows to the exact
frame (ON at 1.0 / 2.0 / 3.0 / 5.0 / 6.0 s), which you can check against the
ground-truth schedule that `generate_demo.py` prints.

### On real footage

```bash
python led_sidechannel.py my_keyboard.mp4 --roi <x> <y> <w> <h>
```

Pass the pixel box around the LED with `--roi`. Omit it to auto-select the
brightest region (convenience only — see limitations).

## Outputs (`./output/`)

| file              | contents                                         |
|-------------------|--------------------------------------------------|
| `brightness.csv`  | per-frame `time_s, brightness, state`            |
| `transitions.csv` | detected `time_s, edge` (ON/OFF) events          |
| `brightness.png`  | brightness trace with threshold + shaded ON runs |

![example brightness trace](output/brightness.png)

## How it works

- **ROI + grayscale.** Only the LED region matters, so each frame is converted
  to grayscale and cropped to the ROI before measuring mean intensity. This
  keeps the signal to a single brightness value per frame.
- **Adaptive threshold (Otsu).** The brightness histogram of the whole clip is
  split into two classes (off vs on) by maximizing between-class variance. This
  avoids a magic constant and generalizes across recordings.
- **Debounce.** Runs shorter than `--min-run` frames are absorbed into the
  previous state to suppress single-frame noise.

## Known limitations / future work

- **Auto-ROI is fragile.** The "brightest blob" fallback can lock onto a bright
  background region and produce spurious transitions. A supplied `--roi` is the
  reliable path. A real improvement would be motion/periodicity-based ROI
  detection (find the region whose brightness *changes* on a plausible cadence),
  not just the brightest pixel.
- **Single global threshold.** Otsu assumes a roughly bimodal brightness
  distribution. Under changing ambient light a rolling/adaptive threshold would
  be more robust.
- **No sub-frame timing.** Blink resolution is bounded by frame rate; fast
  patterns need a higher-fps capture.
- Synthetic demo is idealized (clean square LED, static camera). Real footage
  adds motion, reflections, rolling shutter, and exposure drift.

## Files

- `led_sidechannel.py` — detector (measurement, thresholding, classification, output)
- `generate_demo.py` — synthetic blinking-LED video generator for testing
- `requirements.txt` — dependencies

## Note on scope

This is an academic proof of concept exploring how a status LED can leak
activity timing. It recovers *when the LED changes state*, not keystrokes or
content. Test only on devices and footage you own or are authorized to record.
