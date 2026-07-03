"""
LED Side-Channel Detector
==========================

Proof-of-concept that recovers the ON/OFF state of a status LED (e.g. a
keyboard Caps Lock / Num Lock light) from ordinary video. The blink pattern of
such an LED can leak information about user activity, which is why LED state is
treated as an unintended side channel in the security literature.

Pipeline:
    frame -> grayscale -> ROI crop -> mean brightness -> adaptive threshold
          -> per-frame ON/OFF state -> transition list

The detector does NOT hardcode a magic brightness cutoff. It derives the
ON/OFF threshold from the brightness distribution of the clip itself (Otsu's
method), so it adapts to different cameras, exposures, and LED colors.

Usage:
    python led_sidechannel.py <video> --roi x y w h
    python led_sidechannel.py <video>            # falls back to brightest region

Outputs (written to --outdir, default ./output):
    brightness.csv    per-frame timestamp, brightness, state
    transitions.csv   detected ON/OFF edges with timestamps
    brightness.png    brightness trace with threshold + shaded ON regions
"""

import argparse
import csv
import os

import cv2
import numpy as np


def find_default_roi(gray, win=None):
    """Pick an ROI automatically when the user doesn't pass one.

    Heuristic: an active LED is a small, persistently bright blob. We blur to
    suppress single-pixel noise, take the brightest point, and place a fixed
    window around it. This is a convenience fallback -- a supplied --roi is
    always more reliable.
    """
    h, w = gray.shape
    if win is None:
        win = max(8, min(h, w) // 20)  # window scales with frame size
    blurred = cv2.GaussianBlur(gray, (0, 0), sigmaX=2)
    _, _, _, max_loc = cv2.minMaxLoc(blurred)
    cx, cy = max_loc
    x = int(np.clip(cx - win // 2, 0, w - win))
    y = int(np.clip(cy - win // 2, 0, h - win))
    return x, y, win, win


def measure_brightness(video_path, roi=None):
    """Return (timestamps, brightness, fps, resolved_roi).

    brightness[i] is the mean grayscale value of the ROI in frame i.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    timestamps, brightness = [], []
    resolved_roi = roi
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if resolved_roi is None:
            resolved_roi = find_default_roi(gray)

        x, y, w, h = resolved_roi
        patch = gray[y:y + h, x:x + w]
        brightness.append(float(patch.mean()))
        timestamps.append(idx / fps)
        idx += 1

    cap.release()
    if not brightness:
        raise ValueError("No frames were read from the video.")
    return np.array(timestamps), np.array(brightness), fps, resolved_roi


def otsu_threshold(values):
    """Otsu's method on a 1-D brightness signal.

    Splits the brightness histogram into two classes (LED off vs on) by
    maximizing between-class variance. Returns the cutoff value.
    """
    v = values.astype(np.float64)
    lo, hi = v.min(), v.max()
    if hi - lo < 1e-6:
        return hi + 1.0  # flat signal -> everything reads as OFF
    # 256-bin histogram over the observed range
    hist, edges = np.histogram(v, bins=256, range=(lo, hi))
    centers = (edges[:-1] + edges[1:]) / 2.0
    total = hist.sum()
    w0 = np.cumsum(hist)
    w1 = total - w0
    valid = (w0 > 0) & (w1 > 0)
    mu0 = np.cumsum(hist * centers) / np.maximum(w0, 1)
    mu_total = (hist * centers).sum() / total
    mu1 = (mu_total * total - np.cumsum(hist * centers)) / np.maximum(w1, 1)
    between = w0 * w1 * (mu0 - mu1) ** 2
    between[~valid] = -1
    return float(centers[int(np.argmax(between))])


def classify(brightness, threshold, min_run=1):
    """Threshold brightness into ON/OFF, then debounce short runs.

    min_run collapses flickers shorter than min_run frames so a single noisy
    frame doesn't register as a spurious transition.
    """
    state = (brightness >= threshold).astype(int)
    if min_run > 1:
        state = _debounce(state, min_run)
    return state


def _debounce(state, min_run):
    out = state.copy()
    n = len(out)
    i = 0
    while i < n:
        j = i
        while j < n and out[j] == out[i]:
            j += 1
        if (j - i) < min_run and i > 0:
            out[i:j] = out[i - 1]  # too short -> absorb into previous state
        i = j
    return out


def transitions(timestamps, state):
    """List of (time, 'ON'|'OFF') edges."""
    edges = []
    for i in range(1, len(state)):
        if state[i] != state[i - 1]:
            edges.append((timestamps[i], "ON" if state[i] == 1 else "OFF"))
    return edges


def save_outputs(outdir, timestamps, brightness, state, threshold, edges, fps):
    os.makedirs(outdir, exist_ok=True)

    with open(os.path.join(outdir, "brightness.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time_s", "brightness", "state"])
        for t, b, s in zip(timestamps, brightness, state):
            w.writerow([f"{t:.4f}", f"{b:.3f}", int(s)])

    with open(os.path.join(outdir, "transitions.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time_s", "edge"])
        for t, e in edges:
            w.writerow([f"{t:.4f}", e])

    _plot(outdir, timestamps, brightness, state, threshold)


def _plot(outdir, timestamps, brightness, state, threshold):
    import matplotlib
    matplotlib.use("Agg")  # headless
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(timestamps, brightness, linewidth=1.0, label="ROI brightness")
    ax.axhline(threshold, linestyle="--", linewidth=1.0,
               label=f"threshold ({threshold:.1f})")
    # shade ON regions
    on = state == 1
    ax.fill_between(timestamps, brightness.min(), brightness.max(),
                    where=on, alpha=0.15, step="mid", label="LED ON")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("mean grayscale (0-255)")
    ax.set_title("Keyboard LED brightness trace")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "brightness.png"), dpi=120)
    plt.close(fig)


def parse_roi(values):
    if values is None:
        return None
    if len(values) != 4:
        raise argparse.ArgumentTypeError("--roi needs exactly x y w h")
    return tuple(int(v) for v in values)


def main():
    p = argparse.ArgumentParser(description="Detect keyboard LED ON/OFF from video.")
    p.add_argument("video", help="path to input video")
    p.add_argument("--roi", nargs=4, type=int, metavar=("X", "Y", "W", "H"),
                   help="LED region of interest; omit to auto-select brightest region")
    p.add_argument("--outdir", default="output", help="directory for results")
    p.add_argument("--min-run", type=int, default=2,
                   help="debounce: minimum frames a state must persist (default 2)")
    args = p.parse_args()

    roi = parse_roi(args.roi)
    timestamps, brightness, fps, resolved_roi = measure_brightness(args.video, roi)
    threshold = otsu_threshold(brightness)
    state = classify(brightness, threshold, min_run=args.min_run)
    edges = transitions(timestamps, state)
    save_outputs(args.outdir, timestamps, brightness, state, threshold, edges, fps)

    duty = 100.0 * state.mean()
    print(f"frames: {len(brightness)}  fps: {fps:.1f}  roi: {resolved_roi}")
    print(f"threshold (Otsu): {threshold:.2f}")
    print(f"LED on {duty:.1f}% of the clip  |  {len(edges)} transitions detected")
    print(f"results written to: {os.path.abspath(args.outdir)}")


if __name__ == "__main__":
    main()
