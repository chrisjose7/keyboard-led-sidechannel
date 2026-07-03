"""
Generate a synthetic keyboard-LED video for testing the detector without
hardware. A small bright square (the "LED") blinks in a known pattern against a
dark, slightly noisy background. The ground-truth blink schedule is printed so
you can verify the detector recovers it.

Usage:
    python generate_demo.py                 # writes samples/demo.mp4
    python generate_demo.py --out foo.mp4
"""

import argparse

import cv2
import numpy as np


# (start_second, end_second) windows during which the LED is ON.
DEFAULT_PATTERN = [(1.0, 1.4), (2.0, 2.2), (3.0, 3.8), (5.0, 5.3), (6.0, 6.1)]


def generate(out_path, seconds=7.0, fps=30, size=(320, 240),
             led_xywh=(150, 90, 18, 18), pattern=None, noise=6.0, seed=0):
    if pattern is None:
        pattern = DEFAULT_PATTERN
    rng = np.random.default_rng(seed)
    w, h = size
    lx, ly, lw, lh = led_xywh
    n_frames = int(seconds * fps)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError("VideoWriter failed to open (codec issue?)")

    def led_on(t):
        return any(a <= t < b for a, b in pattern)

    for i in range(n_frames):
        t = i / fps
        frame = rng.normal(18, noise, (h, w, 3)).clip(0, 255).astype(np.uint8)
        if led_on(t):
            # bright greenish LED with a soft glow
            cv2.rectangle(frame, (lx, ly), (lx + lw, ly + lh), (60, 230, 90), -1)
            glow = cv2.GaussianBlur(frame, (0, 0), sigmaX=4)
            frame = cv2.addWeighted(frame, 0.7, glow, 0.3, 0)
        writer.write(frame)

    writer.release()
    return led_xywh, pattern, fps, n_frames


def main():
    p = argparse.ArgumentParser(description="Make a synthetic blinking-LED clip.")
    p.add_argument("--out", default="samples/demo.mp4")
    p.add_argument("--seconds", type=float, default=7.0)
    p.add_argument("--fps", type=int, default=30)
    args = p.parse_args()

    roi, pattern, fps, n = generate(args.out, seconds=args.seconds, fps=args.fps)
    print(f"wrote {args.out}  ({n} frames @ {fps}fps)")
    print(f"LED ROI (ground truth): x={roi[0]} y={roi[1]} w={roi[2]} h={roi[3]}")
    print("ground-truth ON windows (s):")
    for a, b in pattern:
        print(f"  {a:.2f} - {b:.2f}")


if __name__ == "__main__":
    main()
