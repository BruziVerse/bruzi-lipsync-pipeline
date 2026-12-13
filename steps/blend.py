"""Keep the original face, take only the mouth area from the lip-synced clip.

Lip-sync models redraw (and soften) the whole face. This puts the original eyes, hair and clothes back:
the colour of the lip-synced clip is fitted to the original on areas it did not need to change, then only a
horizontal band around the mouth is mixed in, with soft edges at the top and bottom.

    python blend.py LIPSYNCED.mp4 ORIGINAL.mp4 OUT.mp4 [--top 0.33 0.38] [--bottom 0.52 0.56]

--top / --bottom: where the band fades in and out, as a share of the picture height. Put the top just under the
eyes and the bottom just under the chin, for the highest and lowest position of the head in your clip.
Both clips need the same size and the same frames. Needs numpy and ffmpeg.
"""
import argparse

import numpy as np

from video import frames, size, writer


def ramp(a, b, x):
    t = np.clip((x - a) / max(b - a, 1e-6), 0, 1)
    return t * t * (3 - 2 * t)


def fit_colour(synced, original, w, h, top, bottom):
    """least-squares 3x4 colour matrix: lip-synced -> original, measured outside the mouth band"""
    rows = np.zeros(h, bool)
    rows[int(h * 0.02):int(h * top * 0.6)] = True
    rows[int(h * min(bottom + 0.04, 0.96)):int(h * 0.97)] = True
    a, b = [], []
    for n, (x, y) in enumerate(zip(frames(synced, w, h), frames(original, w, h))):
        if n % 25 == 0:
            a.append(x[rows][:, ::7].reshape(-1, 3)); b.append(y[rows][:, ::7].reshape(-1, 3))
    a, b = np.concatenate(a).astype(np.float32), np.concatenate(b).astype(np.float32)
    m, *_ = np.linalg.lstsq(np.c_[a, np.ones(len(a))], b, rcond=None)
    print(f"colour error {np.abs(a - b).mean():.2f} -> {np.abs(np.c_[a, np.ones(len(a))] @ m - b).mean():.2f}")
    return m.astype(np.float32)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("synced"); p.add_argument("original"); p.add_argument("out")
    p.add_argument("--top", nargs=2, type=float, default=(0.33, 0.38))
    p.add_argument("--bottom", nargs=2, type=float, default=(0.52, 0.56))
    a = p.parse_args()
    w, h = size(a.original)
    if size(a.synced) != (w, h):
        raise SystemExit(f"different sizes: {size(a.synced)} and {(w, h)}")
    m = fit_colour(a.synced, a.original, w, h, a.top[0], a.bottom[1])
    y = np.arange(h, dtype=np.float32)[:, None, None] / h
    mask = ramp(*a.top, y) * (1 - ramp(*a.bottom, y))
    out, n = writer(a.out, w, h, audio=a.synced), 0
    for s, o in zip(frames(a.synced, w, h), frames(a.original, w, h)):
        s = s.astype(np.float32) @ m[:3] + m[3]
        out.stdin.write(np.clip(o * (1 - mask) + s * mask, 0, 255).astype(np.uint8).tobytes()); n += 1
    out.stdin.close()
    if out.wait():
        raise SystemExit("ffmpeg failed")
    print(n, "frames ->", a.out)


if __name__ == "__main__":
    main()
