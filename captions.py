"""Word-by-word captions, burned into a video: up to three words at a time, the spoken word in colour.

    python captions.py IN.mp4 OUT.mp4 [--script script.txt] [--words words.json] [--colour FFD43B] [--y 0.68]

The times come from faster-whisper. With --script the captions show your own text instead of what Whisper heard
(names and numbers stay right); every script word gets the time of the matching heard word.
--words keeps the times in a JSON file ([[start, end, word], ...]): it is written once and reused, so you can correct it.
"""
import argparse
import difflib
import json
import os
import re
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "steps"))
from video import FFMPEG, size  # noqa: E402


def listen(path, language, model):
    import numpy as np
    from faster_whisper import WhisperModel
    # decode with ffmpeg: some versions of PyAV do not work with faster-whisper's own loader
    raw = subprocess.run([FFMPEG, "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "-"], capture_output=True).stdout
    if not raw:
        raise SystemExit(f"no sound in {path}")
    sound = np.frombuffer(raw, np.int16).astype(np.float32) / 32768
    segments, _ = WhisperModel(model, device="auto", compute_type="default").transcribe(sound, word_timestamps=True, language=language)
    return [[round(w.start, 3), round(w.end, 3), w.word.strip()] for s in segments for w in s.words or []]


def key(word):
    return re.sub(r"[\W_]", "", word.lower())


def align(script, heard):
    """give every script word a time; words Whisper missed share the gap between their neighbours"""
    words = [w for w in script.split() if key(w)]
    times = [None] * len(words)
    match = difflib.SequenceMatcher(None, [key(w) for w in words], [key(h[2]) for h in heard], autojunk=False)
    for m in match.get_matching_blocks():
        for k in range(m.size):
            times[m.a + k] = heard[m.b + k][:2]
    end = heard[-1][1] if heard else 0.0
    i = 0
    while i < len(words):
        if times[i]:
            i += 1; continue
        j = i
        while j < len(words) and not times[j]:
            j += 1
        t0 = times[i - 1][1] if i else 0.0
        t1 = times[j][0] if j < len(words) else max(end, t0)
        step = max(t1 - t0, 0.0) / (j - i)
        for k in range(i, j):
            times[k] = [t0 + step * (k - i), t0 + step * (k - i + 1)]
        i = j
    found = sum(n.size for n in match.get_matching_blocks())
    print(f"{found} of {len(words)} script words found in the sound")
    return [[round(s, 3), round(e, 3), w] for (s, e), w in zip(times, words)]


def groups(words, most=3, letters=16):
    out, g = [], []
    for w in words:
        pause = g and w[0] - g[-1][1] > 0.6
        stop = g and g[-1][2][-1:] in ".!?"
        if g and (len(g) == most or pause or stop or sum(len(x[2]) + 1 for x in g) + len(w[2]) > letters):
            out.append(g); g = []
        g.append(w)
    return out + [g] if g else out


def stamp(t):
    c = max(0, round(t * 100))
    return f"{c // 360000}:{c // 6000 % 60:02d}:{c // 100 % 60:02d}.{c % 100:02d}"


def ass(words, w, h, colour, y, font, upper):
    bgr = colour[4:6] + colour[2:4] + colour[0:2]
    unit = min(w, h)
    head = (f"[Script Info]\nScriptType: v4.00+\nPlayResX: {w}\nPlayResY: {h}\nWrapStyle: 2\n\n[V4+ Styles]\n"
            "Format: Name, Fontname, Fontsize, PrimaryColour, OutlineColour, BackColour, Bold, BorderStyle, Outline, Shadow, Alignment\n"
            f"Style: C,{font},{round(unit * 0.078)},&H00FFFFFF,&H00000000,&H80000000,-1,1,{unit * 0.005:.1f},{unit * 0.003:.1f},5\n\n"
            "[Events]\nFormat: Layer, Start, End, Style, Text\n")
    lines, gs = [], groups(words)
    safe = lambda s: re.sub(r"[{}\\\n]", "", s.upper() if upper else s)
    for n, g in enumerate(gs):
        last = min(g[-1][1] + 0.5, gs[n + 1][0][0] if n + 1 < len(gs) else 1e9)
        for k, word in enumerate(g):
            t0, t1 = word[0], g[k + 1][0] if k + 1 < len(g) else last
            if t1 <= t0:
                continue
            text = " ".join(f"{{\\c&H{bgr}&}}{safe(x[2])}{{\\c&HFFFFFF&}}" if i == k else safe(x[2]) for i, x in enumerate(g))
            lines.append(f"Dialogue: 0,{stamp(t0)},{stamp(t1)},C,{{\\pos({w // 2},{round(h * y)})}}{text}")
    return head + "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video"); p.add_argument("out")
    p.add_argument("--script"); p.add_argument("--words")
    p.add_argument("--colour", default="FFD43B"); p.add_argument("--y", type=float, default=0.68, help="height of the captions, 0 top to 1 bottom")
    p.add_argument("--font", default="Arial"); p.add_argument("--keep-case", action="store_true")
    p.add_argument("--language", default="en"); p.add_argument("--model", default="small")
    a = p.parse_args()
    if not re.fullmatch(r"[0-9A-Fa-f]{6}", a.colour):
        raise SystemExit("--colour: six hex digits, like FFD43B")
    if a.words and os.path.exists(a.words):
        with open(a.words, encoding="utf-8") as f:
            words = json.load(f)
    else:
        words = listen(a.video, a.language, a.model)
        if a.script:
            with open(a.script, encoding="utf-8") as f:
                words = align(f.read(), words)
        if a.words:
            with open(a.words, "w", encoding="utf-8") as f:
                json.dump(words, f, ensure_ascii=False)
    if not words:
        raise SystemExit("no speech found")
    w, h = size(a.video); video, out = os.path.abspath(a.video), os.path.abspath(a.out)
    with tempfile.TemporaryDirectory() as tmp:            # ffmpeg runs inside this folder: no path quoting trouble on Windows
        with open(os.path.join(tmp, "c.ass"), "w", encoding="utf-8") as f:
            f.write(ass(words, w, h, a.colour.upper(), a.y, a.font, not a.keep_case))
        subprocess.run([FFMPEG if os.path.dirname(FFMPEG) else "ffmpeg", "-v", "error", "-y", "-i", video, "-vf", "ass=c.ass",
                        "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart", out], cwd=tmp, check=True)
    print(len(words), "words ->", a.out)


if __name__ == "__main__":
    main()
