r"""Prepare a lip-sync job for a free Kaggle GPU.

    python make_notebook.py --job intro face.mp4 intro.wav --job tips face.mp4 tips.wav

Every --job is NAME FACE_VIDEO VOICE. Writes
    job/data/            NAME.mp4 + NAME.flac for every job: upload these as a PRIVATE Kaggle dataset
    job/lipsync.ipynb    import this notebook, add that dataset, GPU T4 x2, internet on, "Save & Run All"

The notebook installs LatentSync 1.5 and Real-ESRGAN from their own projects, shares the jobs between both GPUs and leaves
    out/NAME_lipsync.mp4   LatentSync result
    out/NAME_blend.mp4     original face with only the new mouth area
    out/NAME_final.mp4     the same at double size, sharpened
Give a face video at least as long as the voice: it is not looped (a loop shows as a jump).
"""
import argparse
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "steps"))
from video import FFMPEG  # noqa: E402

SETUP = r'''# 1. Install LatentSync 1.5 (own Python 3.10) and get the model files from their own projects
import glob, os, queue, shutil, subprocess, sys, threading, time
T0 = time.time(); OUT = "/kaggle/working/out"; W = "/tmp/w"
os.makedirs(OUT, exist_ok=True); os.makedirs(W, exist_ok=True)
src = {os.path.basename(f)[:-5]: os.path.dirname(f) for f in glob.glob("/kaggle/input/**/*.flac", recursive=True)}
jobs = sorted(n for n, d in src.items() if os.path.exists(f"{d}/{n}.mp4"))
assert jobs, "add the dataset with NAME.mp4 + NAME.flac"
print("jobs:", jobs, flush=True)
SETUP = r"""set -ex
cd /tmp && git clone -q --depth 1 https://github.com/bytedance/LatentSync.git && cd LatentSync && git log -1 --format=%h
pip install -q uv spandrel
uv venv -q -p 3.10 /tmp/lsenv
sed -i -E 's/^mediapipe==.*/mediapipe/' requirements.txt     # the pinned version is gone from PyPI
uv pip install -p /tmp/lsenv/bin/python -r requirements.txt "huggingface_hub[cli]" setuptools
/tmp/lsenv/bin/python -c "from huggingface_hub import hf_hub_download as d; [d('ByteDance/LatentSync-1.5', f, local_dir='checkpoints') for f in ('latentsync_unet.pt', 'whisper/tiny.pt')]"
wget -q -O /tmp/w/x2.pth https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth
"""
with open(f"{OUT}/setup.log", "w") as f:
    r = subprocess.run(["bash", "-c", SETUP], stdout=f, stderr=subprocess.STDOUT)
print("setup exit", r.returncode, f"{(time.time() - T0) / 60:.0f} min", flush=True)
assert r.returncode == 0, open(f"{OUT}/setup.log").read()[-3000:]
'''

RUN = r'''# 3. One queue of jobs, shared by all GPUs
STEPS, GUIDANCE, STRENGTH, BLEND = __OPTIONS__
q = queue.Queue(); [q.put(n) for n in jobs]; res = {}
def sh(cmd, log, gpu, cwd):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), MPLBACKEND="Agg", PYTHONUNBUFFERED="1")   # Kaggle's own MPLBACKEND breaks LatentSync
    with open(log, "a") as f: r = subprocess.run(cmd, cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode: raise RuntimeError(f"{os.path.basename(cmd[1])} exit {r.returncode}\n" + open(log).read()[-1500:])
def work(gpu):
    code = f"/tmp/ls{gpu}"; shutil.copytree("/tmp/LatentSync", code); time.sleep(gpu * 60)        # it uses a fixed temp folder: one copy per GPU
    while True:
        try: n = q.get_nowait()
        except queue.Empty: return
        t = time.time(); log = f"{OUT}/{n}.log"; face, wav = f"{src[n]}/{n}.mp4", f"{W}/{n}.wav"
        a, b, c = (f"{OUT}/{n}_{k}.mp4" for k in ("lipsync", "blend", "final"))
        try:
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", f"{src[n]}/{n}.flac", wav], check=True)
            sh(["/tmp/lsenv/bin/python", "-m", "scripts.inference", "--unet_config_path", "configs/unet/stage2.yaml", "--inference_ckpt_path", "checkpoints/latentsync_unet.pt",
                "--inference_steps", str(STEPS), "--guidance_scale", str(GUIDANCE), "--video_path", face, "--audio_path", wav, "--video_out_path", a], log, gpu, code)
            sh([sys.executable, "/tmp/w/blend.py", a, face, b, *BLEND], log, gpu, W)
            sh([sys.executable, "/tmp/w/upscale.py", b, c, "--weights", "/tmp/w/x2.pth", "--strength", str(STRENGTH)], log, gpu, W)
            res[n] = "ok"; os.remove(log)
        except Exception as e:
            res[n] = "FAILED"; print(n, e, flush=True)
        print(n, res[n], f"gpu{gpu} {(time.time() - t) / 60:.0f} min", flush=True)
import torch
th = [threading.Thread(target=work, args=(g,)) for g in range(torch.cuda.device_count())]
[t.start() for t in th]
while any(t.is_alive() for t in th):
    time.sleep(120); print(f"{(time.time() - T0) / 60:.0f} min", res, flush=True)
print("ALL DONE", res)
'''


def ff(*args):
    subprocess.run([FFMPEG, "-v", "error", "-y", *args], check=True)


def seconds(path):
    err = subprocess.run([FFMPEG, "-i", path], capture_output=True, text=True, errors="replace").stderr
    h, m, s = re.search(r"Duration: (\d+):(\d+):([\d.]+)", err).groups()
    return int(h) * 3600 + int(m) * 60 + float(s)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--job", nargs=3, action="append", required=True, metavar=("NAME", "FACE", "VOICE"))
    p.add_argument("--out", default="job")
    p.add_argument("--skip", type=float, default=0, help="seconds to cut from the start of the face video (LatentSync stops at a frame without a face)")
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--guidance", type=float, default=1.5)
    p.add_argument("--strength", type=float, default=0.5, help="sharpening, 0 to 1")
    p.add_argument("--top", nargs=2, default=["0.33", "0.38"], help="see steps/blend.py")
    p.add_argument("--bottom", nargs=2, default=["0.52", "0.56"], help="see steps/blend.py")
    a = p.parse_args()
    data = os.path.join(a.out, "data"); os.makedirs(data, exist_ok=True)
    for name, face, voice in a.job:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise SystemExit(f"{name}: use only letters, digits, - and _")
        need, have = seconds(voice), seconds(face) - a.skip
        if have < need:
            raise SystemExit(f"{name}: the face video is {have:.1f} s but the voice is {need:.1f} s")
        ff("-ss", str(a.skip), "-i", face, "-t", f"{need + 0.2:.2f}", "-an", "-vf", "fps=25", "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p", os.path.join(data, name + ".mp4"))
        ff("-i", voice, "-ac", "1", "-ar", "16000", os.path.join(data, name + ".flac"))
        print(f"{name}: {need:.1f} s, about {need * 1.6:.0f} min on one T4")
    files = "# 2. The two steps that run after the lip sync (steps/ in the repo)\n"
    for f in ("video.py", "blend.py", "upscale.py"):
        with open(os.path.join(HERE, "steps", f), encoding="utf-8") as h:
            files += f"open('/tmp/w/{f}', 'w').write({h.read()!r})\n"
    run = RUN.replace("__OPTIONS__", repr((a.steps, a.guidance, a.strength, ["--top", *a.top, "--bottom", *a.bottom])))
    cells = []
    for c in (SETUP, files, run):
        compile(c, "cell", "exec")
        cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": c.splitlines(True)})
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    with open(os.path.join(a.out, "lipsync.ipynb"), "w", encoding="utf-8") as h:
        json.dump(nb, h, indent=1)
    print("ready:", data, "and", os.path.join(a.out, "lipsync.ipynb"))


if __name__ == "__main__":
    main()
