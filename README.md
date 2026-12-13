# Bruzi lip-sync pipeline

Make a talking-head video match a new voice track on a **free Kaggle GPU**, then add word-by-word captions on your own PC.

It is a small set of scripts around existing open models. It prepares the job, writes the Kaggle notebook, repairs what the lip-sync model softens, and burns in the captions.

```
face video + voice ──> make_notebook.py ──> Kaggle: LatentSync ─> blend.py ─> upscale.py ──> captions.py ──> finished video
       your PC                                     free T4 GPUs                                  your PC
```

## Use it only with a face and a voice you have the right to use

Use your own face and voice, or those of someone who has clearly agreed. Label the result as AI-made where the platform asks for it (YouTube: "Altered or synthetic content"). Keep your Kaggle dataset and notebook **private**: they hold a face and a voice.

## Install

Python 3.10 or newer:

```
pip install -r requirements.txt
```

FFmpeg comes with `imageio-ffmpeg`. Nothing else is needed on the PC; the GPU work runs on Kaggle.

## 1. Prepare the job

```
python make_notebook.py --job intro face.mp4 intro.wav --job tips face.mp4 tips.wav
```

This writes `job/data/` (one video and one sound file per job) and `job/lipsync.ipynb`.

- The face video must be at least as long as the voice. It is not looped, because a loop shows as a jump.
- LatentSync stops at a frame without a face. If your video starts with a black frame, add `--skip 0.1`.

## 2. Run it on Kaggle

1. Create a **private** dataset from the files in `job/data/`.
2. Create a notebook, choose *File > Import Notebook* and pick `job/lipsync.ipynb`.
3. Add your dataset, set the accelerator to **GPU T4 x2** and turn the internet on.
4. *Save Version > Save & Run All*. When it is done, download `out/` from the Output tab.

A 29.5-second clip took 50 minutes on one T4 in our test, sharpening included. The jobs are shared between both GPUs.

| File | What it is |
|---|---|
| `NAME_lipsync.mp4` | the LatentSync result |
| `NAME_blend.mp4` | your original video with only the new mouth area |
| `NAME_final.mp4` | the same at double size and sharpened |

If a run stays "Queued" for more than about 10 minutes, stop it and save again. That often gets a GPU at once.

## 3. Captions

```
python captions.py out/intro_final.mp4 intro_captions.mp4 --script intro.txt
```

Up to three words at a time, with the spoken word in colour. With `--script` the captions show your own text, so names and numbers stay right. `--words words.json` saves the word times, so you can correct them by hand and run it again.

## Settings worth knowing

| Option | Default | Use |
|---|---|---|
| `--top`, `--bottom` | `0.33 0.38`, `0.52 0.56` | where the new mouth area fades in and out, as a share of the picture height; just under the eyes and just under the chin |
| `--strength` | `0.5` | sharpening; 1 can look over-smooth |
| `--steps`, `--guidance` | `20`, `1.5` | LatentSync quality and how strongly it follows the sound |

The defaults of `--top` and `--bottom` fit a vertical 9:16 head-and-shoulders video. Check them for your own clip.

## Problems we hit, and what the notebook does about them

- **`Face not detected`**: one frame without a face, often a black first frame. Use `--skip`.
- **Exit code 5 at once**: Kaggle's own `MPLBACKEND` setting breaks LatentSync. The notebook sets `Agg`.
- **Wrong or mixed frames with two GPUs**: LatentSync writes to one fixed temp folder. Each GPU gets its own copy of the code.
- **A soft face with slightly different colours**: LatentSync redraws the whole face. `blend.py` fits the colour back and keeps your own eyes, hair and clothes.

## Limits

- The head keeps the movement of the original video. A calm clip, looking at the camera, gives the best result.
- One face per video. It has been tried on one person and one vertical clip so far.

## Models and licences

The code in this repository is [MIT](LICENSE). It contains no model code or weights. The notebook downloads these from their own projects, and their licences apply to you:

| Project | Used for | Licence |
|---|---|---|
| [LatentSync 1.5](https://github.com/bytedance/LatentSync) | lip sync | code Apache-2.0, [weights](https://huggingface.co/ByteDance/LatentSync-1.5) OpenRAIL++ (has use restrictions) |
| [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) | sharpening | BSD-3-Clause |
| [spandrel](https://github.com/chaiNNer-org/spandrel) | loads Real-ESRGAN | MIT |
| [faster-whisper](https://github.com/SYSTRAN/faster-whisper) | word times for captions | MIT |

We left out CodeFormer and GFPGAN on purpose: CodeFormer, and parts of GFPGAN, are licensed for non-commercial use only.

## How it was made

Built by [BruziVerse](https://github.com/BruziVerse) for its own videos, with code written together with Claude Code.
