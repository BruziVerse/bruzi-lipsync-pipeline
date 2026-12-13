"""Sharpen and double the size of a clip with Real-ESRGAN (the whole picture, so face, hair and clothes match).

    python upscale.py IN.mp4 OUT.mp4 --weights RealESRGAN_x2plus.pth [--strength 0.5]

--strength: 0 = plain enlargement, 1 = full Real-ESRGAN. Around 0.5 looks natural; 1 can look over-smooth.
Needs a GPU, torch and spandrel (pip install spandrel).
"""
import argparse

import torch
from spandrel import ModelLoader

from video import frames, size, writer


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("src"); p.add_argument("out"); p.add_argument("--weights", required=True)
    p.add_argument("--strength", type=float, default=0.5)
    a = p.parse_args()
    net = ModelLoader().load_from_file(a.weights).cuda().eval().model.half()
    w, h = size(a.src); out, n = writer(a.out, w * 2, h * 2, audio=a.src), 0
    with torch.no_grad():
        for f in frames(a.src, w, h):
            x = torch.from_numpy(f.copy()).cuda().permute(2, 0, 1)[None].half() / 255
            y = net(x).float()
            plain = torch.nn.functional.interpolate(x.float(), scale_factor=2, mode="bicubic", align_corners=False)
            y = (y * a.strength + plain * (1 - a.strength)).clamp(0, 1)
            out.stdin.write((y[0].permute(1, 2, 0) * 255).round().byte().cpu().numpy().tobytes()); n += 1
    out.stdin.close()
    if out.wait():
        raise SystemExit("ffmpeg failed")
    print(n, "frames ->", a.out)


if __name__ == "__main__":
    main()
