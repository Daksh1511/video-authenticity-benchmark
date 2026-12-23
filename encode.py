"""Shared preprocessing for local video inference and benchmarking."""

from pathlib import Path
import sys, json
import numpy as np
from PIL import Image
import cv2, torch
from torchvision.models import resnext50_32x4d, ResNeXt50_32X4D_Weights

cv2.setNumThreads(1)
face = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def crops(path):
    v = cv2.VideoCapture(str(path))
    n = int(v.get(cv2.CAP_PROP_FRAME_COUNT))
    if n < 8:
        raise ValueError("Need a readable video with at least 8 frames")
    idx = set(np.linspace(0.1 * n, 0.9 * n, 8).astype(int).tolist())
    out = []
    found = 0
    try:
        for i in range(max(idx) + 1):
            if not v.grab():
                raise ValueError("Unexpected video end")
            if i not in idx:
                continue
            ok, frame = v.retrieve()
            if not ok:
                raise ValueError("Frame decode failed")
            h, w = frame.shape[:2]
            scale = 480 / max(h, w)
            small = cv2.resize(
                cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), None, fx=scale, fy=scale
            )
            boxes = face.detectMultiScale(small, 1.12, 5, minSize=(20, 20))
            if len(boxes):
                x, y, a, b = max(boxes, key=lambda z: z[2] * z[3])
                cx, cy, r = (
                    int((x + a / 2) / scale),
                    int((y + b / 2) / scale),
                    int(0.74 * max(a, b) / scale),
                )
                found += 1
            else:
                cx, cy, r = w // 2, h // 2, min(w, h) // 3
            crop = frame[max(0, cy - r) : cy + r, max(0, cx - r) : cx + r]
            out.append(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))
    finally:
        v.release()
    assert len(out) == 8
    return out, found


def encoder():
    w = ResNeXt50_32X4D_Weights.DEFAULT
    net = resnext50_32x4d(weights=w)
    net.fc = torch.nn.Identity()
    return net.eval().to(
        "mps" if torch.backends.mps.is_available() else "cpu"
    ), w.transforms()


@torch.inference_mode()
def embed(net, prep, path):
    frames, n = crops(path)
    x = torch.stack([prep(f) for f in frames])
    return net(x.to(next(net.buffers()).device)).cpu(), n


def main(root):
    torch.set_num_threads(3)
    net, prep = encoder()
    cache = root / "features"
    cache.mkdir(exist_ok=True)
    for i, (part, src, fake) in enumerate(
        json.loads((root / "pairs.json").read_text())
    ):
        for f in (src, fake):
            dest = cache / (f + ".pt")
            if not dest.exists():
                torch.save(embed(net, prep, root / str(part) / f), dest)
        if i % 10 == 0:
            print(i, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
