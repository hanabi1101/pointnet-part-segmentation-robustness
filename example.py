"""Render paired training inputs with a common camera and part colors."""
from pathlib import Path
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from augmentation import augment
from dataset import ShapeNetPart

np.random.seed(42)
data = ShapeNetPart("train", 2048, 42, sys.argv[1])
i = next(i for i, name in enumerate(data.files) if name.startswith("03001627/"))
x, _, parts, _ = data[i]
rng = np.random.default_rng(42)
x *= np.float32(rng.uniform(.8, 1.25))
x += rng.uniform(-.1, .1, 3).astype(np.float32)
image = Image.new("RGB", (1600, 510), "white")
draw = ImageDraw.Draw(image)
font = ImageFont.load_default(size=23)
colors = ["#196390", "#dd7221", "#188376", "#924991"]
archive = {}
for panel, mode in enumerate(["baseline", "noise", "dropout", "both"]):
    points, labels = augment(x[None], parts[None], rng, mode)
    _, ids = augment(x[None], np.arange(2048)[None], rng, mode)
    assert np.array_equal(labels, parts[ids])
    archive[mode] = points[0]
    archive[mode + "_labels"] = labels[0]
    archive[mode + "_indices"] = ids[0]
    u, v, t = points[0].T
    for j in np.argsort(t):
        xx = panel * 400 + 200 + 168 * (.84*u[j] + .54*t[j])
        yy = 212 - 168 * (.93*v[j] + .35*(.54*u[j] - .84*t[j]))
        draw.ellipse((xx-2, yy-2, xx+2, yy+2), fill=colors[labels[0,j]-12])
    draw.text((200+400*panel, 420), mode.title(), font=font, fill="#142945", anchor="mm")
    count = len(np.unique(ids))
    draw.text((200+400*panel, 460), f"{count} retained positions", font=font, fill="#395577", anchor="mm")
out = Path(__file__).parent
image.save(out / "augmentation.png")
np.savez_compressed(out / "example.npz", source=data.files[i], **archive)
