"""Show disconnected pieces of the classical 45-degree O-beta region on labeled vehicles."""
from pathlib import Path
import csv
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
from beta_experiments import vehicles
from vehicle_pipeline.hull_common import obeta_polygon
from vehicle_pipeline.obeta_graham import staircase_membership

data = ROOT / "datasets" / "vietnam-seg-review-100"
out = ROOT / "results" / "beta" / "vehicle_gaps_45"
with (data / "manifest.csv").open(encoding="utf-8") as f:
    paths = {Path(row["image_path"]).name: data / row["image_path"] for row in csv.DictReader(f)}

cases = []
for i, v in enumerate(vehicles(data)):
    _, result = obeta_polygon(v["contour"], 45)
    if not result["unique"]:
        cases.append((i, v, result))

fig, axes = plt.subplots(4, 5, figsize=(17, 13))
for ax, (i, v, result) in zip(axes.flat, cases):
    c = v["contour"]
    x0, y0 = c.min(0); x1, y1 = c.max(0)
    pad = 8
    image = cv2.cvtColor(cv2.imread(str(paths[v["image"]])), cv2.COLOR_BGR2RGB)
    xa, ya = max(0, int(x0-pad)), max(0, int(y0-pad))
    xb, yb = min(image.shape[1], int(x1+pad+1)), min(image.shape[0], int(y1+pad+1))
    step = 0.25
    xx, yy = np.meshgrid(np.arange(xa, xb, step), np.arange(ya, yb, step))
    region = staircase_membership(result, xx+yy, -yy)
    labels, count = ndimage.label(region)
    sizes = np.bincount(labels.ravel()); sizes[0] = 0
    main = int(np.argmax(sizes))
    ax.imshow(image, extent=(0, image.shape[1], image.shape[0], 0), alpha=0.85)
    ax.contourf(xx, yy, (labels == main).astype(int), levels=[0.5, 1.5],
                colors=["#2D8BCB"], alpha=0.70)
    fragment_sizes = []
    for k in range(1, count+1):
        if k == main:continue
        py, px = np.where(labels == k)
        if not len(px):continue
        cx, cy = float(xx[py, px].mean()), float(yy[py, px].mean())
        ax.plot(cx, cy, "o", color="#D82420", ms=10, mec="white", mew=1.2)
        fragment_sizes.append(len(px))
    ax.set(xlim=(xa, xb), ylim=(yb, ya))
    ax.set_title(f"#{i} {v['cls']} | {count} parts | small: {sorted(fragment_sizes, reverse=True)[:2]}", fontsize=8)
    ax.axis("off")
    print(i, "parts", count, "small_piece_samples", sorted(fragment_sizes, reverse=True))
for ax in axes.flat[len(cases):]:ax.axis("off")
fig.suptitle("45-degree O-beta region: blue = largest part, red dots = detached pieces (magnified markers)", fontsize=13)
fig.tight_layout()
target = out / "all_19_disconnected_regions.png"
fig.savefig(target, dpi=180)
print(target)
