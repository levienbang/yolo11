"""Render all labeled vehicles flagged nonconnected by the 45-degree O-beta test."""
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

DATA = ROOT / "datasets" / "vietnam-seg-review-100"
OUT = ROOT / "results" / "beta" / "vehicle_gaps_45"
OUT.mkdir(parents=True, exist_ok=True)
with (DATA / "manifest.csv").open(encoding="utf-8") as f:
    paths = {Path(row["image_path"]).name: DATA / row["image_path"] for row in csv.DictReader(f)}

bad = []
for i, vehicle in enumerate(vehicles(DATA)):
    _, result = obeta_polygon(vehicle["contour"], 45)
    if not result["unique"]:
        bad.append((i, vehicle, result))

fig, axes = plt.subplots(4, 5, figsize=(17, 12))
for panel, (i, v, result) in zip(axes.flat, bad):
    c = v["contour"]
    x0, y0 = c.min(axis=0); x1, y1 = c.max(axis=0)
    pad = 12
    image = cv2.cvtColor(cv2.imread(str(paths[v["image"]])), cv2.COLOR_BGR2RGB)
    xa, ya = max(0, int(x0-pad)), max(0, int(y0-pad))
    xb, yb = min(image.shape[1], int(x1+pad+1)), min(image.shape[0], int(y1+pad+1))
    crop = image[ya:yb, xa:xb]
    mask = v["mask"][ya:yb, xa:xb]
    shown = crop.copy()
    shown[mask] = (0.55 * shown[mask] + 0.45 * np.array([39, 116, 190])).astype(np.uint8)
    # Exact beta direction: image y points down, so original y is negated.
    # At 45 degrees, transformed horizontal coordinate is x+y.
    xx, yy = np.meshgrid(np.arange(xa, xb, 0.5), np.arange(ya, yb, 0.5))
    region = staircase_membership(result, xx + yy, -yy)
    components = ndimage.label(region)[1]
    region_pixels = cv2.resize(region.astype(np.uint8), (xb-xa, yb-ya), interpolation=cv2.INTER_NEAREST).astype(bool)
    overlay = crop.copy()
    overlay[region_pixels] = (0.3 * overlay[region_pixels] + 0.7 * np.array([243, 154, 73])).astype(np.uint8)
    panel.imshow(np.concatenate([shown, overlay], axis=1))
    panel.set_title(f"#{i} {v['cls']} / label {v['index']}", fontsize=9)
    panel.axis("off")
    name = f"case_{i:03d}.png"
    one, one_axes = plt.subplots(1, 2, figsize=(8, 4))
    one_axes[0].imshow(shown)
    one_axes[0].set_title("Original image + labeled vehicle")
    one_axes[1].imshow(crop)
    one_axes[1].contourf(xx-xa, yy-ya, region.astype(int), levels=[0.5, 1.5],
                            colors=["#F39A49"], alpha=0.75)
    one_axes[1].contour(xx-xa, yy-ya, region.astype(int), levels=[0.5],
                            colors=["#A34812"], linewidths=1)
    one_axes[1].set(xlim=(0, xb-xa), ylim=(yb-ya, 0))
    one_axes[1].set_title(f"O-beta hull 45° / {components} sampled parts")
    for ax in one_axes:ax.axis("off")
    one.suptitle(f"Case #{i}: {v['image']} / label {v['index']}", fontsize=9)
    one.tight_layout()
    one.savefig(OUT / name, dpi=150)
    plt.close(one)
    print(i, v["image"], v["index"], v["cls"], components, name)

for ax in axes.flat[len(bad):]:ax.axis("off")
fig.suptitle(f"All {len(bad)} / 540 vehicles flagged at 45°; blue = ground-truth mask", fontsize=14)
fig.tight_layout()
fig.savefig(OUT / "all_19_cases.png", dpi=150)
print("total", len(bad))
