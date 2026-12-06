"""Reproduce a small O-beta hull that splits at 45 degrees."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vehicle_pipeline.obeta_graham import graham_hull, staircase_membership

points = np.array([(1, 1), (5, 1), (1, 3), (5, 3),
                   (2, 9), (6, 9), (2, 11), (6, 11)])
x, y = np.meshgrid(np.linspace(0, 7, 701), np.linspace(0, 12, 1201))
fig, axes = plt.subplots(1, 2, figsize=(10, 6), sharey=True)
for ax, degree, direction, color in zip(
    axes, (90, 45), ((0, 1), (1, 1)), ("#5A9BD4", "#E69A52")
):
    result = graham_hull(points, direction)
    region = staircase_membership(result, x - direction[0] * y, y)
    components = ndimage.label(region)[1]
    ax.contourf(x, y, region.astype(int), levels=[0.5, 1.5], colors=[color], alpha=0.55)
    ax.contour(x, y, region.astype(int), levels=[0.5], colors=[color], linewidths=1.8)
    ax.scatter(points[:, 0], points[:, 1], s=45, c="#15263D", zorder=3)
    ax.set(xlim=(0, 7), ylim=(0, 12), aspect="equal", xlabel="x",
           title=f"beta = {degree}°: {components} connected component(s)")
    ax.grid(alpha=0.15)
    print(f"beta={degree}: unique={result['unique']}, components={components}, gap={result['gap_type']}")
axes[0].set_ylabel("y")
axes[1].axhline(6, linestyle="--", color="#9C4338", linewidth=1)
axes[1].text(0.2, 6.25, "gap: no hull points at y = 6", color="#9C4338")
fig.suptitle("Same eight points, different beta angles")
fig.tight_layout()
out = Path(__file__).resolve().parents[1] / "results" / "beta" / "obeta_45_gap_example.png"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=170)
print(out)
