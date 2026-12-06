"""Create a report illustration of the 45-degree O-beta hull on labeled vehicles."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
from beta_experiments import vehicles
from vehicle_pipeline.hull_common import obeta_polygon

vs = list(vehicles(ROOT / "datasets" / "vietnam-seg-review-100"))
choices = []
for cls, min_points in (("car", 400), ("motorcycle", 250)):
    choices.append(next(v for v in vs if v["cls"] == cls
                        and len(v["contour"]) > min_points
                        and obeta_polygon(v["contour"], 45)[1]["unique"]))

fig, axes = plt.subplots(1, 2, figsize=(9, 4.4))
for ax, v, title in zip(axes, choices, ("Car", "Motorcycle")):
    contour = v["contour"]
    ring, _ = obeta_polygon(contour, 45)
    ax.fill(contour[:, 0], contour[:, 1], color="#DCE5EC")
    ax.plot(ring[:, 0], ring[:, 1], color="#C6631B", linewidth=2.2)
    ax.set_title(title)
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.axis("off")
fig.tight_layout()
target = ROOT / "bao-cao-prism" / "figs" / "obeta_45_vehicles.png"
fig.savefig(target, dpi=180)
print(target)
