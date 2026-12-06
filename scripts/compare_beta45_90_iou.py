"""Compare rasterized 45- and 90-degree hulls with the same ground-truth vehicle masks."""
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
from prepare_vietnam_segmentation import CLASSES, load_polygons, names_from_yaml
from vehicle_pipeline.hull_common import compute_hull

dataset = ROOT / "datasets" / "vietnam-seg-review-100"
out = ROOT / "results" / "beta"
out.mkdir(parents=True, exist_ok=True)
rows = []
def vehicles():
    names = names_from_yaml(dataset / "dataset.yaml")
    with (dataset / "manifest.csv").open(encoding="utf-8") as f:
        manifest = csv.DictReader(f)
        for item in manifest:
            image = cv2.imread(str(dataset / item["image_path"]))
            if image is None:
                raise FileNotFoundError(dataset / item["image_path"])
            height, width = image.shape[:2]
            for index, target in enumerate(load_polygons(dataset / item["label_path"], names, (height, width))):
                mask = np.zeros((height, width), np.uint8)
                cv2.fillPoly(mask, [target["pixels"].reshape(-1, 1, 2)], 1)
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                if not contours:
                    continue
                yield {"image": Path(item["image_path"]).name, "index": index,
                       "cls": CLASSES[target["class_id"]], "mask": mask.astype(bool),
                       "contour": np.vstack([c.reshape(-1, 2) for c in contours]).astype(np.int64)}

for v in vehicles():
    mask = v["mask"]
    row = {"image": v["image"], "label_index": v["index"], "class": v["cls"]}
    for name, algorithm, beta in (("90", "oquickhull", 90), ("45", "obeta", 45)):
        polygon = np.rint(compute_hull(v["contour"], algorithm, beta)).astype(np.int32)
        region = np.zeros(mask.shape, np.uint8)
        cv2.fillPoly(region, [polygon.reshape(-1, 1, 2)], 1)
        inside = np.logical_and(mask, region).sum()
        union = np.logical_or(mask, region).sum()
        row[f"iou_{name}"] = float(inside / union)
        row[f"missed_pixels_{name}"] = int(np.logical_and(mask, ~region.astype(bool)).sum())
    rows.append(row)

with (out / "compare_beta45_90_iou.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

groups = {"all": rows}
for cls in sorted({r["class"] for r in rows}):
    groups[cls] = [r for r in rows if r["class"] == cls]
summary = {}
for name, group in groups.items():
    a = np.array([r["iou_90"] for r in group])
    b = np.array([r["iou_45"] for r in group])
    delta = b - a
    summary[name] = {"n": len(group), "median_iou_90": float(np.median(a)),
                     "median_iou_45": float(np.median(b)),
                     "better_45": int((delta > 1e-9).sum()),
                     "better_90": int((delta < -1e-9).sum()),
                     "equal": int((abs(delta) <= 1e-9).sum()),
                     "missing_mask_90": sum(r["missed_pixels_90"] > 0 for r in group),
                     "missing_mask_45": sum(r["missed_pixels_45"] > 0 for r in group)}
(out / "compare_beta45_90_iou.json").write_text(
    json.dumps({"method": "same labeled mask per vehicle; cv2.fillPoly of actual pipeline hull polygons",
                "dataset": str(dataset.relative_to(ROOT)), "groups": summary},
               indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(summary, indent=2))
