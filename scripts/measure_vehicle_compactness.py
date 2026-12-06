# SPDX-License-Identifier: AGPL-3.0-or-later
"""Measure the pixel area of boxes and orthogonal hulls from annotated masks."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from split_merge_experiment import CLASSES, ROOT, hull_mask, load_gt


def measure(images):
    for image in images:
        item = image['item']
        if len(image['objs']) != int(item['vehicle_instances']):
            raise ValueError(f"Vehicle count differs from manifest: {item['filename']}")
        for index, vehicle in enumerate(image['objs'], start=1):
            mask = vehicle['mask']
            hull = hull_mask(vehicle['points'], 90, mask.shape)
            x0, y0, x1, y1 = vehicle['box']
            box_crop = hull[y0:y1 + 1, x0:x1 + 1]
            mask_area = np.count_nonzero(mask)
            box_area = box_crop.size
            hull_area = np.count_nonzero(hull)
            if not mask_area or np.any(mask > hull) or hull_area != np.count_nonzero(box_crop):
                raise ValueError(f"Expected mask ⊆ hull ⊆ box: {item['filename']}, vehicle {index}")
            yield {
                'filename': item['filename'], 'vehicle_index': index,
                'class': vehicle['cls'], 'image_difficulty': item['difficulty'],
                'mask_area_px': mask_area, 'box_area_px': box_area, 'hull_area_px': hull_area,
                'box_to_mask': box_area / mask_area, 'hull_to_mask': hull_area / mask_area,
                'box_area_removed_pct': 100 * (box_area - hull_area) / box_area,
            }


def summarize(rows):
    metrics = ('box_to_mask', 'hull_to_mask', 'box_area_removed_pct')
    summary = {}
    for label in CLASSES:
        vehicles = [row for row in rows if row['class'] == label]
        stats = {'n': len(vehicles)}
        for metric in metrics:
            if vehicles:
                quartiles = np.percentile([row[metric] for row in vehicles], [25, 50, 75])
                stats[metric] = dict(zip(('q1', 'median', 'q3'), quartiles.tolist()))
            else:
                stats[metric] = None
        summary[label] = stats
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=ROOT / 'datasets/vietnam-seg-review-100')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'outputs/vehicle-compactness')
    args = parser.parse_args()

    rows = list(measure(load_gt(args.dataset)))
    if not rows:
        parser.error('The dataset contains no vehicle annotations.')

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / 'per_vehicle.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        'by_class': summarize(rows),
        'easy_images_by_class': summarize([row for row in rows if row['image_difficulty'] == 'easy']),
    }
    (args.output_dir / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
