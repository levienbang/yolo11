#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Draw derived boxes and hulls without displaying the input annotation masks."""
import argparse
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT/'src')]
from prepare_vietnam_segmentation import load_polygons, names_from_yaml
from vehicle_pipeline.hull_common import compute_hull
from beta_experiments import vehicles
from make_beta_figures import hull_panels


def vehicle_regions(dataset, output):
    filename = 'train07_00000_jpg.rf.3eaf863ae7f7e3f3b4fab349e991b297.jpg'
    image = cv2.imread(str(dataset/'images'/filename))
    if image is None:
        raise ValueError(f'Missing example image: {filename}')
    names = names_from_yaml(dataset/'dataset.yaml')
    target = load_polygons(dataset/'labels'/Path(filename).with_suffix('.txt').name,
                           names, image.shape[:2])[6]
    annotation = np.zeros(image.shape[:2], np.uint8)
    cv2.fillPoly(annotation, [target['pixels'].reshape(-1, 1, 2)], 1)
    contours, _ = cv2.findContours(annotation, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    points = np.vstack([contour.reshape(-1, 2) for contour in contours])
    x, y, w, h = cv2.boundingRect(points)
    box = np.array([[x, y], [x+w-1, y], [x+w-1, y+h-1], [x, y+h-1], [x, y]])
    convex = cv2.convexHull(points).reshape(-1, 2)
    convex = np.vstack([convex, convex[:1]])
    orthogonal = compute_hull(points, 'oquickhull')
    pad = 10
    x0, y0 = max(0, x-pad), max(0, y-pad)
    x1, y1 = min(image.shape[1], x+w+pad), min(image.shape[0], y+h+pad)
    crop = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
    fig, axes = plt.subplots(1, 3, figsize=(9, 4.7))
    for ax, polygon, title, color in zip(
            axes, [box, convex, orthogonal],
            ['Hộp chữ nhật', 'Bao lồi thường', 'Bao lồi trực giao'],
            ['#c33d32', '#1683a5', '#e5821d']):
        ax.imshow(crop)
        local = polygon-[x0, y0]
        ax.plot(local[:, 0], local[:, 1], color=color, linewidth=1.7)
        ax.set_title(title, fontsize=13, color='#17212a', pad=10)
        ax.axis('off')
    fig.tight_layout(pad=.7, w_pad=.8)
    for suffix in ['png', 'pdf']:
        path = output/f'hull_real_vehicle.{suffix}'
        fig.savefig(path, dpi=220, bbox_inches='tight', pad_inches=.06)
        print(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=ROOT/'datasets/vietnam-seg-review-100')
    parser.add_argument('--output-dir', type=Path, default=ROOT/'report/overleaf/figs')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    vehicle_regions(args.dataset, args.output_dir)
    hull_panels(list(vehicles(args.dataset)), args.output_dir)
    print(args.output_dir/'beta_hulls.png')


if __name__ == '__main__':
    main()
