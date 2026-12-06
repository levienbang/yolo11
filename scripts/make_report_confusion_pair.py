#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Draw count and row-normalized matrices for the same matched YOLO masks."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LABELS = ['car', 'truck', 'bus', 'motorcycle']


def matrix(ax, counts, normalized):
    values = counts / counts.sum(axis=1, keepdims=True) if normalized else counts
    maximum = 1 if normalized else max(1, counts.max())
    ax.imshow(values, cmap='Blues', vmin=0, vmax=maximum)
    ax.set_xticks(range(4), LABELS, fontsize=11)
    ax.set_yticks(range(4), LABELS, fontsize=11)
    ax.set_xlabel('Lớp dự đoán', fontsize=13, labelpad=8)
    ax.set_ylabel('Lớp nhãn', fontsize=13, labelpad=8)
    ax.set_xticks(np.arange(-.5, 4, 1), minor=True)
    ax.set_yticks(np.arange(-.5, 4, 1), minor=True)
    ax.grid(which='minor', color='white', linewidth=1.5)
    ax.tick_params(which='both', length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for row in range(4):
        for col in range(4):
            value = values[row, col]
            label = f'{value:.1%}'.replace('.', ',') if normalized else str(int(value))
            ax.text(col, row, label, ha='center', va='center', fontsize=13,
                    color='white' if value / maximum > .55 else '#17212a')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metrics', type=Path,
                        default=ROOT/'results/evaluation/vietnam-seg-100-large/metrics.json')
    parser.add_argument('--output-dir', type=Path, default=ROOT/'report/overleaf/figs')
    args = parser.parse_args()
    record = json.loads(args.metrics.read_text())['confusion']['yolo_mask']
    # The report's percentage image includes matched pairs only, not missed/spurious detections.
    counts = np.asarray(record['confusion_matrix'], dtype=int)[:4, :4]
    assert counts.sum() == record['matched_objects'] == 409
    assert np.isclose(np.trace(counts) / counts.sum(), record['matched_classification_accuracy'])
    assert np.round(counts / counts.sum(axis=1, keepdims=True) * 100, 1).tolist() == [
        [92.1, 7.9, 0., 0.], [10.2, 80.7, 9.1, 0.],
        [0., 0., 100., 0.], [.7, 0., 0., 99.3]]
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for normalized, suffix in [(False, 'count'), (True, 'percent')]:
        fig, ax = plt.subplots(figsize=(5.2, 4.5))
        matrix(ax, counts, normalized)
        fig.tight_layout(pad=.7)
        for ext in ['pdf', 'png']:
            fig.savefig(args.output_dir/f'vn_yolo11l_confusion_{suffix}.{ext}',
                        dpi=240, bbox_inches='tight', pad_inches=.06)
        plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.9))
    for ax, normalized, title in zip(axes, [False, True], ['Số lượng', 'Tỉ lệ theo hàng']):
        matrix(ax, counts, normalized)
        ax.set_title(title, fontsize=15, pad=12)
    fig.tight_layout(pad=1.2, w_pad=2)
    fig.savefig(args.output_dir/'vn_yolo11l_confusion_pair.png', dpi=200,
                bbox_inches='tight', pad_inches=.08)
    plt.close(fig)
    print('Matched pairs:', counts.sum(), '; correct:', np.trace(counts))
    print(args.output_dir/'vn_yolo11l_confusion_pair.png')


if __name__ == '__main__':
    main()
