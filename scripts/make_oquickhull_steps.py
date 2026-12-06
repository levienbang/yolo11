#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Draw a six-step trace of the current O-Quickhull implementation.

The example shows the northwest chain only, in mathematical coordinates (y up).
All pivots, subsets and inserted corners are computed by the production helpers.
Run: python scripts/make_oquickhull_steps.py
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from vehicle_pipeline.o_quickhull import odist2, on_right, o_quickhull, right_vertex

POINTS = dict(a=(9, 9), b=(1, 1), c=(3, 7), d=(7, 8),
              e=(2, 4), f=(8, 8), u=(5, 5), w=(6, 3))
INK, GRAY, GREEN, BLUE, ORANGE, RED = (
    '#233d50', '#9ba7af', '#00866b', '#008cb7', '#e87812', '#c64258')


def example_trace():
    """Expose the example's calls and verify them against o_quickhull itself."""
    names = {p: name for name, p in POINTS.items()}

    def visit(a, b, candidates):
        if not candidates:
            return dict(a=names[a], b=names[b], candidates=[], output=[])
        v = right_vertex(a, b)
        c = max(candidates, key=lambda p: odist2(p, v))
        v1, v2 = right_vertex(a, c), right_vertex(c, b)
        left = [p for p in candidates if on_right(p, a, v1, c)]
        right = [p for p in candidates if on_right(p, c, v2, b)]
        lc, rc = visit(a, c, left), visit(c, b, right)
        output = lc['output'] + [names[c]] + rc['output']
        assert [POINTS[n] for n in output] == o_quickhull(a, b, candidates)
        return dict(a=names[a], b=names[b], corner=v,
                    candidates=[names[p] for p in candidates], pivot=names[c],
                    distance_squared={names[p]: odist2(p, v) for p in candidates},
                    excluded=[names[p] for p in candidates if p != c and p not in left + right],
                    left=lc, right=rc, output=output)

    a, b = POINTS['a'], POINTS['b']
    candidates = [p for name, p in POINTS.items() if name not in ('a', 'b')]
    assert all(on_right(p, a, right_vertex(a, b), b) for p in candidates)
    trace = visit(a, b, candidates)
    assert trace['pivot'] == 'c' and trace['output'] == ['d', 'c', 'e']
    assert trace['left']['candidates'] == ['d', 'f']
    assert trace['right']['candidates'] == ['e']
    assert trace['left']['excluded'] == ['f']
    return trace


def path(ax, points, color=GRAY, **kwargs):
    xy = np.asarray(points)
    ax.plot(xy[:, 0], xy[:, 1], color=color, **kwargs)


def oline(ax, a, b, **kwargs):
    v = right_vertex(a, b)
    path(ax, [a, v, b], **kwargs)
    return v


def corner(ax, p, label=None, color=GRAY, offset=(5, -12)):
    ax.scatter(*p, s=26, facecolors='white', edgecolors=color, linewidths=1.1, zorder=5)
    if label:
        ax.annotate(label, p, xytext=offset, textcoords='offset points',
                    fontsize=11, color=color, zorder=6)


def base(ax, title, footnote):
    ax.set(xlim=(.4, 9.65), ylim=(.4, 9.7), aspect='equal')
    ax.set_xticks([1, 3, 5, 7, 9]); ax.set_yticks([1, 3, 5, 7, 9])
    ax.tick_params(labelsize=8.7, length=0, colors=GRAY, pad=3)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(color='#e8edf0', linewidth=.55, zorder=0)
    ax.set_title(title, fontsize=12.2, fontweight='bold', color=INK, pad=14)
    ax.text(.5, -.12, footnote, transform=ax.transAxes, ha='center', va='top',
            fontsize=10.0, color=INK, linespacing=1.55)


def points(ax, colors=None, excluded=()):
    colors = colors or {}
    offsets = {'a': (5, 3), 'b': (-13, -2), 'c': (-13, 5), 'd': (-14, 7),
               'e': (-13, 3), 'f': (6, 4), 'u': (5, 4), 'w': (5, 3)}
    for name, p in POINTS.items():
        color = colors.get(name, INK)
        if name in excluded:
            ax.scatter(*p, marker='x', s=62, linewidths=1.5, color=RED, zorder=6)
            color = RED
        else:
            ax.scatter(*p, s=48 if name in colors else 24, color=color, zorder=6)
        ax.annotate(name, p, xytext=offsets[name], textcoords='offset points',
                    fontsize=12, fontweight='bold' if name in colors else 'normal',
                    color=color, zorder=7)


def draw(out_dir):
    trace = example_trace()
    a, b, c, d, e = [POINTS[n] for n in ('a', 'b', 'c', 'd', 'e')]
    v = tuple(trace['corner'])
    v1, v2 = tuple(trace['left']['corner']), tuple(trace['right']['corner'])
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42,
                         'svg.fonttype': 'none', 'mathtext.fontset': 'dejavusans'})
    fig, axes = plt.subplots(2, 3, figsize=(11.4, 9.7))
    fig.subplots_adjust(left=.045, right=.975, top=.89, bottom=.21, wspace=.27, hspace=.72)
    fig.suptitle('O-Quickhull',
                 fontsize=17, fontweight='bold', color=INK, y=.976)
    fig.text(.5, .932, 'Ví dụ chuỗi Tây Bắc',
             ha='center', color=INK, fontsize=11.5)

    ax = axes[0, 0]
    base(ax, '1. Lập tập ứng viên '+r'$P_{ab}$',
         'a = (9, 9), b = (1, 1), v = (9, 1).\nSáu điểm nằm bên phải đường a-v-b.')
    ax.add_patch(Rectangle((1, 1), 8, 8, facecolor='#f0f4f7', edgecolor='none', zorder=0))
    oline(ax, a, b, color=GRAY, linestyle='--', linewidth=1.4)
    corner(ax, v, 'v'); points(ax)

    ax = axes[0, 1]
    base(ax, '2. Chọn điểm c xa nhất',
         r'$D^2(c,v)=72$'+' là lớn nhất.\ne 58; d 53; f 50; u 32; w 13.')
    oline(ax, a, b, color=GRAY, linestyle='--', linewidth=1.2)
    path(ax, [v, c], color=ORANGE, linestyle='--', linewidth=1.8)
    corner(ax, v, 'v'); points(ax, {'c': ORANGE})
    ax.text(6.7, 6.0, r'$D^2=72$', fontsize=11.5, color=ORANGE,
            ha='center', bbox=dict(facecolor='white', edgecolor='none', pad=1.5))

    ax = axes[0, 2]
    base(ax, '3. Chia thành hai tập con',
         r'$P_{ac}=\{d,f\}$'+', '+r'$P_{cb}=\{e\}$'+'.\nBỏ u, w khỏi nhánh đang xét.')
    oline(ax, a, c, color=GREEN, linestyle='--', linewidth=1.8)
    oline(ax, c, b, color=BLUE, linestyle='--', linewidth=1.8)
    corner(ax, v1, r'$v_1$', GREEN, offset=(4, -14))
    corner(ax, v2, r'$v_2$', BLUE, offset=(4, -14))
    points(ax, {'c': ORANGE, 'd': GREEN, 'f': GREEN, 'e': BLUE}, excluded=('u', 'w'))

    ax = axes[1, 0]
    base(ax, '4. Xử lý các lời gọi con',
         'Nhánh a-c: chọn d (5 > 2), bỏ f.\nNhánh c-b: chọn e; các tập con đều rỗng.')
    oline(ax, a, c, color=GREEN, linestyle='--', linewidth=1.0)
    oline(ax, c, b, color=BLUE, linestyle='--', linewidth=1.0)
    path(ax, [v1, d], color=GREEN, linestyle=':', linewidth=1.6)
    path(ax, [v2, e], color=BLUE, linestyle=':', linewidth=1.6)
    corner(ax, v1, r'$v_1$', GREEN, offset=(4, -14))
    corner(ax, v2, r'$v_2$', BLUE, offset=(4, -14))
    points(ax, {'c': ORANGE, 'd': GREEN, 'e': BLUE}, excluded=('f', 'u', 'w'))

    ax = axes[1, 1]
    base(ax, '5. Ghép đúng thứ tự trả về',
         r'$[d]+[c]+[e]=[d,c,e]$'+'.\nThêm hai mốc: a → d → c → e → b.')
    path(ax, [a, d, c, e, b], color=GRAY, linestyle='--', linewidth=1.7)
    points(ax, {'c': ORANGE, 'd': GREEN, 'e': BLUE,
                'f': '#c8d1d7', 'u': '#c8d1d7', 'w': '#c8d1d7'})

    ax = axes[1, 2]
    base(ax, '6. Chèn góc nối ngang-dọc',
         'Mỗi cặp mốc nối qua một góc gấp.\nCác vòng tròn rỗng là góc được chèn thêm.')
    chain = [a, d, c, e, b]
    for p, q in zip(chain, chain[1:]):
        turn = oline(ax, p, q, color=ORANGE, linewidth=2.4)
        corner(ax, turn, color=ORANGE)
    points(ax, {'c': ORANGE, 'd': GREEN, 'e': BLUE,
                'f': '#c8d1d7', 'u': '#c8d1d7', 'w': '#c8d1d7'})

    out_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ('png', 'pdf', 'svg'):
        target = out_dir / f'oquickhull_steps.{suffix}'
        fig.savefig(target, dpi=240, facecolor='white', bbox_inches='tight', pad_inches=.12)
        if suffix == 'svg':
            target.write_text('\n'.join(line.rstrip() for line in target.read_text().splitlines())+'\n')
        print(target)
    plt.close(fig)
    (out_dir/'oquickhull_steps_trace.json').write_text(
        json.dumps(dict(points=POINTS, trace=trace), ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT/'report/overleaf/figs')
    draw(parser.parse_args().output_dir)
