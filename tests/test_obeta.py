# SPDX-License-Identifier: AGPL-3.0-or-later
# Đề tài: Nhận dạng các loại xe trên đường phố bằng YOLO kết hợp bao lồi trực giao
# Đồ án cơ sở trong Khoa học dữ liệu - Lớp UD24KDL1
# Khoa Khoa học Ứng dụng, Trường Đại học Bách Khoa TP. Hồ Chí Minh
# GVHD: GS. Phan Thành An, TS. Phong Thị Thu Huyền, ThS. Trần Anh Dũng
# Sinh viên: Lê Viễn Bằng (2410323), Nguyễn Thành Long (2411931), Đinh Hữu Phúc (2412701)
# Liên hệ: bang.le18@hcmut.edu.vn
# Copyright (C) 2026 nhóm sinh viên trên. Dùng Ultralytics YOLO11 (AGPL-3.0); xem LICENSE và README.
"""O_beta-hull in the pipeline, checked against the independent O-Graham code.

beta = 90: same polygon as O-Graham. beta = 45 and 135: shear the points so that the beta
direction becomes vertical, run O-Graham there, shear back; the result must be the same polygon.
Only point sets with a unique connected hull are compared, because otherwise each method may
pick a different one of the valid hulls.
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import math
import random
import unittest
import numpy as np
from vehicle_pipeline.hull_common import compute_hull, obeta_polygon
from reference_ograham import o_graham
from vehicle_pipeline import obeta_graham


def canonical(poly):
    """Boundary as a set of unit lattice steps, so that vertex order, repeated or collinear
    vertices and zero-area (segment-like) hulls do not matter. Every edge here is horizontal,
    vertical or at 45 degrees, so it splits exactly into unit steps."""
    p = np.asarray(poly, dtype=np.int64).reshape(-1, 2)
    p = np.vstack([p, p[:1]])
    steps = set()
    for a, b in zip(p[:-1], p[1:]):
        d = b - a
        n = int(np.abs(d).max())
        if n == 0:
            continue
        u = d // n
        assert np.array_equal(u * n, d), 'edge not horizontal, vertical or diagonal'
        for i in range(n):
            steps.add(tuple(sorted((tuple(a + u*i), tuple(a + u*(i+1))))))
    return steps if steps else {tuple(map(tuple, p[:1]))}


def sheared_ograham(points, v1):
    """O_beta-hull for the direction (v1, 1) on screen via O-Graham in sheared coordinates."""
    x, y = points[:, 0], -points[:, 1]                     # y-up, as in obeta_polygon
    hull = o_graham(np.stack([x - v1 * y, y], axis=1))
    s, t = hull[:, 0].astype(np.int64), hull[:, 1].astype(np.int64)
    return np.stack([s + v1 * t, -t], axis=1)


class ObetaTests(unittest.TestCase):
    def random_sets(self, count, seed):
        r = random.Random(seed)
        for _ in range(count):
            n = r.randrange(4, 80)
            yield np.unique(np.array([(r.randrange(25), r.randrange(25)) for _ in range(n)]), axis=0)

    def test_beta90_matches_oquickhull(self):
        compared = 0
        for p in self.random_sets(1500, 2026):
            ring, res = obeta_polygon(p, 90)
            if res['unique']:
                compared += 1
                self.assertEqual(canonical(np.rint(ring)), canonical(compute_hull(p, 'oquickhull')))
        self.assertGreater(compared, 300)

    def test_beta45_and_135_match_sheared_ograham(self):
        for beta, v1 in ((45, 1), (135, -1)):
            compared = 0
            for p in self.random_sets(1500, 7 + beta):
                ring, res = obeta_polygon(p, beta)
                if res['unique']:
                    compared += 1
                    self.assertEqual(canonical(np.rint(ring)), canonical(sheared_ograham(p, v1)))
            self.assertGreater(compared, 300)

    def test_edges_follow_horizontal_or_beta_direction(self):
        for beta in (30, 45, 60, 90, 120, 135):
            d = np.array([math.cos(math.radians(beta)), -math.sin(math.radians(beta))])  # screen
            for p in self.random_sets(200, beta):
                ring, res = obeta_polygon(p, beta)
                for e in np.diff(ring, axis=0):
                    if np.allclose(e, 0):
                        continue
                    horizontal = abs(e[1]) < 1e-9
                    along_beta = abs(e[0] * d[1] - e[1] * d[0]) < 1e-6
                    self.assertTrue(horizontal or along_beta, (beta, e))

    def test_compute_hull_is_closed_integer_polygon(self):
        for p in [[(0, 0), (10, 0), (10, 20), (0, 20), (3, 5)], [(5, 5)], [(0, 0), (4, 4)]]:
            h = compute_hull(p, 'obeta', 45)
            self.assertEqual(h.dtype, np.int32)
            if len(h) > 1:
                np.testing.assert_array_equal(h[0], h[-1])

    def test_manuscript_selftest(self):
        try:
            import scipy  # noqa: F401
        except ImportError:
            self.skipTest('scipy not installed')
        self.assertTrue(obeta_graham.selftest(trials=500))


if __name__ == '__main__':
    unittest.main()
