# SPDX-License-Identifier: AGPL-3.0-or-later
# Đề tài: Nhận dạng các loại xe trên đường phố bằng YOLO kết hợp bao lồi trực giao
# Đồ án cơ sở trong Khoa học dữ liệu - Lớp UD24KDL1
# Khoa Khoa học Ứng dụng, Trường Đại học Bách Khoa TP. Hồ Chí Minh
# GVHD: GS. Phan Thành An, TS. Phong Thị Thu Huyền, ThS. Trần Anh Dũng
# Sinh viên: Lê Viễn Bằng (2410323), Nguyễn Thành Long (2411931), Đinh Hữu Phúc (2412701)
# Liên hệ: bang.le18@hcmut.edu.vn
# Copyright (C) 2026 nhóm sinh viên trên. Dùng Ultralytics YOLO11 (AGPL-3.0); xem LICENSE và README.
"""O-Quickhull for the connected orthogonal convex hull COCH(P).

Follows Algorithm 1 and Section 5.2 of
N. K. Linh, P. T. An, T. V. Hoai, "A fast and efficient algorithm for determining the connected
orthogonal convex hulls", Applied Mathematics and Computation 429 (2022) 127183.
Reference code of the authors: https://github.com/linhnk2109/O-Convexhull

Names follow the paper: orient (Eq. 1), the right o. line L^v_R(a, b) (Def. 9), points on its right
(Def. 10), Odist and the farthest point (Def. 11), the eight points q_i, q'_i (Def. 7).
Coordinates are mathematical (y up); compute_hull flips image coordinates before calling.
"""


def orient(a, b, c):
    """Determinant of Eq. (1): > 0 positive, < 0 negative, = 0 zero orientation."""
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def right_vertex(a, b):
    """Vertex v of the right o. line L^v_R(a, b): b is on the right of the directed line av (Def. 9)."""
    for v in ((a[0], b[1]), (b[0], a[1])):
        if orient(a, v, b) < 0:
            return v
    raise ValueError('a and b must satisfy x_a != x_b and y_a != y_b')


def on_right(p, a, v, b):
    """p is on the right of L^v_R(a, b): on the right of av and of vb (Def. 10)."""
    return orient(a, v, p) < 0 and orient(v, b, p) < 0


def odist2(p, v):
    """Squared Odist(p, L^v_R(a, b)) = |[p, v]|^2 (Def. 11)."""
    return (p[0] - v[0]) ** 2 + (p[1] - v[1]) ** 2


def o_quickhull(a, b, P_ab):
    """Function O-Quickhull(a, b, P_ab) of Algorithm 1 (recursion replaced by an explicit stack)."""
    out, stack = [], [('call', a, b, P_ab)]
    while stack:
        item = stack.pop()
        if item[0] == 'emit':
            out.append(item[1])
            continue
        _, a, b, P_ab = item
        if not P_ab:                                   # 1. if P_ab = empty then return ()
            continue
        v = right_vertex(a, b)
        c = max(P_ab, key=lambda p: odist2(p, v))      # 2(a) farthest point from L^v_R(a, b)
        v1, v2 = right_vertex(a, c), right_vertex(c, b)
        P_ac = [p for p in P_ab if on_right(p, a, v1, c)]   # 2(b)
        P_cb = [p for p in P_ab if on_right(p, c, v2, b)]   # 2(c)
        # 2(d) return O-Quickhull(a, c, P_ac) U {c} U O-Quickhull(c, b, P_cb)
        stack += [('call', c, b, P_cb), ('emit', c), ('call', a, c, P_ac)]
    return out


def eight_points(P):
    """q1, q1', q2, q2', q3, q3', q4, q4' of Definition 7 (Fig. 5)."""
    xmin = min(p[0] for p in P); xmax = max(p[0] for p in P)
    ymin = min(p[1] for p in P); ymax = max(p[1] for p in P)
    top = [p for p in P if p[1] == ymax]; bottom = [p for p in P if p[1] == ymin]
    left = [p for p in P if p[0] == xmin]; right = [p for p in P if p[0] == xmax]
    q1 = min(top);  q4_ = max(top)                         # leftmost / rightmost highest
    q1_ = max(left, key=lambda p: p[1]); q2 = min(left, key=lambda p: p[1])   # highest / lowest leftmost
    q2_ = min(bottom); q3 = max(bottom)                    # leftmost / rightmost lowest
    q3_ = min(right, key=lambda p: p[1]); q4 = max(right, key=lambda p: p[1])  # lowest / highest rightmost
    return q1, q1_, q2, q2_, q3, q3_, q4, q4_


def coch_extreme_points(points):
    """Extreme points of COCH(P) in counterclockwise order (Section 5.2):

    {q1} U O-Quickhull(q1, q1', P_q1q1') U {q1', q2} U O-Quickhull(q2, q2', P_q2q2')
    U {q2', q3} U O-Quickhull(q3, q3', P_q3q3') U {q3', q4} U O-Quickhull(q4, q4', P_q4q4') U {q4'}.
    O-Quickhull is applied to the pair q_i, q'_i only when q_i != q'_i.
    """
    P = sorted(set(map(tuple, points)))
    if len(P) < 2:
        return P
    q = eight_points(P)
    chain = []
    for i in range(4):
        qi, qi_ = q[2 * i], q[2 * i + 1]
        chain.append(qi)
        if qi != qi_:
            if qi[0] != qi_[0] and qi[1] != qi_[1]:
                v = right_vertex(qi, qi_)
                chain += o_quickhull(qi, qi_, [p for p in P if on_right(p, qi, v, qi_)])
            chain.append(qi_)
    return [p for k, p in enumerate(chain) if p != chain[k - 1]] or chain[:1]


def coch_polygon(points):
    """Closed boundary of COCH(P) (Lemma 3): two consecutive extreme points a, b are joined by the
    right o. line L^v_R(a, b), i.e. the segments [a, v] and [v, b]; P_ab is empty there."""
    ext = coch_extreme_points(points)
    if len(ext) < 2:
        return ext
    ring = []
    for a, b in zip(ext, ext[1:] + ext[:1]):
        ring.append(a)
        if a[0] != b[0] and a[1] != b[1]:
            ring.append(right_vertex(a, b))
    return ring + ring[:1]
