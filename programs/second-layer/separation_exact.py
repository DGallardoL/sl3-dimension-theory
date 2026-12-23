"""Exact (rational) certificate of strong separation for a Z/3-cyclic 3-state HMM filter IFS.
SSC: for y != y', every triangle F_{y w}(Delta) is disjoint from every F_{y' w'}(Delta), |w|=|w'|=k-1.
Since K = supp(Blackwell) = U_{|v|=k} F_v(K) subset U F_v(Delta), this certifies F_y(K) cap F_y'(K) = empty.
Usage: python3 separation_exact.py p0 p+ p- q0 q1 q2 k      (Example (1) of Section 22 is certified at level k = 5)"""
from fractions import Fraction as Fr
import itertools, sys, time
def setup(ps, pp, pm, q):
    P = [[Fr(0)]*3 for _ in range(3)]; E = [[Fr(0)]*3 for _ in range(3)]
    for x in range(3):
        P[x][x] = ps; P[x][(x+1) % 3] = pp; P[x][(x-1) % 3] = pm
        for k in range(3): E[x][(x+k) % 3] = q[k]
    assert all(sum(r) == 1 for r in P) and all(sum(r) == 1 for r in E)
    M = [[[E[i][y] * P[j][i] for j in range(3)] for i in range(3)] for y in range(3)]   # M_y = D_y P^T
    return P, E, M
def apply(M, v):
    w = [sum(M[i][j] * v[j] for j in range(3)) for i in range(3)]; s = sum(w)
    return tuple(c / s for c in w)
def triangles(M, k):
    tri = {(): ((Fr(1), Fr(0), Fr(0)), (Fr(0), Fr(1), Fr(0)), (Fr(0), Fr(0), Fr(1)))}
    for _ in range(k):
        tri = {(y,) + w: tuple(apply(M[y], v) for v in V) for w, V in tri.items() for y in range(3)}
    return tri
def xy(v): return (v[1], v[2])          # affine chart of the simplex (b0 = 1 - b1 - b2)
def bbox(T): xs = [p[0] for p in T]; ys = [p[1] for p in T]; return min(xs), max(xs), min(ys), max(ys)
def separated(A, B):
    for TT, OO in ((A, B), (B, A)):
        for e in range(3):
            p0, p1 = TT[e], TT[(e+1) % 3]; nx, ny = -(p1[1] - p0[1]), p1[0] - p0[0]
            pa = [nx * p[0] + ny * p[1] for p in TT]; po = [nx * p[0] + ny * p[1] for p in OO]
            if max(po) < min(pa) or min(po) > max(pa): return True
    return False
def certify(ps, pp, pm, q, k):
    P, E, M = setup(ps, pp, pm, q)
    t0 = time.time(); tri = triangles(M, k)
    groups = {y: [tuple(xy(v) for v in V) for w, V in tri.items() if w[0] == y] for y in range(3)}
    boxes = {y: [bbox(T) for T in groups[y]] for y in range(3)}
    nchk = 0; bad = 0
    for y1, y2 in ((0, 1), (0, 2), (1, 2)):
        for i, A in enumerate(groups[y1]):
            a = boxes[y1][i]
            for j, B in enumerate(groups[y2]):
                b = boxes[y2][j]
                if a[1] < b[0] or b[1] < a[0] or a[3] < b[2] or b[3] < a[2]: continue
                nchk += 1
                if not separated(A, B): bad += 1
    return bad == 0, nchk, bad, time.time() - t0
if __name__ == "__main__":
    ps, pp, pm = Fr(sys.argv[1]), Fr(sys.argv[2]), Fr(sys.argv[3])
    q = (Fr(sys.argv[4]), Fr(sys.argv[5]), Fr(sys.argv[6])); k = int(sys.argv[7])
    ok, nchk, bad, dt = certify(ps, pp, pm, q, k)
    print(f"params P=({ps},{pp},{pm}) q={tuple(str(v) for v in q)} level k={k}: SSC certified={ok}  (exact SAT tests on {nchk} bbox-overlapping pairs, {bad} failures, {dt:.1f}s)")
