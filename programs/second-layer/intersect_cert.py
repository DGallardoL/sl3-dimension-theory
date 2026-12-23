r"""RIGOROUS certificate that the observation pieces of a cyclic 3-state HMM with mirror symmetry (p+ = p-, q0 = q1)
GENUINELY INTERSECT:  F_0(K) cap F_1(K) != empty   (K = supp of the Blackwell measure = attractor of {F_0,F_1,F_2}).

Proof structure (all inequalities below are checked in exact integer arithmetic):
 (0) M_y > 0 entrywise, so F_y(Delta) subset int(Delta) and diam F_w(K) -> 0 (Birkhoff).  For every y,
     F_y^{-1}(Delta) = P^{-T}(Delta) =: closure(D'), so the family of centres  O_cal = P^2 \ D'  (D' = P^{-T}(int Delta))
     satisfies F_y^{-1}(O_cal) subset O_cal (see intersection_certificate.md).
 (1) A finite set of closed projective cells (cones spanned by 3 integer vectors) covers O_cal (cells contained in the open
     cone over D' are dropped, after an exact test).  For each cell, for at least two of the three pairs {a,b} of pieces,
     witness cylinders T1=F_u(Delta), T3=F_u'(Delta) (u_0 = u'_0 = a), T2=F_v(Delta), T4=F_v'(Delta) (v_0 = v'_0 = b) satisfy
          det(g, t1, t2) >= 0  and  det(g, t4, t3) >= 0     for every cell generator g and all vertices t_i of T_i.
     By bilinearity this holds for every centre O in the cell, i.e. in the pencil order at O some point of F_a(K) lies
     before some point of F_b(K) and vice versa, so the hull intervals of the projections of F_a(K), F_b(K) from O
     intersect.  Two such pairs => the three hull intervals have connected union.
 (2) Induction (lemma in intersection_certificate.md): for every O in O_cal the set of lines through O meeting K is connected.
 (3) Hence {b1 - b2 : b in F_0(K)} is an interval (pencil through O_inf = [-2:1:1], centre F_0^{-1}(O_inf) in O_cal).
     Exact witnesses: a cylinder of F_0 strictly inside {b1 < b2} and one strictly inside {b1 > b2}.  So F_0(K) meets the
     mirror line L = {b1 = b2}; the reflection R (swap b1,b2) satisfies R F_0 R = F_1, R K = K, so p in F_0(K) cap L
     gives p = Rp in F_1(K).
Usage: python -I intersect_cert.py p0 p+ p- q0 q1 q2 [witness_level=6] [max_cell_depth=14]
Writes intersect_cert_result.txt and intersect_cert_cells.json (the certificate, re-checkable by verify_intersect.py)."""
import sys, json, time, itertools
from fractions import Fraction as Fr
from math import lcm
import numpy as np

def integer_model(p0, pp, pm, q):
    P = [[Fr(0)]*3 for _ in range(3)]; E = [[Fr(0)]*3 for _ in range(3)]
    for x in range(3):
        P[x][x] = p0; P[x][(x+1) % 3] = pp; P[x][(x-1) % 3] = pm
        for k in range(3): E[x][(x+k) % 3] = q[k]
    assert all(sum(r) == 1 for r in P) and all(sum(r) == 1 for r in E)
    M = [[[E[i][y] * P[j][i] for j in range(3)] for i in range(3)] for y in range(3)]     # M_y = D_y P^T
    den = lcm(*[c.denominator for m in M for r in m for c in r])
    Mi = [[[int(c * den) for c in r] for r in m] for m in M]
    dP = lcm(*[c.denominator for r in P for c in r])
    PTi = [[int(P[j][i] * dP) for j in range(3)] for i in range(3)]                    # dP * P^T  (integer)
    return P, Mi, PTi, den

def matmul(A, B): return [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
def matvec(A, v): return [sum(A[i][k] * v[k] for k in range(3)) for i in range(3)]
def det3(a, b, c):
    return (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0]))

def words_products(Mi, L):
    out = {(): [[1, 0, 0], [0, 1, 0], [0, 0, 1]]}
    for _ in range(L):
        out = {(y,) + w: matmul(Mi[y], A) for w, A in out.items() for y in range(3)}
    return out

def tri_vertices(A):            # columns of the integer product = F_w(e_j) (positive integer vectors)
    return [[A[i][j] for i in range(3)] for j in range(3)]

def in_open_cone_Dprime(PTi, gens):
    s = [matvec(PTi, g) for g in gens]
    return all(all(c > 0 for c in v) for v in s) or all(all(c < 0 for c in v) for v in s)

class Searcher:
    """float search for witnesses; exactness is enforced afterwards by integer determinants."""
    def __init__(self, tri_int, labels):
        self.tri_int = tri_int; self.labels = np.array(labels)
        V = np.array([[[float(c) for c in v] for v in t] for t in tri_int])          # (n, 3 vertices, 3)
        self.V = V / V.sum(2, keepdims=True)
        self.c = np.array([1/3, 1/3, 1/3])
    def coords(self, g):
        g = np.asarray(g, float); g = g / np.linalg.norm(g)
        e1 = np.cross(g, [0.31, -0.77, 0.55]); e1 /= np.linalg.norm(e1); e2 = np.cross(g, e1)
        n = np.cross(g[None, None, :], self.V)                                       # normals of lines g-x
        th = np.mod(np.arctan2(n @ e2, n @ e1), np.pi)                                # line directions mod pi
        # cut the pencil RP^1 at the largest circular gap of the witness directions (Delta subtends < pi from g not in Delta)
        srt = np.sort(th.reshape(-1)); gaps = np.diff(np.concatenate([srt, srt[:1] + np.pi]))
        cut = srt[(np.argmax(gaps) + 1) % len(srt)]
        s = np.mod(th - cut, np.pi)
        # orient s so that s(x) < s(x')  <=>  det(g, x, x') > 0   (test on two vertices with distinct s)
        flat = s.reshape(-1); i, j = np.argmin(flat), np.argmax(flat)
        xi = self.V.reshape(-1, 3)[i]; xj = self.V.reshape(-1, 3)[j]
        if np.linalg.det(np.array([g, xi, xj])) < 0: s = -s
        return s                                                                      # (n, 3)
    def find_pair(self, gens, a, b, k=12):
        """indices (i1, i2): T_i1 in piece a entirely before T_i2 in piece b at every generator (float, with slack)."""
        S = [self.coords(g) for g in gens]
        lo = np.stack([s.min(1) for s in S], 1); hi = np.stack([s.max(1) for s in S], 1)  # (n, ngen)
        wid = np.array([s.max() - s.min() for s in S]) + 1e-12
        A = np.nonzero(self.labels == a)[0]; B = np.nonzero(self.labels == b)[0]
        ca = A[np.argsort((hi[A] / wid).sum(1))[:k]]; cb = B[np.argsort(-(lo[B] / wid).sum(1))[:k]]
        best = None
        for i1 in ca:
            slack = (lo[cb] - hi[i1][None, :]).min(1)
            j = np.argmax(slack)
            if slack[j] > 0 and (best is None or slack[j] > best[0]): best = (slack[j], int(i1), int(cb[j]))
        return None if best is None else best[1:]

def exact_before(gens, T, Tp):
    return all(det3(g, t, tp) >= 0 for g in gens for t in T for tp in Tp)

def certify_cell(gens, srch, tri_int):
    cert = {}
    for a, b in ((0, 1), (1, 2), (0, 2)):
        p1 = srch.find_pair(gens, a, b); p2 = srch.find_pair(gens, b, a)
        if p1 is None or p2 is None: continue
        if exact_before(gens, tri_int[p1[0]], tri_int[p1[1]]) and exact_before(gens, tri_int[p2[0]], tri_int[p2[1]]):
            cert[f"{a}{b}"] = [p1[0], p1[1], p2[0], p2[1]]
        if len(cert) >= 2: return cert
    return None

def main(argv):
    p0, pp, pm, q0, q1, q2 = [Fr(s) for s in argv[:6]]
    L = int(argv[6]) if len(argv) > 6 else 6
    maxdepth = int(argv[7]) if len(argv) > 7 else 14
    assert pp == pm and q0 == q1, "mirror symmetry (p+ = p-, q0 = q1) is used in step (3)"
    P, Mi, PTi, den = integer_model(p0, pp, pm, (q0, q1, q2))
    log = []
    def pr(s): print(s, flush=True); log.append(s)
    pr(f"model P=({p0},{pp},{pm}) q=({q0},{q1},{q2}); integer matrices = {den} * M_y: {Mi}")
    assert all(c > 0 for m in Mi for r in m for c in r); pr("(0) all M_y entries > 0: True")
    # F_y^{-1}(Delta) = P^{-T}(Delta) for all y:  M_y^{-1} e_j is proportional to P^{-T} e_j  (D_y diagonal)  -- exact check
    import sympy as sp
    Ps = sp.Matrix(3, 3, lambda i, j: sp.Rational(P[i][j].numerator, P[i][j].denominator))
    for y in range(3):
        My = sp.Matrix(Mi[y]); Ainv = My.inv(); B = Ps.T.inv()
        for j in range(3):
            u = Ainv[:, j]; v = B[:, j]
            assert u.cross(v) == sp.zeros(3, 1)
    pr("(0) checked exactly: M_y^{-1} e_j  ||  P^{-T} e_j  for all y, j  (so F_y^{-1}(Delta) = P^{-T}(Delta) for every y)")
    Rm = [[1, 0, 0], [0, 0, 1], [0, 1, 0]]
    assert matmul(matmul(Rm, Mi[0]), Rm) == Mi[1] and matmul(matmul(Rm, Mi[2]), Rm) == Mi[2]
    pr("(0) checked exactly: R M_0 R = M_1 and R M_2 R = M_2 for the reflection R = swap(b1, b2)  (so R F_0 R = F_1, R K = K)")
    t0 = time.time()
    prods = words_products(Mi, L)
    keys = sorted(prods)
    tri_int = [tri_vertices(prods[w]) for w in keys]; labels = [w[0] for w in keys]
    srch = Searcher(tri_int, labels)
    pr(f"witness cylinders: all {len(keys)} level-{L} triangles F_w(Delta), exact integer vertices ({time.time()-t0:.1f}s)")
    # initial cells: the 4 octants of the closed upper hemisphere  (o_2 >= 0 represents every point of P^2)
    cells = [([sx, 0, 0], [0, sy, 0], [0, 0, 1], 0, (r,)) for r, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1)))]
    skipped_paths = []
    done = []; skipped = 0; failed = []
    while cells:
        g1, g2, g3, d, path = cells.pop()
        gens = [g1, g2, g3]
        if in_open_cone_Dprime(PTi, gens): skipped += 1; skipped_paths.append(path); continue
        cert = certify_cell(gens, srch, tri_int)
        if cert is not None: done.append((gens, cert, path)); continue
        if d >= maxdepth: failed.append((gens, path)); continue
        m12 = [a + b for a, b in zip(g1, g2)]; m13 = [a + b for a, b in zip(g1, g3)]; m23 = [a + b for a, b in zip(g2, g3)]
        cells += [(g1, m12, m13, d+1, path + (0,)), (m12, g2, m23, d+1, path + (1,)), (m13, m23, g3, d+1, path + (2,)), (m12, m23, m13, d+1, path + (3,))]
        if len(done) % 500 == 0 and len(done): pass
    pr(f"(1) cells certified: {len(done)}, cells inside open cone(D') skipped (exact test): {skipped}, FAILED: {len(failed)}  ({time.time()-t0:.0f}s)")
    depths = {}
    # (3) mirror-line witnesses: cylinders of F_0 strictly on both sides of L = {b1 = b2}; beam search, exact final test
    def find_side(sign, beam=60, maxlen=40):
        front = [((0,), Mi[0])]
        for _ in range(maxlen):
            cand = []
            for w, A in front:
                for y in range(3):
                    B = matmul(A, Mi[y]); V = tri_vertices(B)
                    if all(sign * (v[1] - v[2]) > 0 for v in V): return w + (y,)
                    score = min(Fr(sign * (v[1] - v[2]), v[0] + v[1] + v[2]) for v in V)
                    cand.append((score, w + (y,), B))
            cand.sort(key=lambda t: -t[0]); front = [(w, B) for _, w, B in cand[:beam]]
        return None
    neg = find_side(-1); pos = find_side(+1)
    pr(f"(3) witness F_u(Delta) subset {{b1 < b2}}: u = {neg};   witness F_v(Delta) subset {{b1 > b2}}: v = {pos}")
    ok = (len(failed) == 0) and neg is not None and pos is not None
    pr(f"VERDICT: F_0(K) cap F_1(K) != empty is {'CERTIFIED' if ok else 'NOT certified'}")
    tag = argv[8] if len(argv) > 8 else ""
    with open(f"intersect_cert_cells{tag}.json", "w") as f:
        json.dump({"model": [str(x) for x in (p0, pp, pm, q0, q1, q2)], "L": L,
                   "cells": [{"path": list(p), "gens": g, "cert": {k: [list(keys[i]) for i in v] for k, v in c.items()}} for g, c, p in done],
                   "skipped_paths": [list(p) for p in skipped_paths], "failed": [{"gens": g, "path": list(p)} for g, p in failed], "neg_witness": list(neg) if neg else None, "pos_witness": list(pos) if pos else None}, f)
    with open(f"intersect_cert_result{tag}.txt", "w") as f: f.write("\n".join(log) + "\n")
    return ok

if __name__ == "__main__":
    main(sys.argv[1:])
