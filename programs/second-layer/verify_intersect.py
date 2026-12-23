"""Independent exact re-verification of intersect_cert_cells.json (no floating point anywhere):
  - rebuilds every cell's generators from its quad-tree path and checks them against the stored ones;
  - checks the leaves (certified + skipped) form a COMPLETE partition of the 4 root octants of the upper hemisphere;
  - checks each skipped cell lies in the open cone over D' = P^{-T}(int Delta);
  - re-computes every witness cylinder F_w(Delta) from its word in exact integers and re-checks all determinant signs;
  - re-checks the two mirror-line witnesses and the identities R M_0 R = M_1, R M_2 R = M_2, M_y > 0.
Usage: python3 -I verify_intersect.py intersect_cert_cells.json"""
import sys, json
from fractions import Fraction as Fr
from math import lcm

def matmul(A, B): return [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
def matvec(A, v): return [sum(A[i][k] * v[k] for k in range(3)) for i in range(3)]
def det3(a, b, c): return (a[0]*(b[1]*c[2]-b[2]*c[1]) - a[1]*(b[0]*c[2]-b[2]*c[0]) + a[2]*(b[0]*c[1]-b[1]*c[0]))

def main(fn):
    D = json.load(open(fn))
    p0, pp, pm, q0, q1, q2 = [Fr(s) for s in D["model"]]
    q = (q0, q1, q2)
    P = [[Fr(0)]*3 for _ in range(3)]; E = [[Fr(0)]*3 for _ in range(3)]
    for x in range(3):
        P[x][x] = p0; P[x][(x+1) % 3] = pp; P[x][(x-1) % 3] = pm
        for k in range(3): E[x][(x+k) % 3] = q[k]
    M = [[[E[i][y] * P[j][i] for j in range(3)] for i in range(3)] for y in range(3)]
    den = lcm(*[c.denominator for m in M for r in m for c in r])
    Mi = [[[int(c * den) for c in r] for r in m] for m in M]
    dP = lcm(*[c.denominator for r in P for c in r]); PTi = [[int(P[j][i] * dP) for j in range(3)] for i in range(3)]
    assert all(c > 0 for m in Mi for r in m for c in r)
    Rm = [[1, 0, 0], [0, 0, 1], [0, 1, 0]]
    assert matmul(matmul(Rm, Mi[0]), Rm) == Mi[1] and matmul(matmul(Rm, Mi[2]), Rm) == Mi[2]
    roots = [([1, 0, 0], [0, 1, 0], [0, 0, 1]), ([1, 0, 0], [0, -1, 0], [0, 0, 1]), ([-1, 0, 0], [0, 1, 0], [0, 0, 1]), ([-1, 0, 0], [0, -1, 0], [0, 0, 1])]
    def gens_of(path):
        g1, g2, g3 = roots[path[0]]
        for c in path[1:]:
            m12 = [a + b for a, b in zip(g1, g2)]; m13 = [a + b for a, b in zip(g1, g3)]; m23 = [a + b for a, b in zip(g2, g3)]
            g1, g2, g3 = [(g1, m12, m13), (m12, g2, m23), (m13, m23, g3), (m12, m23, m13)][c]
        return [g1, g2, g3]
    leaves = set()
    cache = {}
    def prod(w):
        w = tuple(w)
        if w not in cache:
            A = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
            for y in w: A = matmul(A, Mi[y])
            cache[w] = A
        return cache[w]
    tri = lambda w: [[prod(w)[i][j] for i in range(3)] for j in range(3)]
    ncert = 0
    for c in D["cells"]:
        path = tuple(c["path"]); g = gens_of(path); assert g == c["gens"], "generator mismatch"
        leaves.add(path)
        pairs = c["cert"]; assert len(pairs) >= 2
        for ab, (w1, w2, w4, w3) in pairs.items():
            a, b = int(ab[0]), int(ab[1])
            assert w1[0] == a and w3[0] == a and w2[0] == b and w4[0] == b, "witness labels"
            T1, T2, T4, T3 = tri(w1), tri(w2), tri(w4), tri(w3)
            assert all(det3(gg, t, tp) >= 0 for gg in g for t in T1 for tp in T2)
            assert all(det3(gg, t, tp) >= 0 for gg in g for t in T4 for tp in T3)
        ncert += 1
    for p in D["skipped_paths"]:
        p = tuple(p); g = gens_of(p); leaves.add(p)
        s = [matvec(PTi, v) for v in g]
        assert all(all(x > 0 for x in v) for v in s) or all(all(x < 0 for x in v) for v in s)
    assert not D["failed"], "certificate has failed cells"
    # completeness of the partition (each node is a leaf or has all 4 children covered); also prefix-freeness
    def covered(node, depth=0):
        if node in leaves: return True
        if depth > 60: return False
        return all(covered(node + (c,), depth + 1) for c in range(4))
    assert all(covered((r,)) for r in range(4)), "cells do not cover the hemisphere"
    for lf in leaves:
        for k in range(1, len(lf)): assert lf[:k] not in leaves, "not prefix-free"
    neg, pos = D["neg_witness"], D["pos_witness"]
    assert neg[0] == 0 and pos[0] == 0
    assert all(v[1] < v[2] for v in tri(neg)) and all(v[1] > v[2] for v in tri(pos))
    print(f"verified: {ncert} certified cells + {len(D['skipped_paths'])} skipped cells form a complete partition of P^2;"
          f" all witness determinants >= 0; mirror witnesses OK  =>  F_0(K) cap F_1(K) != empty  [model {D['model']}]")

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "intersect_cert_cells.json")
