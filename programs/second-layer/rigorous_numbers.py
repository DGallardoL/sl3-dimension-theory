"""RIGOROUS numbers for a cyclic 3-state HMM (exact rationals + mpmath interval arithmetic with outward rounding):
  (a) entropy sandwich  L_n <= h <= U_n,   L_n = H(Y_n | Y_1^{n-1}, X_0),  U_n = H(Y_n | Y_1^{n-1})   (X_0 ~ uniform =
      stationary, P doubly stochastic).  All joint probabilities are exact rationals; only the logarithms are intervals.
  (b) K = -log(q0 q1 q2 det P) and S = chi1 + chi2 = K - 3h  in  [K - 3U_n, K - 3L_n]   (exact identity).
  (c) Birkhoff lower bound c_k <= chi1 from k-blocks of the symmetrized walk {M_y G^x, weight P(x,0) e_0(y)}:
      chi1 >= -(1/k) E log tau(block), tau = tanh(Delta/4), Delta = log max cross-ratio (max found EXACTLY in integers).
  (d) Kaplan-Yorke bracket (valid when h < S, i.e. 4h < K):  2h/S <= KY(h) <= 1 + (h - c)/(S - c).
      Also: h > chi1 is certified when 5 L_n > K  (since chi1 <= S/2).
Usage: python3 -I rigorous_numbers.py p0 p+ p- q0 q1 q2 n_sandwich k_birkhoff"""
import sys, time, itertools
from fractions import Fraction as Fr
from math import lcm
from mpmath import iv, mp
iv.prec = 160

def setup(p0, pp, pm, q):
    P = [[Fr(0)]*3 for _ in range(3)]; E = [[Fr(0)]*3 for _ in range(3)]
    for x in range(3):
        P[x][x] = p0; P[x][(x+1) % 3] = pp; P[x][(x-1) % 3] = pm
        for k in range(3): E[x][(x+k) % 3] = q[k]
    return P, E

def ivfr(fr): return iv.mpf(fr.numerator) / iv.mpf(fr.denominator)
def lo(x): return mp.mpf(x._mpi_[0])          # rigorous lower endpoint of an interval
def hi(x): return mp.mpf(x._mpi_[1])          # rigorous upper endpoint

def sandwich(P, E, n):
    def H(init):
        layer = [[sum(init[i] * P[i][j] for i in range(3)) for j in range(3)]]        # law of X_1
        for _ in range(n - 1):
            new = []
            for al in layer:
                for y in range(3):
                    b = [al[j] * E[j][y] for j in range(3)]
                    new.append([sum(b[i] * P[i][j] for i in range(3)) for j in range(3)])
            layer = new
        tot = iv.mpf(0)
        for al in layer:
            pz = [sum(al[j] * E[j][y] for j in range(3)) for y in range(3)]; s = sum(pz)
            for p in pz:
                if p > 0: tot -= ivfr(p) * iv.log(ivfr(p / s))
        return tot
    U = H([Fr(1, 3)] * 3)
    L = (H([Fr(1), Fr(0), Fr(0)]) + H([Fr(0), Fr(1), Fr(0)]) + H([Fr(0), Fr(0), Fr(1)])) / 3
    return L, U

def birkhoff(P, E, kmax):
    M = [[[E[i][y] * P[j][i] for j in range(3)] for i in range(3)] for y in range(3)]
    den = lcm(*[c.denominator for m in M for r in m for c in r])
    Mi = [[[int(c * den) for c in r] for r in m] for m in M]
    G = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
    def mm(A, B): return [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    Gp = [[[1, 0, 0], [0, 1, 0], [0, 0, 1]], G, mm(G, G)]
    atoms = [mm(Mi[y], Gp[x]) for x in range(3) for y in range(3)]
    w = [P[x][0] * E[0][y] for x in range(3) for y in range(3)]
    assert sum(w) == 1
    res = []
    blocks = [(a, wt) for a, wt in zip(atoms, w)]
    for k in range(1, kmax + 1):
        t0 = time.time()
        if k > 1:
            blocks = [(mm(A, B), wa * wb) for (A, wa) in blocks for (B, wb) in zip(atoms, w)]
        acc = iv.mpf(0)
        for A, wt in blocks:
            best = Fr(1)                                         # max cross-ratio (>= 1), exact
            for i, j in itertools.combinations(range(3), 2):
                for kk, l in itertools.permutations(range(3), 2):
                    num = A[i][kk] * A[j][l]; dd = A[i][l] * A[j][kk]
                    if num * best.denominator > best.numerator * dd: best = Fr(num, dd)
            r = iv.sqrt(ivfr(best))                              # tau = tanh(log(cr)/4) = (sqrt(cr)-1)/(sqrt(cr)+1)
            acc += ivfr(wt) * (iv.log(r - 1) - iv.log(r + 1))
        c = -acc / k
        res.append((k, c, time.time() - t0))
        print(f"   Birkhoff k={k}: chi1 >= {mp.nstr(lo(c), 10)}  ({len(blocks)} blocks, {time.time()-t0:.0f}s)", flush=True)
    return res

def main(argv):
    p0, pp, pm, q0, q1, q2 = [Fr(s) for s in argv[:6]]; n = int(argv[6]); kb = int(argv[7])
    P, E = setup(p0, pp, pm, (q0, q1, q2))
    out = []
    def pr(s): print(s, flush=True); out.append(s)
    pr(f"model P=({p0},{pp},{pm}) q=({q0},{q1},{q2})")
    t0 = time.time()
    L, U = sandwich(P, E, n)
    pr(f"(a) entropy sandwich n={n}: {mp.nstr(lo(L), 12)} <= h <= {mp.nstr(hi(U), 12)}   (interval arithmetic, {time.time()-t0:.0f}s)")
    detP = p0**3 + pp**3 + pm**3 - 3 * p0 * pp * pm
    K = -iv.log(ivfr(q0 * q1 * q2 * detP))
    pr(f"(b) det P = {detP};  K = -log(q0 q1 q2 det P) in [{mp.nstr(lo(K), 14)}, {mp.nstr(hi(K), 14)}]")
    hI = iv.mpf([lo(L), hi(U)])                                  # rigorous enclosure of h
    S = K - 3 * hI
    pr(f"    S = chi1 + chi2 = K - 3h in [{mp.nstr(lo(S), 10)}, {mp.nstr(hi(S), 10)}]")
    c1 = hi(4 * hI) < lo(K); c2 = lo(5 * hI) > hi(K)
    pr(f"    4h < K (h < S, so KY(h) < 2): {c1};   5h > K (=> h > S/2 >= chi1: high-entropy regime, KY(h) > 1): {c2}")
    if not c1:                                                   # (d) needs h < S
        D = 4 * hI - K
        pr(f"    4h - K in [{mp.nstr(lo(D), 6)}, {mp.nstr(hi(D), 6)}], so (d) does not apply")
        return out
    # KY lower bound 2h/S = 2h/(K-3h) is increasing in h -> evaluate at h = L (interval with K)
    lowKY = 2 * iv.mpf(lo(L)) / (K - 3 * iv.mpf(lo(L)))
    pr(f"(d) rigorous lower bound  KY(h) >= 2h/S >= {mp.nstr(lo(lowKY), 8)}")
    res = birkhoff(P, E, kb)
    best = max(lo(r[1]) for r in res)
    hu = iv.mpf(hi(U)); cc = iv.mpf(best)
    upKY = 1 + (hu - cc) / (K - 3 * hu - cc)                     # increasing in h (h < S) -> evaluate at h = U
    pr(f"(c) best Birkhoff bound chi1 >= {mp.nstr(best, 8)}")
    pr(f"(d) rigorous upper bound  KY(h) <= 1 + (h - c)/(S - c) <= {mp.nstr(hi(upKY), 8)}")
    pr(f"    => {mp.nstr(lo(lowKY), 6)} <= KY(h) <= {mp.nstr(hi(upKY), 6)}")
    return out

if __name__ == "__main__":
    main(sys.argv[1:])
