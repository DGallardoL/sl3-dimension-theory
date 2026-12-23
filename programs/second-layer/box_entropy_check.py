"""Numerical cross-check (NOT a certificate) for the example of Theorem 28.8:
box-counting entropy of the Blackwell measure mu (law of the forward filter b_0), compared with KY(h) ~ 1.56.

We simulate the stationary hidden Markov model, run the forward filter b_t = M_{Y_t} b_{t-1}/||.||_1 (column
convention, M_y = D_y P^T), discard a burn-in, and record b_t in the affine chart (b_1, b_2) of the simplex.
H_k = entropy of the dyadic grid cells of side 2^{-k}; local slopes (H_{k+1}-H_k)/log 2 estimate dim mu.
Also reports the binned ambiguity H(Y_0 | [b_0]_{2^{-k}}), which must vanish at fine scales under strong separation.
Run: python3 -I box_entropy_check.py [N]
"""
import sys
import numpy as np

P = np.array([[7/10, 3/20, 3/20], [1/8, 29/40, 3/20], [3/20, 1/10, 3/4]])
E = np.array([[43/100, 21/50, 3/20], [7/50, 43/100, 43/100], [9/20, 3/25, 43/100]])
N = int(sys.argv[1]) if len(sys.argv) > 1 else 4_000_000
burn = 1000
rng = np.random.default_rng(2026)
M = [np.diag(E[:, y]) @ P.T for y in range(3)]
w, v = np.linalg.eig(P.T)
pi = np.real(v[:, np.argmin(np.abs(w - 1))]); pi = pi / pi.sum()
cP, cE = np.cumsum(P, axis=1), np.cumsum(E, axis=1)

# vectorised simulation in chunks
B = np.empty((N, 2)); Ys = np.empty(N, dtype=np.int8)
x = rng.choice(3, p=pi); b = pi.copy()
U = rng.random((N + burn, 2))
k = 0
for t in range(N + burn):
    x = min(int(np.searchsorted(cP[x], U[t, 0])), 2)
    y = min(int(np.searchsorted(cE[x], U[t, 1])), 2)
    b = M[y] @ b; b /= b.sum()
    if t >= burn:
        B[k] = b[1:]; Ys[k] = y; k += 1


def ent(labels):
    _, c = np.unique(labels, return_counts=True)
    p = c / c.sum()
    return -(p * np.log(p)).sum()


print(f"N = {N} samples (after burn-in {burn})")
Hprev = None
for kk in range(3, 13):
    s = 2 ** kk
    cells = (np.floor(B[:, 0] * s).astype(np.int64) * (s + 1) + np.floor(B[:, 1] * s).astype(np.int64))
    H = ent(cells)
    joint = cells * 3 + Ys
    amb = ent(joint) - H        # H(Y_0 | cell of b_0)
    if Hprev is not None:
        print(f"k={kk-1}->{kk}: H = {Hprev:7.3f} -> {H:7.3f}, slope = {(H - Hprev)/np.log(2):.3f};"
              f"  binned ambiguity H(Y0|[b0]) = {amb:.4f}")
    Hprev = H
