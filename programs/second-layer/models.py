"""The models of Remark C.23.  P[x][z] = transition x -> z, E[x][y] = P(Y=y | X=x)."""
import math
import numpy as np

def _m(P, D, E, N):
    P, E = np.array(P, float) / D, np.array(E, float) / N
    assert np.allclose(P.sum(1), 1) and np.allclose(E.sum(1), 1) and P.min() > 0 and E.min() > 0
    return P, E

MODELS = {
    # explicit example: attractor with non-empty interior, 4h < K, free semigroup (7-adic ping-pong)
    'interior': _m([[15, 1, 2], [1, 15, 2], [1, 1, 16]], 18, [[46, 2, 2], [45, 2, 3], [44, 3, 3]], 50),
    # the same chain, less biased observations: h > chi1 + chi2, so H(Y_0|b_0) = h - chi1 - chi2 = 4h - K > 0 is predicted
    'super': _m([[15, 1, 2], [1, 15, 2], [1, 1, 16]], 18, [[42, 4, 4], [41, 4, 5], [40, 5, 5]], 50),
    # a generic asymmetric model with well separated exponents, chi1 < h < chi1 + chi2 and strong overlaps
    'generic': _m([[16, 3, 1], [2, 15, 3], [2, 3, 15]], 20, [[6, 9, 5], [10, 6, 4], [1, 12, 7]], 20),
}

def stationary(P):
    w, v = np.linalg.eig(P.T); pi = np.real(v[:, np.argmax(np.real(w))]); return pi / pi.sum()

def exponents(P, E, rng, n=6000, reps=400, burn=100):
    """Lyapunov exponents of M_{Y_n}...M_{Y_1}, M_y = D_y P^T (QR method on independent copies); mean and std error"""
    S, m = E.shape; pi = stationary(P); X = rng.choice(S, size=reps, p=pi); cP, cE = P.cumsum(1), E.cumsum(1)
    M = np.stack([np.diag(E[:, y]) @ P.T for y in range(m)]); Q = np.tile(np.eye(3), (reps, 1, 1)); L = np.zeros((reps, 3))
    for t in range(n + burn):
        X = np.minimum((rng.random(reps)[:, None] > cP[X]).sum(1), S - 1)
        Y = np.minimum((rng.random(reps)[:, None] > cE[X]).sum(1), m - 1)
        Q, R = np.linalg.qr(M[Y] @ Q)
        if t >= burn: L += np.log(np.abs(np.einsum('nii->ni', R)))
    L /= n; return L.mean(0), L.std(0) / math.sqrt(reps)
