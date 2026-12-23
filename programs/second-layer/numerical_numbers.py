"""NUMERICAL (Monte Carlo) companions for a cyclic 3-state HMM:
  - Lyapunov exponents chi1, chi2 of the symmetrized walk (batched QR, 2-sigma error bars);
  - Kaplan-Yorke value KY(h) from the MC exponents;
  - box-entropy dimension estimate of the Blackwell measure mu (i.i.d. samples from the HMM filter);
  - binned Jurgens-Crutchfield ambiguity H(Y_0 | b_0) at resolutions 2^-k (if it tends to 0, consistent with dim = KY(h)).
Usage: python3 -I numerical_numbers.py p0 p+ p- q0 q1 q2 h_estimate"""
import sys, numpy as np, time

def model(p0, pp, pm, q):
    P = np.zeros((3, 3)); E = np.zeros((3, 3))
    for x in range(3):
        P[x, x] = p0; P[x, (x+1) % 3] = pp; P[x, (x-1) % 3] = pm
        for k in range(3): E[x, (x+k) % 3] = q[k]
    M = [np.diag(E[:, y]) @ P.T for y in range(3)]
    return P, E, M

def lyap_batched(P, E, M, B=4000, T=3000, burn=200, seed=1):
    rng = np.random.default_rng(seed)
    G = np.roll(np.eye(3), 1, axis=0); Gp = np.array([np.linalg.matrix_power(G, k) for k in range(3)])
    atoms = np.array([M[y] @ Gp[x] for x in range(3) for y in range(3)])
    w = np.array([P[x, 0] * E[0, y] for x in range(3) for y in range(3)])
    Q = np.tile(np.eye(3), (B, 1, 1)); S = np.zeros((B, 3))
    for t in range(T):
        idx = rng.choice(9, B, p=w)
        Z = np.einsum('bij,bjk->bik', atoms[idx], Q)
        Qn, Rn = np.linalg.qr(Z)
        d = np.diagonal(Rn, axis1=1, axis2=2); Q = Qn * np.sign(d)[:, None, :]
        if t >= burn: S += np.log(np.abs(d))
    lam = S / (T - burn)
    c1 = lam[:, 0] - lam[:, 1]; c2 = lam[:, 0] - lam[:, 2]
    return c1.mean(), 2 * c1.std() / np.sqrt(B), c2.mean(), 2 * c2.std() / np.sqrt(B), lam.mean(0)

def filter_samples(P, E, N=4_000_000, T=120, seed=3):
    rng = np.random.default_rng(seed); cP = np.cumsum(P, 1); cE = np.cumsum(E, 1)
    X = rng.integers(0, 3, N); b = np.full((N, 3), 1/3)
    for _ in range(T):
        X = (rng.random(N)[:, None] > cP[X]).sum(1)
        Y = (rng.random(N)[:, None] > cE[X]).sum(1)
        b = (b @ P) * E[:, Y].T; b /= b.sum(1, keepdims=True)
    return b, Y

def cells(b, k):
    x = b[:, 1] + 0.5 * b[:, 2]; y = b[:, 2] * np.sqrt(3) / 2; n = 2**k
    return np.minimum((x * n).astype(np.int64), n - 1) * n + np.minimum((y * n).astype(np.int64), n - 1)

def main(argv):
    v = [eval(s) for s in argv[:6]]; h = float(argv[6])
    P, E, M = model(v[0], v[1], v[2], tuple(v[3:6]))
    out = []
    def pr(s): print(s, flush=True); out.append(s)
    pr(f"model P=({argv[0]},{argv[1]},{argv[2]}) q=({argv[3]},{argv[4]},{argv[5]}), h ~ {h}")
    t0 = time.time()
    c1, e1, c2, e2, lam = lyap_batched(P, E, M)
    pr(f"Lyapunov (4000 chains x 2800 steps, symmetrized walk): chi1 = {c1:.4f} +- {e1:.4f}, chi2 = {c2:.4f} +- {e2:.4f}, "
       f"chi1+chi2 = {c1+c2:.4f}; lambda = {np.round(lam, 4)}  ({time.time()-t0:.0f}s)")
    KY = h / c1 if h <= c1 else min(2.0, 1 + (h - c1) / c2)
    pr(f"KY(h) from MC exponents = {KY:.4f}")
    b, Y = filter_samples(P, E)
    pr("box-entropy dimension of mu: H_k = entropy of the 2^-k grid law (nats); local slopes dH/d(k log 2):")
    prev = None
    for k in range(3, 12):
        _, c = np.unique(cells(b, k), return_counts=True); p = c / c.sum(); Hk = -(p * np.log(p)).sum()
        if prev is not None: pr(f"   k={k-1}->{k}: H={prev:7.3f}->{Hk:7.3f}  slope={(Hk - prev) / np.log(2):.3f}")
        prev = Hk
    pr("binned ambiguity H(Y_0 | b_0 in 2^-k cell)  [-> H(Y_0|b_0) as k grows, if sampling suffices]:")
    for k in range(2, 13):
        cell = cells(b, k)
        _, inv, cnt = np.unique(cell, return_inverse=True, return_counts=True)
        joint = np.bincount(inv * 3 + Y, minlength=3 * len(cnt)).reshape(-1, 3).astype(float)
        pj = joint / joint.sum(); pc = cnt / cnt.sum()
        Hj = -(pj[pj > 0] * np.log(pj[pj > 0])).sum(); Hc = -(pc * np.log(pc)).sum()
        pr(f"   k={k:2d}: {Hj - Hc:.4f}   ({len(cnt)} cells, {cnt.sum()/len(cnt):.1f} pts/cell)")
    return out

if __name__ == "__main__":
    main(sys.argv[1:])
