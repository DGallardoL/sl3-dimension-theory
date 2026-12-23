# Remark A.35: numerical (non-rigorous) estimates of entropy rate h and Lyapunov gaps of the
# filter cocycle for cyclic N-state HMMs: P = (1-N a) I + a J, e_x(x)=1-eps, e_x(y)=eps/(N-1).
import numpy as np, sys
def run(N, a, eps, T=400000, seed=1):
    rng = np.random.default_rng(seed)
    P = (1 - N*a)*np.eye(N) + a*np.ones((N, N))
    E = np.full((N, N), eps/(N-1)); np.fill_diagonal(E, 1-eps)   # E[x,y] = e_x(y)
    M = [np.diag(E[:, y]) @ P.T for y in range(N)]
    x = rng.integers(N); b = np.full(N, 1.0/N)
    Q = np.eye(N); logs = np.zeros(N); hsum = 0.0
    for t in range(T):
        x = rng.choice(N, p=P[x]); y = rng.choice(N, p=E[x])
        pred = P.T @ b
        py = pred @ E[:, y]; hsum -= np.log(py)
        b = E[:, y]*pred; b /= b.sum()
        Q, R = np.linalg.qr(M[y] @ Q)
        logs += np.log(np.abs(np.diag(R)))
    lam = np.sort(logs/T)[::-1]
    h = hsum/T
    return h, lam
for (N, a, eps) in [(3, 1/12, 1/11), (4, 1/16, 1/12), (4, 1/20, 1/20), (5, 1/20, 1/15), (4, 0.08, 0.15)]:
    h, lam = run(N, a, eps, T=200000)
    chi1 = lam[0]-lam[1]
    detP = np.linalg.det((1-N*a)*np.eye(N)+a*np.ones((N,N)))
    print(f"N={N} a={a:.4f} eps={eps:.4f}: h={h:.4f}  lam1={lam[0]:.4f} (should be -h)  chi1={chi1:.4f}  h/chi1={h/chi1:.4f}  detP={detP:.4f}")
