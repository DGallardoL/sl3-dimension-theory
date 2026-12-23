"""Remark C.23: measure of small balls for the Blackwell measure of an asymmetric three-state hidden Markov model with
overlapping pieces.  The models (1), (2), (3) of the remark are generic, interior, super.

mu = law of the filter b_0.  For every word w,  mu(B) = sum_w int_{F_w^{-1}B} |M_w b|_1 dmu(b).  For mu-random x we pull the
ball B(x,2^-n) back along all words that carry a non-negligible share of its mass, until the preimage has size about 2^-A,
and evaluate the preimage on a histogram of mu.  Output:
  D(n) = E[-log2 mu(B(x,2^-n))],  whose slope should tend to dim mu = min{2, KY(h)};
  G(n) = E[log2(mu(B)/mu_w(B))], mu_w(B) = share of the true past word of x.  The slope of D+G is the slope that mu would
         have without overlaps, so G stays bounded if H(Y_0|b_0)=0 and grows linearly otherwise (much less noisy than D);
  A(n) = E[H(Y_0 | b_0 in B(x,2^-n))] in nats, which should tend to H(Y_0|b_0) = max{0, h-chi1-chi2}.
usage: python3 small_balls.py MODEL [nx] [keep] [T]   (nx points x, at most keep words per point, T sample points per preimage)"""
import math, sys, time
import numpy as np
from models import MODELS, exponents, stationary

LF, A = 12, 6

def filter_samples(P, E, rng, par, iters, burn=100, thin=3):
    pi = stationary(P); b = np.tile(pi, (par, 1)); m = E.shape[1]
    for t in range(burn + iters * thin):
        a = b @ P; py = a @ E
        y = np.minimum((rng.random(par)[:, None] > py.cumsum(1)).sum(1), m - 1)
        b = a * E[:, y].T; b /= b.sum(1)[:, None]
        if t >= burn and (t - burn) % thin == 0:
            yield b, y

def pyramid(P, E, rng):
    first = np.concatenate([b for b, _ in filter_samples(P, E, rng, 100000, 5)])
    lo, hi = first[:, 1:].min(0), first[:, 1:].max(0); side = (hi - lo).max() * 1.04; lo = lo - 0.02 * side
    c = np.zeros(4 ** LF, dtype=np.int64)
    for b, _ in filter_samples(P, E, rng, 400000, 60):
        z = np.clip(((b[:, 1:] - lo) / side * 2 ** LF).astype(np.int64), 0, 2 ** LF - 1)
        c += np.bincount(z[:, 0] * 2 ** LF + z[:, 1], minlength=4 ** LF)
    pyr = {LF: c.reshape(2 ** LF, 2 ** LF) / c.sum()}
    for l in range(LF - 1, 2, -1):
        p = pyr[l + 1]; k = 2 ** l; pyr[l] = p.reshape(k, 2, k, 2).sum((1, 3))
    return pyr, lo, side

def dilate(M, r):
    out = M.copy()
    for a in range(-r, r + 1):
        for b in range(-r, r + 1):
            out |= np.roll(np.roll(M, a, 0), b, 1)
    return out

def balls(M, pyr, lo, side, X0, past, n, rng, alpha, T=48, keep=600, cut=math.log(1e5)):
    m, nx = len(M), len(X0); Mi = np.linalg.inv(M); Pm = np.array([[-1., -1.], [1., 0.], [0., 1.]])
    mask = dilate(pyr[A] > 0, 1); W = np.zeros((nx, m)); lost = np.zeros(nx); Wt = np.zeros(nx)
    tr = np.ones(nx, bool); depth = 0
    idx = np.arange(nx); first = -np.ones(nx, int); lw = np.zeros(nx); y = X0.copy(); J = np.tile(np.eye(2), (nx, 1, 1))
    while len(idx):
        new = []
        for i in range(m):
            Y = y @ Mi[i].T; s = Y.sum(1); yn = Y / s[:, None]
            c = np.floor((yn[:, 1:] - lo) / side * 2 ** A)
            ok = (s > 0) & (yn.min(1) > 0) & (c.min(1) >= 0) & (c.max(1) < 2 ** A)
            ok[ok] = mask[c[ok, 0].astype(int), c[ok, 1].astype(int)]
            if not ok.any(): continue
            B = Mi[i] @ Pm; ds = B.sum(0)
            D = (B[None, 1:, :] - yn[ok, 1:, None] * ds[None, None, :]) / s[ok, None, None]
            new.append((idx[ok], np.where(first[ok] < 0, i, first[ok]), lw[ok] - np.log(s[ok]), yn[ok], D @ J[ok], tr[ok] & (past[idx[ok], depth] == i)))
        if not new: break
        idx, first, lw, y, J, tr = (np.concatenate([a[j] for a in new]) for j in range(6)); depth += 1
        fro = (J ** 2).sum((1, 2)); det = np.abs(J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0])
        s1 = np.sqrt((fro + np.sqrt(np.maximum(fro ** 2 - 4 * det ** 2, 0))) / 2)
        stop = s1 * 2.0 ** -n >= 2.0 ** -A
        if stop.any():
            S1 = s1[stop] * 2.0 ** -n; S2 = det[stop] / s1[stop] * 2.0 ** -n; Js = J[stop]
            _, vec = np.linalg.eigh(Js @ Js.transpose(0, 2, 1)); u1, u2 = vec[:, :, 1], vec[:, :, 0]
            lev = np.clip(np.round(-np.log2(S2) + 1), 3, LF).astype(int); ctr = (y[stop, 1:] - lo) / side
            r = np.sqrt((rng.random((len(S1), T)) + np.arange(T)) / T); th = 2 * np.pi * rng.random((len(S1), T))
            pts = ctr[:, None] + (r * np.cos(th) * S1[:, None])[..., None] * u1[:, None] + (r * np.sin(th) * S2[:, None])[..., None] * u2[:, None]
            val = np.zeros(len(S1))
            for l in np.unique(lev):
                q = lev == l; z = np.floor(pts[q] * 2.0 ** l).astype(int); ins = (z.min(2) >= 0) & (z.max(2) < 2 ** l)
                z = np.clip(z, 0, 2 ** l - 1); val[q] = (pyr[l][z[..., 0], z[..., 1]] * ins).mean(1) * 4.0 ** l
            mass = np.exp(lw[stop]) * val * math.pi * S1 * S2
            np.add.at(W, (idx[stop], first[stop]), mass); np.add.at(Wt, idx[stop], mass * tr[stop])
            g = ~stop; idx, first, lw, y, J, s1, tr = idx[g], first[g], lw[g], y[g], J[g], s1[g], tr[g]
        if len(idx):                                    # prune words with a negligible share of the mass
            sc = lw + alpha * np.log(s1); mx = np.full(nx, -np.inf); np.maximum.at(mx, idx, sc)
            o = np.lexsort((-sc, idx)); rank = np.empty(len(o), int); st = np.searchsorted(idx[o], idx[o], 'left')
            rank[o] = np.arange(len(o)) - st
            g = tr | ((sc > mx[idx] - cut) & (rank < keep)); lost[np.unique(idx[(rank >= keep) & (sc > mx[idx] - cut)])] = 1
            idx, first, lw, y, J, tr = idx[g], first[g], lw[g], y[g], J[g], tr[g]
    return W, Wt, lost.mean()

if __name__ == '__main__':
    t0 = time.time(); name = sys.argv[1]; nx = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    P, E = MODELS[name]; rng = np.random.default_rng(11)
    lam, sd = exponents(P, E, rng); h = -lam[0]; c1, c2 = lam[0] - lam[1], lam[0] - lam[2]
    ky = 1 + (h - c1) / c2 if h > c1 else h / c1
    print(f'{name}: h={h:.4f} chi1={c1:.4f} chi2={c2:.4f} KY(h)={ky:.4f}  predicted dim={min(2, ky):.4f}, H(Y_0|b_0)={max(0, h-c1-c2):.4f}')
    M = np.stack([np.diag(E[:, y]) @ P.T for y in range(E.shape[1])]); pyr, lo, side = pyramid(P, E, rng)
    keep = int(sys.argv[3]) if len(sys.argv) > 3 else 600; T = int(sys.argv[4]) if len(sys.argv) > 4 else 48
    S = list(filter_samples(P, E, rng, nx, 260, thin=1)); X = S[-1][0]; past = np.stack([y for _, y in S[::-1]], 1); rows = []
    for n in (6, 9, 12, 15, 18, 21, 24):   # stops early if the time budget is used up
        if time.time() - t0 > 45: break
        W, Wt, lost = balls(M, pyr, lo, side, X, past, n, rng, min(2, ky), T=T, keep=keep); tot = W.sum(1); good = (tot > 0) & (Wt > 0)
        G = np.log2(tot[good] / Wt[good])
        p = W[good] / tot[good, None]; H = -(p * np.log(np.where(p > 0, p, 1))).sum(1); D = -np.log2(np.where(good, tot, 1))
        rows.append((n, D, good, G.mean()))
        s = ''
        if len(rows) > 1:
            g = rows[-2][2] & good; d = (D[g] - rows[-2][1][g]) / (n - rows[-2][0]); s = f'slope {d.mean():.3f} +- {d.std()/math.sqrt(g.sum()):.3f}'
        print(f'  n={n:2d} D={D[good].mean():7.3f} {s:24s} G={G.mean():.3f} +- {G.std()/math.sqrt(len(G)):.3f}  A(n)={H.mean():.4f} +- {H.std()/math.sqrt(len(H)):.4f} nats  capped={lost:.2f} empty={1-good.mean():.3f}  {time.time()-t0:.0f}s', flush=True)
    if len(rows) < 3: sys.exit('  time budget used up before three scales were done')
    g = rows[1][2] & rows[-1][2]; d = (rows[-1][1][g] - rows[1][1][g]) / (rows[-1][0] - rows[1][0])
    print(f'  slope of D from n={rows[1][0]} to n={rows[-1][0]}: {d.mean():.4f} +- {d.std()/math.sqrt(g.sum()):.4f} (predicted {min(2, ky):.4f});'
          f' slope of G: {(rows[-1][3]-rows[1][3])/(rows[-1][0]-rows[1][0]):.4f}')
