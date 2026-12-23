# Section 23.5, two-state example x=1/4, alpha=1/2: entropy of Y_0 given the cell that contains b_0, in bits.
# Usage: python3 two_state_histogram.py F ITERATIONS
# Fine grid with 2^F cells in t=b(0)-b(1); the image of each cell is an interval, split exactly between the (at most 3) cells it meets.
import sys
import numpy as np
F = int(sys.argv[1])
IT = int(sys.argv[2])
N = 1 << F
edge = np.linspace(-1, 1, N+1)
mid = (edge[:-1]+edge[1:])/2
phi = {'0': lambda t: (2+3*t)/(6+t), '1': lambda t: -(2-3*t)/(6-t), '*': lambda t: t/2}
# P(Y=0|t): b=((1+t)/2,(1-t)/2), Pb=((1+t/2)/2,(1-t/2)/2); weights (1/2,1/4),(1/4,1/2),(1/4,1/4)
prob = {'0': (3+mid/2)/8, '1': (3-mid/2)/8, '*': np.full(N, .25)}
del mid
idx, frac = {}, {}
for y, f in phi.items():
    lo = (f(edge[:-1])+1)/2*N
    hi = (f(edge[1:])+1)/2*N
    i = np.minimum(lo.astype(np.int64), N-1)
    L = hi-lo
    # image length is below one cell (all maps contract), so it meets at most two cells
    assert L.max() <= 1+1e-9
    over = np.clip(hi-(i+1), 0, None)/L
    idx[y] = i.astype(np.int32)
    frac[y] = over.astype(np.float32)
    del lo, hi, L, over
del edge


def push(mu, y):
    w = mu*prob[y]
    a = np.bincount(idx[y], w*(1-frac[y]), N+1)
    a[1:] += np.bincount(idx[y], w*frac[y], N)
    return a[:N]


mu = np.full(N, 1/N)
for _ in range(IT):
    mu = sum(push(mu, y) for y in phi)
J = [push(mu, y) for y in phi]
for k in range(10, F+1, 2):
    m = np.array([j.reshape(-1, N >> k).sum(1) for j in J])
    t = m.sum(0)
    with np.errstate(divide='ignore', invalid='ignore'):
        h = -np.where(m > 0, m*np.log2(m/t), 0).sum()
    print('grid 2^%d, cells 2^%d: H(Y0|cell) = %.5f' % (F, k, h), flush=True)
