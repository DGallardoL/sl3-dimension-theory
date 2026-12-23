# Last column of Table 1 and Example (2) of Section 22: Monte Carlo value of chi1 (600 chains, 15000 steps each) and KY(h).
import numpy as np
from math import log
rng = np.random.default_rng(11)


def run(p, q, C=600, n=15000, burn=200):
    P = np.array([[p[(j-i) % 3] for j in range(3)] for i in range(3)])
    T = np.array([P*np.array([q[(y-z) % 3] for z in range(3)]) for y in range(3)])
    Ms = [t.T for t in T]
    R = np.ones((1, 3))
    H = [(0, 0)]
    for _ in range(11):
        R = np.concatenate([R @ M for M in Ms])
        s = R.mean(1)
        H.append((-(R*np.log(R)).sum()/3, -(s*np.log(s)).sum()))
    h = (H[-1][0]-H[-2][0]+H[-1][1]-H[-2][1])/2
    K = -log(q[0]*q[1]*q[2]*np.linalg.det(P))
    cum = T.transpose(1, 0, 2).reshape(3, -1).cumsum(1)
    X = rng.integers(0, 3, C)
    b = np.full((C, 3), 1/3)
    v = np.tile([1., -1., .3], (C, 1))
    acc = np.zeros(C)
    TT = T.transpose(0, 2, 1)
    for t in range(n+burn):
        j = np.minimum((cum[X] < rng.random(C)[:, None]).sum(1), 8)
        y, X = j//3, j % 3
        A = TT[y]
        a = np.einsum('cij,cj->ci', A, b)
        W = np.einsum('cij,cj->ci', A, v)
        n0 = (b*b).sum(1)
        n1 = (a*a).sum(1)
        W -= ((a*W).sum(1)/n1)[:, None]*a
        nw = np.sqrt((W*W).sum(1))
        if t >= burn:
            acc += .5*np.log(n1/n0)-np.log(nw)
        b = a/a.sum(1)[:, None]
        v = W/nw[:, None]
    c = acc/n
    c1, se = c.mean(), c.std(ddof=1)/C**.5
    c2 = K-3*h-c1
    KY = h/c1 if h <= c1 else 1+(h-c1)/c2
    return h, K, c1, se, KY


for name, p, q, txt in [('Example 2', (.75, .125, .125), (.425, .425, .15), 1.762), ('JC(.6,.1)', (.8, .1, .1), (.6, .2, .2), 1.808), ('JC(.01,.01)', (.98, .01, .01), (.01, .495, .495), .709),
                        ('JC(.79,.11)', (.78, .11, .11), (.79, .105, .105), .839), ('JC(.63,.2)', (.6, .2, .2), (.63, .185, .185), .955), ('JC(.6,.15)', (.7, .15, .15), (.6, .2, .2), 1.350)]:
    h, K, c1, se, KY = run(p, q)
    print('%-12s h=%.5f K=%.4f chi1=%.4f(%.4f) KY=%.4f  paper %.3f' % (name, h, K, c1, se, KY, txt), flush=True)
