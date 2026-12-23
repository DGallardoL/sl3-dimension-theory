"""Two-sided bounds for the entropy rate h by enumeration of all words, in double precision: the cyclic models of
Sections 22 and 23, the example of Theorem 28.8 and the two-state family of Section 23.5."""
import numpy as np
from math import log, sqrt


def encl(Ms, pi, n):
    """H(Y_n|Y_1^{n-1},X_0) <= h <= H(Y_n|Y_1^{n-1}); M_y acts on columns; returns nats.
    The law of X_0 is pi (stationary) and P(Y_1..Y_n=w|X_0=x) = 1^T M_{w_n}..M_{w_1} e_x."""
    # rows 1^T M_{w_n}...M_{w_1}: build from the left by appending earlier letters
    R = np.ones((1, len(pi)))
    H = [(0.0, 0.0)]
    for _ in range(n):
        R = np.concatenate([R @ M for M in Ms])
        a = -(pi * (R * np.log(R))).sum()
        s = R @ pi
        b = -(s * np.log(s)).sum()
        H.append((a, b))
    return H[-1][0] - H[-2][0], H[-1][1] - H[-2][1]


def cyc(p, q):
    P = np.array([[p[(j - i) % 3] for j in range(3)] for i in range(3)], float)
    return P, [np.diag([q[(y - x) % 3] for x in range(3)]) @ P.T for y in range(3)]


u3 = np.ones(3)/3
print('--- cyclic models: h, K, 4h-K, regime')
for name, p, q in [('Example 1', (.7, .15, .15), (.4, .4, .2)), ('Example 2', (.75, .125, .125), (.425, .425, .15)), ('Example 3', (7/9, 1/9, 1/9), (.4, .4, .2)),
                   ('Prop. 23.11', (1-2*0.116098104069, 0.116098104069, 0.116098104069), (4.44378299797/6.44378299797, 1/6.44378299797, 1/6.44378299797)),
                   ('JC .6,.1', (.8, .1, .1), (.6, .2, .2)), ('JC .01,.01', (.98, .01, .01), (.01, .495, .495)), ('JC .79,.11', (.78, .11, .11), (.79, .105, .105)),
                   ('JC .63,.2', (.6, .2, .2), (.63, .185, .185)), ('JC .6,.15', (.7, .15, .15), (.6, .2, .2))]:
    P, Ms = cyc(p, q)
    lo, up = encl(Ms, u3, 11)
    K = -log(q[0]*q[1]*q[2]*np.linalg.det(P))
    print('%-11s h in [%.8f,%.8f] K=%.6f 4h-K in [%.6f,%.6f] 5h-K>0: %s  2h/(K-3h)=%.5f' % (name, lo, up, K, 4*lo-K, 4*up-K, 5*lo > K, 2*lo/(K-3*lo)))

print('--- Theorem 28.8 (asymmetric example)')
P = np.array([[.7, .15, .15], [.125, .725, .15], [.15, .1, .75]])
e = np.array([[.43, .42, .15], [.14, .43, .43], [.45, .12, .43]])
pi = np.array([43/136, 21/68, 3/8])
Ms = [np.diag(e[:, y]) @ P.T for y in range(3)]
lo, up = encl(Ms, pi, 9)
py = pi @ e
K = -sum(py[y]*log(abs(np.linalg.det(Ms[y]))) for y in range(3))
S_lo, S_up = K-3*up, K-3*lo
print('h in [%.7f,%.7f]  K=%.7f  S in [%.7f,%.7f]  2h/S>=%.5f' % (lo, up, K, S_lo, S_up, 2*lo/S_up))


def tau(A):
    m = np.inf
    for i in range(3):
        for j in range(3):
            if i != j:
                r = A[..., i, :]/A[..., j, :]
                m = np.minimum(m, r.min(-1)/r.max(-1))
    s = np.sqrt(m)
    return (1-s)/(1+s)


W = np.eye(3)[None]
for _ in range(8):
    W = np.concatenate([np.einsum('ij,wjk->wik', M, W) for M in Ms])
pr = (W.sum(1) @ pi)
c = -(pr*np.log(tau(W))).sum()/8
print('Birkhoff k=8: chi1 >= %.7f (mass %.10f);  dim <= %.5f' % (c, pr.sum(), 1+(up-c)/(S_lo-c)))

print('--- two-state family x=1/4: 3h-K2 in bits, and KY=h/chi1')


def two(al, x=.25, n=12):
    be = (1-al)/2
    P = np.array([[1-x, x], [x, 1-x]])
    Ms = [np.diag(d) @ P for d in ([al, be], [be, al], [be, be])]
    lo, up = encl(Ms, np.ones(2)/2, n)
    K2 = -log(abs(1-2*x))-(1-be)*log(al*be)-2*be*log(be)
    return lo, up, K2


def hull(al, c=.5):
    """convex hull [-T,T] of the support in t=b(0)-b(1), and overlap lengths of the images of the hull"""
    be = (1-al)/2
    s = (al-be)/(al+be)
    f = lambda t: (s+c*t)/(1+s*c*t)
    L, H = -1., 1.
    for _ in range(4000):
        v = [f(L), f(H), -f(-L), -f(-H), c*L, c*H]
        L, H = min(v), max(v)
    I0 = (f(L), f(H))
    I1 = (-I0[1], -I0[0])
    Is = (c*L, c*H)
    ov = lambda A, B: min(A[1], B[1])-max(A[0], B[0])
    return ov(I0, Is), ov(I0, I1)


for al in (.06, .067, .069, .07, .08, .085, .0855, .0856, .09, .2, .3, .32, .35, .4, .5, .6, .64, .6425, .643, .65, .7, .77, .775, .776, .78, .8):
    lo, up, K2 = two(al)
    o = hull(al)
    chi = (K2-2*up, K2-2*lo)
    print('alpha %.4f: 3h-K2 in [%+.6f,%+.6f]  h/chi1 in [%.5f,%.5f]  hull overlap (0,*) %+.5f (0,1) %+.5f' % (al, (3*lo-K2)/log(2), (3*up-K2)/log(2), lo/chi[1], up/chi[0], *o))


def zero(a, b, f):
    fa = f(a)
    for _ in range(45):
        m = (a+b)/2
        if (f(m) > 0) == (fa > 0):
            a = m
        else:
            b = m
    return (a+b)/2


g = lambda al: (lambda r: 3*(r[0]+r[1])/2-r[2])(two(al, n=10))
print('zeros of 3h-K2: %.6f %.6f' % (zero(.05, .2, g), zero(.5, .75, g)))
print('zeros of the hull overlap (0,*): %.6f %.6f' % (zero(.05, .2, lambda a: hull(a)[0]), zero(.5, .9, lambda a: hull(a)[0])))
print('zeros of the hull overlap (0,1): %.6f %.6f' % (zero(.02, .3, lambda a: hull(a)[1]), zero(.4, .9, lambda a: hull(a)[1])))
