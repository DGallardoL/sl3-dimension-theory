"""Exact checks for the example of Theorem 29.4 (the paper proves all of them by hand).
P = (1/18)[[15,1,2],[1,15,2],[1,1,16]],  e = (1/50)[[46,2,2],[45,2,3],[44,3,3]],  T = {b_0<=b_1<=b_2/2, b_0>=1/10}."""
import itertools
from fractions import Fraction as Fr
from mpmath import mp, iv
iv.dps = 30
P = [[15, 1, 2], [1, 15, 2], [1, 1, 16]]; E = [[46, 2, 2], [45, 2, 3], [44, 3, 3]]
M = [[[E[x][y] * P[z][x] for z in range(3)] for x in range(3)] for y in range(3)]          # integer multiples of M_y
app = lambda A, v: [sum(a * b for a, b in zip(r, v)) for r in A]
mul = lambda A, B: [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
det = lambda A: (A[0][0]*(A[1][1]*A[2][2]-A[1][2]*A[2][1]) - A[0][1]*(A[1][0]*A[2][2]-A[1][2]*A[2][0]) + A[0][2]*(A[1][0]*A[2][1]-A[1][1]*A[2][0]))
nrm = lambda v: [Fr(x, sum(v)) for x in v] if isinstance(v[0], int) else [x / sum(v) for x in v]
print('rows sum:', all(sum(r) == 18 for r in P), all(sum(r) == 50 for r in E), ' det P =', Fr(det(P), 18 ** 3))
pi = [Fr(1, 4), Fr(1, 4), Fr(1, 2)]; print('pi stationary:', all(sum(pi[x] * P[x][z] for x in range(3)) == 18 * pi[z] for z in range(3)))

# (H3): no m != 0 with m0+m1+m2=0 and prod_x e_x(y)^{m_x} independent of y.  Exponents of 2,3,5,11,23 in the ratios e_x(y)/e_x(1):
def fac(q):
    q = Fr(q); return [next(k for k in range(60) if q.numerator % p ** (k + 1)) - next(k for k in range(60) if q.denominator % p ** (k + 1)) for p in (2, 3, 5, 11, 23)]
rel = [m for m in itertools.product(range(-6, 7), repeat=3) if any(m) and sum(m) == 0 and
       all(sum(m[x] * fac(Fr(E[x][y], E[x][1]))[j] for x in range(3)) == 0 for y in (0, 2) for j in range(5))]
A = [[fac(Fr(E[x][y], E[x][1]))[j] for x in range(3)] for y in (0, 2) for j in range(5)] + [[1, 1, 1]]
print('(H3) integer relations: none in a box:', not rel, '; exponent matrix with (1,1,1) has rank 3:', any(det([A[i], A[j], A[k]]) for i, j, k in itertools.combinations(range(len(A)), 3)))

# (H4): 7-adic argument, plus brute force up to length 7
u = [1, 1, 2]; assert all((P[i][j] - u[j]) % 7 == 0 for i in range(3) for j in range(3))
v = [[u[x] * E[x][y] % 7 for x in range(3)] for y in range(3)]
prop = lambda a, b: all((a[i] * b[j] - a[j] * b[i]) % 7 == 0 for i in range(3) for j in range(3))
print('(H4) v_y mod 7:', v, ' sums:', [sum(w) % 7 for w in v], ' pairwise non-proportional:', not any(prop(v[a], v[b]) for a in range(3) for b in range(a)))
seen = {}; cur = [[[1, 0, 0], [0, 1, 0], [0, 0, 1]]]; tot = 0
for n in range(8):
    for B in cur: seen[tuple(Fr(x, B[0][0]) for r in B for x in r)] = 1; tot += 1
    cur = [mul(m, B) for B in cur for m in M] if n < 7 else []
print('     words of length <= 7:', tot, ' distinct projective maps:', len(seen))

# regime 4h < K < 5h with H(Y_0|X_0) <= h <= H(Y_0)
ivf = lambda q: iv.mpf(q.numerator) / q.denominator
H = lambda ps: sum(-ivf(p) * iv.log(ivf(p)) for p in ps)
py = [sum(pi[x] * Fr(E[x][y], 50) for x in range(3)) for y in range(3)]; up = H(py); lo = sum(ivf(pi[x]) * H([Fr(e, 50) for e in E[x]]) for x in range(3))
K = -iv.log(ivf(Fr(49, 81))) - sum(ivf(py[y]) * iv.log(ivf(Fr(E[0][y] * E[1][y] * E[2][y], 125000))) for y in range(3))
print('P(Y_0=y) =', py, '\n     H(Y_0|X_0) =', lo, '\n     H(Y_0) =', up, '\n     K =', K); print('     4H(Y_0) < K < 5H(Y_0|X_0):', 4 * up.b < K.a and K.b < 5 * lo.a)
c = iv.log(iv.mpf(8) / 7); print('     KY(h) between', (2 * lo / (K - 3 * lo)).a, 'and', (1 + (up - c) / (K - 3 * up - c)).b)

# the triangle T is covered by its images: exact polygon subtraction, and the three inequalities used in the text
def clip(poly, a):
    val = [a[0] * p[0] + a[1] * p[1] + a[2] for p in poly]; out = []
    for i, p in enumerate(poly):
        q, vp, vq = poly[(i + 1) % len(poly)], val[i], val[(i + 1) % len(poly)]
        if vp >= 0: out.append(p)
        if vp * vq < 0: s = vp / (vp - vq); out.append((p[0] + s * (q[0] - p[0]), p[1] + s * (q[1] - p[1])))
    return out
area = lambda poly: sum(poly[i][0] * poly[(i + 1) % len(poly)][1] - poly[(i + 1) % len(poly)][0] * poly[i][1] for i in range(len(poly))) if len(poly) > 2 else 0
def halfplanes(poly):
    poly = poly if area(poly) > 0 else poly[::-1]
    return [(p[1] - q[1], q[0] - p[0], -((p[1] - q[1]) * p[0] + (q[0] - p[0]) * p[1])) for p, q in zip(poly, poly[1:] + poly[:1])]
T = [[1, 1, 2], [1, 1, 8], [1, 3, 6]]; two = lambda w: tuple(nrm(w)[:2]); im = [[two(app(m, t)) for t in T] for m in M]; rem = [[two(t) for t in T]]
for Q in im:
    new = []
    for R in rem:
        for a in halfplanes(Q):
            o = clip(R, tuple(-x for x in a))
            if area(o) != 0: new.append(o)
            R = clip(R, a)
            if area(R) == 0: break
    rem = new
print('T minus the union of F_y(T): pieces of positive area:', len(rem))
c = [40, 61, 184]; p = two(c)
print('(40,61,184)/285 interior to F_0(T), F_1(T), F_2(T):', [all(a[0] * p[0] + a[1] * p[1] + a[2] > 0 for a in halfplanes(Q)) for Q in im])
print('images of the vertices:', [[tuple(str(x) for x in nrm(app(m, t))) for t in T] for m in M])
