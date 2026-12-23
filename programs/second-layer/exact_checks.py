"""Exact checks of statements that the paper proves by hand (Sections 23, 28 and 29).
Rational or algebraic arithmetic, except for the line with decimal values."""
from fractions import Fraction as F
from itertools import product
import sympy as sp

# ---------- (1) Proposition 23.11: the relation modulo the quartic
r = sp.symbols('r')
quart = sp.Poly(8*r**4 - 23*r**3 - 51*r**2 - 23*r + 8, r)
a = sp.Rational(16, 81)*r**3 - sp.Rational(2, 3)*r**2 - sp.Rational(25, 27)*r + sp.Rational(5, 81)
p = [1 - 2*a, a, a]
q = [r, 1, 1]                      # up to the scalar 1/(r+2), which cancels (both words have length 5)
P = sp.Matrix(3, 3, lambda i, j: p[(j - i) % 3])
M = [sp.diag(*[q[(y - x) % 3] for x in range(3)]) * P.T for y in range(3)]


def red(A):
    return A.applyfunc(lambda z: sp.rem(sp.expand(z), quart.as_expr(), r))


def mul(*L):
    R = L[0]
    for B in L[1:]:
        R = red(R * B)
    return R


D = red(mul(M[1], M[2], M[2], M[2], M[1]) - mul(M[2], M[1], M[1], M[1], M[2]))
print('M1 M2^3 M1 - M2 M1^3 M2 = 0 mod quartic:', D == sp.zeros(3, 3))
print('quartic irreducible over Q:', quart.is_irreducible)
rho = max(sp.Poly(quart, r).nroots(n=40), key=lambda z: sp.re(z))
av = a.subs(r, rho)
K = -sp.log(rho/(rho + 2)**3 * (1 - 3*av)**2)
print('rho', sp.N(rho, 12), 'a', sp.N(av, 12), 'K', sp.N(K, 12), '4 log 3', sp.N(4*sp.log(3), 12))

# ---------- (2) two-state example of Section 23.5, x=1/4, alpha=1/2: histories of equal length n give different beliefs
ph0 = lambda t: (2 + 3*t)/(6 + t)
maps = {'0': ph0, '1': lambda t: -ph0(-t), '*': lambda t: t/2}
S = {(): F(0)}
ok = True
for n in range(1, 10):
    S = {w + (y,): f(t) for w, t in S.items() for y, f in maps.items()}
    ok &= len(set(S.values())) == len(S) == 3**n
print('two-state example: all 3^n beliefs different for n<=9:', ok)


def cls(t):
    if t == 0:
        return 'zero'
    if t.denominator % 2 == 0:
        return '*'
    if t.numerator % 2 == 0:
        return 'even'
    return '0' if (t.numerator*pow(t.denominator, -1, 4)) % 4 == 3 else '1'


print('   class of the belief = last letter (or zero for *^n):',
      all(cls(t) == ('zero' if set(w) == {'*'} else w[-1]) for w, t in S.items()))
# the start 0 is a fixed point of phi_*
print('   phi_*(0)=0:', maps['*'](F(0)) == 0, ' phi_0(0)=', ph0(F(0)), ' phi_1(0)=', maps['1'](F(0)))

# ---------- (3) Theorem 29.4: nine inequalities and determinant data
b = [F(40, 285), F(61, 285), F(184, 285)]
ineq = [45*b[0] < 46*b[1], 88*b[1] < 45*b[2], F(13, 46)*b[0] > F(2, 45)*b[1] + F(1, 22)*b[2],
        b[0] < b[1], 3*b[1] < b[2], 43*b[0] > 4 + 2*b[1], 3*b[0] < 2*b[1], 2*b[1] < b[2], 43*b[0] > 4]
print('Theorem 29.4, nine strict inequalities:', all(ineq), len(ineq))

# ---------- (4) Theorem 28.8: det P, stationary law, multiplicative independence data
P2 = sp.Matrix([[sp.Rational(7, 10), sp.Rational(3, 20), sp.Rational(3, 20)],
                [sp.Rational(1, 8), sp.Rational(29, 40), sp.Rational(3, 20)],
                [sp.Rational(3, 20), sp.Rational(1, 10), sp.Rational(3, 4)]])
pi = sp.Matrix([[sp.Rational(43, 136), sp.Rational(21, 68), sp.Rational(3, 8)]])
print('Theorem 28.8, det P', P2.det(), ' pi P = pi', pi*P2 == pi)
e = [[sp.Rational(43, 100), sp.Rational(21, 50), sp.Rational(3, 20)],
     [sp.Rational(7, 50), sp.Rational(43, 100), sp.Rational(43, 100)],
     [sp.Rational(9, 20), sp.Rational(3, 25), sp.Rational(43, 100)]]
print('   D0 D1^-1 =', [e[x][0]/e[x][1] for x in range(3)], ' rows sum', [sum(z) for z in e])

# ---------- (5) congruence certificates of Table 1 (primes 7, 11, 67, 37, 11) and of Corollary 23.7 (primes 17 and 2)


def val(z, l):
    z = F(z)
    n, d, v = z.numerator, z.denominator, 0
    while n % l == 0:
        n //= l
        v += 1
    while d % l == 0:
        d //= l
        v -= 1
    return v


def case_a(p, q, l):
    vp = [val(z, l) for z in p]
    vq = [val(z, l) for z in q]
    return len(set(vp)) == 1 and vq.count(min(vq)) == 1


def case_b(p, q, l):
    if min(val(z, l) for z in p + q) < 0:
        return False
    R = lambda z: F(z).numerator*pow(F(z).denominator, -1, l) % l
    return len({R(z) for z in p}) == 1 and R(p[0]) != 0 and len({R(z) for z in q}) > 1


tab = [((8, 1, 1), 10, (3, 1, 1), 5, 'b', 7), ((98, 1, 1), 100, (2, 99, 99), 200, 'a', 11), ((78, 11, 11), 100, (158, 21, 21), 200, 'b', 67),
       ((3, 1, 1), 5, (126, 37, 37), 200, 'a', 37), ((14, 3, 3), 20, (3, 1, 1), 5, 'b', 11)]
for pn, pd, qn, qd, c, l in tab:
    p = [F(z, pd) for z in pn]
    q = [F(z, qd) for z in qn]
    print('Table 1', pn, qn, 'case (%s) at %d:' % (c, l), (case_a if c == 'a' else case_b)(p, q, l), ' sums', sum(p), sum(q))
print('Corollary 23.7(a) at 17 (case a):', case_a([F(6, 8), F(1, 8), F(1, 8)], [F(17, 40), F(17, 40), F(6, 40)], 17))
print('Corollary 23.7(b) at 2 (case a):', case_a([F(7, 9), F(1, 9), F(1, 9)], [F(2, 5), F(2, 5), F(1, 5)], 2))
