"""Test of Proposition 23.2 and Remark 23.3 / condition (Z), for prime, composite, odd and even N, in exact arithmetic mod a prime.

For a semigroup S of invertible matrices with infinitely many projective classes:  Zariski closure contains SL_N  <=>  Ad(S) spans End(sl_N),
i.e. rank = (N^2-1)^2.  A rank computed mod p is a LOWER bound for the rank over Q, so "full" is a proof; a deficit that is stable when the number
of random words is doubled is strong evidence of non-density (it is a proof only together with an algebraic reason).
Usage: python3 adjoint_span.py"""
import random, time, math
import numpy as np
P = 2147483629            # prime < 2^31
assert all(P % k for k in range(2, 46341))

def rank_mod(A):
    A = A.copy() % P; r = 0; rows, cols = A.shape
    for c in range(cols):
        piv = np.nonzero(A[r:, c])[0]
        if len(piv) == 0: continue
        k = r + piv[0]
        if k != r: A[[r, k]] = A[[k, r]]
        A[r] = A[r] * pow(int(A[r, c]), P - 2, P) % P
        nz = np.nonzero(A[r+1:, c])[0] + r + 1
        if len(nz): A[nz] = (A[nz] - (A[nz, c][:, None] * A[r][None, :]) % P) % P
        r += 1
        if r == rows: break
    return r

def matmul(A, B):
    n = A.shape[0]; out = np.zeros((n, n), dtype=np.int64)
    for k in range(n): out = (out + A[:, k][:, None] * B[k][None, :] % P) % P
    return out
def inv(A):
    n = A.shape[0]; M = np.concatenate([A % P, np.eye(n, dtype=np.int64)], 1)
    for c in range(n):
        k = c + int(np.nonzero(M[c:, c])[0][0])
        if k != c: M[[c, k]] = M[[k, c]]
        M[c] = M[c] * pow(int(M[c, c]), P - 2, P) % P
        for r in range(n):
            if r != c: M[r] = (M[r] - M[r, c] * M[c] % P) % P
    return M[:, n:]

def gens(p, q):
    N = len(p); g = np.zeros((N, N), dtype=np.int64)
    for x in range(N): g[(x+1) % N, x] = 1
    PT = np.array([[p[(x-z) % N] for z in range(N)] for x in range(N)], dtype=np.int64)
    Ms = [np.array([[q[(y-x) % N] * PT[x, z] for z in range(N)] for x in range(N)], dtype=np.int64) % P for y in range(N)]
    out = []
    G = np.eye(N, dtype=np.int64)
    for d in range(N):
        out += [matmul(M, G) for M in Ms]; G = matmul(G, g)
    return out

def Ad_rank(p, q, factor=1.15, L=9, seed=1):
    N = len(p); rnd = random.Random(seed); Gs = gens(p, q); D = (N*N-1)**2
    # basis of sl_N: E_ij (i!=j), E_ii - E_NN ; coordinates of X in sl_N: off-diagonal entries and first N-1 diagonal entries
    off = [(i, j) for i in range(N) for j in range(N) if i != j]
    rows = []
    m = int(D*factor) + 10
    for _ in range(m):
        A = Gs[rnd.randrange(len(Gs))]
        for _ in range(rnd.randrange(1, L)): A = matmul(A, Gs[rnd.randrange(len(Gs))])
        B = inv(A); cols = []
        for (i, j) in off:                         # A E_ij B
            X = A[:, i][:, None] * B[j][None, :] % P
            cols.append([X[a, b] for (a, b) in off] + [X[a, a] for a in range(N-1)])
        for i in range(N-1):
            X = (A[:, i][:, None] * B[i][None, :] % P - A[:, N-1][:, None] * B[N-1][None, :] % P) % P
            cols.append([X[a, b] for (a, b) in off] + [X[a, a] for a in range(N-1)])
        rows.append(np.array(cols, dtype=np.int64).reshape(-1))
    return rank_mod(np.array(rows)), D

def Zfail(q):
    N = len(q); bad = []
    for d in range(1, N):
        if N % d: continue
        vals = [abs(sum(math.log(q[k]) * complex(math.cos(2*math.pi*j*k/N), math.sin(2*math.pi*j*k/N)) for k in range(N))) for j in range(1, N) if math.gcd(j, N) == d]
        if max(vals) < 1e-12: bad.append(d)
    return bad

tests = [
 ("N=2, q not uniform",                      [3, 1], [2, 5]),
 ("N=3, q not uniform",                      [3, 1, 2], [2, 2, 5]),
 ("N=3, Example 2",                          [6, 1, 1], [17, 17, 6]),
 ("N=4, (Z) holds",                          [5, 1, 2, 1], [2, 3, 7, 5]),
 ("N=4, (Z) holds, det P<0",                 [1, 5, 2, 4], [2, 3, 7, 5]),
 ("N=4, (Z) fails only at d=2 (q0q2=q1q3)",  [5, 1, 2, 1], [1, 2, 6, 3]),
 ("N=4, (Z) fails only at d=2, generic p",   [7, 2, 3, 11], [1, 2, 6, 3]),
 ("N=4, (Z) fails at d=1 (q0=q2,q1=q3)",     [5, 1, 2, 1], [2, 3, 2, 3]),
 ("N=5, q not uniform",                      [5, 1, 2, 1, 3], [2, 3, 3, 3, 3]),
]
if __name__ == "__main__":
    for name, p, q in tests:
        t = time.time(); r, D = Ad_rank(p, q)
        r2 = r if r == D else Ad_rank(p, q, factor=1.4, L=13, seed=7)[0]
        print(f"{name:44s} p={p} q={q}: (Z) fails at d in {Zfail(q)};  rank Ad = {r}{'' if r==r2 else '/'+str(r2)} of {D}  -> {'DENSE (proved)' if r==D else 'not full'}  [{time.time()-t:.1f}s]", flush=True)
