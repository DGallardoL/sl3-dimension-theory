# The closed form 0.24837... of Section 7 of the paper, in exact arithmetic: cup product in the field Q(s5, r),
# s5 = sqrt(5), r^2 = 10 + 6 s5, with rational coefficients. (second_variation.py does the same with 40 digits.)
from fractions import Fraction as Fr
class K:   # (a + b s5) + (c + d s5) r
    __slots__=("v",)
    def __init__(s,*v): s.v=tuple(Fr(x) for x in v)+(Fr(0),)*(4-len(v))
    def __add__(s,o): o=o if isinstance(o,K) else K(o); return K(*[x+y for x,y in zip(s.v,o.v)])
    __radd__=__add__
    def __neg__(s): return K(*[-x for x in s.v])
    def __sub__(s,o): return s+(-(o if isinstance(o,K) else K(o)))
    def __rsub__(s,o): return (-s)+o
    def __mul__(s,o):
        o=o if isinstance(o,K) else K(o); m=lambda p,q:(p[0]*q[0]+5*p[1]*q[1],p[0]*q[1]+p[1]*q[0])
        A,B,C,D=s.v[:2],s.v[2:],o.v[:2],o.v[2:]; ac,bd,ad,bc=m(A,C),m(B,D),m(A,D),m(B,C); e=m(bd,(Fr(10),Fr(6)))
        return K(ac[0]+e[0],ac[1]+e[1],ad[0]+bc[0],ad[1]+bc[1])
    __rmul__=__mul__
    def inv(s): # via conjugation r -> -r, then s5 -> -s5
        c=K(s.v[0],s.v[1],-s.v[2],-s.v[3]); n=s*c; assert n.v[2]==n.v[3]==0
        d=n.v[0]**2-5*n.v[1]**2; return c*K(n.v[0]/d,-n.v[1]/d)
    def __truediv__(s,o): return s*(o if isinstance(o,K) else K(o)).inv()
    def __eq__(s,o): return s.v==(o if isinstance(o,K) else K(o)).v
    def fl(s): q=5**.5; r=(10+6*q)**.5; a,b,c,d=map(float,s.v); return a+b*q+(c+d*q)*r
mm=lambda A,B:[[sum((A[i][k]*B[k][j] for k in range(len(B))),K(0)) for j in range(len(B[0]))] for i in range(len(A))]
add=lambda A,B:[[x+y for x,y in zip(p,q)] for p,q in zip(A,B)]
c=K(Fr(-1,2),Fr(1,2)); t=K(Fr(3,2),Fr(1,2),Fr(1,2)); ti=K(Fr(3,2),Fr(1,2),Fr(-1,2)); assert t*ti==1 and c*c==1-c
N=[[K(2),K(-1),-c*ti],[K(-1),K(2),K(-1)],[-c*t,K(-1),K(2)]]; dN=[[K(0),K(0),c*ti*ti],[K(0)]*3,[-c,K(0),K(0)]]
S=[[[(K(-1) if a==b else K(0))+(N[i][b] if a==i else K(0)) for b in range(3)] for a in range(3)] for i in range(3)]
dS=[[[dN[i][b] if a==i else K(0) for b in range(3)] for a in range(3)] for i in range(3)]
v=[N[0][1]*N[1][2]-N[0][2]*N[1][1],N[0][2]*N[1][0]-N[0][0]*N[1][2],N[0][0]*N[1][1]-N[0][1]*N[1][0]]
assert all(sum((N[i][j]*v[j] for j in range(3)),K(0))==0 for i in range(3)); print("N(tau0) v = 0 exactly")
B=[[K(1),K(0),v[0]],[K(0),K(1),v[1]],[K(0),K(0),v[2]]]; w=v[2].inv(); Bi=[[K(1),K(0),-v[0]*w],[K(0),K(1),-v[1]*w],[K(0),K(0),w]]
s=[mm(Bi,mm(x,B)) for x in S]; ds=[mm(Bi,mm(x,B)) for x in dS]
inv2=lambda m:(lambda d:[[m[1][1]*d,-m[0][1]*d],[-m[1][0]*d,m[0][0]*d]])((m[0][0]*m[1][1]-m[0][1]*m[1][0]).inv())
def word(i,k):
    g=mm(s[i],s[k]); dg=add(mm(ds[i],s[k]),mm(s[i],ds[k])); j=[r_[:2] for r_ in g[:2]]
    assert g[0][2]==0 and g[1][2]==0 and g[2][2]==1 and j[0][0]*j[1][1]-j[0][1]*j[1][0]==1
    l=mm([g[2][:2]],inv2(j))[0]; return j,[[dg[0][2]],[dg[1][2]]],[[-l[1]*-1*-1],[l[0]]] if False else [[l[1]*0+l[1]*1],[-l[0]]]
# z2 J0^{-1} with J0=[[0,1],[-1,0]], J0^{-1}=[[0,-1],[1,0]]: (l0,l1)J0^{-1}=(l1,-l0)
g1,g3,g13=word(1,0),word(1,2),word(0,2); I=[[K(1),K(0)],[K(0),K(1)]]; neg=lambda A:[[-x for x in r_] for r_ in A]
def q(k):
    fix=lambda W:mm(inv2(add(I,neg(W[0]))),W[k]); FA,FB,FC=fix(g1),fix(g3),fix(g13)
    assert add(mm(g1[0],FC),g1[k])==add(mm(g3[0],FC),g3[k])
    J=[[K(0),K(1)],[K(-1),K(0)]]; tr=lambda z:[[z[0][0],z[1][0]]]
    f=lambda W,d:mm(mm(tr(W[k]),J),mm(W[0],d))[0][0]
    return f(g1,add(FC,neg(FA)))+f(g3,add(FB,neg(FC)))
Q=q(1)*q(2); T=K(8,Fr(8,3),Fr(-8,9),Fr(-8,9))    # (72+24 s5-8 r-8 s5 r)/9
print("q1 q2 =",Q.v,"=",Q.fl()); print("equal to (72+24 s5-8(1+s5) r)/9 exactly:",Q==T)
import math; print("2||f+|| ||h+|| = sqrt(q1 q2)/(4 pi/15) =",math.sqrt(Q.fl())*15/(4*math.pi))
# (15/4pi)^2 * T == (5/2pi)^2 * (18+6 s5-2(1+s5) r):  225/16*T == 25/4*(...)
print("closed form identical:",T*Fr(225,16)==K(18,6,-2,-2)*Fr(25,4))
