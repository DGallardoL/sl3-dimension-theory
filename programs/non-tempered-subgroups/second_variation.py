# |d beta/d tau| at tau_0 predicted by Theorem 1.2(ii), from the cup product only (no modular form):
#   int_O (dF^T J0) ^ dF = 2 Area(O) ||f||^2   for F with F(gx)=gF(x)+z(g);   |2 Im<f,h>| = 2||f|| ||h||  (h = i mu f)
from mpmath import mp, mpf, matrix, sqrt, pi, lu_solve, inverse, eye, findpoly, identify
mp.dps=40
s5=sqrt(5); c=(s5-1)/2; tau0=(3+s5+sqrt((3+s5)**2-4))/2
def gens(t):
    N=matrix([[2,-1,-c/t],[-1,2,-1],[-c*t,-1,2]]); out=[]
    for i in range(3):
        M=-eye(3)
        for j in range(3): M[i,j]+=N[i,j]
        out.append(M)
    return out,N
def dgens(t):
    dN=matrix([[0,0,c/t**2],[0,0,0],[-c,0,0]]); out=[]
    for i in range(3):
        M=matrix(3,3)
        for j in range(3): M[i,j]=dN[i,j]
        out.append(M)
    return out
S,N0=gens(tau0); dS=dgens(tau0)
# kernel of N0: cross product of two rows
r1=[N0[0,j] for j in range(3)]; r2=[N0[1,j] for j in range(3)]
v=[r1[1]*r2[2]-r1[2]*r2[1], r1[2]*r2[0]-r1[0]*r2[2], r1[0]*r2[1]-r1[1]*r2[0]]
def run(b1,b2):
    B=matrix(3,3)
    for i in range(3): B[i,0]=b1[i];B[i,1]=b2[i];B[i,2]=v[i]
    Bi=inverse(B); s=[Bi*x*B for x in S]; ds=[Bi*x*B for x in dS]
    J0=matrix([[0,1],[-1,0]]); I=eye(2)
    # the rotations g1 = s2 s1 (fixes P12) and g3 = s2 s3 (fixes P23), and s1 s3 (fixes P13)
    def word(i,k):
        g=s[i]*s[k]; dg=ds[i]*s[k]+s[i]*ds[k]
        j=matrix([[g[0,0],g[0,1]],[g[1,0],g[1,1]]]); u=matrix([dg[0,2],dg[1,2]]); l=matrix([[g[2,0],g[2,1]]])
        z1=u; w=l*inverse(j)*inverse(J0); z2=matrix([w[0],w[1]])   # both as cocycles with values in the column space
        return j,z1,z2
    g1=word(1,0); g3=word(1,2); g13=word(0,2)
    def q(k):
        fix=lambda w: lu_solve(I-w[0],w[k])
        FA,FB,FC=fix(g1),fix(g3),fix(g13)       # F at P12, P23, P13
        # boundary of D: P13 -> P12 -> s2 P13 -> P23 -> P13; side P12->s2P13 = g1(P12->P13), side s2P13->P23 = g3(P13->P23)
        t1=(w1:=g1[k]).T*J0*g1[0]*(FC-FA)
        t3=g3[k].T*J0*g3[0]*(FB-FC)
        return t1[0]+t3[0]
    # consistency: F(s2 P13) from both sides
    fx=lambda w,k: lu_solve(I-w[0],w[k])
    for k in (1,2):
        a=g1[0]*fx(g13,k)+g1[k]; b=g3[0]*fx(g13,k)+g3[k]; print("  consistency at s2 P13:",mp.nstr(mp.norm(a-b),5))
    area=4*pi/15; q1,q2=q(1),q(2)
    print("  int for z1, z2:",mp.nstr(q1,15),mp.nstr(q2,15),"  same sign:",q1*q2>0)
    pred=sqrt(q1*q2)/area; print("  2||f+|| ||h+|| =",mp.nstr(pred,20)); return q1*q2
p=run([1,0,0],[0,1,0]); run([mpf('0.3'),1,0],[2,mpf('-0.7'),mpf('0.4')])
mp.dps=30
print("q1*q2 =",mp.nstr(p,25)," (closed form: second_variation_exact.py)")
