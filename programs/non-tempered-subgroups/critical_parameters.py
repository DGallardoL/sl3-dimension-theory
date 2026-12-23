"""tau_0 and tau_crit for the triangle groups (5,5,5) and (9,9,9): zeros of the discriminant of the characteristic
polynomial of the product of the three reflections, as in Section 7 of the paper."""
import mpmath as mp
mp.mp.dps=25
for p in (5,9):
    q=(p-1)//2; c=2*mp.cos(q*mp.pi/p)
    S=(8-6*c**2)/c**3; t0=(S+mp.sqrt(S*S-4))/2
    def disc(T):
        tr=-3+3*c**2+c**3*T; ti=-3+3*c**2+c**3/T
        # charpoly x^3 - tr x^2 + (ti*det) x - det, det=-1
        a=-tr;b=-ti;d=mp.mpf(1); return a*a*b*b-4*b**3-4*a**3*d-27*d*d+18*a*b*d
    z=[];T=mp.mpf(1)+mp.mpf('0.001');st=t0/4000;pr=disc(T)
    while T<3*t0:
        T2=T+st;d=disc(T2)
        if d*pr<0: z.append(mp.findroot(disc,(T,T2),solver='anderson'))
        pr=d;T=T2
    print(p,"c",mp.nstr(c,10),"tau0",mp.nstr(t0,14),"disc zeros",[mp.nstr(x,14) for x in z])
