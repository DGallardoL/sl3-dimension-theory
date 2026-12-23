# Direct estimate of delta_rho for the (3,3,5) family (last row of Table 1). It uses only the matrices of the group.
#   gcc -O2 -o count count.c -lm
#   ./count 16.5 0.6 3 3 5 1 1 2 count165.bin 8 5.037559141802 5.423858437874 5.230708789838 4.998929212194 \
#           4.940984317783 4.844409493765 4.747834669747 4.651259845729
#   python3 count_analysis.py count165.bin 16.5
# Arguments of count: radius, margin of the search, orders m12 m23 m13, q12 q23 q13, output file, number of parameters, parameters.
# The first parameter must be tau_0. First block of numbers: corrected with the sums for tau_0, which grow like exp((1-s)n).
# Second block (raw): without this correction; for tau_0 it must be close to 1.
import numpy as np, sys
f=open(sys.argv[1],'rb'); R=float(sys.argv[2]); hd=np.fromfile(f,'f8',4); NS,nt,NB=map(int,hd[:3]); hb=hd[3]
tau=np.fromfile(f,'f8',nt); H=np.fromfile(f,'f8',NS*nt*NB).reshape(NS,nt,NB); r=(np.arange(NB)+.5)*hb
Z=lambda q,s,n: (H[2*n:2*n+2,q]*np.exp(-s*r)).sum()      # sum of exp(-s rho(kappa)) over n<=d<n+1
def root(F,lo=.6,hi=1.6):
    for _ in range(60):
        m=(lo+hi)/2
        if F(m)>0: lo=m
        else: hi=m
    return lo
W=[w for w in ((6,10),(8,12),(10,14),(6,11),(8,13),(10,15)) if w[1]+1<=R]   # complete shells only
print('elements',int(H[:,0].sum()),' windows',W)
for q in range(nt):
    G=lambda q,s,a,b: np.log(Z(q,s,b)/Z(q,s,a))/(b-a)
    out=[root(lambda s:G(q,s,a,b)-G(0,s,a,b)+1-s) for a,b in W]; raw=[root(lambda s:G(q,s,a,b)) for a,b in W]
    print('tau %.4f  delta_rho'%tau[q],' '.join('%.4f'%x for x in out),' spread %.4f   raw'%(max(out)-min(out)),' '.join('%.4f'%x for x in raw))
