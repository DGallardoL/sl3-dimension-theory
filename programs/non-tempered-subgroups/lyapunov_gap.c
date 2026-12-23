// First row of Table 1, and the values for the groups (5,5,5) and (9,9,9).
// Lyapunov gap beta(tau) = lambda1-lambda3 of the flat bundle over the geodesic flow, (p,q,r) triangle group.
// Independent geodesics, start vector uniform for the Liouville measure, estimator (E rho_{T2}-E rho_{T1})/(T2-T1).
//   gcc -O2 -o lyapunov_gap lyapunov_gap.c -lm
//   ./lyapunov_gap SEED N T1 T2 m12 m23 m13 q12 q23 q13 COUNT tau_1 ... tau_COUNT
// m12 m23 m13: orders of the products of the reflections; the entry c of the Cartan matrix is 2cos(pi q/m).
// tau_1 must be tau_0. The last column is 1/beta, corrected with the known value beta(tau_0) = 1.
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
static uint64_t s[4];
static inline uint64_t rotl(uint64_t x,int k){return (x<<k)|(x>>(64-k));}
static inline uint64_t nxt(void){uint64_t r=rotl(s[1]*5,7)*9,t=s[1]<<17;s[2]^=s[0];s[3]^=s[1];s[1]^=s[2];s[0]^=s[3];s[2]^=t;s[3]=rotl(s[3],45);return r;}
static inline double U(void){return ((nxt()>>11)+0.5)*(1.0/9007199254740992.0);}
static uint64_t sm(uint64_t *x){uint64_t z=(*x+=0x9e3779b97f4a7c15ULL);z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;z=(z^(z>>27))*0x94d049bb133111ebULL;return z^(z>>31);}
static double n[3][3];           // unit spacelike normals (x0;x1,x2), form -x0y0+x1y1+x2y2
static inline double B(const double*a,const double*b){return -a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
#define MT 24
static double NN[MT][3][3];
static void setup(double m12,double m23,double m13){
  double c12=-cos(M_PI/m12),c23=-cos(M_PI/m23),c13=-cos(M_PI/m13);
  n[0][0]=0;n[0][1]=1;n[0][2]=0;
  n[1][0]=0;n[1][1]=c12;n[1][2]=sqrt(1-c12*c12);
  double b=c13,cc=(c23-c12*b)/n[1][2],a=sqrt(b*b+cc*cc-1);
  n[2][0]=a;n[2][1]=b;n[2][2]=cc;
}
static double sv_log(const double M[3][3]){ // log operator norm by power iteration on M^T M (3x3), closed form eig
  double S[3][3];int i,j,k;
  double mx=0;for(i=0;i<3;i++)for(j=0;j<3;j++){double a=fabs(M[i][j]);if(a>mx)mx=a;}
  for(i=0;i<3;i++)for(j=0;j<3;j++){double t=0;for(k=0;k<3;k++)t+=(M[k][i]/mx)*(M[k][j]/mx);S[i][j]=t;}
  double q=(S[0][0]+S[1][1]+S[2][2])/3,p1=S[0][1]*S[0][1]+S[0][2]*S[0][2]+S[1][2]*S[1][2];
  double p2=(S[0][0]-q)*(S[0][0]-q)+(S[1][1]-q)*(S[1][1]-q)+(S[2][2]-q)*(S[2][2]-q)+2*p1,p=sqrt(p2/6);
  double A00=(S[0][0]-q)/p,A11=(S[1][1]-q)/p,A22=(S[2][2]-q)/p,A01=S[0][1]/p,A02=S[0][2]/p,A12=S[1][2]/p;
  double r=0.5*(A00*(A11*A22-A12*A12)-A01*(A01*A22-A12*A02)+A02*(A01*A12-A11*A02));
  if(r>1)r=1;if(r<-1)r=-1;
  double l=q+2*p*cos(acos(r)/3);
  return log(mx)+0.5*log(l);
}
int main(int argc,char**argv){
  // args: seed N T1 T2 m12 m23 m13 q12 q23 q13  ntau tau...
  uint64_t seed=strtoull(argv[1],0,10);long Nn=atol(argv[2]);double T1=atof(argv[3]),T2=atof(argv[4]);
  double m12=atof(argv[5]),m23=atof(argv[6]),m13=atof(argv[7]);
  double c12=2*cos(atof(argv[8])*M_PI/m12),c23=2*cos(atof(argv[9])*M_PI/m23),c13=2*cos(atof(argv[10])*M_PI/m13);
  int nt=atoi(argv[11]);double tau[MT];
  for(int a=0;a<nt;a++)tau[a]=strtod(argv[12+a],0);
  for(int i=0;i<4;i++)s[i]=sm(&seed);
  setup(m12,m23,m13);
  for(int a=0;a<nt;a++){double N0[3][3]={{2,-c12,-c13/tau[a]},{-c12,2,-c23},{-c13*tau[a],-c23,2}};memcpy(NN[a],N0,sizeof N0);}
  // interior: vertices as cross products; choose sign of normals so that the interior is <x,n>>0
  double V[3][3];int pr[3][2]={{1,2},{0,2},{0,1}};
  for(int k=0;k<3;k++){const double*a=n[pr[k][0]],*b=n[pr[k][1]];
    double x[3]={-(a[1]*b[2]-a[2]*b[1]),(a[2]*b[0]-a[0]*b[2]),(a[0]*b[1]-a[1]*b[0])};
    double q=B(x,x);double t=1/sqrt(-q);if(x[0]<0)t=-t;for(int i=0;i<3;i++)V[k][i]=x[i]*t;}
  for(int k=0;k<3;k++){double q=B(V[k],n[k]);if(q<0)for(int i=0;i<3;i++)n[k][i]=-n[k][i];}
  double cen[3]={0,0,0};for(int k=0;k<3;k++)for(int i=0;i<3;i++)cen[i]+=V[k][i];
  double q=1/sqrt(-B(cen,cen));for(int i=0;i<3;i++)cen[i]*=q;
  double Rmax=0;for(int k=0;k<3;k++){double d=acosh(-B(cen,V[k]));if(d>Rmax)Rmax=d;}
  // orthonormal frame at cen
  double e1[3]={0,1,0},e2[3]={0,0,1};double t=B(e1,cen);for(int i=0;i<3;i++)e1[i]+=t*cen[i];t=1/sqrt(B(e1,e1));for(int i=0;i<3;i++)e1[i]*=t;
  t=B(e2,cen);for(int i=0;i<3;i++)e2[i]+=t*cen[i];t=B(e2,e1);for(int i=0;i<3;i++)e2[i]-=t*e1[i];t=1/sqrt(B(e2,e2));for(int i=0;i<3;i++)e2[i]*=t;
  double sx[MT]={0},sxx[MT]={0},sd[MT]={0},sdd[MT]={0};double scross=0;
  for(long it=0;it<Nn;it++){
    double p[3],v[3];
    for(;;){double ch=1+(cosh(Rmax)-1)*U(),r=acosh(ch),th=2*M_PI*U(),sh=sinh(r);
      for(int i=0;i<3;i++)p[i]=ch*cen[i]+sh*(cos(th)*e1[i]+sin(th)*e2[i]);
      if(B(p,n[0])>0&&B(p,n[1])>0&&B(p,n[2])>0)break;}
    // random unit tangent vector at p
    {double f1[3],f2[3];double a=B(e1,p);for(int i=0;i<3;i++)f1[i]=e1[i]+a*p[i];a=1/sqrt(B(f1,f1));for(int i=0;i<3;i++)f1[i]*=a;
     a=B(e2,p);for(int i=0;i<3;i++)f2[i]=e2[i]+a*p[i];a=B(f2,f1);for(int i=0;i<3;i++)f2[i]-=a*f1[i];a=1/sqrt(B(f2,f2));for(int i=0;i<3;i++)f2[i]*=a;
     double th=2*M_PI*U();for(int i=0;i<3;i++)v[i]=cos(th)*f1[i]+sin(th)*f2[i];}
    double M[MT][3][3],W[MT][3][3];
    for(int a=0;a<nt;a++)for(int i=0;i<3;i++)for(int j=0;j<3;j++)M[a][i][j]=W[a][i][j]=(i==j);
    double T=0;int last=-1;int st=0;double r1[MT],r2[MT];long cr=0;
    for(;;){
      double best=1e9;int bi=-1;
      for(int k=0;k<3;k++){if(k==last)continue;double a=B(p,n[k]),b=B(v,n[k]);if(b<0&&-b>a){double x=atanh(a/(-b));if(x<best){best=x;bi=k;}}}
      if(bi<0){ // numerically at a vertex: take the closest side
        fprintf(stderr,"vertex\n");break;}
      double Tn=T+best;
      if(st==0&&Tn>T1){for(int a=0;a<nt;a++)r1[a]=sv_log(M[a])+sv_log(W[a]);st=1;}
      if(Tn>T2){for(int a=0;a<nt;a++)r2[a]=sv_log(M[a])+sv_log(W[a]);st=2;break;}
      T=Tn;cr++;
      double ch=cosh(best),sh=sinh(best),p2[3],v2[3];
      for(int i=0;i<3;i++){p2[i]=ch*p[i]+sh*v[i];v2[i]=sh*p[i]+ch*v[i];}
      double a=B(p2,n[bi]);for(int i=0;i<3;i++)p2[i]-=a*n[bi][i];
      a=1/sqrt(-B(p2,p2));for(int i=0;i<3;i++)p2[i]*=a;
      a=B(v2,n[bi]);for(int i=0;i<3;i++)v2[i]-=2*a*n[bi][i];
      a=B(v2,p2);for(int i=0;i<3;i++)v2[i]+=a*p2[i];a=1/sqrt(B(v2,v2));for(int i=0;i<3;i++)v2[i]*=a;
      memcpy(p,p2,sizeof p);memcpy(v,v2,sizeof v);last=bi;
      for(int q=0;q<nt;q++){ // M <- M s_i, W=M^{-1} <- s_i W,   s_i = -1 + e_i N_i
        double (*m)[3]=M[q],(*w)[3]=W[q];const double*Ni=NN[q][bi];
        for(int i=0;i<3;i++){double x=m[i][bi];for(int j=0;j<3;j++)m[i][j]=-m[i][j]+x*Ni[j];}
        double row[3];for(int j=0;j<3;j++)row[j]=Ni[0]*w[0][j]+Ni[1]*w[1][j]+Ni[2]*w[2][j];
        for(int i=0;i<3;i++)for(int j=0;j<3;j++)w[i][j]=-w[i][j];
        for(int j=0;j<3;j++)w[bi][j]+=row[j];
      }
    }
    if(st!=2){it--;continue;}
    scross+=cr;
    double ref=(r2[0]-r1[0])/(T2-T1);
    for(int a=0;a<nt;a++){double x=(r2[a]-r1[a])/(T2-T1);sx[a]+=x;sxx[a]+=x*x;double d=x-ref;sd[a]+=d;sdd[a]+=d*d;}
  }
  printf("N=%ld T1=%g T2=%g mean crossings %.2f\n",Nn,T1,T2,scross/Nn);
  for(int a=0;a<nt;a++){double m=sx[a]/Nn,se=sqrt((sxx[a]/Nn-m*m)/Nn),d=sd[a]/Nn,sde=sqrt((sdd[a]/Nn-d*d)/Nn);
    printf("tau %.9f beta %.6f +- %.6f   beta-beta(tau[0]) %.8f +- %.8f  1/beta(control) %.5f\n",tau[a],m,se,d,sde,1/(1+d));}
  return 0;
}
