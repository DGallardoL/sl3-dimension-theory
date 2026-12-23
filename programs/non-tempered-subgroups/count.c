// Enumerate all elements of the (p,q,r) reflection group with d(x0,gx0)<R (ShortLex tree, no hashing), and
// histogram rho(kappa(sigma_tau(g))) (Frobenius version) in shells of hyperbolic displacement.
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#define MT 12
#define NB 12000
static double G[3][3],Gi[3][3],a0[3],l0[3];static double NN[MT][3][3];static int nt;static double tau[MT];
static double R,marg,Hbin=0.004;static double *H;static int NS;static long tot=0,vis=0;
static double cR;
static void rec(const double*a,double M[MT][3][3],double W[MT][3][3],int depth){
  vis++;
  double ch=-(l0[0]*a[0]+l0[1]*a[1]+l0[2]*a[2]);
  if(ch>cR)return;
  double d=ch>1?acosh(ch):0;
  if(d<R){tot++;int n=(int)(d*2); // shells of width 1/2
    for(int q=0;q<nt;q++){double x=0,y=0;for(int i=0;i<3;i++)for(int j=0;j<3;j++){x+=M[q][i][j]*M[q][i][j];y+=W[q][i][j]*W[q][i][j];}
      double r=0.5*log(x*y)-log(3.0);int b=(int)(r/Hbin);if(b<0)b=0;if(b>=NB)b=NB-1;H[((long)n*nt+q)*NB+b]+=1;}}
  for(int i=0;i<3;i++){
    if(a[i]<0)continue; // descent: g s_i shorter
    double b[3];for(int j=0;j<3;j++)b[j]=a[j]-2*G[i][j]*a[i];
    int ok=1;for(int j=0;j<i;j++)if(b[j]<0){ok=0;break;}
    if(!ok)continue;
    double M2[MT][3][3],W2[MT][3][3];
    for(int q=0;q<nt;q++){const double*Ni=NN[q][i];
      for(int r=0;r<3;r++){double x=M[q][r][i];for(int c=0;c<3;c++)M2[q][r][c]=-M[q][r][c]+x*Ni[c];}
      for(int r=0;r<3;r++)for(int c=0;c<3;c++)W2[q][r][c]=-W[q][r][c];
      for(int c=0;c<3;c++)W2[q][i][c]+=Ni[0]*W[q][0][c]+Ni[1]*W[q][1][c]+Ni[2]*W[q][2][c];}
    rec(b,M2,W2,depth+1);
  }
}
static void inv3(double A[3][3],double B[3][3]){double d=A[0][0]*(A[1][1]*A[2][2]-A[1][2]*A[2][1])-A[0][1]*(A[1][0]*A[2][2]-A[1][2]*A[2][0])+A[0][2]*(A[1][0]*A[2][1]-A[1][1]*A[2][0]);
  for(int i=0;i<3;i++)for(int j=0;j<3;j++){int i1=(i+1)%3,i2=(i+2)%3,j1=(j+1)%3,j2=(j+2)%3;B[j][i]=(A[i1][j1]*A[i2][j2]-A[i1][j2]*A[i2][j1])/d;}}
int main(int argc,char**argv){
  // R margin m12 m23 m13 q12 q23 q13 out ntau tau...
  R=atof(argv[1]);marg=atof(argv[2]);double m12=atof(argv[3]),m23=atof(argv[4]),m13=atof(argv[5]);
  double c12=2*cos(atof(argv[6])*M_PI/m12),c23=2*cos(atof(argv[7])*M_PI/m23),c13=2*cos(atof(argv[8])*M_PI/m13);
  const char*out=argv[9];nt=atoi(argv[10]);for(int q=0;q<nt;q++)tau[q]=strtod(argv[11+q],0);
  double g12=-cos(M_PI/m12),g23=-cos(M_PI/m23),g13=-cos(M_PI/m13);
  double g[3][3]={{1,g12,g13},{g12,1,g23},{g13,g23,1}};memcpy(G,g,sizeof g);inv3(G,Gi);
  for(int q=0;q<nt;q++){double n[3][3]={{2,-c12,-c13/tau[q]},{-c12,2,-c23},{-c13*tau[q],-c23,2}};memcpy(NN[q],n,sizeof n);}
  // x0: point with <x0,n_j>=t w_j ; generic weights ; <x0,x0> = a^T G^-1 a = -1
  double w[3]={1.0,1.137,0.921},s=0;for(int i=0;i<3;i++)for(int j=0;j<3;j++)s+=w[i]*Gi[i][j]*w[j];
  double t=1/sqrt(-s);for(int i=0;i<3;i++)a0[i]=t*w[i];
  for(int j=0;j<3;j++){l0[j]=0;for(int i=0;i<3;i++)l0[j]+=a0[i]*Gi[i][j];}
  cR=cosh(R+marg);NS=(int)(2*R)+1;H=calloc((long)NS*nt*NB,sizeof(double));
  double M[MT][3][3],W[MT][3][3];for(int q=0;q<nt;q++)for(int i=0;i<3;i++)for(int j=0;j<3;j++)M[q][i][j]=W[q][i][j]=(i==j);
  rec(a0,M,W,0);
  double area=M_PI*(1-1/m12-1/m23-1/m13);
  printf("R=%g elements %ld visited %ld, expected 2pi(cosh R-1)/area=%.1f\n",R,tot,vis,2*M_PI*(cosh(R)-1)/area);
  FILE*f=fopen(out,"wb");double hd[4]={NS,nt,NB,Hbin};fwrite(hd,8,4,f);fwrite(tau,8,nt,f);fwrite(H,8,(long)NS*nt*NB,f);fclose(f);
  return 0;
}
