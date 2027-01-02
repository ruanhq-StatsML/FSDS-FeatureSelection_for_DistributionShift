#include <cmath>
#include <vector>
#include <algorithm>
using namespace std;
extern "C" void hscore(int N,int p,const double *X,const double *D,double g1,double *o1,double *o2){
    // With balanced binary domains, H L H is c ss^T, with s=+/-1.
    const int n=N/2,m=N*(N-1)/2; vector<double> b(m),w(m);
    const double c=(1.-exp(-.5))/(N-1)/(N-1);
    for(int i=1,q=0;i<N;i++) for(int j=0;j<i;j++,q++) w[q]=(i<n)==(j<n)?c:-c;
    double a0=0,a1=0;
    for(int q=0;q<m;q++){a0+=w[q]*exp(-.5*D[q]);a1+=w[q]*exp(-g1*D[q]);}
    for(int k=0;k<p;k++){
        const double *x=X+N*k;
        for(int i=1;i<N;i++){
            int s=i*(i-1)/2;
            for(int j=0;j<i;j++){double z=x[i]-x[j];b[s+j]=max(0.,D[s+j]-z*z);}
        }
        double z=0,v=0;
        for(int q=0;q<m;q++){z+=w[q]*exp(-.5*b[q]);v+=w[q]*exp(-g1*b[q]);}
        o1[k]=a0-z;o2[k]=a1-v;
    }
}
