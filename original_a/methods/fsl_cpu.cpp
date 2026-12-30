// CPU kernels for the NumPy port. Preserve the channel-major patch order,
// the exact order of reductions and the same three double-precision passes.
#include <cmath>
#include <cstring>
extern "C" void patch64(int n,int p, const float* __restrict__ x, float* __restrict__ out) {
  for(int s=0;s<n;s++) {
    for(int j=0;j<p;j++){
      for(int c=0;c<64;c++){
        int start=j-2;
        float* y=out+5*c;
        y[0]=start>=0?x[c+64*start]:0.f;
        y[1]=start>=-1?x[c+64*(start+1)]:0.f;
        y[2]=x[c+64*j];
        y[3]=j+1<p?x[c+64*(start+3)]:0.f;
        y[4]=j+2<p?x[c+64*(start+4)]:0.f;
      }
      out+=320;
    }
    x+=64*p;
  }
}
extern "C" void bn64(int rows, const float* __restrict__ x,const float* __restrict__ a,const float* __restrict__ b,
                     float* __restrict__ y) {
   alignas(64) double mean[64]={},sd[64]={};
   for(int j=0;j<rows;j++)for(int c=0;c<64;c++) mean[c]+=x[64*j+c];
   for(int c=0;c<64;c++)mean[c]/=rows;
   for(int j=0;j<rows;j++)for(int c=0;c<64;c++){
     double d=x[64*j+c]-mean[c];sd[c]+=d*d;
   }
   for(int c=0;c<64;c++)sd[c]=std::sqrt(sd[c]/rows+1.e-5);
   for(int j=0;j<rows;j++)for(int c=0;c<64;c++) y[64*j+c]=(x[64*j+c]-mean[c])/sd[c]*a[c]+b[c];
}
