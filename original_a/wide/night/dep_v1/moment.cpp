#include <cstdint>
#include <algorithm>
#include <cstdlib>
// Balanced pooled-rank signs. y marks domain membership, with zero padding bits.
extern "C" void scan(int N,int p,int m,const uint64_t *x,const uint64_t *y,int *pair,int *tri){
  for(int i=0;i<p;i++) for(int j=i+1;j<p;j++){
    int v=0;
    for(int u=0;u<2;u++)for(int w=0;w<2;w++){
      int c=0;
      for(int t=0;t<m;t++)c+=__builtin_popcountll(y[t]^x[(p*u+i)*m+t]^x[(p*w+j)*m+t]);
      v=std::max(v,std::abs(2*c-N));
    }
    pair[i]=std::max(pair[i],v);pair[j]=std::max(pair[j],v);
    for(int k=j+1;k<p;k++){
      int c=0;
      for(int t=0;t<m;t++)c+=__builtin_popcountll(y[t]^x[i*m+t]^x[j*m+t]^x[k*m+t]);
      int d=std::abs(2*c-N);
      tri[i]=std::max(tri[i],d);tri[j]=std::max(tri[j],d);tri[k]=std::max(tri[k],d);
    }
  }
}
