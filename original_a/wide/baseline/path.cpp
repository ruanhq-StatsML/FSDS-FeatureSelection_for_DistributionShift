#include <vector>
#include <algorithm>
#include <cmath>
#include <utility>
#include <cassert>
using namespace std;
// One prediction per observation, aggregated only over trees excluding the row.
// A changed path must pass through the first split using that coordinate.
extern "C" void vimp(int N,int p,int trees,int B,const float *X,const int *perm,
 const int *off,const int *l,const int *r,const int *feat,const double *thr,
 const double *val,const unsigned char *oob,const double *y,double *score,double *pred){
 vector<double> dx((size_t)p*B,0.);
 vector<int> seen(p,-1),active,stamp(p,-1);
 for (int i=0;i<N;++i){
   active.clear();
   const float* x=X+(size_t)i*p;
   double prob=0.;int count=0;
   for(int t=0;t<trees;++t){
     if (!oob[t*N+i]) continue;
     int root=off[t],a=root;
     while(l[a]>=0) a=root+((x[feat[a]]<=thr[a])?l[a]:r[a]);
     const double base=val[a];prob+=base;++count;
     a=root;
     while(l[a]>=0){
       int j=feat[a], next=root+((x[j]<=thr[a])?l[a]:r[a]);
       if(seen[j]!=i*trees+t){
         seen[j]=i*trees+t;
         if(stamp[j]!=i){stamp[j]=i;active.push_back(j);}
         for(int b=0;b<B;++b){
           float z=X[(size_t)perm[i*B+b]*p+j];
           int q=root+((z<=thr[a])?l[a]:r[a]);
           if(z==x[j]) continue;
           while(l[q]>=0){
             float v=(feat[q]==j)?z:x[feat[q]];
             q=root+((v<=thr[q])?l[q]:r[q]);
           }
           dx[j*B+b]+=val[q]-base;
         }
       }
       a=next;
     }
   }
   if(!count){pred[i]=NAN; continue;}
   pred[i]=prob/count;
   double resid=pred[i]-y[i];
   for(int j:active){
      double s=0.;
      for(int b=0;b<B;++b){
        double d=dx[j*B+b]/count;
        s+=d*(2*resid+d);dx[j*B+b]=0.;
      }
      score[j]+=s/(N*B);
   }
 }
}
// Equal sample sizes. Group ties before calculating the two-sample KS statistic.
extern "C" void ks(int n,int p,const float *X,double *out){
 vector<pair<float,int>> z(2*n);
 for(int j=0;j<p;j++){
   int m=0,nz=0;
   for(int i=0;i<2*n;i++){
     float a=X[(size_t)i*p+j];int sign=i<n?1:-1;
     if(a==0)nz+=sign;
     else z[m++]={a,sign};
   }
   if(nz) z[m++]={0,nz};
   sort(z.begin(),z.begin()+m);
   int c=0,best=0;
   for(int i=0;i<m;i++){c+=z[i].second;if(i+1==m||z[i+1].first!=z[i].first)best=max(best,abs(c));}
   out[j]=double(best)/n;
 }
}
