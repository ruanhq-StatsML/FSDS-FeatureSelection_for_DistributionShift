// Exact loss changes for the 20 features and 50 held-out residual permutations.
#include <algorithm>
#include <cstdint>
#include <cmath>
#include <limits>
#include <vector>
#ifdef __AVX512F__
#include <immintrin.h>
#endif

static constexpr int P=20, K=50, MAXNODE=128;
struct Node {
    float t;
    int j, left, right;
    double value;
};

static inline int split_count(const float* z, float threshold){
#ifdef __AVX512F__
    auto t = _mm512_set1_ps(threshold);
    int a = _mm_popcnt_u32(_mm512_cmp_ps_mask(_mm512_loadu_ps(z), t, _CMP_LE_OQ));
    int b = _mm_popcnt_u32(_mm512_cmp_ps_mask(_mm512_loadu_ps(z+16), t, _CMP_LE_OQ));
    int c = _mm_popcnt_u32(_mm512_cmp_ps_mask(_mm512_loadu_ps(z+32), t, _CMP_LE_OQ));
    return a+b+c+(z[48]<=threshold)+(z[49]<=threshold);
#else
    return std::upper_bound(z,z+K,threshold)-z;
#endif
}

struct Range {int node,l,r;};
static inline int next(const Node& v,const float* x){
    return x[v.j]<=v.t ? v.left : v.right;
}

extern "C" int sweep(const float* X,const float* Z,int n,int trees,
    const int* sizes, const int* L,const int* R,const int* F,
    const double* T,const double* values,double* delta,double* pred){
    std::vector<Node> all(trees*MAXNODE);
    for(int t=0;t<trees;t++){
        if(sizes[t]<1 || sizes[t]>MAXNODE) return 1;
        for(int k=0;k<sizes[t];k++){
            int h=t*MAXNODE+k;
            float threshold=(float)T[h];
            if(threshold > T[h]) threshold=std::nextafter(threshold,-std::numeric_limits<float>::infinity());
            all[h]={threshold,F[h],L[h],R[h],values[h]};
        }
    }
    for(int i=0;i<n;i++) {
        const float *x=X+i*P, *z=Z+i*P*K;
        double moves[P][K+1]={};
        double sum=0;
        for(int t=0;t<trees;t++){
            const Node* a=all.data()+t*MAXNODE;
            int path[MAXNODE], len=0, leaf=0;
            while(a[leaf].left>=0) {
                path[len++]=leaf; leaf=next(a[leaf],x);
            }
            double base=a[leaf].value;
            sum+=base;
            int lo[P]={},hi[P]; std::fill_n(hi,P,K);
            for(int h=0;h<len;h++){
                const Node &u=a[path[h]];
                int j=u.j;
                const float* zj=z+j*K;
                int k=split_count(zj,u.t);
                int l=lo[j],r=hi[j],s;
                if(x[j]<=u.t){
                    s=u.right;
                    l=std::max(l,k);
                    hi[j]=std::min(r,k);
                } else {
                    s=u.left;
                    r=std::min(r,k);
                    lo[j]=std::max(l,k);
                }
                if(l>=r) continue;
                Range stack[MAXNODE]; int top=0;
                for(;;){
                    while(a[s].left>=0){
                        const Node& u2=a[s];
                        if(u2.j!=j){s=next(u2,x); continue;}
                        int cut=split_count(zj,u2.t);
                        if(cut<=l){s=u2.right; continue;}
                        if(cut<r){stack[top++]={u2.right,cut,r};r=cut;}
                        s=u2.left;
                    }
                    double d=a[s].value-base;
                    moves[j][l]+=d;
                    moves[j][r]-=d;
                    if(!top)break;
                    auto rr=stack[--top];
                    s=rr.node;l=rr.l;r=rr.r;
                }
            }
        }
        pred[i]=sum/trees;
        for(int j=0;j<P;j++){
            double cur=0;
            for(int k=0;k<K;k++){
                cur+=moves[j][k];
                delta[(i*P+j)*K+k]=cur/trees;
            }
        }
    }
    return 0;
}
