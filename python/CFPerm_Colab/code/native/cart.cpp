// Dense, single-output Gaussian CART. All scores use ordered binary64 reductions.
// Use -ffp-contract=off. Unsupported data go back to sklearn's own splitter.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cfloat>
#include <numeric>

namespace {
constexpr int N = 512, P = 20, CAP = 128;
struct Nodes {
    int *left, *right, *feature;
    double *threshold, *value;
};

struct Builder {
    int n, p, mtry, leaf, used;
    const float* x;
    const double* y;
    const double* w;
    Nodes a;
    uint32_t state;
    uint16_t rank[P][N], order[P][N];
    int features[P];
    bool near[P];
    double wy[N];
    int sample[N], sorted[N];

    // Per-column order for the unweighted training set, shared by all trees.
    bool init() {
        for (int j=0; j<p; ++j) {
            auto o = order[j];
            std::iota(o, o+n, 0);
            std::sort(o, o+n, [this,j](int a, int b) { return x[a*p+j] < x[b*p+j]; });
            near[j] = false;
            for (int k=0; k<n; ++k) {
                rank[j][o[k]] = k;
                if (k && x[o[k]*p+j] <= x[o[k-1]*p+j] + 1e-7f) {
                    if (x[o[k]*p+j] == x[o[k-1]*p+j]) return false;
                    near[j] = true;
                }
            }
        }
        return true;
    }

    int draw(int k) {
        if (!state) state=1;
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return (state & 0x7fffffffU) % k;
    }

    // Distinct feature values permit an exact rank bitset sort.
    void sort_column(int j, const int* rows, int size) {
        uint64_t mask[8] = {};
        auto r = rank[j];
        auto o = order[j];
        for (int i=0; i<size; ++i) {
            unsigned pos=r[rows[i]];
            mask[pos>>6] |= uint64_t(1) << (pos&63);
        }
        int k=0;
        for (int b=0; b<8; ++b) {
            for(uint64_t word=mask[b]; word; word &= word-1)
                sorted[k++] = o[64*b+__builtin_ctzll(word)];
        }
    }

    int node(int* rows, int size) {
        if (used==CAP) return -1;
        int id=used++;
        double sum=0., wt=0., squares=0.;
        for (int k=0; k<size; ++k) {
            int i=rows[k];
            sum+=wy[i]; wt+=w[i]; squares+=wy[i]*y[i];
        }
        a.value[id]=sum/wt;
        a.left[id]=a.right[id]=-1;
        a.feature[id]=-2;
        a.threshold[id]=-2.;
        if (size<2*leaf) return id;
        // Revert to sklearn on numerically pure or poorly scaled responses.
        if (squares/wt - a.value[id]*a.value[id] < 1e-10) return -1;

        int best_j=-1, cut=0;
        double best=-INFINITY, threshold=0.;
        for (int k=0; k<mtry; ++k) {
            int pos=draw(p-k);
            int j=features[pos];
            std::swap(features[pos],features[p-1-k]);
            sort_column(j,rows,size);
            double lsum=0.,lw=0.;
            if (near[j] && x[sorted[size-1]*p+j]<=x[sorted[0]*p+j]+1e-7f) return -1;
            for (int z=0; z<leaf-1; ++z) {
                auto i=sorted[z];
                lsum+=wy[i]; lw+=w[i];
            }
            double high=-INFINITY;
            int high_pos=0;
            if (!near[j]) {
                for (int z=leaf-1; z<size-leaf; ++z) {
                    int i=sorted[z];
                    lsum+=wy[i]; lw+=w[i];
                    double rsum=sum-lsum;
                    double score=(lsum*lsum)/lw + (rsum*rsum)/(wt-lw);
                    if (score>high) {high=score; high_pos=z;}
                }
            } else {
                int last=0;
                for (int z=leaf-1; z<size-leaf; ++z) {
                    int i=sorted[z];
                    lsum+=wy[i]; lw+=w[i];
                    if (x[sorted[z+1]*p+j]<=x[i*p+j]+1e-7f) continue;
                    if (z+1-last > size-z-1) return -1;
                    last=z+1;
                    double rsum=sum-lsum;
                    double score=(lsum*lsum)/lw+(rsum*rsum)/(wt-lw);
                    if (score>high) {high=score; high_pos=z;}
                }
            }
            if (high>best) {
                best=high;
                best_j=j;
                cut=high_pos+1;
                threshold=(double(x[sorted[high_pos]*p+j])+double(x[sorted[cut]*p+j]))/2.;
            }
        }
        if (best_j<0 || best-sum*sum/wt<1e-9) return -1;
        // sklearn leaves the last evaluated column sorted, then partitions it
        // in place. Reproduce the order so later sums match down to the bit.
        std::copy(sorted,sorted+size,rows);
        int lo=0,hi=size-1;
        while (lo<hi) {
            if (x[rows[lo]*p+best_j]<=threshold) ++lo;
            else std::swap(rows[lo],rows[hi--]);
        }
        if (lo+(x[rows[lo]*p+best_j]<=threshold)!=cut) return -1;
        a.feature[id]=best_j;
        a.threshold[id]=threshold;
        int l=node(rows,cut);
        if (l<0) return -1;
        int r=node(rows+cut,size-cut);
        if (r<0) return -1;
        a.left[id]=l;
        a.right[id]=r;
        return id;
    }
};
}
extern "C" int fit_cart(int n,int p,int nt,int leaf,int mtry,
        const float *X,const double *y,const double *weights,const uint32_t *seeds,
        int *left,int *right,int *feature,double *threshold,double *value,int *counts) {
    if(n>N || p>P || p<=0 || n<=0 || leaf<1 || mtry>p) return 1;
    Builder b;
    b.n=n; b.p=p; b.mtry=mtry; b.leaf=leaf; b.x=X; b.y=y;
    if(!b.init()) return 2;
    for(int t=0;t<nt;++t) {
        int off=t*CAP;
        b.a={left+off,right+off,feature+off,threshold+off,value+off};
        b.used=0;
        b.state=seeds[t];
        b.w=weights+n*t;
        std::iota(b.features,b.features+p,0);
        int cnt=0;
        for(int i=0;i<n;++i) {
            if(b.w[i]>0.) b.sample[cnt++]=i;
            b.wy[i]=b.w[i]*y[i];
        }
        if(!cnt || b.node(b.sample,cnt)<0) return 3;
        counts[t]=b.used;
    }
    return 0;
}
extern "C" void predict_cart(int n,int p,int nt,const float *X,const int *left,
        const int *right,const int *feature,const double *threshold,const double *value,
        double *pred) {
    for(int t=0;t<nt;t++) {
        int off=t*CAP;
        for(int i=0;i<n;++i) {
            int k=off;
            while(left[k]>=0) {
                k=off+(X[i*p+feature[k]]<=threshold[k]?left[k]:right[k]);
            }
            pred[i]+=value[k];
        }
    }
}
