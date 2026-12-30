// Equivalent to VIMP_mmd_benchmark.py. Use unordered row pairs for both
// median and U-statistic. Recompute the bandwidth after each deletion.
#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>
using std::vector;
struct Pair { double d; int i, j; };
inline double sq(double x) { return x*x; }
extern "C" void scores(const double *Z, int n, int m, int p, double *out) {
    const int N=n+m, np=N*(N-1)/2;
    vector<double> d(np),wt(np),buf(np),row(N*p),drop(p);
    vector<int> extra(p,0);
    vector<Pair> sorted;
    sorted.reserve(np);
    double maxdrop=0.;
    for(int c=0;c<p;c++) {
        auto x=Z+c*N;
        auto mm=std::minmax_element(x,x+N);
        drop[c]=sq(*mm.second-*mm.first);
        maxdrop=std::max(maxdrop,drop[c]);
        for(int i=0;i<N;i++) row[i*p+c]=x[i];
    }
    int pair=0;
    for(int i=1;i<N;i++) for(int j=0;j<i;j++) {
        auto a=&row[i*p],b=&row[j*p];
        double v=0.;
        for(int c=0;c<p;c++) v+=sq(a[c]-b[c]);
        d[pair]=v;
        wt[pair++]=i<n ? 2./(n*(n-1)) : j>=n ? 2./(m*(m-1)) : -2./(n*m);
        if(v<=0.) continue;
        sorted.push_back({v,i,j});
        // When exactly one coordinate differs the pair will leave the
        // positive-distance bandwidth set on deleting that coordinate.
        if(v<=maxdrop*(1+1e-12)) {
            int only=-1;
            for(int c=0;c<p;c++) if(a[c]!=b[c]) {
                if(only!=-1) { only=-2; break; }
                only=c;
            }
            if(only>=0) extra[only]++;
        }
    }
    std::sort(sorted.begin(),sorted.end(),[](Pair a,Pair b){return a.d<b.d;});
    const int M=sorted.size();
    if(!M) { std::fill_n(out,p,0.); return; }
    const double med=0.5*(std::sqrt(sorted[(M-1)/2].d)+std::sqrt(sorted[M/2].d));
    double base=0.,g0=-1./(2.*med*med+1e-12);
    for(int t=0;t<np;t++) base+=wt[t]*std::exp(g0*d[t]);
    base=std::max(0.,base);
    for(int c=0;c<p;c++) {
        const double *x=Z+c*N;
        if(!drop[c]) {out[c]=0.; continue;}
        if(extra[c]==M) {out[c]=base;continue;}
        int lo=(M+extra[c]-1)/2, hi=(M+extra[c])/2;
        // Each sorted order statistic can only decrease by [0, drop[c]].
        // Count known lower values, then find the exact new middle value(s).
        const double h=drop[c]*(1+1e-12);
        double low=sorted[lo].d-h,high=sorted[hi].d;
        int left=std::lower_bound(sorted.begin(),sorted.end(),low,
                               [](Pair a,double b){return a.d<b;})-sorted.begin();
        int right=std::upper_bound(sorted.begin(),sorted.end(),high+h,
                               [](double a,Pair b){return a<b.d;})-sorted.begin();
        for(int t=left;t<right;t++) {
            auto &q=sorted[t];
            buf[t]=q.d-sq(x[q.i]-x[q.j]);
        }
        std::nth_element(buf.begin()+left,buf.begin()+hi,buf.begin()+right);
        double md=std::sqrt(std::max(0.,buf[hi]));
        if(lo<hi) md=0.5*(md+std::sqrt(std::max(0.,*std::max_element(buf.begin()+left,buf.begin()+hi))));
        if(md==0.) md=1.;
        double g=-1./(2.*md*md+1e-12);
        for(int i=1;i<N;i++) {
            double xi=x[i];
            int start=i*(i-1)/2;
            for(int j=0;j<i;j++) buf[start+j]=std::max(0.,d[start+j]-sq(xi-x[j]));
        }
        double s=0.;
        for(int t=0;t<np;t++) s+=wt[t]*std::exp(g*buf[t]);
        out[c]=base-std::max(0.,s);
    }
}
