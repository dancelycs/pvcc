// Assignment-based lower certificates for simultaneous site updates.
#include <algorithm>
#include <vector>
#include <cmath>
#include <numeric>
struct Site{double x,y,z;};
double distance(Site a, Site b){
    double x=a.x-b.x,y=a.y-b.y,z=a.z-b.z;
    return std::sqrt(x*x+y*y+z*z);
}
double cover(double d){return std::clamp((100.-d)/80.,0.,1.);}
struct Change{double v[6]={};};
Change operator+(Change a,const Change& b){for(int j=0;j<6;++j)a.v[j]+=b.v[j];return a;}
Change operator-(Change a,const Change& b){for(int j=0;j<6;++j)a.v[j]-=b.v[j];return a;}
double margin(Change a){
    return std::min({a.v[0]+a.v[1],a.v[2]+a.v[3],a.v[4]+a.v[5]});
}
// All proposals are calculated before any updates. No extra nearest-neighbor
// searches are needed while selecting a feasible combination.
extern "C" void finish25(int n,int k,const Site *pts,const int* own,const double *dist,
    const double *w,const double *r,const double *lo,const double *hi,
    const Site *src,const Site *fine,const Site *proj,Site *out,int mode,double *audit,const double *baseline){
    std::vector<Change> a(k),b(k);
    Change initial;
    Change cur;
    for(int i=0;i<n;++i){
        int j=own[i];
        if(mode!=2 && (j>=k || dist[i]>=100.))continue;
        int side=i>=n/2;
        double h=mode==2?baseline[i]:cover(dist[i]);
        if(mode==2){
            double old=cover(dist[i])-h;
            cur.v[side]+=w[i]*old;
            cur.v[side+2]+=r[i]*old;
            cur.v[side+4]+=(old<0?hi[i]:lo[i])*old;
        }
        initial.v[side]+=w[i]*h;
        initial.v[side+2]+=r[i]*h;
        if(j>=k || dist[i]>=100.)continue;
        auto record=[&](Change &d,Site s){
            double v=cover(distance(pts[i],s))-h;
            double old=cover(dist[i])-h;
            d.v[side]+=w[i]*(v-old);
            d.v[side+2]+=r[i]*(v-old);
            d.v[side+4]+=(v<0?hi[i]:lo[i])*v-(old<0?hi[i]:lo[i])*old;
        };
        record(a[j],fine[j]);record(b[j],proj[j]);
    }
    auto feasible=[&](Change x){
        const double eps=1.e-12;
        if(mode==0){
            for(double h:x.v)if(h< -eps)return false;
            return true;
        }
        for(int u:{0,2}){
            double l=initial.v[u],r=initial.v[u+1];
            if(x.v[u]+x.v[u+1]< -eps ||
                std::min(l+x.v[u],r+x.v[u+1])<std::min(l,r)-eps)return false;
        }
        return x.v[4]>= -eps && x.v[5]>= -eps;
    };
    std::vector<int> order(k);
    std::iota(order.begin(),order.end(),0);
    std::vector<Change> selected(k);
    std::copy(src,src+k,out);
    int refined=0,corrected=0;
    // Credit the most favorable motion proposals first.
    std::stable_sort(order.begin(),order.end(),[&](int i,int j){return margin(a[i])>margin(a[j]);});
    for(int j:order)if(feasible(mode?cur+a[j]:a[j])){
        cur=cur+a[j];selected[j]=a[j];out[j]=fine[j];++refined;
    }
    // Compare both alternatives to the same anchor. Gain in a truncated
    // objective divided by normal displacement orders corrective proposals.
    std::vector<double> rating(k);
    for(int j=0;j<k;++j)rating[j]=margin(b[j]-selected[j])/std::max(1.e-10,distance(out[j],proj[j]));
    std::stable_sort(order.begin(),order.end(),[&](int i,int j){return rating[i]>rating[j];});
    for(int j:order){
        if(distance(out[j],proj[j])<1.e-10)continue;
        Change test=cur-selected[j]+b[j];
        if(feasible(mode?test:b[j])){
            out[j]=proj[j];cur=test;++corrected;
        }
    }
    std::copy(cur.v,cur.v+6,audit);
    audit[6]=refined;audit[7]=corrected;
}

