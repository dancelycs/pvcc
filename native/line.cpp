// Fixed-assignment lower bounds under normal motion. Distances in millimetres.
#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>
#include <array>
using V=std::array<double,8>;
struct P{double x,y,z;};
static double dist(P a,P b){
    double x=a.x-b.x,y=a.y-b.y,z=a.z-b.z;
    return std::sqrt(x*x+y*y+z*z);
}
static double signed_gain(double d,double l,double u){return d*(d<0?u:l);}
static void add(V& a,int side,double d,double w,double r,double reg){
    a[side]+=w*d;a[2]+=w*d;
    a[3+side]+=r*d;a[5]+=r*d;
    a[6+side]+=reg;
}
extern "C" int line26(int n,int k,const P* q,const int* owner,const double* dd,const double* base,
   const double* w,const double* r,const double* lo,const double* hi,const P* y,const P* dest,
   int discrete,double* step,double* record){
    V budget={},orig={};
    std::vector<V> slope(k);
    for(int i=0;i<n;++i){
        int s=i>=n/2;
        double d=std::clamp((100.-dd[i])/80.,0.,1.)-base[i];
        double f=signed_gain(d,lo[i],hi[i]);
        add(budget,s,d,w[i],r[i],f);
        add(orig,s,base[i],w[i],r[i],0.);
        int j=owner[i];
        if(j<0 || j>=k || dd[i]>=100.)continue;
        double end=std::min(1.,(100.-dist(q[i],dest[j]))/80.);
        if(discrete==1)end=std::max(0.,end);
        double t=end-base[i];
        add(slope[j],s,t-d,w[i],r[i],signed_gain(t,lo[i],hi[i])-f);
    }
    for(int a:{0,3}){
        double m=std::min(orig[a],orig[a+1]);
        budget[a]+=orig[a]-m;budget[a+1]+=orig[a+1]-m;
    }
    for(int i=0;i<8;i++){record[i]=budget[i]; if(budget[i]<-1.e-8)return -1;}
    if(discrete==2){
        for(int j=0;j<k;++j)std::copy(slope[j].begin(),slope[j].end(),step+8*j);
        return 0;
    }
    std::vector<int> order(k);
    std::iota(order.begin(),order.end(),0);
    std::vector<double> priority(k);
    for(int j=0;j<k;++j){
        double peak=0.;
        for(int i=0;i<8;++i)peak=std::max(peak,-slope[j][i]/std::max(1.e-12,budget[i]));
        priority[j]=peak/std::max(1.e-12,dist(y[j],dest[j]));
    }
    std::stable_sort(order.begin(),order.end(),[&](int a,int b){return priority[a]<priority[b];});
    int partial=0;
    for(int j:order){
        double t=1.;
        for(int i=0;i<8;++i)if(slope[j][i]<0.)t=std::min(t,std::max(0.,budget[i])/(-slope[j][i]));
        if(discrete && t<1.)t=0.;
        step[j]=t;
        partial+=t>1.e-9 && t<1.-1.e-9;
        for(int i=0;i<8;++i)budget[i]+=slope[j][i]*t;
    }
    for(int i=0;i<8;i++)record[i+8]=budget[i];
    return partial;
}
