// Batch exchange with a lower bound per view. Units are millimetres.
#include <cmath>
#include <algorithm>
#include <vector>
#include <unordered_map>
#include <cstdint>
struct P{ double x,y,z; };
static P operator-(P a,P b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
static P operator+(P a,P b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
static P operator*(P a,double s){return {a.x*s,a.y*s,a.z*s};}
static double norm(P a){return std::sqrt(a.x*a.x+a.y*a.y+a.z*a.z);}
static double hit(double d){return std::clamp((100.-d)/80.,0.,1.);}
struct V{
 double a=0,b=0,c=0,d=0,e=0,f=0;
 double sum() const{return a+b;}
 double low() const{return std::min(a,b);}
 void add(int i,int n,double x,double z,double t){if(i<n/2){a+=x;c+=z;e+=t;}else{b+=x;d+=z;f+=t;}}
};
static V operator+(V a,V b){return {a.a+b.a,a.b+b.b,a.c+b.c,a.d+b.d,a.e+b.e,a.f+b.f};}
static V operator-(V a,V b){return {a.a-b.a,a.b-b.b,a.c-b.c,a.d-b.d,a.e-b.e,a.f-b.f};}
struct C{P p;V gain;};
constexpr int64_t stride=1LL<<20;
static int64_t cell(P p){return (int64_t(std::floor(p.x/100))*stride+int64_t(std::floor(p.y/100)))*stride+int64_t(std::floor(p.z/100));}
extern "C" int guarded24(int n,int k,int m,const P* pts,const double* w,const double* r,const double* lo,const double* hi,P* y,const P* cand,int priority,double* audit){
 std::unordered_map<int64_t,std::vector<int>> cells;
 for(int i=0;i<n;i++)cells[cell(pts[i])].push_back(i);
 auto visit=[&](P q,auto fn){
   auto key=cell(q);
   for(int dx=-1;dx<=1;dx++)for(int dy=-1;dy<=1;dy++)for(int dz=-1;dz<=1;dz++){
    auto it=cells.find(key+(dx*stride+dy)*stride+dz);
    if(it!=cells.end())for(int i:it->second){
      double d=norm(pts[i]-q);
      if(d<100.)fn(i,d);
    }
   }
 };
 std::vector<double> h(n),second(n);
 std::vector<int> own(n,-1),alt(n,-1);
 for(int j=0;j<k;j++)visit(y[j],[&](int i,double d){
    double v=hit(d);
    if(v>h[i]){second[i]=h[i];alt[i]=own[i];h[i]=v;own[i]=j;}
    else if(v>second[i]){second[i]=v;alt[i]=j;}
 });
 std::vector<V> loss(k);
 std::vector<std::vector<int>> lock(k);
 V start;
 for(int i=0;i<n;i++)if(own[i]>=0){
    start.add(i,n,w[i]*h[i],r[i]*h[i],0.);
    loss[own[i]].add(i,n,w[i]*(h[i]-second[i]),r[i]*(h[i]-second[i]),hi[i]*(h[i]-second[i]));
    if(alt[i]>=0){lock[own[i]].push_back(alt[i]);lock[alt[i]].push_back(own[i]);}
 }
 std::vector<C> a;
 auto score=[&](P p){
    V val;
    visit(p,[&](int i,double d){val.add(i,n,w[i]*std::max(hit(d)-h[i],0.),r[i]*std::max(hit(d)-h[i],0.),lo[i]*std::max(hit(d)-h[i],0.));});
    return val;
 };
 for(int t=0;t<m;t++){
   P p=cand[t];
   for(int it=0;it<2;it++){
     P s={};double den=0;
     visit(p,[&](int i,double d){
       if(hit(d)>h[i]){double u=w[i]/std::max(d,20.);den+=u;s=s+pts[i]*u;}
     });
     if(den==0.)break;
     p=s*(1./den);
   }
   auto g=score(p);
   if(g.sum()>0){if(priority==1 || priority==2){g.a+=g.e;g.b+=g.f;}a.push_back({p,g});}
 }
 std::stable_sort(a.begin(),a.end(),[](const C& x,const C& y){return x.gain.sum()>y.gain.sum();});
 V cur=start;
 std::vector<char> used(k);
 int changed=0;
 for(auto item:a){
   V ins=score(item.p);
   if(ins.sum()<1.e-10)continue;
   int best=-1;double merit=1.e-10;
   for(int j=0;j<k;j++)if(!used[j]){
      V next=cur+ins-loss[j];
      double total=next.sum()-cur.sum(),weak=next.low()-cur.low();
      if(total<=1.e-10 || weak< -1.e-12)continue;
      double val=weak+.5*total;
      {
          double secondary=next.c+next.d-cur.c-cur.d;
          double margin=std::min(next.c,next.d)-std::min(cur.c,cur.d);
          if(secondary<0 || margin<0)continue;
          val=std::min(val,margin+.5*secondary);
      }
      // No deposit from an earlier swap may subsidize this exchange.
      if(priority==2 && (ins.e<loss[j].e-1e-12 || ins.f<loss[j].f-1e-12))continue;
      if(priority==3 && (loss[j].e>0 || loss[j].f>0))continue;
      if(next.e<start.e-1e-12 || next.f<start.f-1e-12)continue;
      if(priority==1 || priority==2)val+=0.5*(next.e+next.f-cur.e-cur.f);
      if(val>merit){merit=val;best=j;}
   }
   if(best<0)continue;
   y[best]=item.p;used[best]=1;
   for(int j:lock[best])used[j]=1;
   visit(item.p,[&](int i,double d){h[i]=std::max(h[i],hit(d));});
   cur=cur+ins-loss[best];
   changed++;
 }
 audit[0]=start.a;audit[1]=start.b;audit[2]=cur.a;audit[3]=cur.b;
 audit[4]=start.c;audit[5]=start.d;audit[6]=cur.c;audit[7]=cur.d;
 audit[8]=start.e;audit[9]=start.f;audit[10]=cur.e;audit[11]=cur.f;
 return changed;
}
