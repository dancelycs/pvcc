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
extern "C" int recover25(int n,int k,int m,const P* pts,const double* w,const double* r,const double* lo,const double* hi,P* y,const P* cand,int policy,double* audit,int record,double* trace){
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
   if(g.sum()>0){g.a+=g.e;g.b+=g.f;a.push_back({p,g});}
 }
 std::stable_sort(a.begin(),a.end(),[](const C& x,const C& y){return x.gain.sum()>y.gain.sum();});
 std::vector<V> recovered(k);
 std::vector<int> touched;
 std::vector<std::vector<int>> owned(k);
 for(int i=0;i<n;++i)if(own[i]>=0)owned[own[i]].push_back(i);
 V cur=start;
 std::vector<char> used(k);
 int changed=0, rescued=0, different=0, local=0;
 // Remaining costs refer to original sites. Inserted sites cannot be deleted.
 // Interlocking the best two original sites keeps the second-best value valid
 // for each still-eligible donor. New insertions may raise that fallback.
 for(const auto& item:a){
   for(int j:touched)recovered[j]=V{};
   touched.clear();
   V ins;
   visit(item.p,[&](int i,double d){
      double v=hit(d),pos=std::max(0.,v-h[i]);
      ins.add(i,n,w[i]*pos,r[i]*pos,lo[i]*pos);
      int j=own[i];
      if(j<0 || used[j])return;
      double rec=std::min(h[i],v)-second[i];
      if(rec<=0.)return;
      auto& a=recovered[j];
      if(a.sum()==0.)touched.push_back(j);
      a.add(i,n,w[i]*rec,r[i]*rec,hi[i]*rec);
   });
   if(ins.sum()<1.e-10)continue;
   auto rank=[&](V delta){
      V next=cur+delta;
      double total=delta.sum(), weak=next.low()-cur.low();
      if(total<=1.e-10 || weak< -1.e-12 || delta.e< -1.e-12 || delta.f< -1.e-12)return -1.;
      double second=delta.c+delta.d;
      double margin=std::min(next.c,next.d)-std::min(cur.c,cur.d);
      if(second< -1.e-12 || margin< -1.e-12)return -1.;
      return std::min(weak+.5*total,margin+.5*second)+.5*(delta.e+delta.f);
   };
   int best=-1;
   double value=1.e-10;
   for(int j=0;j<k;++j)if(!used[j]){
      double v=rank(ins-loss[j]);
      if(v>value){best=j;value=v;}
   }
   int base=best;
   if(policy==2 || (policy==1 && base<0)){
      for(int j:touched){
          double v=rank(ins-loss[j]+recovered[j]);
          if(v>value){best=j;value=v;}
      }
   }
   if(best<0)continue;
   V delta=ins-loss[best]+recovered[best];
   if(base<0)++rescued;
   if(base!=best)++different;
   if(recovered[best].sum()>0.)++local;
   // The first six columns are the exact changes under W_s, W_r and
   // the per-node worst-case change on the interval, split by view.
   if(record){
      double *row=trace+10*changed;
      row[0]=delta.a;row[1]=delta.b;row[2]=delta.c;row[3]=delta.d;
      row[4]=delta.e;row[5]=delta.f;row[6]=best;
      row[7]=item.p.x;row[8]=item.p.y;row[9]=item.p.z;
   }
   cur=cur+delta;
   y[best]=item.p;
   used[best]=1;
   for(int j:lock[best])used[j]=1;
   for(int i:owned[best])h[i]=second[i];
   for(int j:touched)loss[j]=loss[j]-recovered[j];
   visit(item.p,[&](int i,double d){
      double v=hit(d);
      if(own[i]>=0 && !used[own[i]])second[i]=std::max(second[i],std::min(h[i],v));
      h[i]=std::max(h[i],v);
      if(own[i]>=0 && !used[own[i]] && v>=h[i])second[i]=h[i];
   });
   ++changed;
 }
 audit[0]=start.a;audit[1]=start.b;audit[2]=cur.a;audit[3]=cur.b;
 audit[4]=start.c;audit[5]=start.d;audit[6]=cur.c;audit[7]=cur.d;
 audit[8]=cur.e;audit[9]=cur.f;
 audit[10]=rescued;audit[11]=different;audit[12]=local;
 return changed;
}
