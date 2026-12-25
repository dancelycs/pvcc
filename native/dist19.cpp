// Exact nearest distance, capped at 100 mm, for several estimators on identical probes.
#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <vector>
#include <cstdint>
struct V{double x,y,z;};
constexpr int64_t S=1LL<<20;
static int64_t code(const double* p){
    return int64_t(std::floor(p[0]/100.))*S*S+int64_t(std::floor(p[1]/100.))*S+int64_t(std::floor(p[2]/100.));
}
extern "C" void capped(int n,int m,int k,const double* p,const double* sites,double* out){
    std::unordered_map<int64_t,int> cells;
    std::vector<int> id(n);
    for(int i=0;i<n;++i)id[i]=cells.emplace(code(p+3*i),int(cells.size())).first->second;
    std::vector<std::vector<V>> cand(cells.size());
    for(int a=0;a<m;++a){
        for(auto& v:cand)v.clear();
        for(int j=0;j<k;++j){
            auto q=sites+3*(k*a+j); int64_t key=code(q);
            for(int i=-1;i<=1;++i)for(int l=-1;l<=1;++l)for(int r=-1;r<=1;++r){
                auto it=cells.find(key+i*S*S+l*S+r);
                if(it!=cells.end())cand[it->second].push_back({q[0],q[1],q[2]});
            }
        }
        for(int i=0;i<n;++i){
            double best=10000.;
            for(const auto& v:cand[id[i]]){
                double x=v.x-p[3*i], y=v.y-p[3*i+1], z=v.z-p[3*i+2];
                best=std::min(best,x*x+y*y+z*z);
            }
            out[size_t(a)*n+i]=std::sqrt(best);
        }
    }
}
