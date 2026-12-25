// Same bounded nearest-neighbor assignment and original displacement rule.
// Cache observation buckets across iterations, so only sites need reindexing.
#include "step.cpp"
#include <unordered_map>
#include <cstdint>
#include <array>
namespace {
constexpr int64_t stride=1LL<<20;
int64_t key(const double* q) {
  return (int64_t(std::floor(q[0]/100))*stride+int64_t(std::floor(q[1]/100)))*stride+int64_t(std::floor(q[2]/100));
}
}
extern "C" void accelerate23(int n,int k,const double* p,const double* w,double* y){
    std::unordered_map<int64_t,int> index;
    std::vector<int> id(n),owner(n);
    for(int i=0;i<n;i++)id[i]=index.emplace(key(p+i*3),int(index.size())).first->second;
    std::vector<std::vector<int>> rows(index.size());
    std::vector<double> d(n);
    int stats[7]={};
    for(int t=0;t<5;t++){
        for(auto& r:rows)r.clear();
        for(int j=0;j<k;j++){
            auto base=key(y+j*3);
            for(int a=-1;a<=1;a++)for(int b=-1;b<=1;b++)for(int c=-1;c<=1;c++){
                auto it=index.find(base+(a*stride+b)*stride+c);
                if(it!=index.end())rows[it->second].push_back(j);
            }
        }
        for(int i=0;i<n;i++){
            int winner=k;
            double best=10000.;
            for(int j:rows[id[i]]){
                double a=p[i*3]-y[j*3],b=p[i*3+1]-y[j*3+1],c=p[i*3+2]-y[j*3+2];
                double dist=a*a+b*b+c*c;
                if(dist<best){best=dist;winner=j;}
            }
            d[i]=winner<k?std::sqrt(best):1e99;
            owner[i]=winner;
        }
        step18(n,k,p,w,owner.data(),d.data(),y,stats);
    }
}
