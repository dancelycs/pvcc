#include <algorithm>
#include <cmath>
#include <cstdint>
#include <queue>
#include <vector>
#include <unordered_map>
using namespace std;
// Grid cell centers with spacing h. Coordinates below are in grid units.
extern "C" int mass(int n,const double* p,double h,double* all,double* shared){
    using Key=uint64_t;
    unordered_map<Key,int> counts;
    counts.reserve(n*24);
    vector<Key> hits;
    hits.reserve(n*34);
    vector<int> cut(n+1);
    for(int i=0;i<n;i++){
        double x=p[3*i]/h-.5,y=p[3*i+1]/h-.5,z=p[3*i+2]/h-.5;
        if(max({abs(x),abs(y),abs(z)})>1000000) return -1;
        for(int a=ceil(x-2);a<=x+2;a++)
        for(int b=ceil(y-2);b<=y+2;b++)
        for(int c=ceil(z-2);c<=z+2;c++){
            if((x-a)*(x-a)+(y-b)*(y-b)+(z-c)*(z-c)>4)continue;
            Key v=(Key(a+1000010)<<42)|(Key(b+1000010)<<21)|Key(c+1000010);
            ++counts[v];hits.push_back(v);
        }
        cut[i+1]=hits.size();
    }
    for(int i=0;i<n;i++){
        all[i]=shared[i]=0;
        for(int j=cut[i];j<cut[i+1];j++){
            int m=counts.at(hits[j]);
            all[i]+=1./m;
            if(m>=2)shared[i]+=1./m;
        }
    }
    return counts.size();
}
