#include <algorithm>
#include <array>
#include <cmath>
#include <unordered_map>
#include <vector>
struct Cell {
    int x,y,z;
    bool operator==(Cell b)const{return x==b.x&&y==b.y&&z==b.z;}
};
struct Hash {
    size_t operator()(Cell a) const {
        return (unsigned(a.x)*73856093u)^(unsigned(a.y)*19349663u)^(unsigned(a.z)*83492791u);
    }
};
// The grid below only indexes neighbors. Weights depend on displacements.
extern "C" void overlaps(int n,const double* p,double h,double* counts,double* mean){
    std::unordered_map<Cell,std::vector<int>,Hash> cells;
    cells.reserve(n);
    for(int i=0;i<n;++i){
        const double* a=p+3*i;
        cells[{int(floor(a[0]/h)),int(floor(a[1]/h)),int(floor(a[2]/h))}].push_back(i);
        counts[i]=1;
        for(int j=0;j<3;++j) mean[3*i+j]=a[j];
    }
    for(const auto& el:cells){
        auto c=el.first;
        for(int dx=0;dx<=1;++dx)for(int dy=-1;dy<=1;++dy)for(int dz=-1;dz<=1;++dz){
            if(dx==0&&(dy<0||(dy==0&&dz<0)))continue;
            auto other=cells.find({c.x+dx,c.y+dy,c.z+dz});
            if(other==cells.end())continue;
            for(int i:el.second)for(int j:other->second){
                if(!dx&&!dy&&!dz&&j<=i)continue;
                const double* a=p+3*i;const double* b=p+3*j;
                double x=h-std::abs(a[0]-b[0]); if(x<=0)continue;
                double y=h-std::abs(a[1]-b[1]); if(y<=0)continue;
                double z=h-std::abs(a[2]-b[2]); if(z<=0)continue;
                double w=x*y*z/(h*h*h);
                counts[i]+=w;counts[j]+=w;
                for(int l=0;l<3;++l){
                    mean[3*i+l]+=w*b[l];mean[3*j+l]+=w*a[l];
                }
            }
        }
    }
    for(int i=0;i<n;++i)for(int l=0;l<3;++l)mean[3*i+l]/=counts[i];
}
