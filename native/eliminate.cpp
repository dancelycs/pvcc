#include "cyVector.h"
#include "cySampleElim.h"
#include <vector>
extern "C" void eliminate(int n,const double* p,int k,double area,double* out){
    using Vec=cy::Vec3d;
    cy::WeightedSampleElimination<Vec, double, 3, int> wse;
    std::vector<Vec> src(n),dst(k);
    for(int i=0;i<n;i++)src[i]=Vec(p[3*i],p[3*i+1],p[3*i+2]);
    double d=2*wse.GetMaxPoissonDiskRadius(2,k,area);
    wse.Eliminate(src.data(),n,dst.data(),k,false,d,2);
    for(int j=0;j<k;j++)for(int t=0;t<3;t++)out[3*j+t]=dst[j][t];
}
