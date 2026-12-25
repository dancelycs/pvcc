#include <algorithm>
#include <cmath>
#include <vector>
static inline double hit(double d){return std::clamp((100.-d)/80.,0.,1.);}
extern "C" double step18(int n,int k,const double* points,const double* w,const int* owner,
                         const double* distance,double* center,int* stats){
    std::vector<int> head(k,-1),next(n,-1);
    for(int i=0;i<n;++i)if(distance[i]<=100.){
        int j=owner[i]; next[i]=head[j];head[j]=i;
    }
    double total=0;
    for(int j=0;j<k;++j){
        double denom=0,dx[3]={},*c=center+3*j;
        for(int i=head[j];i>=0;i=next[i]){
            if(distance[i]<=20.||distance[i]>=100.)continue;
            const double a=w[i]/distance[i];
            denom+=a;
            for(int d=0;d<3;++d)dx[d]+=a*(points[3*i+d]-c[d]);
        }
        if(denom==0.){++stats[6];continue;}
        for(auto& d:dx)d/=denom;
        bool accepted=false;
        for(int t=0;t<5;++t){
            double gain=0.;
            for(int i=head[j];i>=0;i=next[i]){
                double d2=0.;
                for(int d=0;d<3;++d){
                    double u=points[3*i+d]-(c[d]+dx[d]);
                    d2+=u*u;
                }
                gain+=w[i]*(hit(std::sqrt(d2))-hit(distance[i]));
            }
            if(gain>1.e-13){
                for(int d=0;d<3;++d)c[d]+=dx[d];
                ++stats[t];total+=gain;accepted=true;break;
            }
            for(auto& d:dx)d*=.5;
        }
        if(!accepted)++stats[5];
    }
    return total;
}
