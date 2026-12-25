// Equivalent to sputils._fps_from_given_pc for nonempty unique matches.
// Compile without contraction to preserve the order of floating point operations.
#include <algorithm>
#include <limits>
#include <vector>
extern "C" void complete(int n, int k, int given, const double *x, int *ids){
    std::vector<double> dist(n,std::numeric_limits<double>::infinity());
    for(int j=0;j<k;++j){
        if(j>=given) ids[j]=std::max_element(dist.begin(),dist.end())-dist.begin();
        const double *p=x+3*ids[j];
        for(int i=0;i<n;++i){
            double a=p[0]-x[3*i], b=p[1]-x[3*i+1], c=p[2]-x[3*i+2];
            dist[i]=std::min(dist[i],a*a+b*b+c*c);
        }
    }
}
