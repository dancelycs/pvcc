#include <algorithm>
#include <vector>
#include <cmath>
struct Entry { int id; double response; };
// Every vertex is an original site or an alternative. Ranges use the same
// normalized probability weights as the independent KD-tree evaluator.
extern "C" int compose15(int n,int m,int k,int len,const int* ptr,const int* col,
        const double* v,const double* w,const int* src,const int* dst,const int* order,
        const double* delta,const double* prior,int update,int* out,double* margins) {
    std::vector<std::vector<Entry>> edge(n);
    std::vector<unsigned char> on(m);
    std::vector<double> best(n,0.);
    for(int i=0;i<m;i++){
        on[i]=(i<k);
        for(int a=ptr[i];a<ptr[i+1];a++){
            edge[col[a]].push_back({i,v[a]});
            if(i<k)best[col[a]]=std::max(best[col[a]],v[a]);
        }
    }
    for(int i=0;i<k;i++)out[i]=i;
    int changed=0;
    for(int r=0;r<len;r++){
        int j=order[r],u=src[j],z=dst[j];
        if(!on[u]||on[z]||prior[j]<=0.)continue;
        double diff=0.;
        on[u]=false;
        std::vector<Entry> undo;
        for(int a=ptr[u];a<ptr[u+1];a++){
            int t=col[a];
            if(v[a]<best[t])continue;
            double val=0;
            for(auto e:edge[t])if(on[e.id])val=std::max(val,e.response);
            if(val==best[t])continue;
            undo.push_back({t,best[t]});
            diff+=w[t]*(val-best[t]); best[t]=val;
        }
        for(int a=ptr[z];a<ptr[z+1];a++){
            int t=col[a];
            diff+=w[t]*std::max(0.,v[a]-best[t]);
        }
        double margin=prior[j]+(update?diff-delta[j]:0.);
        if(margin<=1e-12){
            for(auto e:undo)best[e.id]=e.response;
            on[u]=true;
            continue;
        }
        for(int a=ptr[z];a<ptr[z+1];a++){
            int t=col[a];
            best[t]=std::max(best[t],v[a]);
        }
        on[z]=true;
        out[u]=z;
        margins[j]=diff;
        changed++;
    }
    return changed;
}
