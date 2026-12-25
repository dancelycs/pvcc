// Local XYZ-only interface to the unmodified CGAL 5.6 implementation.
#include <CGAL/Simple_cartesian.h>
#include <CGAL/wlop_simplify_and_regularize_point_set.h>
#include <vector>
#include <iostream>
#include <iterator>
#include <cstdlib>
int main(int argc,char** argv) {
    using Point=CGAL::Simple_cartesian<double>::Point_3;
    constexpr int n=16384; const int k=std::atoi(argv[1]); if(k!=400 && k!=800 && k!=1600) return 5;
    double v[3];
    std::vector<Point> input,output;
    for (int i=0;i<n;++i) {
        if(!std::cin.read(reinterpret_cast<char*>(v),sizeof(v))) return 2;
        input.emplace_back(v[0],v[1],v[2]);
    }
    std::srand(1907);
    CGAL::wlop_simplify_and_regularize_point_set<CGAL::Sequential_tag>(
      input,std::back_inserter(output),
      CGAL::parameters::select_percentage(100.*k/n).require_uniform_sampling(argc>2));
    if(output.size()!=k) return 3;
    for(const Point& p:output){
        double out[3]={p.x(),p.y(),p.z()};
        std::cout.write(reinterpret_cast<const char*>(out),sizeof(out));
    }
    return std::cout?0:4;
}
