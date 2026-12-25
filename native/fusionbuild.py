"""Build an XYZ stream harness for the authors' console example."""

import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
out = Path(__file__).resolve().parents[1] / "build/port"
out.mkdir(exist_ok=True)
for src in (root / "PointCloudSimplification.Core").iterdir():
    if src.suffix not in (".hpp", ".h") and src.name != "LICENSE":
        continue
    try:
        text = src.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        text = src.read_text(encoding="gb18030")
    text = text.replace(
        "localtime_s(&localTime, &now) != 0", "localtime_r(&now, &localTime) == nullptr"
    )
    text = text.replace("throw std::exception(", "throw std::runtime_error(")
    text = text.replace("std::format(", "fmt::format(")
    (out / src.name).write_text(text)
example = (root / "PointCloudSimplification.Console/main.cpp").read_text(encoding="utf-8-sig")
config = example[
    example.index("  // Simplification parameters") : example.index("  auto start")
].replace("args.TotalTargetNum = 3595;", "args.TotalTargetNum = k;")
(out / "main.cpp").write_text(
    """#include <fmt/core.h>
#include <iomanip>
#include "pch.h"
#include "Shared.hpp"
#include "ProcessFlow.hpp"
float globalCurrentLength=0;
unique_ptr<SharedStream> logger;
bool writeResult=false;

int main(int argc, char** argv){
  if(argc!=2 && argc!=3)return 1;
  int k=std::stoi(argv[1]);
  if(k!=200 && k!=400 && k!=800 && k!=1600)return 2;
  PointCloud<PointXYZ>::Ptr original(new PointCloud<PointXYZ>);
  float v[3];
  for(int j=0;j<(argc==3 ? 8192 : 16384);++j){
    if(!std::cin.read((char*)v,sizeof(v)))return 3;
    original->emplace_back(v[0],v[1],v[2]);
  }
  auto before=std::cout.rdbuf(std::cerr.rdbuf());
"""
    + config
    + """
  processFlow.Process(simplified);
  std::cout.rdbuf(before);
  if(simplified->size()!=k){std::cerr<<"size "<<simplified->size()<<std::endl;return 4;}
  for(auto& p:*simplified) {
    v[0]=p.x; v[1]=p.y; v[2]=p.z;
    std::cout.write((char*)v,sizeof(v));
  }
  return 0;
}
"""
)
