"""Linux adapter to upstream WPD. Keep the checkout untouched."""

import subprocess as sp
import sys
from pathlib import Path

upstream = Path(sys.argv[1]).resolve()
cache = Path(__file__).resolve().parents[1] / "build"
for name, tag in [
    ("wpd", "1e7bdce35b4f0b5476feaf4439013ca9ad77cb2d"),
    ("vcglib", "c3410d88322d43a84b312620bf372f14afaebf86"),
]:
    assert (
        sp.check_output(
            ["git", "-c", "safe.directory=" + str(upstream / name), "rev-parse", "HEAD"],
            cwd=upstream / name,
            text=True,
        ).strip()
        == tag
    )
src = upstream / "wpd/WPD-VSProj/WPDV2"
for f in [
    "PCSimplification.h",
    "PcLoad.hpp",
    "voronoi_calculate.hpp",
    "PCSimplification.cpp",
    "mainExe.cpp",
]:
    s = (src / f).read_text(encoding="gbk", errors="replace").replace("CV_AA", "cv::LINE_AA")
    if f == "PCSimplification.cpp":
        s = (
            s[: s.index("int PCSimplification::doSimplification()")]
            + """
int PCSimplification::doSimplification() {
    filePath_ = fileBase_;
    savePath_ = saveBase_;
    PointCloudSimplification();
    return 0;
}
"""
        )
    (cache / f).write_text(s)
flags = sp.check_output(
    "pkg-config --cflags --libs pcl_surface pcl_filters pcl_features opencv4".split(), text=True
).split()
sp.run(
    [
        "g++",
        "-std=c++17",
        "-O2",
        "-DNDEBUG",
        "-I" + str(upstream / "vcglib"),
        "-include",
        "pcl/point_types.h",
        "-include",
        "pcl/point_cloud.h",
        "PCSimplification.cpp",
        "mainExe.cpp",
        str(upstream / "vcglib/wrap/ply/plylib.cpp"),
        "-o",
        "wpd_cli",
        *flags,
    ],
    cwd=cache,
    check=True,
)
