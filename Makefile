CXX ?= g++
MODULES = move guard mass eliminate complete move15 overlap19 accelerate kernel finish line dist19
all: $(MODULES:%=build/%.so)

build/accelerate.so: native/step.cpp
build/%.so: native/%.cpp
	mkdir -p build
	$(CXX) -std=c++17 -O3 -fPIC -shared $< -o $@

.PHONY: all test
test: all
	OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python test.py

build/eliminate.so: native/eliminate.cpp
	mkdir -p build
	$(CXX) -std=c++17 -O3 -I native/cy -fPIC -shared $< -o $@
build/complete.so: native/complete.cpp
	mkdir -p build
	$(CXX) -std=c++17 -O3 -ffp-contract=off -fPIC -shared $< -o $@
build/wlop: native/wlop.cpp
	mkdir -p build
	$(CXX) -std=c++17 -O3 -DNDEBUG -DCGAL_DISABLE_GMP $(CPPFLAGS) $< -o $@
EXTERNAL ?= external
wpd:
	mkdir -p build
	python native/wpdbuild.py "$(EXTERNAL)"
fusion:
	mkdir -p build
	python native/fusionbuild.py "$(EXTERNAL)/PointCloudSimplification"
	$(CXX) -std=c++20 -O3 -fpermissive build/port/main.cpp -o build/fusion $$(pkg-config --cflags --libs pcl_common pcl_kdtree pcl_features pcl_filters) -lfmt -lgomp
.PHONY: wpd fusion
