CXX      := clang++
CXXFLAGS := -std=c++20 -O3 -ObjC++ -fobjc-arc -Wall -Wextra -Wno-unused-parameter
CPPXFLAGS := -std=c++20 -O3 -Wall -Wextra -Wno-unused-parameter -pthread
LDFLAGS  := -framework Metal -framework Foundation

.PHONY: all clean bench

all: build/glimmer_metal build/quantize_mgq build/quantize_gptq build/bench_m5_metal4

build:
	mkdir -p build

build/glimmer_metal: src/main.mm src/glimmer_model.mm src/glimmer_model.hpp src/safetensors.hpp src/mgq_format.hpp shaders/mg_common.h | build
	$(CXX) $(CXXFLAGS) src/main.mm src/glimmer_model.mm $(LDFLAGS) -o $@

build/quantize_mgq: tools/quantize_mgq.cpp src/mgq_format.hpp src/safetensors.hpp | build
	$(CXX) $(CPPXFLAGS) tools/quantize_mgq.cpp -o $@

build/quantize_gptq: tools/quantize_gptq.mm src/glimmer_model.mm src/glimmer_model.hpp src/safetensors.hpp src/mgq_format.hpp shaders/mg_common.h | build
	$(CXX) $(CXXFLAGS) tools/quantize_gptq.mm src/glimmer_model.mm $(LDFLAGS) -framework Accelerate -o $@

build/bench_m5_metal4: bench/bench_m5_metal4.mm | build
	$(CXX) $(CXXFLAGS) $< $(LDFLAGS) -o $@

bench: build/bench_m5_metal4
	./build/bench_m5_metal4

clean:
	rm -rf build
