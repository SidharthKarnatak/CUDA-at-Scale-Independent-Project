NVCC ?= nvcc
ARCH ?= native
CXXFLAGS = -std=c++17 -O2 -arch=$(ARCH) -Iinclude -Ithird_party
LDFLAGS = -lnppif -lnppc -lnppial -lnppisu

pipeline: src/main.cu src/kernels.cu src/cpu_ref.cc
	$(NVCC) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)

lint:
	cpplint --filter=-legal/copyright,-build/include_subdir src/* include/*

clean:
	rm -f pipeline

.PHONY: lint clean
