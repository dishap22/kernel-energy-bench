# Softmax energy benchmark.
#   make                      # builds build/softmax_bench for sm_61 + sm_75
#   make ARCHS="75"           # Turing only (RTX 2080 Ti)
#   make ARCHS="61"           # Pascal only (GTX 1080 Ti)
#   make ARCHS="120" ...      # RTX 50-series (needs CUDA >= 12.8)
#   make NVML=0               # build without NVML (time-only, no energy)
#   make BUILD=build_61 ARCHS=61   # separate output dir per GPU arch (shared filesystems)
NVCC      ?= nvcc
CUDA_HOME ?= $(patsubst %/bin/nvcc,%,$(shell which $(NVCC) 2>/dev/null))
ARCHS     ?= 61 75
NVML      ?= 1
BUILD     ?= build

GENCODE := $(foreach a,$(ARCHS),-gencode arch=compute_$(a),code=sm_$(a))
CXXFLAGS := -O3 -std=c++14 -lineinfo -Xcompiler -pthread

ifeq ($(NVML),1)
  NVML_FLAGS := -I$(CUDA_HOME)/include
  # Link against the stub at build time; the real libnvidia-ml.so.1 is loaded from the
  # driver at run time (run on a GPU node).
  NVML_LIBS  := -L$(CUDA_HOME)/lib64/stubs -lnvidia-ml
else
  NVML_FLAGS := -DNO_NVML
  NVML_LIBS  :=
endif

SRC := src/main.cu src/kernels.cu
HDR := src/common.cuh src/kernels.cuh src/energy.cuh

$(BUILD)/softmax_bench: $(SRC) $(HDR)
	@mkdir -p $(BUILD)
	$(NVCC) $(CXXFLAGS) $(GENCODE) $(NVML_FLAGS) -o $@ $(SRC) $(NVML_LIBS)

clean:
	rm -rf build build_*

.PHONY: clean
