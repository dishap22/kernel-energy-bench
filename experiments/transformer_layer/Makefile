# Transformer-layer energy benchmark (per-kernel SM count x clock).
#   make                      # builds build/block_bench for sm_89 (L40S) + sm_120 (RTX PRO 5000)
#   make ARCHS="89"           # L40S only (faster build)
#   make emu                  # CPU emulator test of the new kernels (g++ >= 11)
# Needs cuBLAS (CUDA toolkit lib64) and NVML. No -lcuda: driver calls go through cudaGetDriverEntryPointByVersion.
NVCC      ?= nvcc
CUDA_HOME ?= $(patsubst %/bin/nvcc,%,$(shell which $(NVCC) 2>/dev/null))
ARCHS     ?= 89 120
NVML      ?= 1
BUILD     ?= build

GENCODE := $(foreach a,$(ARCHS),-gencode arch=compute_$(a),code=sm_$(a))
CXXFLAGS := -O3 -std=c++17 -lineinfo -Xcompiler -pthread -I$(CUDA_HOME)/include
LIBS := -L$(CUDA_HOME)/lib64 -L$(CUDA_HOME)/lib -lcublas -lcublasLt -Xlinker -rpath=$(CUDA_HOME)/lib64

ifeq ($(NVML),1)
  LIBS += -L$(CUDA_HOME)/lib64/stubs -lnvidia-ml
else
  CXXFLAGS += -DNO_NVML
endif

HDR := src/common.cuh src/energy.cuh src/emu.cuh src/rowops.cuh src/permute.cuh src/decode.cuh src/gctx.cuh src/attn/kernels.cuh

$(BUILD)/block_bench: src/main.cu src/attn/kernels.cu $(HDR)
	@mkdir -p $(BUILD)
	$(NVCC) $(CXXFLAGS) $(GENCODE) -o $@ src/main.cu src/attn/kernels.cu $(LIBS)

emu: $(BUILD)/test_emu
	$(BUILD)/test_emu

$(BUILD)/test_emu: emu/test_emu.cpp src/rowops.cuh src/permute.cuh src/emu.cuh
	@mkdir -p $(BUILD)
	g++ -std=c++20 -O1 -DEMU -pthread -o $@ emu/test_emu.cpp

clean:
	rm -rf build

.PHONY: clean emu
