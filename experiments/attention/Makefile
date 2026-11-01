# Attention energy benchmark.
#   make                      # builds build/attention_bench for sm_89 (L40S) + sm_120 (RTX PRO 5000)
#   make ARCHS="89"           # L40S only (faster build)
#   make ARCHS="80 86"        # A100 / RTX 30xx. A5 needs sm_70+, A6-A8 need sm_80+ (skipped below that)
#   make NVML=0               # build without NVML (time-only, no energy)
#   make emu                  # CPU emulator test: runs every kernel without a GPU (g++ >= 11)
NVCC      ?= nvcc
CUDA_HOME ?= $(patsubst %/bin/nvcc,%,$(shell which $(NVCC) 2>/dev/null))
ARCHS     ?= 89 120
NVML      ?= 1
BUILD     ?= build

GENCODE := $(foreach a,$(ARCHS),-gencode arch=compute_$(a),code=sm_$(a))
CXXFLAGS := -O3 -std=c++17 -lineinfo -Xcompiler -pthread

ifeq ($(NVML),1)
  NVML_FLAGS := -I$(CUDA_HOME)/include
  NVML_LIBS  := -L$(CUDA_HOME)/lib64/stubs -lnvidia-ml
else
  NVML_FLAGS := -DNO_NVML
  NVML_LIBS  :=
endif

SRC := src/main.cu src/kernels.cu
HDR := src/common.cuh src/kernels.cuh src/energy.cuh src/emu.cuh

$(BUILD)/attention_bench: $(SRC) $(HDR)
	@mkdir -p $(BUILD)
	$(NVCC) $(CXXFLAGS) $(GENCODE) $(NVML_FLAGS) -o $@ $(SRC) $(NVML_LIBS)

# register / spill report per kernel (useful for the A3/A4 D=128 spill discussion)
ptxas: src/kernels.cu $(HDR)
	$(NVCC) $(CXXFLAGS) $(GENCODE) -Xptxas -v -c src/kernels.cu -o /dev/null

emu: $(BUILD)/test_emu
	$(BUILD)/test_emu

$(BUILD)/test_emu: emu/test_emu.cpp src/kernels.cu src/kernels.cuh src/emu.cuh
	@mkdir -p $(BUILD)
	g++ -std=c++20 -O1 -DEMU -pthread -o $@ emu/test_emu.cpp

clean:
	rm -rf build build_*

.PHONY: clean emu ptxas
