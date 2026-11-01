# SM-count (software DVFS) energy benchmark for memory-bound row ops.
#   make                      # builds build/smthrottle for sm_89 (L40S) + sm_120 (RTX PRO 5000)
#   make ARCHS="89"           # L40S only (faster build)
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

SRC := src/main.cu
HDR := src/common.cuh src/kernels.cuh src/decode.cuh src/energy.cuh src/emu.cuh

all: $(BUILD)/smthrottle $(BUILD)/decode_bench

$(BUILD)/smthrottle: $(SRC) $(HDR)
	@mkdir -p $(BUILD)
	$(NVCC) $(CXXFLAGS) $(GENCODE) $(NVML_FLAGS) -o $@ $(SRC) $(NVML_LIBS)

$(BUILD)/decode_bench: src/decode_main.cu $(HDR)
	@mkdir -p $(BUILD)
	$(NVCC) $(CXXFLAGS) $(GENCODE) $(NVML_FLAGS) -o $@ src/decode_main.cu $(NVML_LIBS)

emu: $(BUILD)/test_emu $(BUILD)/test_decode
	$(BUILD)/test_emu && $(BUILD)/test_decode

$(BUILD)/test_emu: emu/test_emu.cpp src/kernels.cuh src/emu.cuh
	@mkdir -p $(BUILD)
	g++ -std=c++20 -O1 -DEMU -pthread -o $@ emu/test_emu.cpp

$(BUILD)/test_decode: emu/test_decode.cpp src/decode.cuh src/emu.cuh
	@mkdir -p $(BUILD)
	g++ -std=c++20 -O1 -DEMU -pthread -o $@ emu/test_decode.cpp

clean:
	rm -rf build build_*

.PHONY: all clean emu
