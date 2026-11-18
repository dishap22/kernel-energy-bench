# Convolution energy benchmark.
#   make                      # builds build/conv_bench for sm_89 (L40S) + sm_120 (RTX PRO 5000)
#   make ARCHS="89"           # L40S only (faster build)
#   make CUDNN=1              # add the forced cuDNN algorithms as extra variants; finds the cuDNN that torch
#                             # ships (nvidia-cudnn wheel) through PY, or set CUDNN_HOME=/path/with/include+lib
#   make NVML=0               # build without NVML (time-only, no energy)
#   make emu                  # CPU emulator test: runs every kernel without a GPU (g++ >= 11)
NVCC      ?= nvcc
CUDA_HOME ?= $(patsubst %/bin/nvcc,%,$(shell which $(NVCC) 2>/dev/null))
ARCHS     ?= 89 120
NVML      ?= 1
CUDNN     ?= 0
PY        ?= python3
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

ifeq ($(CUDNN),1)
  CUDNN_HOME ?= $(shell $(PY) -c "import nvidia.cudnn as c; print(list(c.__path__)[0])" 2>/dev/null)
  CUDNN_LIB  := $(firstword $(wildcard $(CUDNN_HOME)/lib/libcudnn.so.* $(CUDNN_HOME)/lib64/libcudnn.so.*))
  CUDNN_FLAGS := -DHAVE_CUDNN -I$(CUDNN_HOME)/include
  # nvcc rejects a versioned .so as an input file, so link it by exact name with -l:
  CUDNN_LIBS  := -L$(dir $(CUDNN_LIB)) -l:$(notdir $(CUDNN_LIB)) -Xlinker -rpath -Xlinker $(dir $(CUDNN_LIB))
endif

SRC := src/main.cu src/kernels.cu
HDR := src/common.cuh src/kernels.cuh src/energy.cuh src/emu.cuh

$(BUILD)/conv_bench: $(SRC) $(HDR)
	@mkdir -p $(BUILD)
ifeq ($(CUDNN),1)
	@test -n "$(CUDNN_LIB)" || { echo "cuDNN not found: set CUDNN_HOME or PY=<python with torch>"; exit 1; }
	@echo "cuDNN: $(CUDNN_LIB)"
endif
	$(NVCC) $(CXXFLAGS) $(GENCODE) $(NVML_FLAGS) $(CUDNN_FLAGS) -o $@ $(SRC) $(NVML_LIBS) $(CUDNN_LIBS)

# register / spill report per kernel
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
