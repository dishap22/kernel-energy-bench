#!/bin/sh
# builds build/libours.so: our attention, decode, layer and co-location kernels with a plain C API (block/src/keb_api.cu)
#   sh keb_ours/build.sh            # for the GPU in this machine
#   ARCHS="89 120" sh keb_ours/build.sh
#   BLOCK=experiments/transformer_layer sh experiments/keb_integration/build.sh   # inside kernel-energy-bench,
#                                       # where the block/ sources live in experiments/transformer_layer
HERE=$(cd "$(dirname "$0")" && pwd); TOP=$(dirname "$HERE")
BLOCK=${BLOCK:-$TOP/block}
[ -f "$BLOCK/src/keb_api.cu" ] || { echo "no $BLOCK/src/keb_api.cu (set BLOCK=... to the folder holding src/keb_api.cu)"; exit 1; }
for d in "$(dirname "$(command -v nvcc 2>/dev/null)" 2>/dev/null)" /usr/local/cuda/bin $(ls -d /usr/local/cuda-1*/bin 2>/dev/null | sort -rV); do
  [ -n "$d" ] && [ -x "$d/nvcc" ] && { CUDA_BIN=$d; break; }
done
[ -n "$CUDA_BIN" ] || { echo "no nvcc found: put your CUDA bin folder on PATH"; exit 1; }
CUDA_HOME=${CUDA_BIN%/bin}
if [ -z "$ARCHS" ]; then
  ARCHS=$(nvidia-smi -i "${DEV:-0}" --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d '. ')
  [ -n "$ARCHS" ] || ARCHS=89
fi
GEN=""; for a in $ARCHS; do GEN="$GEN -gencode arch=compute_$a,code=sm_$a"; done
mkdir -p "$HERE/build"
set -x
"$CUDA_BIN/nvcc" -O3 -std=c++17 -lineinfo -shared -Xcompiler -fPIC -Xcompiler -pthread $GEN -I"$CUDA_HOME/include" \
  -o "$HERE/build/libours.so" "$BLOCK/src/keb_api.cu" "$BLOCK/src/attn/kernels.cu" \
  -L"$CUDA_HOME/lib64" -L"$CUDA_HOME/lib" -lcublas -lcublasLt -L"$CUDA_HOME/lib64/stubs" -lnvidia-ml \
  -Xlinker -rpath="$CUDA_HOME/lib64"
