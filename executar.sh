#!/bin/bash
set -e

bench=0
default_args=(2000000 8 16 100 42)
run_args=()

for arg in "$@"; do
  if [ "$arg" = "--bench" ]; then
    bench=1
  else
    run_args+=("$arg")
  fi
done

if [ ${#run_args[@]} -eq 0 ]; then
  run_args=("${default_args[@]}")
fi

if ! command -v gcc >/dev/null 2>&1; then
  echo "gcc nao encontrado no PATH."
  exit 1
fi

if ! command -v make >/dev/null 2>&1; then
  echo "make nao encontrado no PATH."
  exit 1
fi

if [ "$bench" -eq 1 ]; then
  make bench
  exit 0
fi

make sequential

seq_bin="src/kmeans"
cuda_bin="src/kmeans_cuda"

if [ -f "src/kmeans.exe" ]; then
  seq_bin="src/kmeans.exe"
fi

if [ -f "src/kmeans_cuda.exe" ]; then
  cuda_bin="src/kmeans_cuda.exe"
fi

echo "--- Sequencial ---"
"$seq_bin" "${run_args[@]}"

if command -v nvcc >/dev/null 2>&1; then
  make cuda
  echo "--- CUDA ---"
  "$cuda_bin" "${run_args[@]}"
else
  echo "nvcc nao encontrado; versao CUDA ignorada."
fi
