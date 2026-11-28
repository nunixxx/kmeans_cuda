CC ?= gcc
NVCC ?= nvcc
CFLAGS ?= -O2 -std=c11
NVCCFLAGS ?= -O2 -std=c++14
LDLIBS ?= -lm
ARGS ?= 2000000 8 16 100 42

ifeq ($(OS),Windows_NT)
EXE_EXT := .exe
CL_X64_POSIX := $(shell /usr/bin/find "/c/Program Files (x86)/Microsoft Visual Studio" -path "*/bin/Hostx64/x64/cl.exe" 2>/dev/null | /usr/bin/sed -n 1p)
ifneq ($(CL_X64_POSIX),)
CL_DIR_POSIX := $(shell /usr/bin/dirname '$(CL_X64_POSIX)')
NVCC_HOST := -ccbin "$(shell cygpath -w '$(CL_DIR_POSIX)')"
endif
else
EXE_EXT :=
endif

SEQ_SRC := src/kmeans.c
CUDA_SRC := src/kmeans_cuda.cu
SEQ_BIN := src/kmeans$(EXE_EXT)
CUDA_BIN := src/kmeans_cuda$(EXE_EXT)
TESTS := 100000 250000 500000 1000000 2500000

NVCC_VERSION := $(shell $(NVCC) --version 2>&1)
ifneq ($(findstring Cuda compilation tools,$(NVCC_VERSION)),)
NVCC_AVAILABLE := yes
endif

.PHONY: all sequential cuda run run-sequential run-cuda bench clean

all: sequential

ifeq ($(NVCC_AVAILABLE),yes)
all: cuda
endif

sequential: $(SEQ_BIN)

$(SEQ_BIN): $(SEQ_SRC)
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)

ifeq ($(NVCC_AVAILABLE),yes)
cuda: $(CUDA_BIN)

$(CUDA_BIN): $(CUDA_SRC)
	$(NVCC) $(NVCCFLAGS) $(NVCC_HOST) $< -o $@
else
cuda:
	@echo "nvcc nao encontrado; versao CUDA ignorada"
endif

run: all
	@echo "--- Sequencial ---"
	$(SEQ_BIN) $(ARGS)
ifeq ($(NVCC_AVAILABLE),yes)
	@echo "--- CUDA ---"
	$(CUDA_BIN) $(ARGS)
else
	@echo "nvcc nao encontrado; executando apenas a versao sequencial"
endif

run-sequential: sequential
	$(SEQ_BIN) $(ARGS)

ifeq ($(NVCC_AVAILABLE),yes)
run-cuda: cuda
	$(CUDA_BIN) $(ARGS)
else
run-cuda:
	@echo "nvcc nao encontrado; versao CUDA ignorada"
endif

bench: all
	@mkdir -p results/sequential
	@set -e; i=1; for n in $(TESTS); do \
		echo "T$$i sequencial: n=$$n"; \
		$(SEQ_BIN) $$n 8 16 100 42 > results/sequential/T$$i.txt; \
		i=$$((i + 1)); \
	done
ifeq ($(NVCC_AVAILABLE),yes)
	@mkdir -p results/cuda
	@set -e; i=1; for n in $(TESTS); do \
		echo "T$$i CUDA: n=$$n"; \
		$(CUDA_BIN) $$n 8 16 100 42 > results/cuda/T$$i.txt; \
		i=$$((i + 1)); \
	done
else
	@echo "nvcc nao encontrado; resultados CUDA nao gerados"
endif

clean:
	$(RM) $(SEQ_BIN) $(CUDA_BIN)
