# K-Means — Implementação Sequencial (C) e Paralela (CUDA)

Este projeto implementa o algoritmo K-means (Lloyd) com geração de dataset sintético reproduzível, inicialização de centroides sem reposição e critério de parada por deslocamento máximo (`1e-4`). A versão sequencial executa integralmente na CPU; a versão paralela executa as três fases do algoritmo na GPU com CUDA.

---

## Arquivos

* `src/kmeans.c` — Implementação sequencial em C11 executada na CPU.
* `src/kmeans_cuda.cu` — Implementação paralela em CUDA C++ (1 thread por ponto, blocos de 256).
* `Makefile` — Automatiza a compilação com otimização (`-O2`), detecta `nvcc` e fornece os alvos `run` e `bench`.
* `executar.sh` — Script para compilar, executar e gerar benchmarks em ambiente Linux/MSYS2.
* `executar.bat` — Script equivalente para ambiente Windows.
* `README.md` — Documento de instruções.
* `results/sequential/T1.txt` ... `T5.txt` — Saídas registradas da versão sequencial.
* `results/cuda/T1.txt` ... `T5.txt` — Saídas registradas da versão CUDA.

---

## Algoritmo e paralelismo

Cada iteração possui três fases:

1. **Atribuição** `O(n*k*d)` — cada ponto recebe o centroide de menor distância euclidiana ao quadrado. Na GPU, uma thread processa um ponto e acumula o SSE com `atomicAdd`.
2. **Acumulação** `O(n*d)` — as coordenadas dos pontos são somadas por cluster. Na GPU, `atomicAdd` evita corridas entre threads do mesmo cluster.
3. **Atualização** `O(k*d)` — uma thread por cluster calcula a nova média. O maior deslocamento é reduzido com `atomicMax` sobre a representação em bits do valor; a convergência ocorre quando `sqrt(max_shift) < 1e-4`.

O dataset e os centroides iniciais são gerados pelas mesmas funções nas duas versões, com o mesmo `seed`, permitindo comparar SSE e centroides.

---

## Arquivos de Entrada e Saída

* **Entradas:** não há arquivos externos. Os parâmetros são passados por linha de comando:

  `programa [n_points] [n_dims] [k] [max_iter] [seed]`

  Valores padrão do código: `200000 4 8 100 42`.
  `make run`, `executar.sh` e `executar.bat` usam `2000000 8 16 100 42` quando nenhum argumento é informado. Para outros valores: `make run ARGS="100000 8 16 100 42"`.

* **Saídas geradas após a execução:** impressas na saída padrão: parâmetros, número de iterações, SSE, tempo total, tempo das três fases e os centroides finais.
* **Saídas geradas por `make bench` / `--bench`:** `results/sequential/T1.txt` a `T5.txt` e, quando CUDA está disponível, `results/cuda/T1.txt` a `T5.txt`. Os arquivos são sobrescritos com a saída padrão dos programas em UTF-8.

Os cenários de benchmark usam `d=8`, `k=16`, `max_iter=100`, `seed=42` e os seguintes valores de `n_points`:

| Teste | `n_points` |
|---|---:|
| T1 | 100000 |
| T2 | 250000 |
| T3 | 500000 |
| T4 | 1000000 |
| T5 | 2500000 |

---

## Requisitos e ambiente de execução

- Sistema operacional: Windows 10/11 ou Linux.
- Google Colab: runtime GPU com NVIDIA compute capability 6.0 ou superior (T4, A100 ou L4).
- Compilador C: GCC com suporte a C11 (Recomenda-se MSYS2/MinGW no Windows).
- GNU Make.
- CUDA Toolkit: 13.5.
- Compilador host CUDA no Windows: `cl.exe` x64 do Visual Studio/BuildTools no `PATH` ou instalado em `C:\Program Files (x86)\Microsoft Visual Studio`.
- NVIDIA Driver: versão 621.24 ou compatível com CUDA 13.5.
- GPU: NVIDIA com compute capability 6.0 ou superior (necessário para `atomicAdd` de `double`).
- Ambiente verificado: NVIDIA GeForce RTX 3050 (compute capability 8.6), CUDA 13.5 e driver 621.40.

---

## Execução

### Linux / MSYS2

Pré-requisitos para a versão sequencial:

- GNU Make;
- compilador C com suporte a C11.

Para a versão CUDA:

- driver NVIDIA compatível;
- CUDA Toolkit com `nvcc`;
- GPU NVIDIA compatível.

Na pasta do projeto, execute:

`make run`

Ou:

```bash
chmod +x executar.sh
./executar.sh
```

Para parâmetros personalizados:

```bash
./executar.sh 100000 8 16 100 42
```

Para gerar T1–T5 e sobrescrever os arquivos em `results/`:

```bash
make bench
```

Ou:

```bash
./executar.sh --bench
```

Nota: se `nvcc` não estiver disponível, a versão sequencial continua sendo compilada e executada, e os arquivos CUDA do benchmark não são gerados.

### Windows

Pré-requisitos para a versão sequencial:

- GNU Make e `gcc` do MSYS2/MinGW no `PATH`.

Para a versão CUDA:

- driver NVIDIA compatível;
- CUDA Toolkit com `nvcc` no `PATH`;
- GPU NVIDIA compatível.

Na pasta do projeto, execute:

```bat
executar.bat
```

Com parâmetros personalizados:

```bat
executar.bat 100000 8 16 100 42
```

Para gerar T1–T5:

```bat
executar.bat --bench
```

Também é possível usar `make run` e `make bench` em um terminal MSYS2. O Makefile e os scripts localizam automaticamente o `cl.exe` x64 do Visual Studio/BuildTools quando ele não está no `PATH`; como alternativa, abra um `x64 Native Tools Command Prompt`. O arquivo BAT compila e executa a versão sequencial; se `nvcc` estiver disponível, também compila e executa a versão CUDA. Sem CUDA, a versão sequencial continua sendo executada.

### Google Colab

No Colab, ative a GPU em `Runtime → Alterar tipo de runtime → GPU`. As GPUs T4, A100 e L4 atendem ao requisito de compute capability 6.0 ou superior.

Envie o projeto como arquivo ZIP:

```python
from google.colab import files
files.upload()
```

```python
!mkdir -p /content/project
!unzip -q "/content/Trabalho 2.zip" -d /content/project
%cd "/content/project/Trabalho 2"
```

Se o ZIP tiver outro nome, ajuste o caminho. Como alternativa, use o Google Drive:

```python
from google.colab import drive
drive.mount('/content/drive')
```

```python
%cd "/content/drive/MyDrive/Trabalho 2"
```

Verifique o ambiente:

```python
!nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv
!gcc --version | head -n 1
!make --version | head -n 1
```

Se `nvcc` não estiver no `PATH`, mas estiver instalado em `/usr/local/cuda/bin`:

```python
import os, shutil
if shutil.which("nvcc") is None and os.path.exists("/usr/local/cuda/bin/nvcc"):
    os.environ["PATH"] = "/usr/local/cuda/bin:" + os.environ["PATH"]
```

```python
!nvcc --version
```

Compile e faça um teste rápido:

```python
!make clean
!make all
!make run ARGS="10000 4 4 5 42"
```

Para o teste padrão (`2000000 8 16 100 42`):

```python
!make run
```

Para gerar T1–T5:

```python
!make bench
```

Os resultados ficam em `results/sequential` e `results/cuda`. Como o armazenamento do Colab é efêmero, baixe os arquivos ou copie-os para o Drive:

```python
from google.colab import files
import glob
for path in sorted(glob.glob("results/*/T*.txt")):
    files.download(path)
```

Nota: em Linux o Makefile não usa a detecção de `cl.exe` do Windows. Se `nvcc` não estiver disponível, a versão sequencial continua sendo executada; se a GPU tiver compute capability menor que 6.0, a versão CUDA falha. A versão do CUDA Toolkit no Colab pode ser diferente da 13.5, mas o código usa apenas APIs CUDA estáveis.

---

## Compilação manual

```bash
make sequential
make cuda
```

Os binários são gerados em `src/kmeans` (`src/kmeans.exe` no Windows) e `src/kmeans_cuda` (`src/kmeans_cuda.exe` no Windows). Para remover os binários:

```bash
make clean
```
