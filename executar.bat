@echo off
setlocal EnableDelayedExpansion

set "bench=0"
set "run_args="

for %%A in (%*) do (
  if /I "%%~A"=="--bench" (
    set "bench=1"
  ) else (
    set "run_args=!run_args! %%~A"
  )
)

where gcc >NUL 2>NUL
if errorlevel 1 (
  echo gcc nao encontrado no PATH.
  exit /b 1
)

where make >NUL 2>NUL
if errorlevel 1 (
  echo make nao encontrado no PATH.
  exit /b 1
)

if "!bench!"=="1" (
  make bench
  exit /b !errorlevel!
)

make sequential
if errorlevel 1 exit /b 1

echo --- Sequencial ---
src\kmeans.exe !run_args!
if errorlevel 1 exit /b 1

where nvcc >NUL 2>NUL
if errorlevel 1 (
  echo nvcc nao encontrado; versao CUDA ignorada.
  exit /b 0
)

make cuda
if errorlevel 1 exit /b 1

echo --- CUDA ---
src\kmeans_cuda.exe !run_args!
exit /b !errorlevel!
