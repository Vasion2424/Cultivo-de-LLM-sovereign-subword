# =============================================================================
# train.ps1 - Entrenamiento desde cero (equivale a la linea 1 de comandos.txt)
#
# Usa data/data1.txt (corpus de entrenamiento) y escribe la salida en
# checkpoints/etapaCFULL.desde_cero.pt por defecto, para no sobrescribir
# checkpoints/etapaCFULL.pt (checkpoint del repo).
#   - Salida: CULTIVO_CKPT (por defecto checkpoints/etapaCFULL.desde_cero.pt)
# Ejemplo:  $env:CULTIVO_CKPT='otra/ruta.pt'; powershell -File reproduce\train.ps1
#
# Uso: powershell -ExecutionPolicy Bypass -File reproduce\train.ps1
# Requiere: python 3.13 (o compatible) en el PATH.
# AVISO: 100000 pasos es un entrenamiento largo.
# =============================================================================
$ErrorActionPreference = 'Stop'

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$Data = if ($env:CULTIVO_DATA) { $env:CULTIVO_DATA } else { 'data/data1.txt' }
$Eval = if ($env:CULTIVO_EVAL) { $env:CULTIVO_EVAL } else { 'data/data1_val.txt' }
$Ckpt = if ($env:CULTIVO_CKPT) { $env:CULTIVO_CKPT } else { 'checkpoints/etapaCFULL.desde_cero.pt' }

New-Item -ItemType Directory -Force -Path (Split-Path -Parent $Ckpt) | Out-Null

python sovereign_growing_subword.py `
  --dataset $Data `
  --steps 100000 `
  --out $Ckpt `
  --autosave-interval 1000 `
  --eval-dataset $Eval

if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
