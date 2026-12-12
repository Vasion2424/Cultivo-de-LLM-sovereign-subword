# =============================================================================
# resume.ps1 - Reanudar entrenamiento desde el checkpoint (equivale a la linea 3
#              de comandos.txt)
#
# Usa data/data1.txt (corpus) y checkpoints/etapaCFULL.pt como checkpoint de
# ENTRADA (solo lectura).
#
# La salida NO es el checkpoint de entrada: por defecto se escribe en
# checkpoints/etapaCFULL.resumed.pt, asi checkpoints/etapaCFULL.pt nunca se
# sobrescribe.
#   - Entrada: CULTIVO_CKPT (por defecto checkpoints/etapaCFULL.pt)
#   - Salida:  CULTIVO_OUT  (por defecto checkpoints/etapaCFULL.resumed.pt)
# Ejemplo:  $env:CULTIVO_OUT='otra/ruta.pt'; powershell -File reproduce\resume.ps1
# No apuntes CULTIVO_OUT al checkpoint de entrada: lo sobrescribiria.
#
# Uso: powershell -ExecutionPolicy Bypass -File reproduce\resume.ps1
# Requiere: python 3.13 (o compatible) en el PATH y el checkpoint existente.
# =============================================================================
$ErrorActionPreference = 'Stop'

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$Data = if ($env:CULTIVO_DATA) { $env:CULTIVO_DATA } else { 'data/data1.txt' }
$Eval = if ($env:CULTIVO_EVAL) { $env:CULTIVO_EVAL } else { 'data/data1_val.txt' }
$Ckpt = if ($env:CULTIVO_CKPT) { $env:CULTIVO_CKPT } else { 'checkpoints/etapaCFULL.pt' }
$Out  = if ($env:CULTIVO_OUT)  { $env:CULTIVO_OUT }  else { 'checkpoints/etapaCFULL.resumed.pt' }

if (-not (Test-Path $Ckpt)) {
    Write-Error "No existe el checkpoint: $Ckpt"
    exit 1
}

New-Item -ItemType Directory -Force -Path (Split-Path -Parent $Out) | Out-Null

python sovereign_growing_subword.py `
  --dataset $Data `
  --steps 100000 `
  --checkpoint $Ckpt `
  --out $Out `
  --autosave-interval 1000 `
  --eval-dataset $Eval

if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
