# =============================================================================
# chat.ps1 - Chat interactivo con el checkpoint (equivale a la linea 2 de
#            comandos.txt)
#
# Usa checkpoints/etapaCFULL.pt, ruta relativa a la raiz del repo.
# Para otro checkpoint: $env:CULTIVO_CKPT='ruta/al/modelo.pt'
#
# Uso: powershell -ExecutionPolicy Bypass -File reproduce\chat.ps1
# Requiere: python 3.13 (o compatible) en el PATH.
# =============================================================================
$ErrorActionPreference = 'Stop'

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$Ckpt = if ($env:CULTIVO_CKPT) { $env:CULTIVO_CKPT } else { 'checkpoints/etapaCFULL.pt' }

if (-not (Test-Path $Ckpt)) {
    Write-Error "No existe el checkpoint: $Ckpt"
    exit 1
}

python sovereign_growing_subword.py --chat --checkpoint $Ckpt

if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
