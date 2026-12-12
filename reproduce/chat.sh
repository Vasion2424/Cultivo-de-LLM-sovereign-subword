#!/usr/bin/env bash
# =============================================================================
# chat.sh - Chat interactivo con el checkpoint (equivale a la linea 2 de
#           comandos.txt)
#
# Usa checkpoints/etapaCFULL.pt, ruta relativa a la raiz del repo.
# Para otro checkpoint: CULTIVO_CKPT=ruta/al/modelo.pt bash reproduce/chat.sh
#
# Uso (desde cualquier carpeta):  bash reproduce/chat.sh
# Requiere: python 3.13 (o compatible) en el PATH.
# =============================================================================
set -euo pipefail

cd "$(dirname "$0")/.."

CKPT="${CULTIVO_CKPT:-checkpoints/etapaCFULL.pt}"

if [ ! -f "$CKPT" ]; then
  echo "ERROR: no existe el checkpoint: $CKPT" >&2
  exit 1
fi

python sovereign_growing_subword.py --chat --checkpoint "$CKPT"
