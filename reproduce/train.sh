#!/usr/bin/env bash
# =============================================================================
# train.sh - Entrenamiento desde cero (equivale a la linea 1 de comandos.txt)
#
# Usa data/data1.txt (corpus de entrenamiento) y escribe la salida en
# checkpoints/etapaCFULL.desde_cero.pt por defecto, para no sobrescribir
# checkpoints/etapaCFULL.pt (checkpoint del repo).
#   - Salida: CULTIVO_CKPT (por defecto checkpoints/etapaCFULL.desde_cero.pt)
# Ejemplo:  CULTIVO_CKPT=otra/ruta.pt bash reproduce/train.sh
#
# Uso (desde cualquier carpeta):  bash reproduce/train.sh
# Requiere: python 3.13 (o compatible) en el PATH.
# AVISO: 100000 pasos es un entrenamiento largo.
# =============================================================================
set -euo pipefail

cd "$(dirname "$0")/.."

DATA="${CULTIVO_DATA:-data/data1.txt}"
EVAL="${CULTIVO_EVAL:-data/data1_val.txt}"
CKPT="${CULTIVO_CKPT:-checkpoints/etapaCFULL.desde_cero.pt}"

mkdir -p "$(dirname "$CKPT")"

python sovereign_growing_subword.py \
  --dataset "$DATA" \
  --steps 100000 \
  --out "$CKPT" \
  --autosave-interval 1000 \
  --eval-dataset "$EVAL"
