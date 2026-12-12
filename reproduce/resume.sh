#!/usr/bin/env bash
# =============================================================================
# resume.sh - Reanudar entrenamiento desde el checkpoint (equivale a la linea 3
#             de comandos.txt)
#
# Usa data/data1.txt (corpus) y checkpoints/etapaCFULL.pt como checkpoint de
# ENTRADA (solo lectura).
#
# La salida NO es el checkpoint de entrada: por defecto se escribe en
# checkpoints/etapaCFULL.resumed.pt, asi checkpoints/etapaCFULL.pt nunca se
# sobrescribe.
#   - Entrada: CULTIVO_CKPT (por defecto checkpoints/etapaCFULL.pt)
#   - Salida:  CULTIVO_OUT  (por defecto checkpoints/etapaCFULL.resumed.pt)
# Ejemplo:  CULTIVO_OUT=otra/ruta.pt bash reproduce/resume.sh
# No apuntes CULTIVO_OUT al checkpoint de entrada: lo sobrescribiria.
#
# Uso (desde cualquier carpeta):  bash reproduce/resume.sh
# Requiere: python 3.13 (o compatible) en el PATH y el checkpoint existente.
# =============================================================================
set -euo pipefail

cd "$(dirname "$0")/.."

DATA="${CULTIVO_DATA:-data/data1.txt}"
EVAL="${CULTIVO_EVAL:-data/data1_val.txt}"
CKPT="${CULTIVO_CKPT:-checkpoints/etapaCFULL.pt}"
OUT="${CULTIVO_OUT:-checkpoints/etapaCFULL.resumed.pt}"

if [ ! -f "$CKPT" ]; then
  echo "ERROR: no existe el checkpoint: $CKPT" >&2
  exit 1
fi

mkdir -p "$(dirname "$OUT")"

python sovereign_growing_subword.py \
  --dataset "$DATA" \
  --steps 100000 \
  --checkpoint "$CKPT" \
  --out "$OUT" \
  --autosave-interval 1000 \
  --eval-dataset "$EVAL"
