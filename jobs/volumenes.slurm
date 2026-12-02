#!/bin/bash
# Guarda las series elegidas ya estandarizadas (uint8) en data/volumenes/<plano>/, un plano por tarea.
# Uso (desde la raíz del repo):
#   sbatch jobs/volumenes.slurm
#   sbatch --array=0 --export=ALL,LIMITE=20 jobs/volumenes.slurm   # prueba: sagital, 20 series
#SBATCH -A p089
#SBATCH -J rsna-volumenes
#SBATCH -p cpu
#SBATCH --array=0-2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH -o jobs/logs/%x_%A_%a.out
#SBATCH -e jobs/logs/%x_%A_%a.err

PLANOS=(Sagittal Coronal Axial)
PLANO=${PLANOS[$SLURM_ARRAY_TASK_ID]}

uv run --no-sync python -m rsna_knee.volumenes --plano "$PLANO" --workers 60 ${LIMITE:+--limite $LIMITE}
