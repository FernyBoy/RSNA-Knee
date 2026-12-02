#!/bin/bash
# Volúmenes de las 5 series fijas del modelo 2.5D, ordenados por posición; una posición por tarea.
# Requiere data/processed/indice_posiciones.csv (libreta 05, sección 2.1).
# Uso (desde la raíz del repo):
#   sbatch jobs/volumenes_5.slurm
#SBATCH -A p089
#SBATCH -J rsna-volumenes-5
#SBATCH -p cpu
#SBATCH --array=0-4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH -o jobs/logs/%x_%A_%a.out
#SBATCH -e jobs/logs/%x_%A_%a.err

POSICIONES=(sagital_fs sagital_sin_fs coronal_fs coronal_sin_fs axial_fs)
uv run --no-sync python -m rsna_knee.volumenes --posicion "${POSICIONES[$SLURM_ARRAY_TASK_ID]}" --workers 60 ${LIMITE:+--limite $LIMITE}
