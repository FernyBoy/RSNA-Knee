#!/bin/bash
# Extrae los embeddings de un modelo, un plano por tarea (arreglo de 3 tareas).
# Uso (desde la raíz del repo):
#   sbatch jobs/embeddings.slurm                          # ResNet, los 3 planos completos
#   sbatch --export=ALL,MODELO=RadImageNet jobs/embeddings.slurm   # otro modelo
#   sbatch --array=0 --export=ALL,LIMITE=20 jobs/embeddings.slurm   # prueba: sagital, 20 series
#SBATCH -A p082
#SBATCH -J rsna-embeddings
#SBATCH -p gpu
#SBATCH --array=0-2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --gres=gpu:1
#SBATCH -o jobs/logs/%x_%A_%a.out
#SBATCH -e jobs/logs/%x_%A_%a.err

type module >/dev/null 2>&1 || source /usr/share/Modules/init/bash
module load rocm/6.4.3
export MIOPEN_USER_DB_PATH="$HOME/.cache/miopen" MIOPEN_CUSTOM_CACHE_DIR="$HOME/.cache/miopen"
mkdir -p "$MIOPEN_USER_DB_PATH"

PLANOS=(Sagittal Coronal Axial)
PLANO=${PLANOS[$SLURM_ARRAY_TASK_ID]}

uv run --no-sync python -m rsna_knee.embeddings --modelo "${MODELO:-ResNet}" --plano "$PLANO" --workers 14 ${LIMITE:+--limite $LIMITE}
