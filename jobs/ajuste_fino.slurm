#!/bin/bash
# Ajuste fino de un modelo preentrenado con las pseudo-etiquetas (una GPU).
# Uso (desde la raíz del repo):
#   sbatch --export=ALL,MODELO=RadImageNet jobs/ajuste_fino.slurm
#   sbatch --export=ALL,MODELO=OrthoFoundation,ARGS="--epocas 5 --lote 4" jobs/ajuste_fino.slurm
#   sbatch --export=ALL,MODELO=RadImageNet,ARGS="--limite 64 --epocas 1" jobs/ajuste_fino.slurm   # prueba
#SBATCH -A p089
#SBATCH -J rsna-ajuste-fino
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:1
#SBATCH -o jobs/logs/%x_%j.out
#SBATCH -e jobs/logs/%x_%j.err

type module >/dev/null 2>&1 || source /usr/share/Modules/init/bash
module load rocm/6.4.3
export MIOPEN_USER_DB_PATH="$HOME/.cache/miopen" MIOPEN_CUSTOM_CACHE_DIR="$HOME/.cache/miopen"
mkdir -p "$MIOPEN_USER_DB_PATH"

uv run --no-sync python -m rsna_knee.ajuste_fino --modelo "${MODELO:-RadImageNet}" --workers 14 $ARGS
