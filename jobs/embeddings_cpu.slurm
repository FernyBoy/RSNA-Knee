#!/bin/bash
# Igual que embeddings.slurm, pero en nodos de CPU (para cuando las GPUs del grupo están ocupadas).
# En CPU tarda unos 2-3 s por serie: ~3-4 h por plano, contra ~15 min en GPU.
# Uso (desde la raíz del repo):
#   sbatch --export=ALL,MODELO=RadImageNet jobs/embeddings_cpu.slurm
#SBATCH -A p082
#SBATCH -J rsna-emb-cpu
#SBATCH -p cpu
#SBATCH --array=0-2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH -o jobs/logs/%x_%A_%a.out
#SBATCH -e jobs/logs/%x_%A_%a.err

PLANOS=(Sagittal Coronal Axial)
PLANO=${PLANOS[$SLURM_ARRAY_TASK_ID]}

uv run --no-sync python -m rsna_knee.embeddings --modelo "${MODELO:-ResNet}" --plano "$PLANO" --workers 16 ${LIMITE:+--limite $LIMITE}
