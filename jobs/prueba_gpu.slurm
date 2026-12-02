#!/bin/bash
# Verifica que PyTorch vea las GPUs AMD y mide la velocidad de ResNet-50.
# Uso (desde la raíz del repo): sbatch jobs/prueba_gpu.slurm
#SBATCH -A p082
#SBATCH -J rsna-prueba-gpu
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --gres=gpu:1
#SBATCH -o jobs/logs/%x_%j.out
#SBATCH -e jobs/logs/%x_%j.err

type module >/dev/null 2>&1 || source /usr/share/Modules/init/bash
module load rocm/6.4.3
# MIOpen compila los kernels de convolución la primera vez y los guarda aquí.
export MIOPEN_USER_DB_PATH="$HOME/.cache/miopen" MIOPEN_CUSTOM_CACHE_DIR="$HOME/.cache/miopen"
mkdir -p "$MIOPEN_USER_DB_PATH"

uv run --no-sync python - <<'PY'
import time, torch, torchvision
print(torch.__version__, torch.version.hip, torch.cuda.is_available(), torch.cuda.device_count(), torch.cuda.get_device_name(0), flush=True)
m = torchvision.models.resnet50().cuda().eval().half()
x = torch.randn(64, 3, 512, 512, device="cuda", dtype=torch.half)
with torch.no_grad():
    t = time.time(); m(x); torch.cuda.synchronize()
    print(f"primera pasada (incluye compilar kernels): {time.time() - t:.0f} s", flush=True)
    t = time.time()
    for _ in range(10):
        m(x)
    torch.cuda.synchronize()
print(f"ResNet-50 fp16 512x512: {640 / (time.time() - t):.0f} imágenes/s", flush=True)
PY
