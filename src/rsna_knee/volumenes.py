"""Guarda en disco las series elegidas ya estandarizadas, para el ajuste fino.

Para cada serie de indice_series.csv (una por estudio y plano) aplica
`estandarizar_serie` y guarda el volumen (n_cortes, 512, 512) en uint8 (0-255):
después de normalizar por percentiles, 256 niveles bastan y ocupa la mitad que float16.

Uso (desde la raíz del repo; en Yuca, dentro de un trabajo de Slurm en CPU):

    uv run python -m rsna_knee.volumenes --plano Sagittal --workers 32
    uv run python -m rsna_knee.volumenes --plano Sagittal --limite 5     # prueba rápida

Salida: data/volumenes/<plano>/<SeriesInstanceUID>.npy
Si un archivo ya existe se salta, así que se puede relanzar si el trabajo se interrumpe.
Para leerlos: np.load(ruta, mmap_mode="r") y dividir entre 255.
"""

import argparse
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from rsna_knee.preprocesamiento import estandarizar_serie

RAIZ = Path(__file__).resolve().parents[2]
CARPETA_SERIES = RAIZ / "data" / "raw" / "train_series"
INDICE = RAIZ / "data" / "processed" / "indice_series.csv"
SALIDA = RAIZ / "data" / "volumenes"


def _iniciar():
    torch.set_num_threads(1)  # cada proceso usa un núcleo; el paralelismo viene del Pool


def guardar(args) -> str | None:
    """Estandariza una serie y la guarda; regresa un mensaje de error o None."""
    estudio, serie, destino = args
    if destino.exists():
        return None
    try:
        vol, _ = estandarizar_serie(CARPETA_SERIES / estudio / serie)
        vol = np.round(vol.astype(np.float32) * 255).astype(np.uint8)
        temporal = destino.with_suffix(".tmp.npy")
        np.save(temporal, vol)
        temporal.rename(destino)  # así nunca queda un archivo a medias con el nombre final
    except Exception as e:  # una serie dañada no debe detener todo el proceso
        return f"{serie}: {e}"
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plano", required=True, choices=["Sagittal", "Coronal", "Axial"])
    parser.add_argument("--limite", type=int, help="procesar solo las primeras N series (prueba)")
    parser.add_argument("--workers", type=int, default=8, help="procesos en paralelo")
    args = parser.parse_args()

    indice = pd.read_csv(INDICE)
    indice = indice[indice["plano"] == args.plano]
    if args.limite:
        indice = indice.head(args.limite)
    carpeta = SALIDA / args.plano.lower()
    carpeta.mkdir(parents=True, exist_ok=True)
    tareas = [(e, s, carpeta / f"{s}.npy") for e, s in zip(indice["StudyInstanceUID"], indice["SeriesInstanceUID"])]

    print(f"{args.plano}: {len(tareas)} series -> {carpeta}", flush=True)
    inicio = time.time()
    with Pool(args.workers, initializer=_iniciar) as pool:
        errores = [m for m in tqdm(pool.imap_unordered(guardar, tareas, chunksize=4),
                                   total=len(tareas), mininterval=30) if m]
    for m in errores:
        print("Error en", m, flush=True)
    print(f"Listo: {len(tareas) - len(errores)} series guardadas, {len(errores)} con error, "
          f"{time.time() - inicio:.0f} s", flush=True)


if __name__ == "__main__":
    main()
