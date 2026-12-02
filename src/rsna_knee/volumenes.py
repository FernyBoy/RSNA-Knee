"""Guarda en disco las series elegidas ya estandarizadas, para el ajuste fino.

Para cada serie de indice_series.csv (una por estudio y plano) aplica
`estandarizar_serie` y guarda el volumen (n_cortes, 512, 512) en uint8 (0-255):
después de normalizar por percentiles, 256 niveles bastan y ocupa la mitad que float16.

Uso (desde la raíz del repo; en Yuca, dentro de un trabajo de Slurm en CPU):

    uv run python -m rsna_knee.volumenes --plano Sagittal --workers 32
    uv run python -m rsna_knee.volumenes --plano Sagittal --limite 5     # prueba rápida

Salida: data/volumenes/<plano>/<SeriesInstanceUID>.npy

Con --posicion se usan en cambio las 5 series fijas del modelo 2.5D (data/processed/indice_posiciones.csv),
con los cortes ordenados por su posición física en lugar de InstanceNumber:

    uv run python -m rsna_knee.volumenes --posicion sagital_sin_fs --workers 60

Salida: data/volumenes_5/<posicion>/<SeriesInstanceUID>.npy, y en data/processed/orden_volumenes_5/<posicion>.csv
si el orden por posición coincide con InstanceNumber ("igual"), es el inverso ("invertido") o es otro ("distinto").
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

from rsna_knee.preprocesamiento import POSICIONES, estandarizar_serie

RAIZ = Path(__file__).resolve().parents[2]
CARPETA_SERIES = RAIZ / "data" / "raw" / "train_series"
INDICE = RAIZ / "data" / "processed" / "indice_series.csv"
SALIDA = RAIZ / "data" / "volumenes"
INDICE_POSICIONES = RAIZ / "data" / "processed" / "indice_posiciones.csv"
SALIDA_POSICIONES = RAIZ / "data" / "volumenes_5"
ORDEN_POSICIONES = RAIZ / "data" / "processed" / "orden_volumenes_5"


def _iniciar():
    torch.set_num_threads(1)  # cada proceso usa un núcleo; el paralelismo viene del Pool


def tipo_de_orden(orden) -> str:
    n = len(orden)
    if (orden == np.arange(n)).all():
        return "igual"
    return "invertido" if (orden == np.arange(n)[::-1]).all() else "distinto"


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


def guardar_por_posicion(args):
    """Como `guardar`, pero con los cortes ordenados por posición; regresa (serie, orden o error)."""
    estudio, serie, destino = args
    try:
        vol, info = estandarizar_serie(CARPETA_SERIES / estudio / serie)
        orden = info["orden_posicion"]
        if not destino.exists():
            vol = np.round(vol[orden].astype(np.float32) * 255).astype(np.uint8)
            temporal = destino.with_suffix(".tmp.npy")
            np.save(temporal, vol)
            temporal.rename(destino)
        return serie, tipo_de_orden(orden)
    except Exception as e:  # una serie dañada no debe detener todo el proceso
        return serie, f"error: {e}"


def main_posicion(posicion: str, workers: int, limite: int | None) -> None:
    indice = pd.read_csv(INDICE_POSICIONES)
    indice = indice[indice["posicion"] == posicion]
    if limite:
        indice = indice.head(limite)
    carpeta = SALIDA_POSICIONES / posicion
    carpeta.mkdir(parents=True, exist_ok=True)
    ORDEN_POSICIONES.mkdir(parents=True, exist_ok=True)
    tareas = [(e, s, carpeta / f"{s}.npy") for e, s in zip(indice["StudyInstanceUID"], indice["SeriesInstanceUID"])]
    print(f"{posicion}: {len(tareas)} series -> {carpeta}", flush=True)
    inicio = time.time()
    with Pool(workers, initializer=_iniciar) as pool:
        resultados = list(tqdm(pool.imap_unordered(guardar_por_posicion, tareas, chunksize=4),
                               total=len(tareas), mininterval=30))
    orden = pd.DataFrame(resultados, columns=["SeriesInstanceUID", "orden"])
    if not limite:
        orden.to_csv(ORDEN_POSICIONES / f"{posicion}.csv", index=False)
    errores = orden[orden["orden"].str.startswith("error")]
    for _, fila in errores.iterrows():
        print("Error en", fila["SeriesInstanceUID"], fila["orden"], flush=True)
    print(orden["orden"].where(~orden["orden"].str.startswith("error"), "error").value_counts().to_dict(), flush=True)
    print(f"Listo: {len(tareas) - len(errores)} series guardadas, {len(errores)} con error, "
          f"{time.time() - inicio:.0f} s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plano", choices=["Sagittal", "Coronal", "Axial"])
    parser.add_argument("--posicion", choices=[p[0] for p in POSICIONES])
    parser.add_argument("--limite", type=int, help="procesar solo las primeras N series (prueba)")
    parser.add_argument("--workers", type=int, default=8, help="procesos en paralelo")
    args = parser.parse_args()
    if args.posicion:
        return main_posicion(args.posicion, args.workers, args.limite)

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
