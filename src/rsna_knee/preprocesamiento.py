"""Estandarización de una serie de resonancia magnética.

Lleva todas las series al mismo tamaño físico de píxel y al mismo lienzo sin
estirar la anatomía:

    1. Leer los .dcm y ordenarlos por InstanceNumber (además se calcula el orden por posición
       física, ImagePositionPatient, que usa el modelo 2.5D).
    2. Aplicar RescaleSlope / RescaleIntercept (valores reales de intensidad).
    3. Normalizar la intensidad por serie (percentiles 1-99 -> [0, 1]).
    4. Remuestrear en el plano a SPACING_OBJETIVO mm por píxel.
    5. Centrar en un lienzo de LIENZO x LIENZO: rellenar con ceros o, si sobra,
       recortar los bordes.
    6. El eje z (número de cortes) no se modifica.

Se usa igual en el entrenamiento y en la notebook de envío de Kaggle.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
import torch
import torch.nn.functional as F

SPACING_OBJETIVO = 0.375  # mm por píxel
LIENZO = 512  # píxeles por lado (512 * 0.375 = 192 mm, cubre el 95 % de los FOV)


def leer_volumen(carpeta_serie: Path) -> tuple[np.ndarray, dict]:
    """Lee una serie y regresa el volumen (n_cortes, filas, columnas) en float32."""
    cortes = [pydicom.dcmread(p) for p in Path(carpeta_serie).glob("*.dcm")]
    cortes.sort(key=lambda d: int(d.InstanceNumber))

    # Slope e intercept se aplican corte por corte porque pueden variar entre cortes.
    vol = np.stack([
        d.pixel_array.astype(np.float32) * float(getattr(d, "RescaleSlope", 1))
        + float(getattr(d, "RescaleIntercept", 0))
        for d in cortes
    ])
    ref = cortes[0]
    if ref.PhotometricInterpretation == "MONOCHROME1":  # blanco = 0: se invierte
        vol = vol.max() - vol

    info = {
        "n_cortes": len(cortes),
        "orden_posicion": orden_por_posicion(cortes),
        "forma_original": vol.shape[1:],
        "pixel_spacing": tuple(float(x) for x in ref.PixelSpacing),  # (entre filas, entre columnas)
        "spacing_z": float(getattr(ref, "SpacingBetweenSlices", 0) or getattr(ref, "SliceThickness", 0) or 0),
        "fabricante": getattr(ref, "Manufacturer", ""),
    }
    return vol, info


def orden_por_posicion(cortes) -> np.ndarray:
    """Permutación que ordena los cortes (ya ordenados por InstanceNumber) por su posición física.

    La posición de cada corte es ImagePositionPatient proyectada sobre la normal del plano
    (producto cruz de los dos vectores de ImageOrientationPatient). InstanceNumber no siempre
    sigue el orden espacial, y para la entrada 2.5D los tres canales deben ser cortes vecinos de
    verdad. Si faltan las etiquetas, se conserva el orden por InstanceNumber.
    """
    try:
        orientacion = np.array(cortes[0].ImageOrientationPatient, dtype=float)
        normal = np.cross(orientacion[:3], orientacion[3:])
        posiciones = np.array([np.dot(np.array(d.ImagePositionPatient, dtype=float), normal) for d in cortes])
    except (AttributeError, TypeError, ValueError):
        return np.arange(len(cortes))
    return np.argsort(posiciones, kind="stable")


def normalizar_intensidad(vol: np.ndarray, p_bajo: float = 1, p_alto: float = 99) -> np.ndarray:
    """Recorta a los percentiles del volumen completo y escala a [0, 1]."""
    bajo, alto = np.percentile(vol, [p_bajo, p_alto])
    return np.clip((vol - bajo) / max(alto - bajo, 1e-6), 0, 1)


def remuestrear(vol: np.ndarray, pixel_spacing: tuple[float, float]) -> np.ndarray:
    """Cambia el tamaño en el plano para que cada píxel mida SPACING_OBJETIVO mm."""
    filas, columnas = vol.shape[1:]
    nuevo = (round(filas * pixel_spacing[0] / SPACING_OBJETIVO),
             round(columnas * pixel_spacing[1] / SPACING_OBJETIVO))
    t = torch.from_numpy(vol)[:, None]  # (cortes, 1, filas, columnas): cada corte por separado
    # antialias evita el aliasing (patrones falsos) cuando la imagen se reduce
    t = F.interpolate(t, size=nuevo, mode="bilinear", antialias=True, align_corners=False)
    return t[:, 0].numpy()


def ajustar_lienzo(vol: np.ndarray, n: int = LIENZO) -> np.ndarray:
    """Centra cada corte en un lienzo n x n: recorta lo que sobra y rellena con ceros."""
    salida = np.zeros((vol.shape[0], n, n), dtype=vol.dtype)
    alto, ancho = vol.shape[1:]
    # Recorte centrado (solo si la imagen es más grande que el lienzo)
    y0, x0 = max((alto - n) // 2, 0), max((ancho - n) // 2, 0)
    recorte = vol[:, y0:y0 + n, x0:x0 + n]
    # Relleno centrado
    h, w = recorte.shape[1:]
    y1, x1 = (n - h) // 2, (n - w) // 2
    salida[:, y1:y1 + h, x1:x1 + w] = recorte
    return salida


def elegir_serie(series: pd.DataFrame, carpeta_series: Path, plano: str = "Sagittal",
                 todas: bool = False) -> pd.DataFrame:
    """Elige una serie por estudio del plano indicado ("Sagittal", "Coronal" o "Axial").

    Recibe train_series.csv o test_series.csv. Prioridad: la serie con supresión
    grasa y, si el estudio no tiene, la serie sin supresión grasa. Si hay varias
    candidatas, se queda con la de menos cortes, lo que evita las series 3D de 120 a
    320 cortes. Solo usa las columnas del CSV y el número de archivos, así que
    funciona igual en Kaggle.

    Con todas=True regresa todas las candidatas en orden de preferencia (en Kaggle sirve
    para usar la siguiente si la primera está dañada).
    """
    candidatas = series[series["Anatomical_Plane"] == plano].copy()
    candidatas["n_cortes"] = [
        len(list((carpeta_series / est / ser).glob("*.dcm")))
        for est, ser in zip(candidatas["StudyInstanceUID"], candidatas["SeriesInstanceUID"])
    ]
    candidatas = candidatas.sort_values(
        ["StudyInstanceUID", "Fat_Suppression", "n_cortes", "SeriesInstanceUID"],
        ascending=[True, False, True, True],  # el desempate por UID hace la elección reproducible
    )
    if not todas:
        candidatas = candidatas.drop_duplicates("StudyInstanceUID")
    return candidatas.reset_index(drop=True)


# Las 5 series fijas del modelo 2.5D: (nombre, plano, supresión grasa).
POSICIONES = [("sagital_fs", "Sagittal", 1), ("sagital_sin_fs", "Sagittal", 0), ("coronal_fs", "Coronal", 1),
              ("coronal_sin_fs", "Coronal", 0), ("axial_fs", "Axial", 1)]


def elegir_posiciones(series: pd.DataFrame, carpeta_series: Path, todas: bool = False) -> pd.DataFrame:
    """Elige una serie por estudio para cada una de las 5 POSICIONES (plano y supresión grasa).

    Dentro de cada posición se usa la misma regla que `elegir_serie`: la de menos cortes y,
    en empate, por SeriesInstanceUID. Un estudio sin series de una posición no tiene fila para
    ella. Con todas=True regresa todas las candidatas en orden de preferencia (respaldo en Kaggle).
    """
    candidatas = series.copy()
    candidatas["n_cortes"] = [
        len(list((carpeta_series / est / ser).glob("*.dcm")))
        for est, ser in zip(candidatas["StudyInstanceUID"], candidatas["SeriesInstanceUID"])
    ]
    partes = []
    for nombre, plano, supresion in POSICIONES:
        parte = candidatas[(candidatas["Anatomical_Plane"] == plano) & (candidatas["Fat_Suppression"] == supresion)]
        parte = parte.sort_values(["StudyInstanceUID", "n_cortes", "SeriesInstanceUID"])
        if not todas:
            parte = parte.drop_duplicates("StudyInstanceUID")
        partes.append(parte.assign(posicion=nombre))
    return pd.concat(partes, ignore_index=True)


def estandarizar_serie(carpeta_serie: Path) -> tuple[np.ndarray, dict]:
    """Pipeline completo: regresa un volumen (n_cortes, LIENZO, LIENZO) en float16 y su info."""
    vol, info = leer_volumen(carpeta_serie)
    vol = normalizar_intensidad(vol)
    vol = remuestrear(vol, info["pixel_spacing"])
    vol = ajustar_lienzo(vol)
    return vol.astype(np.float16), info
