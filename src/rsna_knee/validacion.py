"""Datos, partición y métrica comunes a las libretas 02 y 03 y al ajuste fino.

- Entrenamiento: los 4349 estudios con pseudo-etiquetas, en 5 pliegues estratificados por fabricante.
- Prueba: los 58 estudios con etiquetas reales (nunca se entrena ni se ajusta con ellos).
- Métrica: AUC de cada hallazgo, promediado (la de la competencia).
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from rsna_knee.embeddings import cargar_embeddings

RAIZ = Path(__file__).resolve().parents[2]
PLANOS = ["Sagittal", "Coronal", "Axial"]


def cargar_datos():
    """Regresa un diccionario con todo lo necesario para entrenar y evaluar.

    hallazgos   lista de los 12 hallazgos
    Y, Y_58     etiquetas (n, 12): pseudo-etiquetas de los 4349 y etiquetas reales de los 58
    ENT, PRU    StudyInstanceUID de entrenamiento (4349) y de prueba (58), en el orden de Y y Y_58
    pseudo_58   pseudo-etiquetas de los 58 (referencia)
    indice      indice_series.csv (una serie elegida por estudio y plano)
    meta        metadatos DICOM, una fila por estudio
    fabricante  fabricante por estudio
    pliegues    lista de 5 pares (índices de entrenamiento, índices de validación) sobre ENT
    """
    train = pd.read_csv(RAIZ / "data" / "raw" / "train.csv")
    hallazgos = list(train.columns[2:14])
    pseudo = pd.read_csv(RAIZ / "datos" / "pseudo_etiquetas" / "claude_code_4349.csv").set_index("StudyInstanceUID")
    real_58 = train.dropna(subset=hallazgos).set_index("StudyInstanceUID")[hallazgos].astype(int)
    pseudo_58 = (pd.read_csv(RAIZ / "datos" / "pseudo_etiquetas" / "claude_code_58.csv")
                 .set_index("StudyInstanceUID").loc[real_58.index])
    meta = (pd.read_csv(RAIZ / "data" / "processed" / "metadatos_train.csv", low_memory=False)
            .drop_duplicates("StudyInstanceUID").set_index("StudyInstanceUID"))
    indice = pd.read_csv(RAIZ / "data" / "processed" / "indice_series.csv")
    fabricante = indice.drop_duplicates("StudyInstanceUID").set_index("StudyInstanceUID")["fabricante"]

    ENT = pseudo.index
    pliegues = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=0).split(ENT, fabricante.loc[ENT]))
    return dict(hallazgos=hallazgos, Y=pseudo[hallazgos].to_numpy(), Y_58=real_58.to_numpy(),
                ENT=ENT, PRU=real_58.index, pseudo_58=pseudo_58, indice=indice, meta=meta,
                fabricante=fabricante, pliegues=pliegues)


def auc_promedio(y, p):
    """Métrica de la competencia: AUC de cada hallazgo y su promedio (se omiten columnas con una sola clase)."""
    aucs = [roc_auc_score(y[:, j], p[:, j]) for j in range(y.shape[1]) if 0 < y[:, j].sum() < len(y)]
    return float(np.mean(aucs))


def auc_por_hallazgo(y, p, hallazgos):
    return pd.Series([roc_auc_score(y[:, j], p[:, j]) for j in range(y.shape[1])], index=hallazgos)


def intervalo_bootstrap(y, p, n=2000, semilla=0):
    """Intervalo del 95 % del AUC promedio, remuestreando estudios con reemplazo."""
    rng = np.random.default_rng(semilla)
    valores = [auc_promedio(y[i], p[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(n))]
    return np.percentile(valores, [2.5, 97.5])


def diferencia_bootstrap(y, p_a, p_b, n=2000, semilla=0):
    """Diferencia de AUC promedio (a - b) sobre los mismos estudios remuestreados: media e intervalo del 95 %."""
    rng = np.random.default_rng(semilla)
    d = [auc_promedio(y[i], p_a[i]) - auc_promedio(y[i], p_b[i])
         for i in (rng.integers(0, len(y), len(y)) for _ in range(n))]
    return float(np.mean(d)), *np.percentile(d, [2.5, 97.5])


def matriz_embeddings(modelo, indice=None):
    """Una fila por estudio: media y máximo de los tres planos, más si la serie tiene supresión grasa."""
    bloques = []
    for plano in PLANOS:
        media, maximo, info = cargar_embeddings(modelo, plano, indice)
        columnas = [f"{plano}_{i}" for i in range(media.shape[1] + maximo.shape[1])]
        bloque = pd.DataFrame(np.hstack([media, maximo]), index=info["StudyInstanceUID"], columns=columnas)
        bloque[f"{plano}_FS"] = info["Fat_Suppression"].to_numpy()
        bloques.append(bloque)
    return pd.concat(bloques, axis=1)  # un plano faltante queda como NaN
