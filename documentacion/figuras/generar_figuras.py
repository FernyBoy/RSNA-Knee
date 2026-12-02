"""Figuras del documento (estilo claro del sistema Investigación UNISON).

Uso, desde la raíz del repo:  uv run python documentacion/figuras/generar_figuras.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rsna_knee.validacion import RAIZ, auc_promedio, cargar_datos

SALIDA = Path(__file__).resolve().parent
AF = RAIZ / "data" / "modelos" / "ajuste_fino"
TINTA, AZUL, GRIS, GRISCLARO, BEIGE = "#3A3A3A", "#0400A3", "#6B6B6B", "#999999", "#F2EEE3"
SERIE = [AZUL, "#C2410C", "#0F766E", "#7E22CE", "#B45309", GRIS]
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": TINTA, "axes.labelcolor": TINTA,
    "text.color": TINTA, "xtick.color": TINTA, "ytick.color": TINTA, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#E6E6E6", "grid.linewidth": 0.6,
    "axes.titleweight": "bold", "axes.titlesize": 10, "legend.frameon": False, "savefig.dpi": 200,
    "savefig.bbox": "tight",
})
d = cargar_datos()
HALLAZGOS = d["hallazgos"]
POS = {"sagital_fs": "Sagital FS", "sagital_sin_fs": "Sagital sin FS", "coronal_fs": "Coronal FS",
       "coronal_sin_fs": "Coronal sin FS", "axial_fs": "Axial FS"}

# 1. Curvas de entrenamiento: base contra atención
fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
for modelo, color in [("RadImageNet", AZUL), ("OrthoFoundation", "#C2410C")]:
    for sufijo, estilo, etiqueta in [("", "--", "base"), ("_atencion", "-", "con atención")]:
        h = pd.read_csv(AF / f"{modelo}{sufijo}" / "historial.csv")
        for ax, col in zip(axes, ["auc_validacion", "auc_58"]):
            ax.plot(h["epoca"], h[col], estilo, marker="o", ms=3, color=color, lw=1.4,
                    alpha=0.55 if sufijo == "" else 1, label=f"{modelo} {etiqueta}")
for ax, titulo in zip(axes, ["Validación (pliegue 1, 870 estudios)", "Prueba (58 estudios reales)"]):
    ax.set(title=titulo, xlabel="Época", ylabel="AUC promedio")
axes[1].legend(fontsize=7.5, loc="lower right")
fig.savefig(SALIDA / "curvas_atencion.pdf")

# 2 y 3. Atención por serie y a lo largo de la serie sagital FS (pliegue 1)
atencion = {m: np.load(AF / f"{m}_atencion" / "predicciones.npz", allow_pickle=True) for m in ["RadImageNet", "OrthoFoundation"]}
posiciones = [POS[p] for p in atencion["RadImageNet"]["posiciones"]]
fig, axes = plt.subplots(2, 1, figsize=(8, 6.4))
fig.subplots_adjust(hspace=0.55)
for ax, (modelo, z) in zip(axes, atencion.items()):
    a = z["atencion_val"].astype(np.float32).sum(axis=2).mean(axis=0)
    im = ax.imshow(a, cmap="Blues", vmin=0, vmax=0.7)
    ax.set(title=modelo, xticks=range(12), yticks=range(5))
    ax.set_xticklabels(HALLAZGOS, rotation=35, ha="right", fontsize=8)
    ax.set_yticklabels(posiciones, fontsize=8)
    ax.grid(False)
    for (i, j), v in np.ndenumerate(a):
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5, color="white" if v > 0.4 else TINTA)
fig.colorbar(im, ax=axes, shrink=0.8, label="Fracción de la atención")
fig.savefig(SALIDA / "atencion_series.pdf")

fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
for ax, (modelo, z) in zip(axes, atencion.items()):
    a = z["atencion_val"].astype(np.float32)
    a = a / np.clip(a.sum(axis=2, keepdims=True), 1e-8, None)
    presente = a.sum(axis=(2, 3)) > 0
    for color, h in zip(SERIE, ["ACL", "Medial Meniscus", "Lateral Meniscus", "Effusion", "Baker's", "Fracture"]):
        j = HALLAZGOS.index(h)
        ax.plot(range(1, 17), a[:, 0, :, j][presente[:, 0]].mean(axis=0), marker="o", ms=2.5, lw=1.3, color=color, label=h)
    ax.axhline(1 / 16, ls=":", lw=1, color=GRISCLARO)
    ax.set(title=modelo, xlabel="Ventana de la serie sagital FS", ylabel="Fracción de la atención")
axes[1].legend(fontsize=7.5)
fig.savefig(SALIDA / "atencion_cortes.pdf")

# 4. Ruta de mejora (AUC en los 58 y en Kaggle)
pasos = [("Solo metadatos", 0.601, None), ("ResNet congelado\n(línea base)", 0.785, None),
         ("RadImageNet\ncongelado", 0.814, None), ("Ajuste fino\nRadImageNet", 0.874, None),
         ("Ajuste fino\nOrthoFoundation", 0.877, None), ("Ensamble\nbase", 0.894, 0.918),
         ("Ensamble\nbase + atención", 0.905, 0.924)]
fig, ax = plt.subplots(figsize=(9, 3.2))
ax.set_axisbelow(True)
ax.grid(axis="x", visible=False)
x = np.arange(len(pasos))
ax.bar(x, [p[1] for p in pasos], color=[GRISCLARO] * 2 + [GRIS] + [AZUL] * 4, width=0.6, label="Prueba (58)")
k = [i for i, p in enumerate(pasos) if p[2]]
ax.scatter(k, [pasos[i][2] for i in k], marker="D", color="#C2410C", zorder=3, label="Kaggle público")
for i in k:
    ax.text(i + 0.36, pasos[i][2], f"{pasos[i][2]:.3f}", va="center", fontsize=7.5, color="#C2410C")
for i, p in enumerate(pasos):
    ax.text(i, p[1] - 0.025, f"{p[1]:.3f}", ha="center", fontsize=7.5, color="white")
ax.set(xticks=x, ylim=(0.55, 0.95), ylabel="AUC promedio")
ax.set_xticklabels([p[0] for p in pasos], fontsize=7.5)
ax.legend(loc="upper left", fontsize=8)
fig.savefig(SALIDA / "ruta_mejora.pdf")
print("listo")
