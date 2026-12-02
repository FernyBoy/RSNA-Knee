"""Extracción de embeddings con un modelo preentrenado congelado.

Modelos disponibles:
    ResNet       ResNet-50 entrenada en ImageNet (torchvision).
    RadImageNet  ResNet-50 entrenada en RadImageNet (1.35 M imágenes médicas);
                 pesos en data/modelos/RadImageNet/ResNet50.pt.
    OrthoFoundation  ViT-L de DINOv3 con preentrenamiento continuado en 1.25 M imágenes
                 de rodilla; pesos en data/modelos/OrthoFoundation/OrthoFoundation-L.pth
                 y código de DINOv3 en data/modelos/OrthoFoundation/dinov3.

Para cada serie del índice (una por estudio y plano):
    1. Se estandariza al vuelo con `estandarizar_serie` (no se guardan volúmenes).
    2. Cada corte pasa por la red congelada -> un vector por corte (2048 en ResNet, 1024 en OrthoFoundation).
    3. Se resume la serie con el promedio y el máximo de los vectores de sus cortes.

Uso (desde la raíz del repo; en Yuca, dentro de un trabajo de Slurm con GPU):

    uv run python -m rsna_knee.embeddings --modelo ResNet --plano Sagittal
    uv run python -m rsna_knee.embeddings --modelo ResNet --plano Sagittal --limite 20   # prueba rápida

Salida: data/processed/embeddings/<modelo>/<plano>.npz con
    uids    StudyInstanceUID de cada fila
    series  SeriesInstanceUID usada
    media   (n_estudios, d) promedio de los cortes (d = 2048 en ResNet, 1024 en OrthoFoundation)
    maximo  (n_estudios, d) máximo de los cortes
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision
from tqdm import tqdm

from rsna_knee.preprocesamiento import estandarizar_serie

RAIZ = Path(__file__).resolve().parents[2]
CARPETA_SERIES = RAIZ / "data" / "raw" / "train_series"
INDICE = RAIZ / "data" / "processed" / "indice_series.csv"
SALIDA = RAIZ / "data" / "processed" / "embeddings"

PESOS_RADIMAGENET = RAIZ / "data" / "modelos" / "RadImageNet" / "ResNet50.pt"
PESOS_ORTHOFOUNDATION = RAIZ / "data" / "modelos" / "OrthoFoundation" / "OrthoFoundation-L.pth"
CODIGO_DINOV3 = RAIZ / "data" / "modelos" / "OrthoFoundation" / "dinov3"
CORTES_POR_PASADA = 64  # cuántos cortes entran a la GPU a la vez


class SeriesDataset(torch.utils.data.Dataset):
    """Devuelve cada serie estandarizada como tensor (n_cortes, 512, 512) en [0, 1]."""

    def __init__(self, indice: pd.DataFrame, carpeta: Path):
        self.indice = indice.reset_index(drop=True)
        self.carpeta = carpeta

    def __len__(self):
        return len(self.indice)

    def __getitem__(self, i):
        fila = self.indice.iloc[i]
        try:
            vol, _ = estandarizar_serie(self.carpeta / fila.StudyInstanceUID / fila.SeriesInstanceUID)
            vol = torch.from_numpy(vol.astype(np.float32))
        except Exception as e:  # una serie dañada no debe detener todo el proceso
            print(f"Error en {fila.SeriesInstanceUID}: {e}", flush=True)
            vol = None
        return fila.StudyInstanceUID, fila.SeriesInstanceUID, vol


class Normalizar(torch.nn.Module):
    """Pasa el corte de [0, 1] y un canal a la entrada que espera cada red: 3 canales y su normalización."""

    def __init__(self, media, std):
        super().__init__()
        self.register_buffer("media", torch.tensor(media).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, x):  # x: (n, 1, alto, ancho), o (n, 3, alto, ancho) con la entrada 2.5D
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        return (x - self.media) / self.std


def cargar_resnet() -> torch.nn.Module:
    """ResNet-50 preentrenada en ImageNet sin la capa de clasificación: 2048 números por imagen."""
    red = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
    red.fc = torch.nn.Identity()
    # Normalización con la que se entrenó la red en ImageNet.
    normalizar = Normalizar([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    return torch.nn.Sequential(normalizar, red).eval()


def cargar_radimagenet() -> torch.nn.Module:
    """ResNet-50 preentrenada en RadImageNet sin la capa de clasificación: 2048 números por imagen."""
    estado = torch.load(PESOS_RADIMAGENET, map_location="cpu", weights_only=True)
    # El archivo guarda las capas como backbone.0 ... backbone.7 (conv1, bn1, relu, maxpool,
    # layer1 a layer4); se renombran a los nombres de torchvision.
    nombres = {"0": "conv1", "1": "bn1", "4": "layer1", "5": "layer2", "6": "layer3", "7": "layer4"}
    estado = {nombres[k.split(".")[1]] + k[len("backbone.") + len(k.split(".")[1]):]: v for k, v in estado.items()}
    red = torchvision.models.resnet50()
    red.fc = torch.nn.Identity()
    red.load_state_dict(estado)
    # El ejemplo oficial de PyTorch lleva los píxeles de [0, 255] a [-1, 1]: media 0.5 y std 0.5 en [0, 1].
    normalizar = Normalizar([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    return torch.nn.Sequential(normalizar, red).eval()


class OrthoFoundation(torch.nn.Module):
    """ViT-L de OrthoFoundation: regresa el token CLS (1024 números por imagen).

    Replica el paso hacia adelante del código de los autores (nets/dinov3_vit.py):
    los bloques se aplican sin las posiciones RoPE de DINOv3 y se toma el token CLS
    después de la normalización final. Como se preentrenó con recortes de 224x224,
    cada corte de 512x512 se reduce a 224x224 antes de entrar a la red.
    """

    TAMANO = 224

    def __init__(self, vit):
        super().__init__()
        self.normalizar = Normalizar([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        self.vit = vit

    def forward(self, x):  # x: (n, 1, alto, ancho)
        x = torch.nn.functional.interpolate(x, size=(self.TAMANO, self.TAMANO), mode="bilinear",
                                            antialias=True, align_corners=False)
        tokens, _ = self.vit.prepare_tokens_with_masks(self.normalizar(x))
        for bloque in self.vit.blocks:
            tokens = bloque(tokens)
        return self.vit.norm(tokens)[:, 0]


def cargar_orthofoundation() -> torch.nn.Module:
    """OrthoFoundation-L sobre la arquitectura ViT-L/16 de DINOv3."""
    # Se importa solo el módulo de las redes base: hubconf.py de DINOv3 pide dependencias
    # de segmentación que no se usan.
    sys.path.insert(0, str(CODIGO_DINOV3))
    from dinov3.hub.backbones import dinov3_vitl16

    vit = dinov3_vitl16(pretrained=False)
    estado = torch.load(PESOS_ORTHOFOUNDATION, map_location="cpu", weights_only=True)
    vit.load_state_dict({k.removeprefix("backbone."): v for k, v in estado.items()})
    return OrthoFoundation(vit).eval()


MODELOS = {"ResNet": cargar_resnet, "RadImageNet": cargar_radimagenet, "OrthoFoundation": cargar_orthofoundation}


def cargar_embeddings(modelo: str, plano: str, indice: pd.DataFrame | None = None):
    """Lee data/processed/embeddings/<modelo>/<plano>.npz.

    Regresa (media, maximo, info): dos arreglos (n, d) y un DataFrame con una fila por
    estudio, en el mismo orden, unido a indice_series.csv (fabricante, supresión, etc.).
    """
    d = np.load(SALIDA / modelo / f"{plano.lower()}.npz")
    indice = pd.read_csv(INDICE) if indice is None else indice
    info = (pd.DataFrame({"StudyInstanceUID": d["uids"], "SeriesInstanceUID": d["series"]})
            .merge(indice.drop(columns="StudyInstanceUID"), on="SeriesInstanceUID", how="left"))
    return d["media"], d["maximo"], info


@torch.no_grad()
def embeber_volumen(modelo, vol: torch.Tensor, dispositivo) -> torch.Tensor:
    """Pasa los cortes por la red en grupos y devuelve (n_cortes, dimensión del modelo)."""
    salidas = []
    for inicio in range(0, len(vol), CORTES_POR_PASADA):
        grupo = vol[inicio:inicio + CORTES_POR_PASADA]
        n = len(grupo)
        # Se rellena siempre a CORTES_POR_PASADA cortes: con un tamaño de lote fijo,
        # MIOpen (ROCm) compila los kernels una sola vez en lugar de uno por cada tamaño.
        grupo = torch.nn.functional.pad(grupo, (0, 0, 0, 0, 0, CORTES_POR_PASADA - n))
        x = grupo.unsqueeze(1).to(dispositivo, non_blocking=True)  # (n, 1, 512, 512)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=dispositivo.type == "cuda"):
            salidas.append(modelo(x)[:n].float().cpu())  # se descartan los cortes de relleno
    return torch.cat(salidas)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--modelo", default="ResNet", choices=list(MODELOS))
    parser.add_argument("--plano", required=True, choices=["Sagittal", "Coronal", "Axial"])
    parser.add_argument("--limite", type=int, help="procesar solo las primeras N series (prueba)")
    parser.add_argument("--workers", type=int, default=8, help="procesos que leen y estandarizan DICOM")
    args = parser.parse_args()

    indice = pd.read_csv(INDICE)
    indice = indice[indice["plano"] == args.plano]
    if args.limite:
        indice = indice.head(args.limite)

    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"{args.modelo} / {args.plano}: {len(indice)} series en {dispositivo}", flush=True)
    modelo = MODELOS[args.modelo]().to(dispositivo)

    cargador = torch.utils.data.DataLoader(
        SeriesDataset(indice, CARPETA_SERIES),
        batch_size=None,  # cada elemento ya es una serie completa
        num_workers=args.workers,
        prefetch_factor=4 if args.workers else None,
    )

    uids, series, medias, maximos = [], [], [], []
    inicio = time.time()
    for uid, serie, vol in tqdm(cargador, total=len(indice), mininterval=30):
        if vol is None:
            continue
        emb = embeber_volumen(modelo, vol, dispositivo)
        uids.append(uid)
        series.append(serie)
        medias.append(emb.mean(0).numpy())
        maximos.append(emb.max(0).values.numpy())

    sufijo = f"_prueba{args.limite}" if args.limite else ""
    destino = SALIDA / args.modelo / f"{args.plano.lower()}{sufijo}.npz"
    destino.parent.mkdir(parents=True, exist_ok=True)
    np.savez(destino, uids=np.array(uids), series=np.array(series),
             media=np.stack(medias), maximo=np.stack(maximos))
    print(f"Guardado {destino}: {len(uids)} estudios en {time.time() - inicio:.0f} s", flush=True)


if __name__ == "__main__":
    main()
