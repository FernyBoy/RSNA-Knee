"""Arma data/kaggle/: la carpeta que se sube a Kaggle como Dataset para la libreta 04.

La competencia corre sin internet, así que el Dataset lleva todo lo necesario:

    rsna_knee/            nuestro código (estandarización, arquitectura del clasificador)
    dinov3/               código de DINOv3 para construir el ViT de OrthoFoundation
    RadImageNet.pt        pesos del ajuste fino con los 4349 estudios (--todos)
    OrthoFoundation.pt    ídem; se guardan en float16 para que pesen la mitad

Uso (desde la raíz del repo):

    uv run python -m rsna_knee.paquete_kaggle
    uv run python -m rsna_knee.paquete_kaggle --sufijo ""   # pesos de la validación (pliegues 2-5)
"""

import argparse
import shutil

import torch

from rsna_knee.validacion import RAIZ

AJUSTE_FINO = RAIZ / "data" / "modelos" / "ajuste_fino"
CODIGO_DINOV3 = RAIZ / "data" / "modelos" / "OrthoFoundation" / "dinov3"
DESTINO = RAIZ / "data" / "kaggle"
MODULOS = ["__init__.py", "preprocesamiento.py", "embeddings.py", "validacion.py", "ajuste_fino.py"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sufijo", default="_completo", help="carpeta de pesos: <modelo><sufijo>")
    args = parser.parse_args()

    (DESTINO / "rsna_knee").mkdir(parents=True, exist_ok=True)
    for modulo in MODULOS:
        shutil.copy(RAIZ / "src" / "rsna_knee" / modulo, DESTINO / "rsna_knee" / modulo)
    shutil.copytree(CODIGO_DINOV3 / "dinov3", DESTINO / "dinov3" / "dinov3", dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__", "*.ipynb"))
    for modelo in ["RadImageNet", "OrthoFoundation"]:
        estado = torch.load(AJUSTE_FINO / f"{modelo}{args.sufijo}" / "modelo.pt", map_location="cpu", weights_only=True)
        estado = {k: v.half() if v.is_floating_point() else v for k, v in estado.items()}
        torch.save(estado, DESTINO / f"{modelo}.pt")
    tamano = sum(p.stat().st_size for p in DESTINO.rglob("*") if p.is_file()) / 2**20
    print(f"Listo: {DESTINO} ({tamano:.0f} MB)")


if __name__ == "__main__":
    main()
