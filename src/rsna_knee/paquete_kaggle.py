"""Arma data/kaggle/: la carpeta que se sube a Kaggle como Dataset para la libreta 04.

La competencia corre sin internet, así que el Dataset lleva todo lo necesario:

    rsna_knee/            nuestro código (estandarización, arquitectura del clasificador)
    dinov3/               código de DINOv3 para construir el ViT de OrthoFoundation
    <modelo>.pt           pesos de cada red del ensamble (carpetas de data/modelos/ajuste_fino/),
                          en float16 para que pesen la mitad; la libreta 04 promedia todas
    rsna_knee_paquete.txt lista de modelos; la libreta 04 lo usa para encontrar el Dataset

Uso (desde la raíz del repo):

    uv run python -m rsna_knee.paquete_kaggle   # RadImageNet_completo y OrthoFoundation_completo
    uv run python -m rsna_knee.paquete_kaggle --modelos RadImageNet_completo OrthoFoundation_completo \
        RadImageNet_completo_con58_s1 OrthoFoundation_completo_con58_s1
    uv run python -m rsna_knee.paquete_kaggle --destino data/kaggle_2atencion --modelos ...   # otra carpeta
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
    parser.add_argument("--modelos", nargs="+", default=["RadImageNet_completo", "OrthoFoundation_completo"],
                        help="carpetas de data/modelos/ajuste_fino/ que entran al ensamble")
    parser.add_argument("--destino", default=str(DESTINO.relative_to(RAIZ)),
                        help="carpeta del paquete, relativa a la raíz del repo (por defecto data/kaggle)")
    args = parser.parse_args()
    destino = RAIZ / args.destino

    (destino / "rsna_knee").mkdir(parents=True, exist_ok=True)
    for modulo in MODULOS:
        shutil.copy(RAIZ / "src" / "rsna_knee" / modulo, destino / "rsna_knee" / modulo)
    shutil.copytree(CODIGO_DINOV3 / "dinov3", destino / "dinov3" / "dinov3", dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__", "*.ipynb"))
    for anterior in destino.glob("*.pt"):  # que no quede ningún modelo de un paquete anterior
        anterior.unlink()
    for modelo in args.modelos:
        estado = torch.load(AJUSTE_FINO / modelo / "modelo.pt", map_location="cpu", weights_only=True)
        estado = {k: v.half() if v.is_floating_point() else v for k, v in estado.items()}
        torch.save(estado, destino / f"{modelo}.pt")
    (destino / "rsna_knee_paquete.txt").write_text("\n".join(args.modelos) + "\n")
    tamano = sum(p.stat().st_size for p in destino.rglob("*") if p.is_file()) / 2**20
    print(f"Listo: {destino} ({tamano:.0f} MB)")


if __name__ == "__main__":
    main()
