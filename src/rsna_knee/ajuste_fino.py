"""Ajuste fino de RadImageNet u OrthoFoundation con las pseudo-etiquetas.

Cada estudio entra con sus tres planos (la serie elegida de cada uno, ya estandarizada en
data/volumenes/). De cada plano se toman K cortes repartidos a lo largo del volumen; cada corte
pasa por la red preentrenada (compartida entre planos) y se resume el plano con el promedio y el
máximo de sus cortes, como en los embeddings. Los tres resúmenes se concatenan y una capa lineal
da los 12 hallazgos. A diferencia del extractor congelado, aquí también se ajustan los pesos de la red:

    RadImageNet      ResNet-50 completa (25 M de parámetros), cortes de 256x256.
    OrthoFoundation  solo los últimos bloques del ViT-L (los demás quedan congelados), cortes de 224x224.

Se entrena con 4 de los 5 pliegues de la libreta 02 y el quinto sirve de validación: se guarda el
modelo de la época con mejor AUC en ese pliegue. En cada época también se predicen los 58 estudios
reales solo para registrarlos; no se usan para elegir nada.

Con --todos se entrena con los 4349 estudios (sin validación) durante las épocas indicadas y se guarda
la última; es para el modelo final, después de fijar las épocas con la validación.
Con --con-58 N se agregan además los 58 estudios con etiquetas reales, repetidos N veces por época
y sin label smoothing (sus etiquetas no tienen ruido). --semilla cambia la inicialización y el orden
de los datos, para entrenar otra red con la misma receta y promediarlas.

Uso (desde la raíz del repo; en Yuca, dentro de un trabajo de Slurm con GPU):

    uv run python -m rsna_knee.ajuste_fino --modelo RadImageNet
    uv run python -m rsna_knee.ajuste_fino --modelo RadImageNet --tamano 512 --lote 4   # cortes de 512x512
    uv run python -m rsna_knee.ajuste_fino --modelo RadImageNet --limite 64 --epocas 1   # prueba rápida
    uv run python -m rsna_knee.ajuste_fino --modelo RadImageNet --epocas 12 --todos      # modelo final

Salida en data/modelos/ajuste_fino/<modelo>/ (o <modelo>_<tamaño>/ si se cambia --tamano):
    modelo.pt          pesos de la mejor época
    predicciones.npz   predicciones del pliegue de validación y de los 58 en la mejor época
    historial.csv      pérdida y AUC por época
Con --todos la carpeta es <modelo>_completo/ y se guarda la última época; --con-58 y --semilla agregan
_con58 y _s<semilla> al nombre.

Modelo mejorado (--arquitectura atencion, carpeta <modelo>_atencion...):
    - 5 series fijas por estudio (sagital, coronal y axial con supresión grasa, más sagital y coronal
      sin ella; data/volumenes_5/), con los cortes ordenados por posición física.
    - Entrada 2.5D: cada imagen lleva 3 cortes vecinos como canales; 16 ventanas por serie (48 cortes).
    - Atención por hallazgo: cada hallazgo aprende cuánto pesa cada ventana de cada serie, en lugar
      del promedio y el máximo. También se guardan los pesos de atención de la mejor época.

    uv run python -m rsna_knee.ajuste_fino --modelo RadImageNet --arquitectura atencion --epocas 12
"""

import argparse
import math
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from rsna_knee.embeddings import cargar_orthofoundation, cargar_radimagenet
from rsna_knee.preprocesamiento import POSICIONES
from rsna_knee.validacion import PLANOS, RAIZ, auc_promedio, cargar_datos

VOLUMENES = RAIZ / "data" / "volumenes"
VOLUMENES_5 = RAIZ / "data" / "volumenes_5"
INDICE_POSICIONES = RAIZ / "data" / "processed" / "indice_posiciones.csv"
SALIDA = RAIZ / "data" / "modelos" / "ajuste_fino"


class Estudios(torch.utils.data.Dataset):
    """Devuelve (cortes uint8 (3, K, 512, 512), presencia de cada plano (3,), etiquetas (12,))."""

    def __init__(self, uids, Y, indice, cortes, entrenamiento):
        self.uids, self.Y, self.k, self.entrenamiento = list(uids), Y, cortes, entrenamiento
        series = indice.set_index(["StudyInstanceUID", "plano"])["SeriesInstanceUID"]
        self.rutas = [[VOLUMENES / p.lower() / f"{series.get((u, p))}.npy" for p in PLANOS] for u in self.uids]

    def __len__(self):
        return len(self.uids)

    def indices(self, n):
        """K cortes repartidos de forma uniforme; al entrenar se desplazan al azar dentro de su tramo."""
        posiciones = np.linspace(0, n - 1, self.k)
        if self.entrenamiento:
            posiciones = posiciones + np.random.uniform(-0.5, 0.5, self.k) * (n - 1) / max(self.k - 1, 1)
        return np.clip(np.round(posiciones), 0, n - 1).astype(int)

    def __getitem__(self, i):
        x = np.zeros((len(PLANOS), self.k, 512, 512), dtype=np.uint8)
        presente = np.zeros(len(PLANOS), dtype=np.float32)
        for j, ruta in enumerate(self.rutas[i]):
            if ruta.exists():  # faltan las 2 series dañadas
                vol = np.load(ruta, mmap_mode="r")
                x[j] = vol[self.indices(len(vol))]
                presente[j] = 1
        return torch.from_numpy(x), torch.from_numpy(presente), torch.from_numpy(self.Y[i].astype(np.float32))


def indices_ventanas(n, ventanas, entrenamiento):
    """(ventanas, 3) índices de cortes: cada ventana es un corte central y sus dos vecinos.

    Los centros se reparten de forma uniforme a lo largo del volumen; al entrenar se desplazan al
    azar dentro de su tramo. En los bordes se repite el corte extremo.
    """
    centros = np.linspace(1, n - 2, ventanas) if n >= 3 else np.linspace(0, n - 1, ventanas)
    if entrenamiento:
        centros = centros + np.random.uniform(-0.5, 0.5, ventanas) * max(n - 3, 0) / max(ventanas - 1, 1)
    centros = np.clip(np.round(centros), 0, n - 1).astype(int)
    return np.clip(centros[:, None] + np.array([-1, 0, 1]), 0, n - 1)


def preparar_ventanas(vol, ventanas, tamano, entrenamiento=False):
    """Volumen uint8 (n, 512, 512) -> ventanas 2.5D uint8 (ventanas, 3, tamano, tamano)."""
    x = torch.from_numpy(np.ascontiguousarray(vol[indices_ventanas(len(vol), ventanas, entrenamiento)]))
    if x.shape[-1] != tamano:  # se reduce aquí, en la CPU, para no mover imágenes de 512 a la GPU
        x = F.interpolate(x.float(), size=(tamano, tamano), mode="bilinear", antialias=True, align_corners=False)
        x = x.round().clamp(0, 255).to(torch.uint8)
    return x


class EstudiosAtencion(torch.utils.data.Dataset):
    """Devuelve (ventanas uint8 (P, V, 3, t, t), presencia de cada serie (P,), etiquetas)."""

    def __init__(self, uids, Y, indice, posiciones, ventanas, tamano, entrenamiento):
        self.uids, self.Y, self.v, self.t, self.entrenamiento = list(uids), Y, ventanas, tamano, entrenamiento
        series = indice.set_index(["StudyInstanceUID", "posicion"])["SeriesInstanceUID"]
        self.rutas = [[VOLUMENES_5 / p / f"{series.get((u, p))}.npy" for p in posiciones] for u in self.uids]

    def __len__(self):
        return len(self.uids)

    def __getitem__(self, i):
        x = torch.zeros((len(self.rutas[i]), self.v, 3, self.t, self.t), dtype=torch.uint8)
        presente = torch.zeros(len(self.rutas[i]))
        for j, ruta in enumerate(self.rutas[i]):
            if ruta.exists():  # posición que el estudio no tiene, o serie dañada
                x[j] = preparar_ventanas(np.load(ruta, mmap_mode="r"), self.v, self.t, self.entrenamiento)
                presente[j] = 1
        return x, presente, torch.from_numpy(self.Y[i].astype(np.float32))


def aumentar(x):
    """Aumento de datos en GPU, igual para todos los cortes de un mismo plano.

    Pequeña rotación (±10°), escala (0.9-1.1) y traslación (±5 %), más cambios de brillo y contraste.
    x: (n_planos, K, 1, alto, ancho) en [0, 1].
    """
    n, k = x.shape[:2]
    angulo = torch.empty(n, device=x.device).uniform_(-10, 10) * math.pi / 180
    escala = torch.empty(n, device=x.device).uniform_(0.9, 1.1)
    traslacion = torch.empty(n, 2, device=x.device).uniform_(-0.05, 0.05)
    theta = torch.zeros(n, 2, 3, device=x.device)
    theta[:, 0, 0] = torch.cos(angulo) / escala
    theta[:, 0, 1] = -torch.sin(angulo) / escala
    theta[:, 1, 0] = torch.sin(angulo) / escala
    theta[:, 1, 1] = torch.cos(angulo) / escala
    theta[:, :, 2] = traslacion
    theta = theta.repeat_interleave(k, 0)
    planos = x.flatten(0, 1)
    rejilla = F.affine_grid(theta, planos.shape, align_corners=False)
    planos = F.grid_sample(planos, rejilla, align_corners=False).view_as(x)
    contraste = torch.empty(n, 1, 1, 1, 1, device=x.device).uniform_(0.85, 1.15)
    brillo = torch.empty(n, 1, 1, 1, 1, device=x.device).uniform_(-0.05, 0.05)
    return ((planos - 0.5) * contraste + 0.5 + brillo).clamp(0, 1)


class RedOrthoParcial(torch.nn.Module):
    """OrthoFoundation con solo los últimos bloques entrenables; los demás corren sin gradiente."""

    def __init__(self, ortho, entrenables):
        super().__init__()
        self.normalizar, self.vit, self.n = ortho.normalizar, ortho.vit, entrenables
        for parametro in self.vit.parameters():
            parametro.requires_grad = False
        for modulo in [*self.vit.blocks[-entrenables:], self.vit.norm]:
            for parametro in modulo.parameters():
                parametro.requires_grad = True

    def forward(self, x):
        with torch.no_grad():
            tokens, _ = self.vit.prepare_tokens_with_masks(self.normalizar(x))
            for bloque in self.vit.blocks[:-self.n]:
                tokens = bloque(tokens)
        for bloque in self.vit.blocks[-self.n:]:
            tokens = bloque(tokens)
        return self.vit.norm(tokens)[:, 0]


class Clasificador(torch.nn.Module):
    """Red por corte -> promedio y máximo por plano -> capa lineal con los 12 hallazgos."""

    def __init__(self, red, dim, tamano, n_hallazgos):
        super().__init__()
        self.red, self.tamano = red, tamano
        self.norma = torch.nn.LayerNorm(2 * dim)
        self.cabeza = torch.nn.Sequential(torch.nn.Dropout(0.3),
                                          torch.nn.Linear(len(PLANOS) * 2 * dim + len(PLANOS), n_hallazgos))

    def forward(self, x, presente, entrenamiento=False):
        b, p, k = x.shape[:3]
        x = x.view(b * p, k, 1, *x.shape[-2:]).float() / 255
        x = F.interpolate(x.flatten(0, 1), size=(self.tamano, self.tamano), mode="bilinear",
                          antialias=True, align_corners=False).view(b * p, k, 1, self.tamano, self.tamano)
        if entrenamiento:
            x = aumentar(x)
        f = self.red(x.flatten(0, 1)).float().view(b, p, k, -1)
        f = self.norma(torch.cat([f.mean(2), f.amax(2)], -1)) * presente[..., None]
        return self.cabeza(torch.cat([f.flatten(1), presente], 1))


class ClasificadorAtencion(torch.nn.Module):
    """Red por ventana 2.5D -> atención por hallazgo sobre todas las ventanas de todas las series.

    Para cada hallazgo h, cada ventana i recibe un puntaje s(i, h) = w_h · f_i; una softmax sobre las
    ventanas de las series presentes da los pesos a(i, h), y el resumen del hallazgo es la suma de
    a(i, h) f_i. A cada vector se le suma un vector aprendido de su serie, para que la atención sepa
    de qué serie viene cada ventana.
    """

    def __init__(self, red, dim, tamano, n_posiciones, n_hallazgos):
        super().__init__()
        self.red, self.tamano = red, tamano
        self.norma = torch.nn.LayerNorm(dim)
        self.posicion = torch.nn.Parameter(torch.zeros(n_posiciones, dim))
        self.puntaje = torch.nn.Linear(dim, n_hallazgos)
        self.abandono = torch.nn.Dropout(0.3)
        self.pesos = torch.nn.Parameter(torch.empty(n_hallazgos, dim).uniform_(-dim ** -0.5, dim ** -0.5))
        self.sesgo = torch.nn.Parameter(torch.zeros(n_hallazgos))
        self.presencia = torch.nn.Linear(n_posiciones, n_hallazgos)

    def forward(self, x, presente, entrenamiento=False, devolver_atencion=False):
        b, p, v = x.shape[:3]
        x = x.view(b * p, v, *x.shape[-3:]).float() / 255
        if x.shape[-1] != self.tamano:
            x = F.interpolate(x.flatten(0, 1), size=(self.tamano, self.tamano), mode="bilinear",
                              antialias=True, align_corners=False).view(b * p, v, 3, self.tamano, self.tamano)
        if entrenamiento:
            x = aumentar(x)
        f = self.red(x.flatten(0, 1)).float().view(b, p, v, -1)
        f = self.norma(f) + self.posicion[None, :, None]
        puntajes = self.puntaje(f).float().masked_fill(presente[:, :, None, None] == 0, -1e4)
        atencion = torch.softmax(puntajes.flatten(1, 2), dim=1)                     # (b, p*v, hallazgos)
        resumen = torch.einsum("bnh,bnd->bhd", atencion, f.flatten(1, 2))          # (b, hallazgos, dim)
        logits = (self.abandono(resumen) * self.pesos).sum(-1) + self.sesgo + self.presencia(presente)
        return (logits, atencion.view(b, p, v, -1)) if devolver_atencion else logits


TAMANO_POR_DEFECTO = {"RadImageNet": 256, "OrthoFoundation": 224}


def construir(nombre, n_hallazgos, entrenables, tamano, arquitectura="base", n_posiciones=5):
    if nombre == "RadImageNet":
        red, dim = cargar_radimagenet(), 2048
    else:
        red, dim = RedOrthoParcial(cargar_orthofoundation(), entrenables), 1024
    if arquitectura == "atencion":
        return ClasificadorAtencion(red, dim, tamano, n_posiciones, n_hallazgos)
    return Clasificador(red, dim, tamano, n_hallazgos)


@torch.no_grad()
def predecir(modelo, cargador, dispositivo, atencion=False):
    """Probabilidades (n, hallazgos); con atencion=True también los pesos de atención (n, P, V, hallazgos)."""
    modelo.eval()
    salidas, pesos = [], []
    for x, presente, _ in cargador:
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            salida = modelo(x.to(dispositivo, non_blocking=True), presente.to(dispositivo),
                            **({"devolver_atencion": True} if atencion else {}))
        logits = salida[0] if atencion else salida
        salidas.append(torch.sigmoid(logits.float()).cpu())
        if atencion:
            pesos.append(salida[1].half().cpu())
    probabilidades = torch.cat(salidas).numpy()
    return (probabilidades, torch.cat(pesos).numpy()) if atencion else probabilidades


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--modelo", required=True, choices=["RadImageNet", "OrthoFoundation"])
    parser.add_argument("--epocas", type=int, default=8)
    parser.add_argument("--lote", type=int, default=8, help="estudios por lote")
    parser.add_argument("--cortes", type=int, default=16, help="cortes por plano")
    parser.add_argument("--lr", type=float, default=1e-4, help="tasa de aprendizaje de la red (la cabeza usa 10x)")
    parser.add_argument("--tamano", type=int, help="lado de los cortes al entrar a la red (por defecto 256 en "
                        "RadImageNet y 224 en OrthoFoundation; los volúmenes guardados son de 512)")
    parser.add_argument("--entrenables", type=int, default=4, help="bloques entrenables de OrthoFoundation")
    parser.add_argument("--pliegue", type=int, default=0, help="pliegue de validación (0-4)")
    parser.add_argument("--suavizado", type=float, default=0.05, help="label smoothing por el ruido de las pseudo-etiquetas")
    parser.add_argument("--limite", type=int, help="usar solo N estudios de entrenamiento y validación (prueba)")
    parser.add_argument("--todos", action="store_true",
                        help="entrenar con los 4349 estudios, sin validación, y guardar la última época")
    parser.add_argument("--con-58", type=int, default=0,
                        help="agregar los 58 estudios con etiquetas reales, repetidos N veces (requiere --todos)")
    parser.add_argument("--semilla", type=int, default=0)
    parser.add_argument("--arquitectura", choices=["base", "atencion"], default="base",
                        help="base: 3 planos, media y máximo; atencion: 5 series, 2.5D y atención por hallazgo")
    parser.add_argument("--ventanas", type=int, default=16, help="ventanas 2.5D por serie (arquitectura atencion)")
    parser.add_argument("--posiciones", nargs="+", default=[p[0] for p in POSICIONES],
                        choices=[p[0] for p in POSICIONES], help="series fijas que usa la arquitectura atencion")
    parser.add_argument("--workers", type=int, default=14)
    args = parser.parse_args()

    assert not args.con_58 or args.todos, "--con-58 solo tiene sentido con --todos: los 58 dejan de ser prueba"
    torch.manual_seed(args.semilla)
    np.random.seed(args.semilla)
    d = cargar_datos()
    ent, val = d["pliegues"][args.pliegue]
    if args.todos:
        ent, val = np.arange(len(d["ENT"])), np.array([], dtype=int)
    if args.limite:
        ent, val = ent[:args.limite], val[:args.limite]
    Y, ENT = d["Y"], d["ENT"]

    tamano = args.tamano or TAMANO_POR_DEFECTO[args.modelo]
    atencion = args.arquitectura == "atencion"
    if atencion:
        indice_posiciones = pd.read_csv(INDICE_POSICIONES)

    def iniciar_trabajador(_):
        np.random.seed(torch.initial_seed() % 2**32)
        torch.set_num_threads(1)

    def cargador(uids, y, entrenamiento):
        if atencion:
            datos = EstudiosAtencion(uids, y, indice_posiciones, args.posiciones, args.ventanas, tamano, entrenamiento)
        else:
            datos = Estudios(uids, y, d["indice"], args.cortes, entrenamiento)
        return torch.utils.data.DataLoader(
            datos, batch_size=args.lote, shuffle=entrenamiento, drop_last=entrenamiento,
            num_workers=args.workers, pin_memory=True, persistent_workers=True, prefetch_factor=4,
            worker_init_fn=iniciar_trabajador)

    # Una columna extra marca las etiquetas reales: a esas no se les aplica label smoothing.
    uids_ent = list(ENT[ent])
    y_ent = np.hstack([Y[ent], np.zeros((len(ent), 1))])
    if args.con_58:
        uids_ent += list(d["PRU"]) * args.con_58
        y_ent = np.vstack([y_ent, np.tile(np.hstack([d["Y_58"], np.ones((len(d["PRU"]), 1))]), (args.con_58, 1))])
    c_ent = cargador(uids_ent, y_ent, True)
    c_val = cargador(ENT[val], Y[val], False) if len(val) else None
    c_58 = cargador(d["PRU"], d["Y_58"], False)

    dispositivo = torch.device("cuda")
    modelo = construir(args.modelo, len(d["hallazgos"]), args.entrenables, tamano, args.arquitectura,
                       len(args.posiciones)).to(dispositivo)
    red = [p for p in modelo.red.parameters() if p.requires_grad]
    resto = [p for n, p in modelo.named_parameters() if not n.startswith("red.")]
    optimizador = torch.optim.AdamW([{"params": red, "lr": args.lr}, {"params": resto, "lr": args.lr * 10}],
                                    weight_decay=1e-2)
    pasos = args.epocas * len(c_ent)
    calentamiento = max(1, min(300, pasos // 10))
    programa = torch.optim.lr_scheduler.LambdaLR(optimizador, lambda s: min(1, (s + 1) / calentamiento)
                                                 * 0.5 * (1 + math.cos(math.pi * min(s, pasos) / pasos)))
    # Peso de los positivos como class_weight="balanced": los hallazgos raros pesan más (máximo 10).
    prevalencia = Y[ent].mean(0)
    peso_positivos = torch.tensor(np.clip((1 - prevalencia) / prevalencia, 1, 10), dtype=torch.float32, device=dispositivo)
    perdida_fn = torch.nn.BCEWithLogitsLoss(pos_weight=peso_positivos)

    # Con un tamaño distinto al de por defecto se guarda en otra carpeta, p. ej. RadImageNet_512.
    carpeta = SALIDA / (args.modelo if tamano == TAMANO_POR_DEFECTO[args.modelo] else f"{args.modelo}_{tamano}")
    if atencion:
        carpeta = carpeta.with_name(carpeta.name + "_atencion"
                                    + (f"_{len(args.posiciones)}series" if len(args.posiciones) != len(POSICIONES) else "")
                                    + (f"_v{args.ventanas}" if args.ventanas != 16 else ""))
    if args.todos:
        carpeta = carpeta.with_name(carpeta.name + "_completo"
                                    + (f"_con58" if args.con_58 else "") + (f"_s{args.semilla}" if args.semilla else ""))
    carpeta.mkdir(parents=True, exist_ok=True)
    entrenables = sum(p.numel() for p in red) / 1e6
    print(f"{args.modelo}: {entrenables:.1f} M parámetros entrenables en la red | "
          f"{len(ent)} estudios de entrenamiento (+ los 58 x {args.con_58}), {len(val)} de validación, "
          f"{len(c_ent)} pasos por época", flush=True)

    historial, mejor = [], -1
    for epoca in range(1, args.epocas + 1):
        modelo.train()
        inicio, total = time.time(), 0.0
        for paso, (x, presente, y) in enumerate(c_ent, 1):
            y, real = y[:, :-1].to(dispositivo), y[:, -1:].to(dispositivo)
            suavizado = args.suavizado * (1 - real)  # 0 para las etiquetas reales
            y = y * (1 - 2 * suavizado) + suavizado
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = modelo(x.to(dispositivo, non_blocking=True), presente.to(dispositivo), entrenamiento=True)
            perdida = perdida_fn(logits.float(), y)
            optimizador.zero_grad(set_to_none=True)
            perdida.backward()
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
            optimizador.step()
            programa.step()
            total += perdida.item()
            if paso % 100 == 0:
                print(f"  época {epoca} paso {paso}/{len(c_ent)} pérdida {total / paso:.4f} "
                      f"({time.time() - inicio:.0f} s)", flush=True)

        a_val = a_58 = np.empty(0)
        if c_val is None:
            p_val = np.empty((0, Y.shape[1]))
        elif atencion:
            p_val, a_val = predecir(modelo, c_val, dispositivo, atencion=True)
        else:
            p_val = predecir(modelo, c_val, dispositivo)
        if atencion:
            p_58, a_58 = predecir(modelo, c_58, dispositivo, atencion=True)
        else:
            p_58 = predecir(modelo, c_58, dispositivo)
        fila = {"epoca": epoca, "perdida": total / len(c_ent),
                "auc_validacion": auc_promedio(Y[val], p_val) if c_val is not None else np.nan,
                "auc_58": auc_promedio(d["Y_58"], p_58), "segundos": time.time() - inicio}
        historial.append(fila)
        pd.DataFrame(historial).to_csv(carpeta / "historial.csv", index=False)
        print(f"Época {epoca}: pérdida {fila['perdida']:.4f} | AUC validación {fila['auc_validacion']:.4f} | "
              f"AUC 58 {fila['auc_58']:.4f} | {fila['segundos']:.0f} s | "
              f"memoria GPU máx. {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
        if args.todos or fila["auc_validacion"] > mejor:  # se elige la época solo con la validación
            mejor = fila["auc_validacion"]
            torch.save(modelo.state_dict(), carpeta / "modelo.pt")
            np.savez(carpeta / "predicciones.npz", epoca=epoca, val_uids=np.asarray(ENT[val]), val=p_val,
                     prueba_uids=np.asarray(d["PRU"]), prueba=p_58, atencion_val=a_val, atencion_prueba=a_58,
                     posiciones=np.asarray(args.posiciones if atencion else PLANOS))
    print(f"Listo: mejor AUC de validación {mejor:.4f}", flush=True)


if __name__ == "__main__":
    main()
