"""Pseudo-etiquetado de los reportes radiológicos con Claude Opus 5.5.

Lee los reportes de `train.csv`, le pide a Claude que marque cada uno de los 12
hallazgos como presente (1) o ausente (0) y guarda el resultado.

Usa la Message Batches API: las solicitudes se procesan de forma asíncrona
(normalmente en menos de 1 hora) a la mitad del precio normal.

Uso (desde la raíz del repositorio; requiere ANTHROPIC_API_KEY):

    # 1. Probar el prompt solo con los 58 estudios etiquetados a mano
    uv run python -m rsna_knee.pseudo_etiquetas enviar --solo-etiquetados

    # 2. Revisar el estado y, cuando termine, descargar los resultados
    uv run python -m rsna_knee.pseudo_etiquetas descargar <batch_id>

    # 3. Si el acuerdo con los 58 es bueno, etiquetar todos los estudios
    uv run python -m rsna_knee.pseudo_etiquetas enviar

Salidas en `datos/pseudo_etiquetas/`:
    lote_<batch_id>.json        qué se envió: modelo, prompt, fecha y custom_id -> estudio
    respuestas_<batch_id>.jsonl respuesta cruda de cada estudio (para auditar)
    pseudo_etiquetas_<batch_id>.csv  StudyInstanceUID + 12 columnas 0/1
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import anthropic
import pandas as pd
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request

RAIZ = Path(__file__).resolve().parents[2]
TRAIN_CSV = RAIZ / "data" / "raw" / "train.csv"
SALIDA = RAIZ / "datos" / "pseudo_etiquetas"

MODELO = "claude-opus-5-5"
ESFUERZO = "low"  # tarea de clasificación: no necesita razonamiento largo

HALLAZGOS = [
    "ACL", "MCL", "Medial Meniscus", "Lateral Meniscus", "Medial OA", "Lateral OA",
    "PF OA", "Effusion", "Synovitis", "Baker's", "Contusion", "Fracture",
]

# Las definiciones y reglas de abajo son decisiones del equipo: se validan
# comparando contra los 58 estudios etiquetados a mano.
SYSTEM_PROMPT = """You label knee MRI radiology reports for a machine-learning dataset.

Reports come from many countries and may be written in any language (English, Spanish, Turkish, Croatian, Greek, German, Bulgarian, Dutch, French, ...). Read the report in its original language.

For each of the 12 findings below, output 1 if the report states the finding is present in the examined knee, and 0 otherwise.

Findings:
- ACL: anterior cruciate ligament tear, partial or complete (including a torn ACL graft).
- MCL: medial collateral ligament injury (sprain, partial or complete tear).
- Medial Meniscus: tear of the medial meniscus (any tear type, including degenerative tears).
- Lateral Meniscus: tear of the lateral meniscus (any tear type, including degenerative tears).
- Medial OA: osteoarthritis / degenerative arthrosis of the medial tibiofemoral compartment (cartilage loss with degenerative changes, osteophytes).
- Lateral OA: osteoarthritis / degenerative arthrosis of the lateral tibiofemoral compartment.
- PF OA: osteoarthritis / degenerative arthrosis of the patellofemoral compartment (including advanced chondromalacia patellae with degenerative changes).
- Effusion: joint effusion beyond a physiological amount (small, moderate or large effusion; hemarthrosis counts).
- Synovitis: synovitis or synovial thickening/proliferation.
- Baker's: Baker's (popliteal) cyst.
- Contusion: bone contusion / bone bruise / post-traumatic bone marrow edema.
- Fracture: any fracture (including osteochondral, avulsion, stress or insufficiency fractures).

Rules:
- Mark 1 when the finding is described as present, including when it is described as probable or likely.
- Mark 0 when the finding is negated, described as normal or intact, only mentioned as "cannot be excluded", or not mentioned at all.
- Placeholders such as [DATE], [NAME] or [REDACTED] are anonymization markers; ignore them."""

ESQUEMA = {
    "type": "object",
    "properties": {h: {"type": "integer", "enum": [0, 1]} for h in HALLAZGOS},
    "required": HALLAZGOS,
    "additionalProperties": False,
}


def construir_solicitud(custom_id: str, reporte: str) -> Request:
    return Request(
        custom_id=custom_id,
        params=MessageCreateParamsNonStreaming(
            model=MODELO,
            max_tokens=4000,  # el razonamiento interno también cuenta aquí
            system=SYSTEM_PROMPT,
            output_config={"effort": ESFUERZO, "format": {"type": "json_schema", "schema": ESQUEMA}},
            messages=[{"role": "user", "content": f"<report>\n{reporte}\n</report>"}],
        ),
    )


def enviar(solo_etiquetados: bool, limite: int | None) -> None:
    train = pd.read_csv(TRAIN_CSV)
    if solo_etiquetados:
        train = train.dropna(subset=HALLAZGOS)
    if limite:
        train = train.head(limite)

    # custom_id solo admite letras, números, "_" y "-" (máx. 64), así que usamos
    # el número de fila y guardamos la correspondencia con el StudyInstanceUID.
    ids = {f"fila-{i}": uid for i, uid in zip(train.index, train["StudyInstanceUID"])}
    solicitudes = [construir_solicitud(cid, rep) for cid, rep in zip(ids, train["Report"])]

    lote = anthropic.Anthropic().messages.batches.create(requests=solicitudes)

    SALIDA.mkdir(parents=True, exist_ok=True)
    info = {
        "batch_id": lote.id,
        "fecha": datetime.now(timezone.utc).isoformat(),
        "modelo": MODELO,
        "esfuerzo": ESFUERZO,
        "solo_etiquetados": solo_etiquetados,
        "n_solicitudes": len(solicitudes),
        "system_prompt": SYSTEM_PROMPT,
        "custom_ids": ids,
    }
    (SALIDA / f"lote_{lote.id}.json").write_text(json.dumps(info, indent=1, ensure_ascii=False))
    print(f"Lote creado: {lote.id} ({len(solicitudes)} solicitudes)")
    print(f"Revisa el estado con: uv run python -m rsna_knee.pseudo_etiquetas descargar {lote.id}")


def descargar(batch_id: str) -> None:
    client = anthropic.Anthropic()
    lote = client.messages.batches.retrieve(batch_id)
    c = lote.request_counts
    print(f"Estado: {lote.processing_status} | procesando={c.processing} ok={c.succeeded} "
          f"error={c.errored} expiradas={c.expired} canceladas={c.canceled}")
    if lote.processing_status != "ended":
        print("El lote sigue en proceso; vuelve a intentarlo más tarde.")
        return

    ids = json.loads((SALIDA / f"lote_{batch_id}.json").read_text())["custom_ids"]
    filas, problemas = [], []
    tokens_entrada = tokens_salida = 0
    with open(SALIDA / f"respuestas_{batch_id}.jsonl", "w", encoding="utf-8") as crudo:
        # Los resultados llegan en cualquier orden: se asocian por custom_id.
        for r in client.messages.batches.results(batch_id):
            crudo.write(r.to_json(indent=None) + "\n")
            uid = ids[r.custom_id]
            if r.result.type != "succeeded":
                problemas.append((uid, r.result.type))
                continue
            msg = r.result.message
            tokens_entrada += msg.usage.input_tokens
            tokens_salida += msg.usage.output_tokens
            if msg.stop_reason != "end_turn":  # p. ej. "max_tokens" o "refusal"
                problemas.append((uid, msg.stop_reason))
                continue
            texto = next(b.text for b in msg.content if b.type == "text")
            filas.append({"StudyInstanceUID": uid, **json.loads(texto)})

    tabla = pd.DataFrame(filas, columns=["StudyInstanceUID", *HALLAZGOS])
    tabla.to_csv(SALIDA / f"pseudo_etiquetas_{batch_id}.csv", index=False)
    print(f"Guardados {len(tabla)} estudios en {SALIDA / f'pseudo_etiquetas_{batch_id}.csv'}")
    print(f"Tokens usados: {tokens_entrada:,} de entrada, {tokens_salida:,} de salida")
    if problemas:
        print(f"{len(problemas)} estudios sin etiqueta: {problemas[:10]}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="comando", required=True)
    p_enviar = sub.add_parser("enviar", help="crea un lote de solicitudes")
    p_enviar.add_argument("--solo-etiquetados", action="store_true", help="solo los 58 estudios con etiquetas")
    p_enviar.add_argument("--limite", type=int, help="enviar solo los primeros N estudios (para pruebas)")
    p_desc = sub.add_parser("descargar", help="revisa el estado y descarga los resultados")
    p_desc.add_argument("batch_id")
    args = parser.parse_args()

    if args.comando == "enviar":
        enviar(args.solo_etiquetados, args.limite)
    else:
        descargar(args.batch_id)


if __name__ == "__main__":
    main()
