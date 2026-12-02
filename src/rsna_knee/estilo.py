"""Formato de las tablas de las libretas.

    from rsna_knee.estilo import formatear
    formatear(df)                            # decimales fijos y encabezados alineados
    formatear(df, resaltar="Ensamble")       # resalta una fila (o una lista de filas)
    formatear(df, decimales=4)
"""

import pandas as pd

FONDO_RESALTADO = "#F2EEE3"
AZUL = "#0400A3"


def formatear(datos, decimales=3, resaltar=None):
    """Regresa un Styler de pandas con decimales fijos y, opcionalmente, filas resaltadas.

    Solo cambia cómo se muestra la tabla: los valores no se redondean.
    """
    df = datos.to_frame() if isinstance(datos, pd.Series) else datos
    estilo = df.style.format(precision=decimales, na_rep="—")
    if resaltar is not None:
        filas = [resaltar] if not isinstance(resaltar, (list, tuple)) else list(resaltar)
        filas = [f for f in filas if f in df.index]
        estilo = estilo.set_properties(subset=pd.IndexSlice[filas, :],
                                       **{"background-color": FONDO_RESALTADO, "font-weight": "bold"})
    return estilo.set_table_styles([
        {"selector": "th", "props": [("text-align", "left"), ("font-weight", "bold")]},
        {"selector": "th.col_heading", "props": [("color", AZUL), ("border-bottom", f"1px solid {AZUL}")]},
        {"selector": "td", "props": [("text-align", "right"), ("padding", "4px 10px")]},
    ])
