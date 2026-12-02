# Documentación

Documento del proyecto con el sistema de diseño **Investigación UNISON** (`unison-investigacion.sty`).

Compilar desde esta carpeta con XeLaTeX (dos veces, para el índice):

```bash
xelatex documentacion.tex && xelatex documentacion.tex
```

También se puede subir la carpeta completa a Overleaf y elegir el compilador XeLaTeX.
Si la fuente Victoria Tech no está instalada, el paquete usa TeX Gyre Heros.

Las figuras de `figuras/*.pdf` se regeneran desde la raíz del repo con:

```bash
uv run python documentacion/figuras/generar_figuras.py
```
