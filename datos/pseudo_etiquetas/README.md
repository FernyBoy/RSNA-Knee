# Pseudo-etiquetas

Etiquetas 0/1 de los 12 hallazgos, extraídas de los reportes radiológicos de `train.csv`.
Se generaron con Claude Code (Claude Opus 5.5), que leyó cada reporte en su idioma original;
no se usaron reglas ni palabras clave.

| Archivo | Estudios | Cómo se generó |
|---|---|---|
| `claude_code_58.csv` | 58 con etiqueta real | Una sola sesión, sin ver las etiquetas reales; sirve para medir el acuerdo (84.5 %) |
| `claude_code_4349.csv` | 4349 sin etiqueta | 40 subagentes en paralelo, unos 109 reportes cada uno |

Las instrucciones son las mismas en ambos casos: las definiciones y reglas de `SYSTEM_PROMPT`
en `src/rsna_knee/pseudo_etiquetas.py`, más una regla extra: si un estudio trae dos reportes
(nota bilateral), un hallazgo cuenta si aparece en cualquiera de los dos.

Limitaciones conocidas:
- Cada subagente aplicó con criterio propio los casos límite. Por ejemplo, algunos contaron
  el derrame "mínimo" como 1 y otros como 0, y lo mismo pasó con hallazgos "posibles" o "R/O".
- Las prevalencias son más bajas que en los 58 estudios etiquetados a mano, sobre todo en Synovitis,
  Fracture, ACL y Contusion. Parte de la diferencia viene de que las etiquetas reales parecen basarse también en las imágenes,
  y parte de que los 58 probablemente no son una muestra representativa.
- No es reproducible al 100 %: volver a generarlas puede cambiar algunos casos ambiguos.
