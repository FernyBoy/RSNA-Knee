Integrantes:
Angel Fernando Bórquez Guerrero: a219108106
Angel Alberto Amaya Soria: albertoamaya
Javier Leonardo Miranda Sánchez: javiermirandasanchez

Secciones:
1. El problema. 
Qué se predice, con qué datos, con qué métrica y por qué esa métrica tiene sentido para ese problema.

2. Los datos. 
Qué encontraron en la exploración que cambió lo que hicieron: distribuciones, faltantes, desbalance, estructura temporal o por grupos, diferencias entre entrenamiento y prueba.

3. La validación. 
Cómo separaron los datos para validar, por qué esa partición imita a la de la competencia, y una tabla que compare la puntuación en validación con la del leaderboard público en varios envíos. Si no se parecen, qué creen que pasa.

4. La línea base y la ruta de mejora. 
El modelo más simple razonable y cada mejora importante después, con su puntuación en validación. Incluye lo que no funcionó.

5. El modelo final. 
Qué es, sus hiperparámetros y cómo se eligieron, y cuánto tarda en entrenar.

6. El resultado. 
Puntuación del envío final (pública y privada, si la hay), lugar en la tabla o lugar equivalente, número de equipos y las capturas correspondientes.

7. Qué harían con más tiempo.

8. Equipo y uso de IA. 
Qué hizo cada integrante y para qué usaron asistentes de IA.

Uso de IA:
- `datos/descargar.py`: Angel Fernando Bórquez Guerrero usó Claude Code (Claude Opus 5.5), que creó el archivo a partir del fragmento de `kagglehub` que proporciona Kaggle; agregó la función `main()` y el docstring con los requisitos de uso.
- Archivos DICOM: Angel Alberto Amaya Soria usó Claude Code (Claude Opus 5.5) para obtener una explicación de qué son los archivos DICOM (imagen y metadatos), cómo se organizan en estudios, series e instancias en los datos de la competencia y qué implica eso para el proyecto.
- Estructura de los datos: Angel Fernando Bórquez Guerrero usó Claude Code (Claude Opus 5.5) para entender mejor cómo se distribuyen los estudios, las series y los archivos DICOM (qué es una rebanada o *slice*, qué identifica cada UID y la relación entre visita, secuencias y cortes).
- Metadatos DICOM: Angel Fernando Bórquez Guerrero y Angel Alberto Amaya Soria usaron Claude Code (Claude Opus 5.5) para obtener una breve descripción de cada campo de la metadata de un archivo `.dcm` y una lista de qué campos sirven para el EDA.
- Contexto del proyecto y revisión del plan: Angel Fernando Bórquez Guerrero y Angel Alberto Amaya Soria usaron Claude Code (Claude Opus 5.5) para revisar la estructura del repositorio, los datos y los requisitos del curso, y para obtener comentarios sobre el plan del EDA, el uso de los reportes y el modelo. De ahí salieron las sugerencias de leer solo la cabecera DICOM, usar un clasificador de idioma en lugar de un LLM, no quitar las *stopwords* antes de los embeddings, extraer pseudo-etiquetas de los reportes con un LLM y validar con los 58 estudios etiquetados.
- `src/rsna_knee/metadatos.py`: Angel Fernando Bórquez Guerrero y Angel Alberto Amaya Soria usaron Claude Code (Claude Opus 5.5), que escribió el módulo que extrae los metadatos DICOM a un CSV (una fila por serie, leyendo solo la cabecera y en paralelo) y agregó `pandas` como dependencia.
- EDA de resonancias (secciones 1.1 a 1.3 de `01-exploracion.ipynb`): Angel Fernando Bórquez Guerrero usó Claude Code (Claude Opus 5.5) para obtener el código de las celdas y las gráficas (barras, boxplots, histogramas, primer vistazo de los cortes) y la interpretación de los resultados.
- Definiciones de campos DICOM: Angel Alberto Amaya Soria usó Claude Code (Claude Opus 5.5) para obtener definiciones breves en prosa de Pixel Spacing, campo de visión, Slice Thickness, Spacing Between Slices, Photometric Interpretation, Bits Stored, Pixel Representation, Window Center y Width, y Rescale Slope e Intercept.
- EDA de reportes (sección 2 de `01-exploracion.ipynb`): Angel Fernando Bórquez Guerrero usó Claude Code (Claude Opus 5.5), que sugirió la librería `lingua` para detectar idiomas, detectó que los reportes clasificados como latín y bosnio eran en realidad inglés y croata, y dio el código para analizar los 58 estudios etiquetados (prevalencia y matriz de correlación).
- Corrección de errores en `01-exploracion.ipynb`: Angel Fernando Bórquez Guerrero usó Claude Code (Claude Opus 5.5) para resolver errores: el nombre del estilo de `catppuccin`, una variable no definida, la instalación del paquete equivocado (`lingua` en lugar de `lingua-language-detector`) y la columna `idioma` incluida por error entre los hallazgos.
- Conclusiones del EDA: Angel Alberto Amaya Soria usó Claude Code (Claude Opus 5.5), que redactó la sección de conclusiones al final de `01-exploracion.ipynb` (tabla de hallazgos y decisiones, y resumen).
- Pseudo-etiquetado (`src/rsna_knee/pseudo_etiquetas.py`): Angel Fernando Bórquez Guerrero y Angel Alberto Amaya Soria usaron Claude Code (Claude Opus 5.5), que escribió el script que envía los reportes a Claude Opus 5.5 mediante la Message Batches API para marcar los 12 hallazgos con 0 o 1, y que guarda el prompt, las respuestas crudas y las pseudo-etiquetas en `datos/pseudo_etiquetas/`. Al final, las pseudo-etiquetas no se generaron con el script sino directamente en Claude Code (Claude Opus 5.5): primero los 58 estudios etiquetados, para medir el acuerdo (84.5 %), y después los 4349 restantes con 40 subagentes en paralelo. Los resultados y sus limitaciones están en `datos/pseudo_etiquetas/`.
- Asesoría sobre clustering, CNN y envío a Kaggle: Angel Fernando Bórquez Guerrero y Angel Alberto Amaya Soria usaron Claude Code (Claude Opus 5.5) para resolver dudas sobre qué algoritmos de clustering usar (K-means, HDBSCAN) y cómo evaluarlos, qué recibe una red neuronal y cómo extraer embeddings con una CNN preentrenada, y cómo funciona una notebook de envío en Kaggle (sin reportes en el test, pesos subidos como Dataset, sin internet).
- Preprocesamiento de imágenes (`src/rsna_knee/preprocesamiento.py`): Angel Fernando Bórquez Guerrero usó Claude Code (Claude Opus 5.5) para definir el pipeline de estandarización de una serie (escala de intensidad, normalización por percentiles, remuestreo a 0.375 mm por píxel y relleno a un lienzo de 512×512 sin modificar el eje z) y la regla para elegir una serie sagital por estudio. Claude Code escribió el módulo y lo probó con series de todos los fabricantes.
- Celdas de `05-preprocesamiento.ipynb` (secciones 1, 2 y 3.1): Angel Fernando Bórquez Guerrero usó Claude Code (Claude Opus 5.5) para obtener el código de las celdas y su interpretación: EDA de las pseudo-etiquetas (acuerdo con los 58, prevalencias, idioma y correlaciones), elección de una serie por estudio y plano, figura antes y después de la estandarización, e índice de series con el fabricante; y en la sección 3.1, la carga de los embeddings de ResNet y la varianza explicada por PCA.
- Espacio en Yuca y GPUs: Angel Fernando Bórquez Guerrero usó Claude Code (Claude Opus 5.5) para revisar la cuota de almacenamiento, que llevó a estandarizar las series al vuelo en lugar de guardar los volúmenes, y para configurar las GPUs AMD: se quitó `vllm`, se instaló PyTorch para ROCm y se agregaron `scikit-learn`, `tqdm` e `ipykernel` en `pyproject.toml`. Claude Code escribió `jobs/prueba_gpu.slurm`.
- Embeddings (`src/rsna_knee/embeddings.py` y `jobs/embeddings.slurm`): Angel Fernando Bórquez Guerrero usó Claude Code (Claude Opus 5.5), que escribió el script que estandariza cada serie al vuelo, la pasa por ResNet-50 (ImageNet) sin su última capa y guarda el promedio y el máximo de los cortes, y el trabajo de Slurm que corre un plano por GPU. Claude Code detectó que MIOpen recompilaba los kernels con cada tamaño de lote y lo resolvió rellenando siempre a 64 cortes.
- Modelos preentrenados de rodilla: Angel Fernando Bórquez Guerrero usó Claude Code (Claude Opus 5.5) para investigar OrthoDiffusion, OrthoFoundation, KneePreM, MRNet y RadImageNet (disponibilidad de pesos, licencias, entradas y riesgos). De ahí salió el plan de comparar ResNet-ImageNet, RadImageNet y OrthoFoundation con extractor congelado y con ajuste fino.
- RadImageNet y OrthoFoundation en `src/rsna_knee/embeddings.py`: Angel Fernando Bórquez Guerrero usó Claude Code (Claude Opus 5.5), que descargó los pesos oficiales y verificó su SHA-256, adaptó los nombres de las capas de RadImageNet a torchvision con la normalización de su ejemplo oficial, y cargó OrthoFoundation sobre el ViT-L de DINOv3 replicando el paso hacia adelante de sus autores (sin RoPE, token CLS, cortes de 224×224). Claude Code también escribió `jobs/embeddings_cpu.slurm`, movió el repositorio a `/lustre/proyectos/p089` y lanzó los trabajos en las GPUs de Yuca.
- Declaración de uso de IA: Angel Fernando Bórquez Guerrero usó Claude Code (Claude Opus 5.5) para redactar y agregar las entradas de esta lista.

9. Cómo reproducirlo. Los comandos, en orden, para pasar de un repositorio recién clonado al archivo submission.csv.
