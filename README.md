Integrantes:
Angel Fernando Bórquez Guerrero: a219108106
Angel Alberto Amaya Soria: albertoamaya
Javier Leonardo Miranda Sánchez: javiermirandasanchez

Secciones:
1. El problema. 
Qué se predice, con qué datos, con qué métrica y por qué esa métrica tiene sentido para ese problema.

La competencia [RSNA Knee Abnormality Detection](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection) pide detectar **12 hallazgos en resonancias magnéticas de rodilla**: lesión del ligamento cruzado anterior (ACL) y del colateral medial (MCL), lesión del menisco medial y del lateral, osteoartritis medial, lateral y patelofemoral, derrame articular, sinovitis, quiste de Baker, contusión ósea y fractura. Para cada estudio (una visita de un paciente) hay que dar una probabilidad por hallazgo. Es un problema **multietiqueta**: una misma rodilla suele tener varios hallazgos a la vez.

- **Datos de entrenamiento**: 4407 estudios con unas 24 mil series DICOM (secuencias sagitales, coronales y axiales, con y sin supresión grasa) y el reporte radiológico de cada uno, en texto libre y en 9 idiomas. **Solo 58 estudios tienen las 12 etiquetas.**
- **Prueba**: unos 1300 estudios ocultos, solo con imágenes (sin reportes). Es una competencia de código: la predicción corre en una libreta de Kaggle con GPU, sin internet y en menos de 9 horas.
- **Métrica**: el AUC de cada hallazgo, promediado sobre los 12. Tiene sentido porque mide cada hallazgo por separado, como pide un problema multietiqueta; no depende de un umbral, sino de qué tan bien se ordenan los estudios, que es lo que necesita un radiólogo para priorizar casos; y no se ve afectada por la prevalencia. Fracture aparece en el 7 % de los estudios: decir siempre "no fractura" daría 93 % de exactitud, pero 0.5 de AUC.

2. Los datos. 
Qué encontraron en la exploración que cambió lo que hicieron: distribuciones, faltantes, desbalance, estructura temporal o por grupos, diferencias entre entrenamiento y prueba.

La exploración completa está en las libretas `01-exploracion.ipynb` y `05-preprocesamiento.ipynb`. Lo que cambió nuestras decisiones:

| Hallazgo de la exploración | Qué hicimos |
|---|---|
| **Solo 58 de 4407 estudios están etiquetados**, pero todos tienen reporte radiológico | Extraer **pseudo-etiquetas** de los 4349 reportes restantes con un LLM (Claude Opus 5.5) y entrenar con ellas. Contra los 58 reales coinciden en el 84.5 % de las etiquetas (AUC 0.832). Los 58 quedaron como prueba. |
| Los reportes están en **9 idiomas** (solo el 38 % en inglés) | Usar un LLM multilingüe que lee cada reporte en su idioma, en lugar de traducir primero. |
| **En la prueba no hay reportes** | El modelo solo usa imágenes; los reportes solo sirven para etiquetar el entrenamiento. |
| Los 58 están **enriquecidos**: ACL en el 41 % contra 16 % en las pseudo-etiquetas, Synovitis 47 % contra 12 %, Fracture 31 % contra 7 % | No son una muestra aleatoria. Usamos el AUC, que no depende de la prevalencia, y no esperamos que validación y prueba coincidan. |
| **Synovitis**: es donde más difieren reportes y radiólogos | Es el hallazgo más débil de todos los modelos (~0.75); lo atribuimos a las etiquetas y no a la imagen. |
| Equipos de **muchos fabricantes**, con intensidades (Window Center de 5 a 64 666), resoluciones y campos de visión muy distintos | **Estandarizar** cada serie: normalización de intensidad por percentiles, remuestreo a 0.375 mm por píxel y lienzo de 512×512. |
| Los embeddings de ResNet-ImageNet se agrupan **por fabricante** antes que por hallazgo (clustering, libreta 05) | Estratificar los pliegues de validación por fabricante. |
| Cada estudio tiene **de 3 a 14 series**, pero todos tienen los 3 planos; `Fluid_Sensitive` y `Fat_Suppression` son idénticos | Elegir una serie por plano (modelo base) y después 5 series fijas por plano y supresión grasa (modelo con atención). |
| `InstanceNumber` viene **invertido** en el 44 % de las series sagitales y el 68 % de las axiales | Ordenar los cortes por su posición física (`ImagePositionPatient`) para la entrada 2.5D, donde importan los cortes vecinos. |
| `PatientID` es distinto en los 4407 estudios | No se puede agrupar por paciente; partimos por estudio, que es la unidad que evalúa Kaggle. |

3. La validación. 
Cómo separaron los datos para validar, por qué esa partición imita a la de la competencia, y una tabla que compare la puntuación en validación con la del leaderboard público en varios envíos. Si no se parecen, qué creen que pasa.

Usamos dos conjuntos con papeles distintos (libreta `02-validacion-y-linea-base.ipynb`, código en `src/rsna_knee/validacion.py`):

- **Validación**: los 4349 estudios con pseudo-etiquetas, en **5 pliegues estratificados por fabricante** (`StratifiedKFold`, semilla 0). Con ellos se eligen hiperparámetros, épocas y ensambles. Los modelos lineales usan los 5 pliegues; las redes, por costo, solo el pliegue 1 (870 estudios).
- **Prueba**: los **58 estudios con etiquetas reales**. No se usan para elegir nada. Como son pocos, reportamos su AUC con intervalo de confianza del 95 % por bootstrap, y comparamos modelos con bootstrap pareado.

La partición imita a la competencia porque el conjunto oculto son estudios nuevos con etiquetas de radiólogos y el modelo solo ve las imágenes. Los 58 son lo más parecido: etiquetas reales, estudios que el modelo nunca vio. La estratificación por fabricante hace que cada pliegue tenga la misma mezcla de equipos que el total.

| Envío | Validación (pliegue 1) | Prueba (58) | Kaggle público | Kaggle privado |
|---|---|---|---|---|
| Ensamble base (2 redes) | 0.902 | 0.894 | 0.918 | 0.905 |
| Solo con atención (2 redes) | 0.897 | 0.904 | 0.915 | 0.904 |
| Base + atención (4 redes, final) | 0.907 | 0.905 | 0.924 | 0.913 |

Las columnas de validación y prueba son de las redes entrenadas sin el pliegue 1; las de Kaggle, de las mismas configuraciones reentrenadas con todos los estudios y, en los dos últimos envíos, con los 58.

- **La validación ordenó los envíos igual que Kaggle**: la atención sola queda abajo del ensamble base y las 4 redes arriba. Los 58, en cambio, ponían a la atención sola por encima del base (0.904 contra 0.894), y Kaggle mostró que no. Con 58 estudios, diferencias de 0.01 son ruido; por eso decidimos con la validación y no con los 58.
- **Kaggle da números más altos que la validación** (+0.017 en promedio). Creemos que se debe a dos cosas: la validación se mide contra pseudo-etiquetas, que tienen errores, mientras Kaggle usa etiquetas de radiólogos; y los modelos enviados se entrenaron con 25 % más estudios que los validados.
- **Lo privado sigue a lo público** con unas 0.01 menos, en el mismo orden en todos los envíos.

4. La línea base y la ruta de mejora. 
El modelo más simple razonable y cada mejora importante después, con su puntuación en validación. Incluye lo que no funcionó.

La **línea base** es lo más simple razonable con imágenes: ResNet-50 preentrenada en ImageNet, congelada, como extractor de características (media y máximo de los cortes de cada plano) y una regresión logística por hallazgo. Detalle en las libretas 02 y 03; todas las filas están en `experimentos.csv`.

| Paso | Validación | Prueba (58) | Kaggle público | ¿Funcionó? |
|---|---|---|---|---|
| Referencia: solo metadatos (fabricante, sexo, campo magnético) | 0.584 (5 pliegues) | 0.601 | | piso: casi azar |
| **Línea base**: ResNet-ImageNet congelado + regresión logística | 0.816 (5 pliegues) | 0.784 | | |
| RadImageNet congelado (preentrenado en imágenes médicas) | 0.838 (5 pliegues) | 0.814 | | poco: +0.029, no significativo |
| OrthoFoundation congelado (preentrenado en resonancias ortopédicas) | 0.831 (5 pliegues) | 0.809 | | poco |
| **Ajuste fino** de RadImageNet (256 px) | 0.893 | 0.874 | | **sí: +0.090 [+0.057, +0.123]** |
| **Ajuste fino** de OrthoFoundation (224 px, últimos 6 bloques) | 0.881 | 0.877 | | **sí: +0.092** |
| RadImageNet a 512 px | 0.879 | 0.850 | | **no**: −0.025 y 4 veces más lento |
| **Ensamble** RadImageNet + OrthoFoundation (promedio) | 0.902 | 0.894 | 0.918 | **sí: +0.020** |
| Reentrenar con los 58 reales ×5 (sin y con, 4 redes) | | | 0.921 | sí, poco: +0.003 |
| Modelo con atención (5 series, 2.5D, atención por hallazgo), ensamble de 2 | 0.897 | 0.904 | 0.915 | **no** como reemplazo: −0.005 en validación |
| **Ensamble base + atención** (4 redes, con los 58) | 0.907 | 0.905 | **0.924** | **sí: +0.005 en validación, +0.006 en Kaggle** |
| Ensamble de 8 redes (base + atención, sin y con los 58) | | | 0.926 | empate: no se adoptó |

La validación de las redes es en el pliegue 1 (870 estudios); la de los modelos congelados también se reporta sobre ese pliegue en la libreta 03.

Lo que aprendimos de la ruta:
- **El salto grande fue el ajuste fino** (+0.09): ajustar la red a la tarea vale mucho más que elegir un extractor preentrenado mejor (+0.03).
- **Los ensambles ayudan cuando los modelos son distintos.** RadImageNet (CNN) y OrthoFoundation (ViT) se complementan; también la entrada base y la entrada con atención. En cambio, agregar copias de las mismas arquitecturas (8 redes) casi no aportó.
- **No funcionó**: subir la resolución a 512 px (más lento y peor) y el modelo con atención como reemplazo del base. Este último sí funcionó como complemento.

5. El modelo final. 
Qué es, sus hiperparámetros y cómo se eligieron, y cuánto tarda en entrenar.

El modelo final es el **promedio simple de las probabilidades de 4 redes**: dos arquitecturas preentrenadas en imágenes médicas (RadImageNet, una CNN, y OrthoFoundation, un ViT de ortopedia), cada una con dos formas de ver el estudio.

| | Entrada base | Entrada con atención |
|---|---|---|
| Series por estudio | 3 (una por plano) | 5 (plano × supresión grasa: sagital FS, sagital sin FS, coronal FS, coronal sin FS, axial FS) |
| Cortes por serie | 16, cada uno repetido en los 3 canales | 16 ventanas de 3 cortes vecinos como canales (2.5D, 48 cortes), ordenados por posición física |
| Resumen del estudio | media y máximo de los cortes de cada plano | atención por hallazgo sobre todas las ventanas de las series presentes |

| | RadImageNet | OrthoFoundation |
|---|---|---|
| Red | ResNet-50, toda entrenable, 256×256 | ViT-L/16, últimos 6 de 24 bloques entrenables, 224×224 |
| Épocas / lote | 12 / 8 estudios | 10 / 8 estudios |
| Tasa de aprendizaje | 1e-4 (cabeza ×10) | 5e-5 (cabeza ×10) |
| Común | AdamW (wd 1e-2), calentamiento + coseno, BCE con `pos_weight` (1 a 10), *label smoothing* 0.05, bf16 | igual |
| Entrenamiento (1 GPU AMD MI210), base / atención | ~55 min / ~1 h 35 min | ~1 h 40 min / ~2 h 45 min |

Cómo se eligió:
- **Arquitecturas, épocas y tasas de aprendizaje**: con el pliegue 1 (870 estudios) de la validación cruzada sobre las pseudo-etiquetas, comparando contra los 58 estudios con etiquetas reales (libreta 03, secciones 2 a 4).
- **Ensamble de 4 redes**: fue el único que mejoró al ensamble base tanto en validación (+0.005, IC 95 % [+0.002, +0.007]) como en los 58 (+0.011 [+0.001, +0.024]). Las redes con atención solas no mejoraron al modelo base.
- **Peso del ensamble**: promedio simple; en validación la curva de pesos es casi plana alrededor de 0.5 (libreta 03, sección 3).
- **Datos del entrenamiento final**: cada red se reentrenó desde cero con los 4349 estudios pseudo-etiquetados más los 58 con etiquetas reales repetidos 5 veces (sin *label smoothing* en ellos). Agregar los 58 se decidió con el leaderboard público, porque una red entrenada con ellos ya no se puede validar con ellos.

6. El resultado. 
Puntuación del envío final (pública y privada, si la hay), lugar en la tabla o lugar equivalente, número de equipos y las capturas correspondientes.

**Envío final: AUC público 0.924, privado 0.913** (ensamble de 4 redes con los 58).

**Lugar equivalente: entre el 3857 y el 3875 de 6299 equipos** en la tabla privada (alrededor del 61 % superior). La competencia cerró el 22 de octubre de 2026 y nuestros envíos se hicieron después (*late submissions*), así que Kaggle les da puntuación pero no lugar. El lugar equivalente se calculó con la tabla privada final (`leaderboard/leaderboard_privado.csv`): 3856 equipos tienen un AUC privado mayor que 0.913 y 18 están empatados con él (Kaggle redondea a tres decimales). En la tabla pública, el 0.924 quedaría entre el lugar 3938 y el 3983. El ganador obtuvo 0.960 en la privada y la mediana de los equipos fue 0.925.

Capturas y datos en `leaderboard/`: `envios.png` (nuestros 5 envíos con sus puntuaciones) y las tablas pública y privada descargadas de Kaggle.

| Envío | Redes | AUC público | AUC privado |
|---|---|---|---|
| Ensamble base (RadImageNet + OrthoFoundation) | 2 | 0.918 | 0.905 |
| Ensamble base, sin y con los 58 | 4 | 0.921 | 0.909 |
| Solo con atención, con los 58 | 2 | 0.915 | 0.904 |
| **Base + atención, con los 58 (final)** | **4** | **0.924** | **0.913** |
| Base + atención, sin y con los 58 | 8 | 0.926 | 0.914 |

Antes de ver los resultados fijamos la regla: un envío reemplaza al anterior solo si mejora el AUC público, y ante un empate gana el más simple. El de 8 redes quedó 0.002 arriba en el público, una diferencia del tamaño del ruido, así que elegimos el de 4 redes: tarda la mitad en inferencia y cada red aporta una arquitectura o entrada distinta. Los dos están marcados como envíos finales en Kaggle.

7. Qué harían con más tiempo.
- **Etiquetas suaves.** Nuestras pseudo-etiquetas son 0 o 1, aunque el reporte diga "posible desgarro" o "derrame mínimo". Pedirle al LLM una probabilidad por hallazgo permitiría que la red aprenda esa incertidumbre en lugar de forzar una decisión, y reduciría el efecto del ruido de las etiquetas.
- **Reetiquetar con más razonamiento.** Las pseudo-etiquetas se generaron con Claude Opus 5.5 con esfuerzo bajo y tienen un AUC de 0.832 contra los 58 estudios reales, lo que pone un techo al modelo. Repetir el etiquetado con más esfuerzo de razonamiento, y medirlo contra los 58 antes de entrenar, podría subir ese techo; otro equipo de la competencia reporta pasar de 0.895 a 0.911 al aumentar el razonamiento del LLM ([mamounyosef](https://github.com/mamounyosef/knee-abnormality-detection)).
- **Etiquetas multimodales.** Un LLM que lea el reporte y además vea mosaicos de cortes de la resonancia podría corregir los hallazgos que el reporte omite o describe distinto que los radiólogos de la competencia. Es lo que más ayudaría en Synovitis, donde la prevalencia en los reportes (12 %) y en las etiquetas reales (47 %) es muy distinta. Otro equipo reporta que esta fue su mayor ganancia ([HazyViper](https://github.com/HazyViper/rsna-knee-2026-solution)).
- **Orientar todas las rodillas igual.** En las rodillas izquierdas y derechas el compartimento medial aparece en lados opuestos de las imágenes coronales y axiales, así que la red tiene que aprender dos versiones de cada estructura. Reflejar las rodillas izquierdas dejaría el lado medial siempre en la misma posición, lo que afecta a 5 de los 12 hallazgos (Medial y Lateral Meniscus, Medial y Lateral OA, y MCL). El lado solo está en el campo `Laterality` en el 50 % de los estudios; en el resto habría que deducirlo de la geometría DICOM (`ImagePositionPatient` e `ImageOrientationPatient`).

- **Separar el efecto de cada cambio del modelo con atención.** Al modelo con atención le hicimos tres cambios a la vez: 5 series en lugar de 3, ventanas 2.5D con 48 cortes en lugar de 16 cortes sueltos, y atención por hallazgo en lugar de media y máximo. Por eso no sabemos cuál de los tres aporta la mejora. Un estudio de ablación lo separaría: entrenar el modelo base con 5 series y entrada 2.5D, pero resumiendo con media y máximo, y compararlo en el pliegue 1 contra el modelo base y el modelo con atención.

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
- Celdas de `05-preprocesamiento.ipynb` (secciones 1 a 4): Angel Fernando Bórquez Guerrero usó Claude Code (Claude Opus 5.5) para obtener el código de las celdas y su interpretación: EDA de las pseudo-etiquetas (acuerdo con los 58, prevalencias, idioma y correlaciones), elección de una serie por estudio y plano, figura antes y después de la estandarización, e índice de series con el fabricante; en la sección 3, la carga de los embeddings de ResNet-ImageNet, RadImageNet y OrthoFoundation y la comparación de la varianza explicada por PCA; y en la sección 4, el clustering con K-means y HDBSCAN con y sin PCA (silueta, V de Cramér contra el fabricante y contra las pseudo-etiquetas, perfil de hallazgos por grupo y ubicación de los 58 estudios etiquetados).
- Espacio en Yuca y GPUs: Angel Fernando Bórquez Guerrero usó Claude Code (Claude Opus 5.5) para revisar la cuota de almacenamiento, que llevó a estandarizar las series al vuelo en lugar de guardar los volúmenes, y para configurar las GPUs AMD: se quitó `vllm`, se instaló PyTorch para ROCm y se agregaron `scikit-learn`, `tqdm` e `ipykernel` en `pyproject.toml`. Claude Code escribió `jobs/prueba_gpu.slurm`.
- Embeddings (`src/rsna_knee/embeddings.py` y `jobs/embeddings.slurm`): Angel Fernando Bórquez Guerrero usó Claude Code (Claude Opus 5.5), que escribió el script que estandariza cada serie al vuelo, la pasa por ResNet-50 (ImageNet) sin su última capa y guarda el promedio y el máximo de los cortes, y el trabajo de Slurm que corre un plano por GPU. Claude Code detectó que MIOpen recompilaba los kernels con cada tamaño de lote y lo resolvió rellenando siempre a 64 cortes.
- Modelos preentrenados de rodilla: Angel Fernando Bórquez Guerrero usó Claude Code (Claude Opus 5.5) para investigar OrthoDiffusion, OrthoFoundation, KneePreM, MRNet y RadImageNet (disponibilidad de pesos, licencias, entradas y riesgos). De ahí salió el plan de comparar ResNet-ImageNet, RadImageNet y OrthoFoundation con extractor congelado y con ajuste fino.
- RadImageNet y OrthoFoundation en `src/rsna_knee/embeddings.py`: Angel Fernando Bórquez Guerrero usó Claude Code (Claude Opus 5.5), que descargó los pesos oficiales y verificó su SHA-256, adaptó los nombres de las capas de RadImageNet a torchvision con la normalización de su ejemplo oficial, y cargó OrthoFoundation sobre el ViT-L de DINOv3 replicando el paso hacia adelante de sus autores (sin RoPE, token CLS, cortes de 224×224). Claude Code también escribió `jobs/embeddings_cpu.slurm`, movió el repositorio a `/lustre/proyectos/p089` y lanzó los trabajos en las GPUs de Yuca.
- Métodos de clustering: Angel Alberto Amaya Soria usó Claude Code (Claude Opus 5.5) para investigar Fuzzy C-Means como forma de que un estudio perteneciera a varios grupos. Claude Code explicó que sus pertenencias suman 1 (reparten un estudio entre grupos, no indican varias etiquetas a la vez) y que en dimensiones altas tiende a colapsar (Winkler, Klawonn y Kruse, 2011), por lo que se descartó. También explicó qué se pierde y qué no al aplicar PCA, y propuso tratar el carácter multietiqueta con el perfil de prevalencia de los 12 hallazgos en cada grupo. El equipo decidió comparar solo K-means y HDBSCAN, con y sin PCA.
- Volúmenes estandarizados (`src/rsna_knee/volumenes.py` y `jobs/volumenes.slurm`): Angel Fernando Bórquez Guerrero usó Claude Code (Claude Opus 5.5), que escribió el script que guarda las series elegidas ya estandarizadas en `data/volumenes/` como uint8, en paralelo y pudiendo reanudarse si se interrumpe, y el trabajo de Slurm que procesa un plano por tarea. Al tener todo el espacio de p089 se pasó de estandarizar al vuelo a guardar los volúmenes, para el ajuste fino.
- Series por estudio para la clasificación: Angel Fernando Bórquez Guerrero usó Claude Code (Claude Opus 5.5) para analizar cuántos estudios tienen cada combinación de plano y supresión grasa, de donde salió la propuesta de usar 5 series fijas por estudio (sagital, coronal y axial con supresión grasa, más sagital y coronal sin ella) con indicadores de presencia, y de comparar fusión temprana y tardía de los planos.
- Celdas de `02-validacion-y-linea-base.ipynb`: Angel Fernando Bórquez Guerrero usó Claude Code (Claude Opus 5.5) para obtener el código de las celdas y su interpretación: la métrica (AUC promedio de los 12 hallazgos con intervalo de confianza por bootstrap), la partición (validación cruzada de 5 pliegues estratificada por fabricante sobre las 4349 pseudo-etiquetas y los 58 estudios reales como prueba), las referencias (pseudo-etiquetas y un modelo con solo metadatos), la línea base de regresión logística sobre los embeddings de ResNet-ImageNet con la elección de `C`, y el registro en `experimentos.csv`. Claude Code probó las celdas en un nodo de CPU de Yuca antes de entregarlas. También sugirió mantener ResNet como línea base en lugar de descartarlo por su dependencia del fabricante.
- Datos y validación compartidos (`src/rsna_knee/validacion.py`): Angel Fernando Bórquez Guerrero usó Claude Code (Claude Opus 5.5), que escribió el módulo con la carga de datos, los 5 pliegues estratificados por fabricante, el AUC promedio, los intervalos por bootstrap (simple y pareado) y la matriz de embeddings por estudio, para que las libretas 02 y 03 y el ajuste fino usen exactamente la misma partición.
- Ajuste fino (`src/rsna_knee/ajuste_fino.py` y `jobs/ajuste_fino.slurm`): Angel Fernando Bórquez Guerrero usó Claude Code (Claude Opus 5.5), que diseñó y escribió el entrenamiento de punta a punta de RadImageNet y OrthoFoundation (3 planos, 16 cortes, promedio y máximo por plano, pérdida con `pos_weight` y *label smoothing*, aumento de datos en GPU, elección de la época con el pliegue 1), las opciones `--tamano`, `--todos`, `--con-58` y `--semilla`, y lanzó los entrenamientos en las GPUs de Yuca. También recomendó probar 512×512 en RadImageNet, reentrenar con los 4349 estudios y agregar los 58 sobremuestreados con otra semilla.
- Modelo mejorado (5 series, 2.5D y atención): Angel Fernando Bórquez Guerrero usó Claude Code (Claude Opus 5.5), que agregó a `preprocesamiento.py` el orden de los cortes por posición física y la regla de 5 series fijas (`elegir_posiciones`), a `volumenes.py` y `jobs/volumenes_5.slurm` la generación de sus volúmenes, y a `ajuste_fino.py` las ventanas 2.5D y la atención por hallazgo (`--arquitectura atencion`). Claude Code entrenó y comparó el modelo en el pliegue 1, recomendó usarlo junto con el modelo base en lugar de reemplazarlo, lo reentrenó con todos los estudios (sin y con los 58) y armó los paquetes de 2, 4 y 8 redes que el equipo envió a Kaggle para elegir el final.
- Celdas de `03-modelos.ipynb`: Angel Fernando Bórquez Guerrero usó Claude Code (Claude Opus 5.5) para obtener el código de las celdas y su interpretación (extractores congelados, ajuste fino, comparación 256 contra 512, ensamble, modelo con atención y sus mapas de atención, modelo final, tabla de envíos a Kaggle y registro en `experimentos.csv`). Claude Code arregló la libreta cuando fallaba (import faltante y la celda del *linear probing* comentada), guardó en disco las predicciones del *linear probing* para no recalcularlas y la corrió completa en un nodo de CPU de Yuca.
- Envío a Kaggle (`04-envio-final.ipynb` y `src/rsna_knee/paquete_kaggle.py`): Angel Fernando Bórquez Guerrero usó Claude Code (Claude Opus 5.5), que escribió la libreta de inferencia sin internet (selección de series con respaldo, la misma lectura del entrenamiento, carga de todas las redes del paquete y promedio, verificación con los 58) y el script que arma el Dataset con el código y los pesos en float16. Claude Code la verificó en una GPU de Yuca y dio la guía para subirla a Kaggle.
- Cambios en la libreta 05 (secciones 2.1, 2.2 y 2.4): Angel Fernando Bórquez Guerrero usó Claude Code (Claude Opus 5.5) para agregar la regla de 5 series, el orden de los cortes por posición y el análisis de los volúmenes nuevos.
- Mejoras a partir de otras soluciones de la competencia: Angel Fernando Bórquez Guerrero usó Claude Code (Claude Opus 5.5) para revisar las soluciones públicas de otros equipos y proponer mejoras (entrada 2.5D, más cortes, atención por hallazgo, etiquetas suaves, reetiquetado, etiquetas multimodales y orientación de las rodillas). Claude Code redactó la sección 7 de este README con las que el equipo eligió dejar para trabajo futuro.
- Secciones 1 a 6 y 9 de este README: Angel Fernando Bórquez Guerrero usó Claude Code (Claude Opus 5.5) para redactar un borrador a partir de las libretas (problema, hallazgos de los datos y decisiones, validación contra el leaderboard, ruta de mejora, modelo final, envíos y comandos de reproducción), que el equipo revisó.
- Investigación sobre reducción de dimensión, ajuste fino y datos: Javier Leonardo Miranda Sánchez usó Claude (Claude Sonnet 5.5, en claude.ai) para preparar un reporte sobre PCA, UMAP, t-SNE y LDA, el ajuste fino con EfficientNet-B0 (primero la cabeza y después toda la red), el uso de los reportes como etiquetas suaves y conjuntos de datos externos de rodilla (MRNet, fastMRI+, OAI y SKM-TEA). Qué se tomó de cada punto está en el capítulo 7 de `documentacion/`.
- Investigación sobre modelos de lenguaje, DICOM, modelos preentrenados y clustering: Angel Alberto Amaya Soria usó Claude (Claude Opus 5.5) para comparar modelos de Ollama multilingües para traducir los reportes, obtener código para visualizar DICOM con `pydicom`, revisar modelos preentrenados de rodilla (OrthoFoundation, OrthoDiffusion, KneePreM, MRNet), la explicabilidad del aprendizaje por transferencia, el repositorio de OrthoFoundation y la adaptación de OrthoDiffusion (incluido un script de conversión de DICOM a NIfTI que no se usó), y métodos de clustering (espectral, Fuzzy C-Means y sus variantes, y enfoques semisupervisados y multietiqueta). Qué se tomó de cada punto está en el capítulo 7 de `documentacion/`.
- Formato de las libretas: Angel Fernando Bórquez Guerrero usó Claude Code (Claude Opus 5.5) para dar un formato uniforme a las cinco libretas (encabezado con índice, numeración y niveles de títulos, separadores y recuadros de hallazgos y conclusiones) y para el formato de las tablas de las libretas 02 y 03 (`src/rsna_knee/estilo.py`).
- Lugar equivalente en el leaderboard: Angel Fernando Bórquez Guerrero usó Claude Code (Claude Opus 5.5) para calcular el lugar equivalente a partir de las tablas pública y privada descargadas de Kaggle.
- Documentación del proyecto (`documentacion/`): Angel Fernando Bórquez Guerrero usó Claude Code (Claude Opus 5.5) para redactar un borrador del documento en LaTeX con el sistema de diseño Investigación UNISON (portada, índice, introducción, un capítulo por libreta con sus secciones y las decisiones tomadas) y para generar sus figuras.
- Declaración de uso de IA: Angel Fernando Bórquez Guerrero usó Claude Code (Claude Opus 5.5) para redactar y agregar las entradas de esta lista.

9. Cómo reproducirlo. Los comandos, en orden, para pasar de un repositorio recién clonado al archivo submission.csv.

Todo se corrió en Yuca (GPUs AMD MI210 con ROCm 6.4) desde la raíz del repositorio. Los trabajos de Slurm están en `jobs/`.

```bash
# 1. Entorno y datos de la competencia
uv sync
uv run python datos/descargar.py     # luego enlazar la carpeta descargada como data/raw

# 2. Metadatos e índices de series
#    - libretas/01-exploracion.ipynb, sección 1  -> data/processed/metadatos_train.csv
#    - libretas/05-preprocesamiento.ipynb, sección 2 -> data/processed/indice_series.csv e indice_posiciones.csv
#    Las pseudo-etiquetas ya están en datos/pseudo_etiquetas/ (ver su README).

# 3. Volúmenes estandarizados (CPU)
sbatch jobs/volumenes.slurm          # 3 planos, una serie por plano -> data/volumenes/
sbatch jobs/volumenes_5.slurm        # 5 series por estudio, ordenadas por posición -> data/volumenes_5/

# 4. (Opcional, libretas 03 sección 1 y 05) embeddings de los extractores congelados
sbatch jobs/embeddings.slurm
sbatch --export=ALL,MODELO=RadImageNet jobs/embeddings.slurm
sbatch --export=ALL,MODELO=OrthoFoundation jobs/embeddings.slurm

# 5. (Opcional, libreta 03) validación con el pliegue 1
R="--epocas 12 --lote 8 --lr 1e-4"; O="--epocas 10 --lote 8 --entrenables 6 --lr 5e-5"
sbatch --export=ALL,MODELO=RadImageNet,ARGS="$R" jobs/ajuste_fino.slurm
sbatch --export=ALL,MODELO=OrthoFoundation,ARGS="$O" jobs/ajuste_fino.slurm
sbatch --export=ALL,MODELO=RadImageNet,ARGS="$R --arquitectura atencion" jobs/ajuste_fino.slurm
sbatch --export=ALL,MODELO=OrthoFoundation,ARGS="$O --arquitectura atencion" jobs/ajuste_fino.slurm

# 6. Modelo final: las 4 redes con los 4349 estudios + los 58 ×5
F="--todos --con-58 5 --semilla 1"
sbatch --export=ALL,MODELO=RadImageNet,ARGS="$R $F" jobs/ajuste_fino.slurm
sbatch --export=ALL,MODELO=OrthoFoundation,ARGS="$O $F" jobs/ajuste_fino.slurm
sbatch --export=ALL,MODELO=RadImageNet,ARGS="$R $F --arquitectura atencion" jobs/ajuste_fino.slurm
sbatch --export=ALL,MODELO=OrthoFoundation,ARGS="$O $F --arquitectura atencion" jobs/ajuste_fino.slurm

# 7. Paquete para Kaggle (código + pesos en float16) -> data/kaggle/
uv run python -m rsna_knee.paquete_kaggle --modelos \
    RadImageNet_completo_con58_s1 OrthoFoundation_completo_con58_s1 \
    RadImageNet_atencion_completo_con58_s1 OrthoFoundation_atencion_completo_con58_s1
```

Por último, subir `data/kaggle/` como Dataset de Kaggle, agregarlo como entrada de `libretas/04-envio-final.ipynb` junto con la competencia (GPU, sin internet) y correrla: genera `submission.csv`. La misma libreta corre localmente sobre los 58 estudios etiquetados para verificar el paquete.
