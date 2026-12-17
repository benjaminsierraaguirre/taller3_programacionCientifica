# Laboratorio 3 - Clasificación de Variedades de Pistacho (Kirmizi y Siirt)

Proyecto de **Programación Científica (UCN)** para clasificar imágenes de pistachos (`Kirmizi_Pistachio` y `Siirt_Pistachio`) mediante técnicas clásicas de visión por computador, Análisis de Componentes Principales (PCA), NumPy, Pandas y una aplicación interactiva e informativa en Streamlit.

## Estructura del Proyecto

```text
taller3_programacionCientifica/
├── data/
│   └── Pistachio_Image_Dataset/
│       ├── Kirmizi_Pistachio/
│       └── Siirt_Pistachio/
├── src/
│   ├── __init__.py
│   ├── manejo_archivos.py
│   ├── vision_computador.py
│   ├── experimentos_pca.py
│   └── diagramas.py
├── resultados/                  # Generado al ejecutar los experimentos
├── ejecutar_experimentos.py     # Script principal para el servidor UCN
├── app_streamlit.py             # Aplicación web interactiva e informativa
├── requirements.txt
└── README.md
```

## Instalación de Dependencias

```bash
pip install -r requirements.txt
```

## Ejecución en el Servidor UCN (Etapa de Experimentación)

Para procesar las 2.148 imágenes del dataset, extraer características, evaluar PCA y entrenar los modelos comparativos (con y sin PCA):

```bash
python ejecutar_experimentos.py --datos data/Pistachio_Image_Dataset --salida resultados
```

Esto generará en `resultados/`:
- `caracteristicas_pistachos.csv`: tabla completa de características extraídas por imagen.
- `varianza_pca.csv`: varianza explicada individual y acumulada por componente principal.
- `cargas_pca.csv`: pesos de cada característica en los primeros 3 componentes principales.
- `reconstruccion_pca.csv`: error de reconstrucción MSE según la cantidad de componentes `k`.
- `comparacion_componentes_pca.csv`: desempeño según la cantidad de componentes principales `k`.
- `comparacion_modelos.csv`: comparación directa de clasificadores con PCA vs sin PCA.
- `casos_prueba.csv`: muestra de imágenes del conjunto de prueba para análisis de aciertos y errores.
- `matrices_confusion.json`: matrices de confusión de cada modelo en formato JSON legible.
- `resumen_configuracion.json`: parámetros clave en formato legible (`k_optimo` y lista de características) para que Streamlit cargue los resultados sin volver a procesar las 2.148 imágenes.

## Ejecución de la Aplicación Streamlit

Una vez generados los resultados, inicia la aplicación web:

```bash
streamlit run app_streamlit.py
```
