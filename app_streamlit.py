"""Aplicación interactiva e informativa en Streamlit para la clasificación de pistachos."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

from src.diagramas import generar_svg_pipeline, generar_svg_uml
from src.experimentos_pca import comparar_con_y_sin_pca, dividir_y_estandarizar
from src.manejo_archivos import (
    cargar_dataframe_csv,
    cargar_json,
    obtener_rutas_imagenes,
)
from src.vision_computador import cargar_imagen_rgb, procesar_imagen_completo


RUTA_DATASET_DEFECTO = Path("data/Pistachio_Image_Dataset")
RUTA_RESULTADOS_DEFECTO = Path("resultados")


@st.cache_resource
def preparar_modelos_desde_csv(ruta_caracteristicas_str, k_optimo, columnas):
    """Ajusta los modelos usando el CSV ya extraído en el servidor UCN (toma milisegundos)."""
    tabla_car = cargar_dataframe_csv(Path(ruta_caracteristicas_str))
    datos = dividir_y_estandarizar(tabla_car, columnas)
    comparacion = comparar_con_y_sin_pca(
        datos["X_ent_esc"],
        datos["X_pru_esc"],
        datos["y_ent"],
        datos["y_pru"],
        k_optimo=k_optimo,
    )
    paquete = {
        "escalador": datos["escalador"],
        "pca_optimo": comparacion["pca_optimo"],
        "modelos_guardados": comparacion["modelos_guardados"],
        "X_pru_pca": comparacion["X_pru_pca"],
        "y_pru": datos["y_pru"],
    }
    return paquete


def cargar_resultados_disco(ruta_resultados):
    """Carga las tablas CSV y los archivos JSON generados por ejecutar_experimentos.py."""
    ruta_car = ruta_resultados / "caracteristicas_pistachos.csv"
    ruta_resumen = ruta_resultados / "resumen_configuracion.json"
    ruta_matrices = ruta_resultados / "matrices_confusion.json"
    if not ruta_car.exists() or not ruta_resumen.exists() or not ruta_matrices.exists():
        return None

    resumen_config = cargar_json(ruta_resumen)
    matrices_json = cargar_json(ruta_matrices)
    matrices_np = {}
    for clave, lista_filas in matrices_json.items():
        matrices_np[clave] = np.array(lista_filas)

    paquete_modelos = preparar_modelos_desde_csv(
        str(ruta_car),
        resumen_config["k_optimo"],
        resumen_config["columnas_caracteristicas"],
    )

    datos = {
        "paquete_modelos": paquete_modelos,
        "resumen_config": resumen_config,
        "matrices_confusion": matrices_np,
        "varianza_pca": cargar_dataframe_csv(ruta_resultados / "varianza_pca.csv"),
        "cargas_pca": cargar_dataframe_csv(ruta_resultados / "cargas_pca.csv"),
        "reconstruccion_pca": cargar_dataframe_csv(
            ruta_resultados / "reconstruccion_pca.csv"
        ),
        "comparacion_k": cargar_dataframe_csv(
            ruta_resultados / "comparacion_componentes_pca.csv"
        ),
        "comparacion_modelos": cargar_dataframe_csv(
            ruta_resultados / "comparacion_modelos.csv"
        ),
        "casos_prueba": cargar_dataframe_csv(ruta_resultados / "casos_prueba.csv"),
    }
    return datos


def convertir_caracteristicas_a_vector(caracteristicas, columnas_ordenadas):
    """Convierte el diccionario de características en un vector NumPy 2D con el orden esperado."""
    valores = []
    for nombre_col in columnas_ordenadas:
        valores.append(float(caracteristicas[nombre_col]))
    vector = np.array([valores], dtype=np.float64)
    return vector


def mostrar_seccion_introduccion():
    """Renderiza la introducción, motivación, objetivos y descripción de los datos."""
    st.header("1. Introducción y Contextualización")
    st.write(
        "El pistacho es un fruto seco de alto valor agrícola y comercial. "
        "Las variedades **Kirmizi** y **Siirt**, ampliamente cultivadas en Turquía, "
        "presentan diferencias en tamaño, forma, coloración de cáscara, sabor y precio de mercado. "
        "En procesos industriales post-cosecha, la clasificación manual resulta lenta y propensa a errores, "
        "por lo que automatizar esta tarea mediante **visión por computador** aporta eficiencia y consistencia."
    )

    col_obj, col_datos = st.columns(2)
    with col_obj:
        st.subheader("Motivación y Objetivos")
        st.markdown(
            "- **Objetivo general:** Desarrollar un sistema reproducible para clasificar variedades de pistacho "
            "(Kirmizi vs Siirt) combinando visión por computador clásica y Análisis de Componentes Principales (PCA).\n"
            "- **Objetivos específicos:**\n"
            "  1. Implementar un pipeline de preprocesamiento, segmentación (Otsu + morfología) y extracción de "
            "24 características geométricas, de color y textura.\n"
            "  2. Aplicar PCA para reducir dimensionalidad, analizar la varianza explicada y evaluar el error de reconstrucción.\n"
            "  3. Comparar clasificadores clásicos (KNN, Regresión Logística y SVM) **con y sin PCA**.\n"
            "  4. Entregar una aplicación web interactiva en Streamlit para probar nuevas imágenes y explorar resultados."
        )

    with col_datos:
        st.subheader("Descripción y Procedencia de los Datos")
        st.markdown(
            "- **Fuente:** *Pistachio Image Dataset* (Murat Koklu, Ozkan et al. 2021 / Singh et al. 2022).\n"
            "- **Total de imágenes:** 2.148 fotografías RGB de 600x600 píxeles sobre fondo oscuro controlado.\n"
            "- **Distribución de clases:**\n"
            "  - `Kirmizi_Pistachio`: **1.232** imágenes (57,36%).\n"
            "  - `Siirt_Pistachio`: **916** imágenes (42,64%).\n"
            "- **Partición experimental:** 80% entrenamiento (1.718) y 20% prueba (430), de forma estratificada."
        )


def mostrar_seccion_metodologia_y_uml():
    """Renderiza la metodología, el diagrama de pipeline y el diagrama UML."""
    st.header("2. Metodología, Pipeline y Diseño de Software")

    st.subheader("2.1 Técnicas Utilizadas y Justificación")
    st.markdown(
        "- **NumPy y Pandas:** NumPy gestiona los arreglos de píxeles, máscaras booleanas y vectores numéricos; "
        "Pandas estructura las 24 características extraídas y consolida las tablas experimentales en CSV.\n"
        "- **Visión por Computador Clásica (OpenCV):**\n"
        "  - *Preprocesamiento:* Redimensión a 300x300 px para acelerar el cómputo en el servidor UCN, conversión a escala de grises y HSV, y suavizado Gaussiano (5x5) para atenuar ruido.\n"
        "  - *Segmentación:* Umbralización automática de **Otsu** (ideal por el alto contraste entre pistacho y fondo oscuro) seguida de cierre y apertura morfológica (5x5).\n"
        "  - *Extracción de características (24 variables):* 9 descriptores geométricos/morfológicos (área, perímetro, eje mayor/menor, relación de aspecto, excentricidad, circularidad, solidez, extensión), 12 de color (medias y desviaciones RGB y HSV dentro de la máscara) y 3 de textura/bordes (intensidad gris y densidad de bordes Canny).\n"
        "- **Propósito de PCA:** Muchas variables geométricas (ej. área, perímetro y ejes) y de color están fuertemente correlacionadas. "
        "PCA proyecta los datos estandarizados en un subespacio ortogonal de menor dimensión `k` (conservando >= 95% de la varianza), eliminando redundancia y colinealidad.\n"
        "- **Experimentación:** Se ejecutó en el servidor institucional UCN mediante `ejecutar_experimentos.py`, evaluando distintos valores de `k` y comparando KNN, Regresión Logística y SVM con y sin PCA. "
        "Las características extraídas, métricas y configuración óptima se guardaron en archivos `.csv` y `.json` para que Streamlit no tenga que volver a procesar las 2.148 imágenes."
    )

    st.subheader("2.2 Diagrama de Flujo de Procesamiento (Pipeline)")
    svg_pipeline = generar_svg_pipeline()
    st.markdown(svg_pipeline, unsafe_allow_html=True)

    st.subheader("2.3 Diseño de Software (Diagrama UML)")
    st.write(
        "El proyecto separa la interfaz de usuario (`app_streamlit.py`), la generación de diagramas (`src/diagramas.py`), "
        "la lógica de visión por computador (`src/vision_computador.py`), los experimentos con PCA (`src/experimentos_pca.py`), "
        "el manejo de archivos (`src/manejo_archivos.py`) y la ejecución por lotes en servidor (`ejecutar_experimentos.py`)."
    )
    svg_uml = generar_svg_uml()
    st.markdown(svg_uml, unsafe_allow_html=True)


def mostrar_seccion_clasificador_interactivo(resultados):
    """Permite subir o elegir una imagen, ver su segmentación y clasificarla con y sin PCA."""
    st.header("3. Clasificador Interactivo de Pistachos")

    if resultados is None:
        st.warning(
            "Aún no se encuentran los archivos de resultados en `resultados/`. "
            "Ejecuta primero `python ejecutar_experimentos.py` en la terminal o servidor UCN."
        )
        return

    paquete = resultados["paquete_modelos"]
    resumen = resultados["resumen_config"]
    columnas = resumen["columnas_caracteristicas"]
    k_optimo = resumen["k_optimo"]
    escalador = paquete["escalador"]
    pca_optimo = paquete["pca_optimo"]
    modelos_guardados = paquete["modelos_guardados"]

    col_fuente, col_params = st.columns(2)
    with col_fuente:
        modo_entrada = st.radio(
            "Origen de la imagen:",
            ["Seleccionar muestra del dataset", "Subir imagen propia"],
        )
    with col_params:
        nombre_modelo = st.selectbox(
            "Clasificador a utilizar:",
            ["SVM (RBF)", "Regresion Logistica", "KNN (k=7)"],
        )

    imagen_rgb = None
    etiqueta_real = "Desconocida (imagen externa)"

    if modo_entrada == "Subir imagen propia":
        archivo_subido = st.file_uploader(
            "Sube una imagen de pistacho (.jpg, .jpeg, .png)",
            type=["jpg", "jpeg", "png"],
        )
        if archivo_subido is not None:
            imagen_pil = Image.open(archivo_subido).convert("RGB")
            imagen_rgb = np.array(imagen_pil)
    else:
        if RUTA_DATASET_DEFECTO.exists():
            registros = obtener_rutas_imagenes(RUTA_DATASET_DEFECTO)
            clase_elegida = st.selectbox("Variedad de muestra:", ["Kirmizi", "Siirt"])
            rutas_clase = []
            for reg in registros:
                if reg["clase"] == clase_elegida:
                    rutas_clase.append(reg)

            cantidad_max = min(50, len(rutas_clase))
            indice_muestra = st.slider(
                "Índice de muestra:", min_value=0, max_value=cantidad_max - 1, value=0
            )
            registro_elegido = rutas_clase[indice_muestra]
            imagen_rgb = cargar_imagen_rgb(registro_elegido["ruta"])
            etiqueta_real = registro_elegido["clase"] + " (" + registro_elegido["nombre_archivo"] + ")"
        else:
            st.info("No se encontró la carpeta local del dataset. Sube una imagen propia para probar.")

    if imagen_rgb is None:
        return

    # Procesamiento en tiempo real con el módulo de visión por computador
    resultado_cv = procesar_imagen_completo(imagen_rgb)
    vector_crudo = convertir_caracteristicas_a_vector(
        resultado_cv["caracteristicas"], columnas
    )
    vector_escalado = escalador.transform(vector_crudo)
    vector_pca = pca_optimo.transform(vector_escalado)

    modelo_sin_pca = modelos_guardados[nombre_modelo + " | Sin PCA"]
    modelo_con_pca = modelos_guardados[nombre_modelo + " | Con PCA"]

    pred_sin = str(modelo_sin_pca.predict(vector_escalado)[0])
    pred_con = str(modelo_con_pca.predict(vector_pca)[0])

    st.subheader("Etapas de Visión por Computador")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.image(resultado_cv["imagen_rgb"], caption="1. RGB (300x300)", use_container_width=True)
    with c2:
        st.image(resultado_cv["imagen_gris"], caption="2. Escala de grises", use_container_width=True)
    with c3:
        st.image(resultado_cv["mascara"], caption="3. Máscara Otsu + Morfología", use_container_width=True)
    with c4:
        st.image(resultado_cv["imagen_contorno"], caption="4. Contorno principal", use_container_width=True)

    st.subheader("Comparación de Predicción en Tiempo Real")
    m1, m2, m3 = st.columns(3)
    m1.metric("Etiqueta Real", etiqueta_real)
    m2.metric(nombre_modelo + " | Sin PCA (24 vars)", pred_sin)
    m3.metric(nombre_modelo + " | Con PCA (" + str(k_optimo) + " comps)", pred_con)

    if hasattr(modelo_con_pca, "predict_proba"):
        probabilidades = modelo_con_pca.predict_proba(vector_pca)[0]
        clases_modelo = list(modelo_con_pca.classes_)
        texto_probs = ""
        for idx_c in range(len(clases_modelo)):
            porcentaje = round(float(probabilidades[idx_c]) * 100.0, 2)
            texto_probs = texto_probs + str(clases_modelo[idx_c]) + ": " + str(porcentaje) + "%   "
        st.caption("Probabilidades estimadas (Con PCA): " + texto_probs)

    with st.expander("Ver las 24 características extraídas de esta imagen"):
        filas_car = []
        for nombre_col in columnas:
            filas_car.append(
                {
                    "Característica": nombre_col,
                    "Valor": round(float(resultado_cv["caracteristicas"][nombre_col]), 4),
                }
            )
        st.dataframe(pd.DataFrame(filas_car), use_container_width=True)


def mostrar_seccion_explorador_pca(resultados):
    """Muestra análisis interactivo de varianza explicada, proyección 2D, cargas y reconstrucción."""
    st.header("4. Explorador Interactivo de PCA")

    if resultados is None:
        st.warning("Ejecuta primero `ejecutar_experimentos.py` para generar los datos de PCA.")
        return

    tabla_var = resultados["varianza_pca"]
    tabla_cargas = resultados["cargas_pca"]
    tabla_rec = resultados["reconstruccion_pca"]
    paquete = resultados["paquete_modelos"]

    col_izq, col_der = st.columns(2)
    with col_izq:
        st.subheader("Varianza Explicada por Componente")
        fig_var, ax_var = plt.subplots(figsize=(6, 4))
        ax_var.bar(
            tabla_var["componente"],
            tabla_var["varianza_explicada"] * 100.0,
            alpha=0.7,
            label="Individual (%)",
        )
        ax_var.plot(
            tabla_var["componente"],
            tabla_var["varianza_acumulada"] * 100.0,
            color="red",
            marker="o",
            label="Acumulada (%)",
        )
        ax_var.axhline(95.0, color="green", linestyle="--", label="Umbral 95%")
        ax_var.set_xlabel("Componente Principal")
        ax_var.set_ylabel("Varianza Explicada (%)")
        ax_var.legend()
        ax_var.grid(True, alpha=0.3)
        st.pyplot(fig_var)

    with col_der:
        st.subheader("Error de Reconstrucción vs Componentes (k)")
        fig_rec, ax_rec = plt.subplots(figsize=(6, 4))
        ax_rec.plot(
            tabla_rec["k_componentes"],
            tabla_rec["error_reconstruccion_mse"],
            marker="s",
            color="#ea580c",
        )
        ax_rec.set_xlabel("Cantidad de Componentes (k)")
        ax_rec.set_ylabel("Error Cuadrático Medio (MSE)")
        ax_rec.grid(True, alpha=0.3)
        st.pyplot(fig_rec)

    st.subheader("Proyección 2D de Pistachos en el Espacio PCA")
    X_pru_pca = paquete["X_pru_pca"]
    y_pru = paquete["y_pru"]
    k_disp = X_pru_pca.shape[1]

    c_eje1, c_eje2 = st.columns(2)
    with c_eje1:
        eje_x = st.slider("Componente en eje X:", 1, k_disp, 1)
    with c_eje2:
        eje_y = st.slider("Componente en eje Y:", 1, k_disp, min(2, k_disp))

    fig_proj, ax_proj = plt.subplots(figsize=(8, 4.5))
    for clase, color in [("Kirmizi", "#dc2626"), ("Siirt", "#2563eb")]:
        mascara_clase = y_pru == clase
        ax_proj.scatter(
            X_pru_pca[mascara_clase, eje_x - 1],
            X_pru_pca[mascara_clase, eje_y - 1],
            label=clase,
            alpha=0.65,
            c=color,
            edgecolors="k",
            linewidths=0.3,
        )
    ax_proj.set_xlabel("PC" + str(eje_x))
    ax_proj.set_ylabel("PC" + str(eje_y))
    ax_proj.set_title("Conjunto de Prueba proyectado en PC" + str(eje_x) + " vs PC" + str(eje_y))
    ax_proj.legend()
    ax_proj.grid(True, alpha=0.3)
    st.pyplot(fig_proj)

    st.subheader("Cargas (Loadings) en PC1, PC2 y PC3")
    st.dataframe(tabla_cargas, use_container_width=True)


def mostrar_seccion_resultados_y_discusion(resultados):
    """Presenta tablas comparativas, matrices de confusión, casos difíciles y discusión."""
    st.header("5. Resultados y Discusión")

    if resultados is None:
        st.warning("Ejecuta primero `ejecutar_experimentos.py` para visualizar los resultados.")
        return

    tabla_comp = resultados["comparacion_modelos"]
    tabla_k = resultados["comparacion_k"]
    tabla_casos = resultados["casos_prueba"]
    paquete = resultados["paquete_modelos"]

    st.subheader("5.1 Comparación de Clasificadores: Sin PCA vs Con PCA")
    st.dataframe(tabla_comp, use_container_width=True)

    col_g1, col_g2 = st.columns(2)
    with col_g1:
        st.subheader("Exactitud según cantidad de componentes k")
        fig_k, ax_k = plt.subplots(figsize=(6, 4))
        modelos_unicos = list(tabla_k["modelo"].unique())
        for nombre_m in modelos_unicos:
            sub = tabla_k[tabla_k["modelo"] == nombre_m]
            ax_k.plot(sub["k_componentes"], sub["exactitud"] * 100.0, marker="o", label=nombre_m)
        ax_k.set_xlabel("Componentes PCA (k)")
        ax_k.set_ylabel("Exactitud (%)")
        ax_k.legend()
        ax_k.grid(True, alpha=0.3)
        st.pyplot(fig_k)

    with col_g2:
        st.subheader("Matriz de Confusión por Configuración")
        matrices = resultados["matrices_confusion"]
        claves_disp = list(matrices.keys())
        clave_sel = st.selectbox("Selecciona modelo y configuración:", claves_disp)
        matriz = matrices[clave_sel]

        fig_cm, ax_cm = plt.subplots(figsize=(5, 4))
        ax_cm.imshow(matriz, cmap="Blues")
        etiquetas = ["Kirmizi", "Siirt"]
        ax_cm.set_xticks([0, 1])
        ax_cm.set_yticks([0, 1])
        ax_cm.set_xticklabels(etiquetas)
        ax_cm.set_yticklabels(etiquetas)
        ax_cm.set_xlabel("Predicción")
        ax_cm.set_ylabel("Clase Real")
        for fila_i in range(2):
            for col_j in range(2):
                ax_cm.text(
                    col_j,
                    fila_i,
                    str(matriz[fila_i, col_j]),
                    ha="center",
                    va="center",
                    color="black",
                    fontsize=13,
                    fontweight="bold",
                )
        st.pyplot(fig_cm)

    st.subheader("5.2 Análisis de Casos Exitosos y Casos Difíciles")
    filtro_casos = st.radio(
        "Mostrar muestras del conjunto de prueba (modelo SVM RBF + PCA):",
        ["Casos difíciles (errores)", "Casos exitosos (aciertos)"],
        horizontal=True,
    )
    if filtro_casos == "Casos difíciles (errores)":
        sub_casos = tabla_casos[tabla_casos["acierto"] == False]
    else:
        sub_casos = tabla_casos[tabla_casos["acierto"] == True]

    st.write("Total en esta categoría:", len(sub_casos))
    st.dataframe(sub_casos.head(15), use_container_width=True)

    st.subheader("5.3 Interpretación, Aporte de PCA y Limitaciones")
    st.markdown(
        "- **Aporte de PCA:** Al pasar de 24 variables correlacionadas a un subespacio de `k` componentes "
        "(conservando >= 95% de la varianza), los modelos mantienen una exactitud muy similar (o incluso superior en KNN/SVM) "
        "con menor dimensionalidad y menor riesgo de colinealidad.\n"
        "- **Justificación de la configuración final:** Se selecciona **SVM (RBF) con PCA** (y Regresión Logística como alternativa lineal interpretable) "
        "por su balance entre exactitud, F1-score y estabilidad ante fronteras no lineales entre Kirmizi y Siirt.\n"
        "- **Limitaciones observadas:** Los errores ocurren principalmente en pistachos con orientación atípica, sombras en el borde de la cáscara "
        "o ejemplares cuya relación de aspecto y tonalidad caen en la zona de solapamiento entre ambas variedades."
    )


def mostrar_seccion_conclusiones_y_referencias():
    """Presenta las conclusiones finales y las referencias bibliográficas."""
    st.header("6. Conclusiones y Referencias")

    st.subheader("Conclusiones")
    st.markdown(
        "- Se cumplió el objetivo de diseñar e implementar una solución completa de clasificación de pistachos "
        "usando visión por computador clásica (sin requerir Deep Learning) y PCA.\n"
        "- La segmentación mediante Otsu y operaciones morfológicas permitió aislar correctamente los pistachos "
        "y extraer 24 características relevantes de forma, color y textura.\n"
        "- PCA demostró que gran parte de la información de las 24 variables se concentra en pocas componentes principales, "
        "facilitando la visualización 2D y reduciendo la dimensionalidad sin sacrificar desempeño.\n"
        "- **Posibles mejoras futuras:** Incorporar descriptores de textura más ricos (como GLCM o LBP), "
        "evaluar ajuste de hiperparámetros con validación cruzada y probar aumentación de datos para casos con sombras."
    )

    st.subheader("Referencias Bibliográficas y Recursos")
    st.markdown(
        "1. **Ozkan, I. A., Koklu, M., & Saracoglu, R. (2021).** *Classification of Pistachio Species Using Improved K-NN Classifier.* "
        "Progress in Nutrition, 23(2). DOI: 10.23751/pn.v23i2.9686.\n"
        "2. **Singh, D., Taspinar, Y. S., Kursun, R., Cinar, I., Koklu, M., Ozkan, I. A., & Lee, H.-N. (2022).** "
        "*Classification and Analysis of Pistachio Species with Pre-Trained Deep Learning Models.* Electronics, 11(7), 981.\n"
        "3. **Dataset:** Murat Koklu Datasets - Pistachio Image Dataset: https://www.muratkoklu.com/datasets/\n"
        "4. **Bibliotecas utilizadas:** NumPy, Pandas, OpenCV (`cv2`), Scikit-learn (`StandardScaler`, `PCA`, `KNeighborsClassifier`, `LogisticRegression`, `SVC`), Matplotlib y Streamlit."
    )


def main():
    """Punto de entrada de la aplicación Streamlit."""
    st.set_page_config(
        page_title="Lab 3 UCN - Clasificación de Pistachos",
        layout="wide",
    )

    st.title("Clasificación de Variedades de Pistacho (Kirmizi vs Siirt)")
    st.caption("Laboratorio 3 - Programación Científica (UCN) | Visión por Computador + PCA + Streamlit")

    resultados = cargar_resultados_disco(RUTA_RESULTADOS_DEFECTO)

    st.sidebar.title("Navegación")
    seccion = st.sidebar.radio(
        "Ir a sección:",
        [
            "1. Introducción",
            "2. Metodología, Pipeline y UML",
            "3. Clasificador Interactivo",
            "4. Explorador de PCA",
            "5. Resultados y Discusión",
            "6. Conclusiones y Referencias",
        ],
    )

    if seccion == "1. Introducción":
        mostrar_seccion_introduccion()
    elif seccion == "2. Metodología, Pipeline y UML":
        mostrar_seccion_metodologia_y_uml()
    elif seccion == "3. Clasificador Interactivo":
        mostrar_seccion_clasificador_interactivo(resultados)
    elif seccion == "4. Explorador de PCA":
        mostrar_seccion_explorador_pca(resultados)
    elif seccion == "5. Resultados y Discusión":
        mostrar_seccion_resultados_y_discusion(resultados)
    elif seccion == "6. Conclusiones y Referencias":
        mostrar_seccion_conclusiones_y_referencias()


if __name__ == "__main__":
    main()
