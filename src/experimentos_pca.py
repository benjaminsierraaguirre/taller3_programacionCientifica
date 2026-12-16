"""Módulo de experimentación numérica, PCA y comparación de clasificadores."""

import time
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.vision_computador import cargar_imagen_rgb, procesar_imagen_completo


COLUMNAS_METADATOS = ["ruta", "nombre_archivo", "clase", "carpeta"]


def construir_tabla_dataset(lista_registros, mostrar_progreso=True):
    """Procesa todas las imágenes del dataset y retorna un DataFrame con sus características."""
    filas = []
    total = len(lista_registros)

    for indice in range(total):
        registro = lista_registros[indice]
        imagen_rgb = cargar_imagen_rgb(registro["ruta"])
        resultado_cv = procesar_imagen_completo(imagen_rgb)
        caracteristicas = resultado_cv["caracteristicas"]

        fila = {
            "ruta": registro["ruta"],
            "nombre_archivo": registro["nombre_archivo"],
            "clase": registro["clase"],
            "carpeta": registro["carpeta"],
        }
        for clave, valor in caracteristicas.items():
            fila[clave] = valor

        filas.append(fila)

        if mostrar_progreso and (indice + 1) % 250 == 0:
            print("Procesadas:", indice + 1, "de", total, "imágenes")

    tabla = pd.DataFrame(filas)
    return tabla


def obtener_columnas_caracteristicas(tabla):
    """Retorna la lista ordenada de columnas numéricas de características."""
    columnas = []
    for nombre_columna in tabla.columns:
        if nombre_columna not in COLUMNAS_METADATOS:
            columnas.append(nombre_columna)
    return columnas


def dividir_y_estandarizar(
    tabla,
    columnas_caracteristicas,
    proporcion_prueba=0.2,
    semilla=42,
):
    """Divide el dataset en entrenamiento/prueba y estandariza usando solo entrenamiento."""
    X = tabla[columnas_caracteristicas].to_numpy(dtype=np.float64)
    y = tabla["clase"].to_numpy()
    indices = np.arange(len(tabla))

    division = train_test_split(
        X,
        y,
        indices,
        test_size=proporcion_prueba,
        random_state=semilla,
        stratify=y,
    )
    X_ent = division[0]
    X_pru = division[1]
    y_ent = division[2]
    y_pru = division[3]
    idx_ent = division[4]
    idx_pru = division[5]

    escalador = StandardScaler()
    X_ent_esc = escalador.fit_transform(X_ent)
    X_pru_esc = escalador.transform(X_pru)

    datos = {
        "X_ent": X_ent,
        "X_pru": X_pru,
        "X_ent_esc": X_ent_esc,
        "X_pru_esc": X_pru_esc,
        "y_ent": y_ent,
        "y_pru": y_pru,
        "idx_ent": idx_ent,
        "idx_pru": idx_pru,
        "escalador": escalador,
    }
    return datos


def analizar_varianza_pca(X_ent_esc, columnas_caracteristicas):
    """Ajusta PCA completo y calcula varianza explicada, cargas y error de reconstrucción."""
    modelo_pca_completo = PCA()
    modelo_pca_completo.fit(X_ent_esc)

    varianza_individual = modelo_pca_completo.explained_variance_ratio_
    varianza_acumulada = np.cumsum(varianza_individual)

    filas_varianza = []
    for indice in range(len(varianza_individual)):
        filas_varianza.append(
            {
                "componente": indice + 1,
                "varianza_explicada": float(varianza_individual[indice]),
                "varianza_acumulada": float(varianza_acumulada[indice]),
            }
        )
    tabla_varianza = pd.DataFrame(filas_varianza)

    # Cargas de los primeros 3 componentes para interpretar qué variables pesan más
    componentes = modelo_pca_completo.components_
    filas_cargas = []
    for indice_col in range(len(columnas_caracteristicas)):
        nombre_col = columnas_caracteristicas[indice_col]
        fila_carga = {
            "caracteristica": nombre_col,
            "PC1": float(componentes[0, indice_col]),
            "PC2": float(componentes[1, indice_col]),
            "PC3": float(componentes[2, indice_col]),
        }
        filas_cargas.append(fila_carga)
    tabla_cargas = pd.DataFrame(filas_cargas)

    # Error cuadrático medio de reconstrucción según cantidad de componentes k
    total_cols = X_ent_esc.shape[1]
    valores_k = [2, 4, 6, 8, 10, 12, 16, 20, total_cols]
    filas_reconstruccion = []
    for k in valores_k:
        if k <= total_cols:
            pca_k = PCA(n_components=k)
            proyeccion = pca_k.fit_transform(X_ent_esc)
            reconstruida = pca_k.inverse_transform(proyeccion)
            error_mse = float(np.mean((X_ent_esc - reconstruida) ** 2))
            filas_reconstruccion.append(
                {
                    "k_componentes": int(k),
                    "error_reconstruccion_mse": error_mse,
                }
            )
    tabla_reconstruccion = pd.DataFrame(filas_reconstruccion)

    resultado = {
        "pca_completo": modelo_pca_completo,
        "tabla_varianza": tabla_varianza,
        "tabla_cargas": tabla_cargas,
        "tabla_reconstruccion": tabla_reconstruccion,
    }
    return resultado


def calcular_k_para_varianza(tabla_varianza, umbral_varianza=0.95):
    """Determina el mínimo número de componentes para alcanzar el umbral de varianza."""
    for indice in range(len(tabla_varianza)):
        acumulada = float(tabla_varianza.iloc[indice]["varianza_acumulada"])
        if acumulada >= umbral_varianza:
            return int(tabla_varianza.iloc[indice]["componente"])
    return int(len(tabla_varianza))


def evaluar_cantidad_componentes(X_ent_esc, X_pru_esc, y_ent, y_pru):
    """Evalúa el rendimiento de clasificación al variar la cantidad k de componentes PCA."""
    total_caracteristicas = X_ent_esc.shape[1]
    valores_k = [2, 4, 6, 8, 10, 12, 16, 20, total_caracteristicas]
    filas = []

    for k in valores_k:
        if k > total_caracteristicas:
            continue

        pca_k = PCA(n_components=k, random_state=42)
        X_ent_pca = pca_k.fit_transform(X_ent_esc)
        X_pru_pca = pca_k.transform(X_pru_esc)

        clasificadores = [
            ("KNN (k=7)", KNeighborsClassifier(n_neighbors=7)),
            ("Regresion Logistica", LogisticRegression(max_iter=1000, random_state=42)),
            ("SVM (RBF)", SVC(kernel="rbf", random_state=42)),
        ]

        for nombre_modelo, modelo in clasificadores:
            inicio = time.perf_counter()
            modelo.fit(X_ent_pca, y_ent)
            predicciones = modelo.predict(X_pru_pca)
            fin = time.perf_counter()

            exactitud = float(accuracy_score(y_pru, predicciones))
            f1 = float(f1_score(y_pru, predicciones, pos_label="Kirmizi"))
            tiempo_ms = float((fin - inicio) * 1000.0)

            filas.append(
                {
                    "k_componentes": int(k),
                    "modelo": nombre_modelo,
                    "exactitud": exactitud,
                    "f1_score": f1,
                    "tiempo_ms": tiempo_ms,
                }
            )

    return pd.DataFrame(filas)


def crear_clasificador_por_nombre(nombre_modelo):
    """Crea una instancia nueva de un clasificador según su nombre."""
    if nombre_modelo == "KNN (k=7)":
        return KNeighborsClassifier(n_neighbors=7)
    if nombre_modelo == "Regresion Logistica":
        return LogisticRegression(max_iter=1000, random_state=42)
    if nombre_modelo == "SVM (RBF)":
        return SVC(kernel="rbf", probability=True, random_state=42)
    raise ValueError("Modelo no reconocido: " + nombre_modelo)


def comparar_con_y_sin_pca(X_ent_esc, X_pru_esc, y_ent, y_pru, k_optimo):
    """Entrena y compara los clasificadores sin PCA y con PCA (k_optimo componentes)."""
    pca_optimo = PCA(n_components=k_optimo, random_state=42)
    X_ent_pca = pca_optimo.fit_transform(X_ent_esc)
    X_pru_pca = pca_optimo.transform(X_pru_esc)

    nombres_modelos = ["KNN (k=7)", "Regresion Logistica", "SVM (RBF)"]
    etiquetas_clases = ["Kirmizi", "Siirt"]

    filas_resultados = []
    modelos_guardados = {}
    matrices_confusion = {}
    predicciones_por_clave = {}

    for nombre_modelo in nombres_modelos:
        # 1) Entrenamiento SIN PCA (todas las características estandarizadas)
        modelo_sin = crear_clasificador_por_nombre(nombre_modelo)
        inicio_sin = time.perf_counter()
        modelo_sin.fit(X_ent_esc, y_ent)
        pred_sin = modelo_sin.predict(X_pru_esc)
        fin_sin = time.perf_counter()

        clave_sin = nombre_modelo + " | Sin PCA"
        modelos_guardados[clave_sin] = modelo_sin
        predicciones_por_clave[clave_sin] = pred_sin
        matrices_confusion[clave_sin] = confusion_matrix(
            y_pru, pred_sin, labels=etiquetas_clases
        )

        filas_resultados.append(
            {
                "modelo": nombre_modelo,
                "configuracion": "Sin PCA (" + str(X_ent_esc.shape[1]) + " vars)",
                "usa_pca": False,
                "dimensiones": int(X_ent_esc.shape[1]),
                "exactitud": float(accuracy_score(y_pru, pred_sin)),
                "precision": float(precision_score(y_pru, pred_sin, pos_label="Kirmizi")),
                "recall": float(recall_score(y_pru, pred_sin, pos_label="Kirmizi")),
                "f1_score": float(f1_score(y_pru, pred_sin, pos_label="Kirmizi")),
                "tiempo_ms": float((fin_sin - inicio_sin) * 1000.0),
            }
        )

        # 2) Entrenamiento CON PCA (k_optimo componentes)
        modelo_con = crear_clasificador_por_nombre(nombre_modelo)
        inicio_con = time.perf_counter()
        modelo_con.fit(X_ent_pca, y_ent)
        pred_con = modelo_con.predict(X_pru_pca)
        fin_con = time.perf_counter()

        clave_con = nombre_modelo + " | Con PCA"
        modelos_guardados[clave_con] = modelo_con
        predicciones_por_clave[clave_con] = pred_con
        matrices_confusion[clave_con] = confusion_matrix(
            y_pru, pred_con, labels=etiquetas_clases
        )

        filas_resultados.append(
            {
                "modelo": nombre_modelo,
                "configuracion": "Con PCA (" + str(k_optimo) + " comps)",
                "usa_pca": True,
                "dimensiones": int(k_optimo),
                "exactitud": float(accuracy_score(y_pru, pred_con)),
                "precision": float(precision_score(y_pru, pred_con, pos_label="Kirmizi")),
                "recall": float(recall_score(y_pru, pred_con, pos_label="Kirmizi")),
                "f1_score": float(f1_score(y_pru, pred_con, pos_label="Kirmizi")),
                "tiempo_ms": float((fin_con - inicio_con) * 1000.0),
            }
        )

    tabla_comparacion = pd.DataFrame(filas_resultados)

    resultado = {
        "pca_optimo": pca_optimo,
        "tabla_comparacion": tabla_comparacion,
        "modelos_guardados": modelos_guardados,
        "matrices_confusion": matrices_confusion,
        "predicciones_por_clave": predicciones_por_clave,
        "X_ent_pca": X_ent_pca,
        "X_pru_pca": X_pru_pca,
    }
    return resultado


def generar_tabla_casos_prueba(tabla_completa, indices_prueba, y_prueba, y_predicho):
    """Construye una tabla con los casos de prueba indicando si fueron acertados o fallidos."""
    filas = []
    for posicion in range(len(indices_prueba)):
        indice_original = int(indices_prueba[posicion])
        fila_orig = tabla_completa.iloc[indice_original]
        real = str(y_prueba[posicion])
        pred = str(y_predicho[posicion])
        es_correcto = real == pred

        filas.append(
            {
                "ruta": str(fila_orig["ruta"]),
                "nombre_archivo": str(fila_orig["nombre_archivo"]),
                "clase_real": real,
                "clase_predicha": pred,
                "acierto": es_correcto,
                "area": float(fila_orig["area"]),
                "relacion_aspecto": float(fila_orig["relacion_aspecto"]),
                "circularidad": float(fila_orig["circularidad"]),
                "media_r": float(fila_orig["media_r"]),
                "media_g": float(fila_orig["media_g"]),
            }
        )

    return pd.DataFrame(filas)
