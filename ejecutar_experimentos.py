"""Script principal para ejecutar el procesamiento y los experimentos en el servidor UCN."""

import argparse
from pathlib import Path

from src.experimentos_pca import (
    analizar_varianza_pca,
    calcular_k_para_varianza,
    comparar_con_y_sin_pca,
    construir_tabla_dataset,
    dividir_y_estandarizar,
    evaluar_cantidad_componentes,
    generar_tabla_casos_prueba,
    obtener_columnas_caracteristicas,
)
from src.manejo_archivos import (
    asegurar_carpeta_salida,
    guardar_dataframe_csv,
    guardar_json,
    obtener_rutas_imagenes,
)


def crear_parser():
    """Configura los argumentos de consola para ejecutar el pipeline."""
    parser = argparse.ArgumentParser(
        description="Ejecución de experimentos de clasificación de pistachos con visión por computador y PCA."
    )
    parser.add_argument(
        "--datos",
        type=Path,
        default=Path("data/Pistachio_Image_Dataset"),
        help="Ruta a la carpeta del dataset (por defecto: data/Pistachio_Image_Dataset).",
    )
    parser.add_argument(
        "--salida",
        type=Path,
        default=Path("resultados"),
        help="Carpeta donde se guardarán las tablas CSV y modelos (por defecto: resultados).",
    )
    parser.add_argument(
        "--umbral-varianza",
        type=float,
        default=0.95,
        help="Varianza acumulada mínima para elegir k en PCA (por defecto: 0.95).",
    )
    return parser


def main():
    """Ejecuta de forma secuencial la extracción, PCA, comparación de modelos y exportación."""
    argumentos = crear_parser().parse_args()
    ruta_datos = argumentos.datos
    ruta_salida = asegurar_carpeta_salida(argumentos.salida)

    print("=== INICIO EXPERIMENTOS PISTACHOS (SERVIDOR UCN) ===")
    print("1. Leyendo rutas del dataset desde:", ruta_datos)
    lista_registros = obtener_rutas_imagenes(ruta_datos)
    print("   Total de imágenes encontradas:", len(lista_registros))

    print("2. Extrayendo características de visión por computador...")
    tabla_caracteristicas = construir_tabla_dataset(lista_registros, mostrar_progreso=True)
    guardar_dataframe_csv(
        tabla_caracteristicas, ruta_salida / "caracteristicas_pistachos.csv"
    )

    columnas_caracteristicas = obtener_columnas_caracteristicas(tabla_caracteristicas)
    print("   Total de características extraídas:", len(columnas_caracteristicas))

    print("3. Dividiendo entrenamiento/prueba y estandarizando...")
    datos = dividir_y_estandarizar(tabla_caracteristicas, columnas_caracteristicas)

    print("4. Analizando varianza explicada y reconstrucción con PCA...")
    analisis_pca = analizar_varianza_pca(datos["X_ent_esc"], columnas_caracteristicas)
    guardar_dataframe_csv(
        analisis_pca["tabla_varianza"], ruta_salida / "varianza_pca.csv"
    )
    guardar_dataframe_csv(
        analisis_pca["tabla_cargas"], ruta_salida / "cargas_pca.csv"
    )
    guardar_dataframe_csv(
        analisis_pca["tabla_reconstruccion"], ruta_salida / "reconstruccion_pca.csv"
    )

    k_optimo = calcular_k_para_varianza(
        analisis_pca["tabla_varianza"], umbral_varianza=argumentos.umbral_varianza
    )
    print("   Componentes PCA elegidos (varianza >=", argumentos.umbral_varianza, "):", k_optimo)

    print("5. Evaluando rendimiento según cantidad de componentes k...")
    tabla_k = evaluar_cantidad_componentes(
        datos["X_ent_esc"], datos["X_pru_esc"], datos["y_ent"], datos["y_pru"]
    )
    guardar_dataframe_csv(tabla_k, ruta_salida / "comparacion_componentes_pca.csv")

    print("6. Comparando clasificadores SIN PCA vs CON PCA...")
    comparacion = comparar_con_y_sin_pca(
        datos["X_ent_esc"],
        datos["X_pru_esc"],
        datos["y_ent"],
        datos["y_pru"],
        k_optimo=k_optimo,
    )
    tabla_comparacion = comparacion["tabla_comparacion"]
    guardar_dataframe_csv(tabla_comparacion, ruta_salida / "comparacion_modelos.csv")
    print(tabla_comparacion.to_string(index=False))

    # Se usa SVM (RBF) | Con PCA como referencia para analizar casos exitosos y difíciles
    clave_ref = "SVM (RBF) | Con PCA"
    pred_ref = comparacion["predicciones_por_clave"][clave_ref]
    tabla_casos = generar_tabla_casos_prueba(
        tabla_caracteristicas, datos["idx_pru"], datos["y_pru"], pred_ref
    )
    guardar_dataframe_csv(tabla_casos, ruta_salida / "casos_prueba.csv")

    print("7. Guardando parámetros y matrices de confusión en JSON...")
    # Se guardan los parámetros en JSON legible para que Streamlit cargue todo
    # sin tener que repetir el procesamiento de imágenes ni los experimentos.
    resumen_config = {
        "k_optimo": int(k_optimo),
        "umbral_varianza": float(argumentos.umbral_varianza),
        "total_imagenes": int(len(lista_registros)),
        "columnas_caracteristicas": columnas_caracteristicas,
    }
    guardar_json(resumen_config, ruta_salida / "resumen_configuracion.json")

    matrices_serializables = {}
    for clave, matriz in comparacion["matrices_confusion"].items():
        matrices_serializables[clave] = matriz.tolist()
    guardar_json(matrices_serializables, ruta_salida / "matrices_confusion.json")

    print("=== EXPERIMENTOS FINALIZADOS CON ÉXITO ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
