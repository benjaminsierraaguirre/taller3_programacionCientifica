"""Módulo para el manejo de archivos, rutas del dataset y exportación en CSV y JSON."""

import json
from pathlib import Path
import pandas as pd


CLASES_PISTACHO = ["Kirmizi_Pistachio", "Siirt_Pistachio"]
EXTENSIONES_VALIDAS = [".jpg", ".jpeg", ".png"]


def obtener_rutas_imagenes(ruta_dataset):
    """Recorre las carpetas de clases y retorna una lista con ruta y etiqueta de cada imagen."""
    if not ruta_dataset.exists():
        raise FileNotFoundError(
            "No se encontró la carpeta del dataset en: " + str(ruta_dataset)
        )

    lista_registros = []
    for nombre_clase in CLASES_PISTACHO:
        carpeta_clase = ruta_dataset / nombre_clase
        if not carpeta_clase.exists():
            raise FileNotFoundError(
                "No se encontró la carpeta de la clase: " + str(carpeta_clase)
            )

        archivos_ordenados = sorted(carpeta_clase.iterdir())
        for archivo in archivos_ordenados:
            if archivo.is_file():
                extension = archivo.suffix.lower()
                if extension in EXTENSIONES_VALIDAS:
                    etiqueta_simple = nombre_clase.replace("_Pistachio", "")
                    registro = {
                        "ruta": str(archivo),
                        "nombre_archivo": archivo.name,
                        "clase": etiqueta_simple,
                        "carpeta": nombre_clase,
                    }
                    lista_registros.append(registro)

    return lista_registros


def asegurar_carpeta_salida(ruta_salida):
    """Crea la carpeta de salida si no existe y la retorna."""
    ruta_salida.mkdir(parents=True, exist_ok=True)
    return ruta_salida


def guardar_dataframe_csv(tabla, ruta_archivo):
    """Guarda un DataFrame de Pandas en formato CSV sin índice."""
    asegurar_carpeta_salida(ruta_archivo.parent)
    tabla.to_csv(ruta_archivo, index=False, encoding="utf-8")


def cargar_dataframe_csv(ruta_archivo):
    """Carga un archivo CSV en un DataFrame de Pandas."""
    if not ruta_archivo.exists():
        raise FileNotFoundError("No existe el archivo CSV: " + str(ruta_archivo))
    return pd.read_csv(ruta_archivo, encoding="utf-8")


def guardar_json(datos, ruta_archivo):
    """Guarda un diccionario en un archivo JSON legible."""
    asegurar_carpeta_salida(ruta_archivo.parent)
    archivo = open(ruta_archivo, "w", encoding="utf-8")
    json.dump(datos, archivo, indent=2, ensure_ascii=False)
    archivo.close()


def cargar_json(ruta_archivo):
    """Carga un archivo JSON y retorna su contenido."""
    if not ruta_archivo.exists():
        raise FileNotFoundError("No existe el archivo JSON: " + str(ruta_archivo))
    archivo = open(ruta_archivo, "r", encoding="utf-8")
    datos = json.load(archivo)
    archivo.close()
    return datos
