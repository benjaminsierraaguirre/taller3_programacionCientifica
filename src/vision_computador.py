"""Módulo de visión por computador para preprocesamiento, segmentación y extracción de características."""

import math
import cv2
import numpy as np


TAMANO_ESTANDAR = 300


def cargar_imagen_rgb(ruta_imagen):
    """Lee una imagen desde disco y la convierte de BGR a RGB."""
    imagen_bgr = cv2.imread(ruta_imagen)
    if imagen_bgr is None:
        raise ValueError("No se pudo leer la imagen: " + str(ruta_imagen))
    imagen_rgb = cv2.cvtColor(imagen_bgr, cv2.COLOR_BGR2RGB)
    return imagen_rgb


def preprocesar_imagen(imagen_rgb, tamano=TAMANO_ESTANDAR):
    """Redimensiona la imagen, reduce ruido con filtro Gaussiano y convierte a gris y HSV."""
    imagen_redimensionada = cv2.resize(imagen_rgb, (tamano, tamano))
    imagen_gris = cv2.cvtColor(imagen_redimensionada, cv2.COLOR_RGB2GRAY)
    imagen_suavizada = cv2.GaussianBlur(imagen_gris, (5, 5), 0)
    imagen_hsv = cv2.cvtColor(imagen_redimensionada, cv2.COLOR_RGB2HSV)

    resultado = {
        "rgb": imagen_redimensionada,
        "gris": imagen_gris,
        "suavizada": imagen_suavizada,
        "hsv": imagen_hsv,
    }
    return resultado


def segmentar_pistacho(imagen_suavizada):
    """Segmenta el pistacho del fondo usando umbralización de Otsu y operaciones morfológicas."""
    resultado_otsu = cv2.threshold(
        imagen_suavizada, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    mascara_binaria = resultado_otsu[1]

    # Se limpian pequeños huecos internos y ruido externo con cierre y apertura
    kernel = np.ones((5, 5), np.uint8)
    mascara_cerrada = cv2.morphologyEx(mascara_binaria, cv2.MORPH_CLOSE, kernel)
    mascara_limpia = cv2.morphologyEx(mascara_cerrada, cv2.MORPH_OPEN, kernel)
    return mascara_limpia


def obtener_contorno_principal(mascara):
    """Encuentra el contorno de mayor área en la máscara binaria."""
    resultado_contornos = cv2.findContours(
        mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    contornos = resultado_contornos[0]

    if len(contornos) == 0:
        return None

    contorno_mayor = contornos[0]
    area_mayor = cv2.contourArea(contorno_mayor)

    for contorno in contornos:
        area_actual = cv2.contourArea(contorno)
        if area_actual > area_mayor:
            area_mayor = area_actual
            contorno_mayor = contorno

    return contorno_mayor


def dibujar_contorno(imagen_rgb, contorno):
    """Dibuja el contorno principal en verde sobre una copia de la imagen RGB."""
    copia = imagen_rgb.copy()
    if contorno is not None:
        cv2.drawContours(copia, [contorno], -1, (0, 255, 0), 2)
    return copia


def calcular_caracteristicas_geometricas(contorno):
    """Calcula descriptores morfológicos y de forma a partir del contorno principal."""
    caracteristicas = {
        "area": 0.0,
        "perimetro": 0.0,
        "eje_mayor": 0.0,
        "eje_menor": 0.0,
        "relacion_aspecto": 0.0,
        "excentricidad": 0.0,
        "circularidad": 0.0,
        "solidez": 0.0,
        "extension": 0.0,
    }

    if contorno is None:
        return caracteristicas

    area = float(cv2.contourArea(contorno))
    perimetro = float(cv2.arcLength(contorno, True))
    caracteristicas["area"] = area
    caracteristicas["perimetro"] = perimetro

    if perimetro > 0.0:
        circularidad = (4.0 * math.pi * area) / (perimetro * perimetro)
        caracteristicas["circularidad"] = float(circularidad)

    rectangulo = cv2.boundingRect(contorno)
    ancho_rect = float(rectangulo[2])
    alto_rect = float(rectangulo[3])
    area_rect = ancho_rect * alto_rect
    if area_rect > 0.0:
        caracteristicas["extension"] = float(area / area_rect)

    envoltura_convexa = cv2.convexHull(contorno)
    area_convexa = float(cv2.contourArea(envoltura_convexa))
    if area_convexa > 0.0:
        caracteristicas["solidez"] = float(area / area_convexa)

    if len(contorno) >= 5:
        elipse = cv2.fitEllipse(contorno)
        ejes = elipse[1]
        eje_1 = float(ejes[0])
        eje_2 = float(ejes[1])
        eje_mayor = max(eje_1, eje_2)
        eje_menor = min(eje_1, eje_2)

        caracteristicas["eje_mayor"] = eje_mayor
        caracteristicas["eje_menor"] = eje_menor

        if eje_menor > 0.0:
            caracteristicas["relacion_aspecto"] = float(eje_mayor / eje_menor)

        if eje_mayor > 0.0:
            razon = (eje_menor / eje_mayor) ** 2
            excentricidad = math.sqrt(max(0.0, 1.0 - razon))
            caracteristicas["excentricidad"] = float(excentricidad)

    return caracteristicas


def calcular_caracteristicas_color(imagen_rgb, imagen_hsv, mascara):
    """Calcula medias y desviaciones estándar RGB y HSV solo dentro de la máscara del pistacho."""
    pixeles_objeto = mascara > 0
    if np.sum(pixeles_objeto) == 0:
        pixeles_objeto = np.ones(mascara.shape, dtype=bool)

    valores_rgb = imagen_rgb[pixeles_objeto]
    valores_hsv = imagen_hsv[pixeles_objeto]

    caracteristicas = {
        "media_r": float(np.mean(valores_rgb[:, 0])),
        "media_g": float(np.mean(valores_rgb[:, 1])),
        "media_b": float(np.mean(valores_rgb[:, 2])),
        "std_r": float(np.std(valores_rgb[:, 0])),
        "std_g": float(np.std(valores_rgb[:, 1])),
        "std_b": float(np.std(valores_rgb[:, 2])),
        "media_h": float(np.mean(valores_hsv[:, 0])),
        "media_s": float(np.mean(valores_hsv[:, 1])),
        "media_v": float(np.mean(valores_hsv[:, 2])),
        "std_h": float(np.std(valores_hsv[:, 0])),
        "std_s": float(np.std(valores_hsv[:, 1])),
        "std_v": float(np.std(valores_hsv[:, 2])),
    }
    return caracteristicas


def calcular_caracteristicas_textura(imagen_gris, mascara):
    """Calcula intensidad en gris y densidad de bordes Canny dentro del pistacho."""
    pixeles_objeto = mascara > 0
    if np.sum(pixeles_objeto) == 0:
        pixeles_objeto = np.ones(mascara.shape, dtype=bool)

    intensidades = imagen_gris[pixeles_objeto]
    bordes_canny = cv2.Canny(imagen_gris, 50, 150)
    bordes_en_objeto = bordes_canny[pixeles_objeto]

    total_pixeles = float(len(bordes_en_objeto))
    cantidad_bordes = float(np.sum(bordes_en_objeto > 0))
    densidad_bordes = 0.0
    if total_pixeles > 0.0:
        densidad_bordes = cantidad_bordes / total_pixeles

    caracteristicas = {
        "media_gris": float(np.mean(intensidades)),
        "std_gris": float(np.std(intensidades)),
        "densidad_bordes": float(densidad_bordes),
    }
    return caracteristicas


def procesar_imagen_completo(imagen_rgb):
    """Ejecuta todo el pipeline de visión por computador y retorna imágenes intermedias y características."""
    preprocesada = preprocesar_imagen(imagen_rgb)
    mascara = segmentar_pistacho(preprocesada["suavizada"])
    contorno = obtener_contorno_principal(mascara)
    imagen_contorno = dibujar_contorno(preprocesada["rgb"], contorno)

    geom = calcular_caracteristicas_geometricas(contorno)
    color = calcular_caracteristicas_color(
        preprocesada["rgb"], preprocesada["hsv"], mascara
    )
    textura = calcular_caracteristicas_textura(preprocesada["gris"], mascara)

    caracteristicas = {}
    for clave, valor in geom.items():
        caracteristicas[clave] = valor
    for clave, valor in color.items():
        caracteristicas[clave] = valor
    for clave, valor in textura.items():
        caracteristicas[clave] = valor

    resultado = {
        "imagen_rgb": preprocesada["rgb"],
        "imagen_gris": preprocesada["gris"],
        "imagen_suavizada": preprocesada["suavizada"],
        "mascara": mascara,
        "imagen_contorno": imagen_contorno,
        "caracteristicas": caracteristicas,
    }
    return resultado
