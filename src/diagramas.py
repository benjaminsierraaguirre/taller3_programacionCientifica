"""Módulo para generar los diagramas visuales (Pipeline y UML) en formato SVG autocontenido."""


def generar_svg_pipeline():
    """Retorna un diagrama SVG autocontenido del flujo de procesamiento (pipeline)."""
    svg = """
<svg viewBox="0 0 1100 540" width="100%" xmlns="http://www.w3.org/2000/svg" style="background:#f8fafc; border:1px solid #cbd5e1; border-radius:10px; font-family: Arial, sans-serif;">
  <defs>
    <marker id="flecha" markerWidth="10" markerHeight="7" refX="9" refY="3.5" orient="auto">
      <polygon points="0 0, 10 3.5, 0 7" fill="#334155" />
    </marker>
  </defs>

  <text x="550" y="34" text-anchor="middle" font-size="18" font-weight="bold" fill="#0f172a">
    Pipeline de Procesamiento: Clasificación de Pistachos (Kirmizi vs Siirt)
  </text>

  <!-- Fila 1: Entrada -> Preprocesamiento -> Segmentación -> Características -->
  <rect x="30" y="65" width="220" height="125" rx="8" fill="#dbeafe" stroke="#2563eb" stroke-width="2"/>
  <text x="140" y="90" text-anchor="middle" font-size="14" font-weight="bold" fill="#1e3a8a">1. Datos de Entrada</text>
  <text x="140" y="112" text-anchor="middle" font-size="12" fill="#1e293b">Pistachio Image Dataset</text>
  <text x="140" y="130" text-anchor="middle" font-size="12" fill="#1e293b">2.148 imágenes RGB (600x600)</text>
  <text x="140" y="148" text-anchor="middle" font-size="12" fill="#1e293b">• Kirmizi: 1.232 muestras</text>
  <text x="140" y="166" text-anchor="middle" font-size="12" fill="#1e293b">• Siirt: 916 muestras</text>

  <line x1="250" y1="127" x2="295" y2="127" stroke="#334155" stroke-width="2" marker-end="url(#flecha)"/>

  <rect x="300" y="65" width="230" height="125" rx="8" fill="#dcfce7" stroke="#16a34a" stroke-width="2"/>
  <text x="415" y="90" text-anchor="middle" font-size="14" font-weight="bold" fill="#14532d">2. Preprocesamiento</text>
  <text x="415" y="112" text-anchor="middle" font-size="12" fill="#1e293b">• Redimensión a 300x300 px</text>
  <text x="415" y="130" text-anchor="middle" font-size="12" fill="#1e293b">• Conversión RGB → Gris y HSV</text>
  <text x="415" y="148" text-anchor="middle" font-size="12" fill="#1e293b">• Filtro Gaussiano (5x5)</text>
  <text x="415" y="168" text-anchor="middle" font-size="11" font-style="italic" fill="#166534">Salida: tensores (300,300,3)</text>

  <line x1="530" y1="127" x2="575" y2="127" stroke="#334155" stroke-width="2" marker-end="url(#flecha)"/>

  <rect x="580" y="65" width="230" height="125" rx="8" fill="#fef9c3" stroke="#ca8a04" stroke-width="2"/>
  <text x="695" y="90" text-anchor="middle" font-size="14" font-weight="bold" fill="#713f12">3. Segmentación</text>
  <text x="695" y="112" text-anchor="middle" font-size="12" fill="#1e293b">• Umbralización de Otsu</text>
  <text x="695" y="130" text-anchor="middle" font-size="12" fill="#1e293b">• Cierre + Apertura (5x5)</text>
  <text x="695" y="148" text-anchor="middle" font-size="12" fill="#1e293b">• Contorno de mayor área</text>
  <text x="695" y="168" text-anchor="middle" font-size="11" font-style="italic" fill="#854d0e">Salida: máscara binaria limpia</text>

  <line x1="810" y1="127" x2="855" y2="127" stroke="#334155" stroke-width="2" marker-end="url(#flecha)"/>

  <rect x="860" y="65" width="215" height="125" rx="8" fill="#fce7f3" stroke="#db2777" stroke-width="2"/>
  <text x="967" y="90" text-anchor="middle" font-size="14" font-weight="bold" fill="#831843">4. Extracción (24 vars)</text>
  <text x="967" y="112" text-anchor="middle" font-size="12" fill="#1e293b">• 9 Geométricas (área, ejes...)</text>
  <text x="967" y="130" text-anchor="middle" font-size="12" fill="#1e293b">• 12 Color (RGB y HSV en máscara)</text>
  <text x="967" y="148" text-anchor="middle" font-size="12" fill="#1e293b">• 3 Textura (gris y bordes Canny)</text>
  <text x="967" y="168" text-anchor="middle" font-size="11" font-style="italic" fill="#9d174d">Matriz NumPy: (2148 x 24)</text>

  <!-- Conector vertical hacia Fila 2 -->
  <line x1="967" y1="190" x2="967" y2="235" stroke="#334155" stroke-width="2"/>
  <line x1="967" y1="235" x2="140" y2="235" stroke="#334155" stroke-width="2"/>
  <line x1="140" y1="235" x2="140" y2="265" stroke="#334155" stroke-width="2" marker-end="url(#flecha)"/>

  <!-- Fila 2: Estandarización -> PCA -> Clasificadores -> Resultados -->
  <rect x="30" y="270" width="220" height="130" rx="8" fill="#e0e7ff" stroke="#4f46e5" stroke-width="2"/>
  <text x="140" y="295" text-anchor="middle" font-size="14" font-weight="bold" fill="#312e81">5. División y Escalado</text>
  <text x="140" y="318" text-anchor="middle" font-size="12" fill="#1e293b">• Split estratificado 80% / 20%</text>
  <text x="140" y="336" text-anchor="middle" font-size="12" fill="#1e293b">• StandardScaler (media=0, std=1)</text>
  <text x="140" y="354" text-anchor="middle" font-size="12" fill="#1e293b">• Ajuste solo en entrenamiento</text>
  <text x="140" y="376" text-anchor="middle" font-size="11" font-style="italic" fill="#3730a3">Salida: X_ent_esc, X_pru_esc</text>

  <line x1="250" y1="335" x2="295" y2="335" stroke="#334155" stroke-width="2" marker-end="url(#flecha)"/>

  <rect x="300" y="270" width="230" height="130" rx="8" fill="#ffedd5" stroke="#ea580c" stroke-width="2"/>
  <text x="415" y="295" text-anchor="middle" font-size="14" font-weight="bold" fill="#7c2d12">6. Análisis PCA</text>
  <text x="415" y="318" text-anchor="middle" font-size="12" fill="#1e293b">• Varianza explicada y acumulada</text>
  <text x="415" y="336" text-anchor="middle" font-size="12" fill="#1e293b">• Selección k (&gt;= 95% varianza)</text>
  <text x="415" y="354" text-anchor="middle" font-size="12" fill="#1e293b">• Cargas (PC1-PC3) y error MSE</text>
  <text x="415" y="376" text-anchor="middle" font-size="11" font-style="italic" fill="#9a3412">Matriz reducida: (N x k)</text>

  <line x1="530" y1="335" x2="575" y2="335" stroke="#334155" stroke-width="2" marker-end="url(#flecha)"/>

  <rect x="580" y="270" width="230" height="130" rx="8" fill="#f3e8ff" stroke="#9333ea" stroke-width="2"/>
  <text x="695" y="295" text-anchor="middle" font-size="14" font-weight="bold" fill="#581c87">7. Clasificación Comparativa</text>
  <text x="695" y="318" text-anchor="middle" font-size="12" fill="#1e293b">• KNN (k=7)</text>
  <text x="695" y="336" text-anchor="middle" font-size="12" fill="#1e293b">• Regresión Logística</text>
  <text x="695" y="354" text-anchor="middle" font-size="12" fill="#1e293b">• SVM (kernel RBF)</text>
  <text x="695" y="376" text-anchor="middle" font-size="11" font-style="italic" fill="#6b21a8">Evaluado Sin PCA vs Con PCA</text>

  <line x1="810" y1="335" x2="855" y2="335" stroke="#334155" stroke-width="2" marker-end="url(#flecha)"/>

  <rect x="860" y="270" width="215" height="130" rx="8" fill="#ccfbf1" stroke="#0d9488" stroke-width="2"/>
  <text x="967" y="295" text-anchor="middle" font-size="14" font-weight="bold" fill="#134e4a">8. Salidas y App</text>
  <text x="967" y="318" text-anchor="middle" font-size="12" fill="#1e293b">• Predicción: Kirmizi o Siirt</text>
  <text x="967" y="336" text-anchor="middle" font-size="12" fill="#1e293b">• Exactitud, F1, Matriz Confusión</text>
  <text x="967" y="354" text-anchor="middle" font-size="12" fill="#1e293b">• Tablas CSV y archivos JSON</text>
  <text x="967" y="376" text-anchor="middle" font-size="11" font-style="italic" fill="#115e59">Interfaz interactiva Streamlit</text>

  <!-- Pie informativo -->
  <rect x="30" y="430" width="1045" height="80" rx="8" fill="#ffffff" stroke="#94a3b8" stroke-width="1.5"/>
  <text x="50" y="455" font-size="13" font-weight="bold" fill="#0f172a">Flujo de Datos entre Etapas:</text>
  <text x="50" y="476" font-size="12" fill="#334155">1) Servidor UCN (ejecutar_experimentos.py): recorre las 2.148 imágenes → extrae matriz (2148, 24) con NumPy/Pandas → entrena y exporta resultados/.</text>
  <text x="50" y="496" font-size="12" fill="#334155">2) Aplicación Streamlit (app_streamlit.py): lee los archivos CSV y JSON generados → clasifica nuevas muestras en tiempo real y presenta resultados.</text>
</svg>
"""
    return svg.strip()


def generar_svg_uml():
    """Retorna un diagrama SVG autocontenido UML de módulos y componentes del software."""
    svg = """
<svg viewBox="0 0 1100 580" width="100%" xmlns="http://www.w3.org/2000/svg" style="background:#f8fafc; border:1px solid #cbd5e1; border-radius:10px; font-family: Arial, sans-serif;">
  <defs>
    <marker id="flecha_uml" markerWidth="10" markerHeight="7" refX="9" refY="3.5" orient="auto">
      <polygon points="0 0, 10 3.5, 0 7" fill="#475569" />
    </marker>
  </defs>

  <text x="550" y="32" text-anchor="middle" font-size="18" font-weight="bold" fill="#0f172a">
    Diagrama UML de Componentes y Módulos del Sistema
  </text>

  <!-- Capa Presentación: app_streamlit.py -->
  <rect x="60" y="55" width="420" height="145" rx="6" fill="#eff6ff" stroke="#1d4ed8" stroke-width="2"/>
  <rect x="60" y="55" width="420" height="32" rx="6" fill="#1d4ed8"/>
  <text x="270" y="76" text-anchor="middle" font-size="14" font-weight="bold" fill="#ffffff">«Interfaz» app_streamlit.py</text>
  <text x="75" y="106" font-size="12" fill="#1e293b">+ cargar_resultados_disco(ruta_resultados)</text>
  <text x="75" y="124" font-size="12" fill="#1e293b">+ mostrar_seccion_clasificador_interactivo(resultados)</text>
  <text x="75" y="142" font-size="12" fill="#1e293b">+ mostrar_seccion_explorador_pca(resultados)</text>
  <text x="75" y="160" font-size="12" fill="#1e293b">+ mostrar_seccion_resultados_y_discusion(resultados)</text>
  <text x="75" y="178" font-size="12" fill="#1e293b">+ mostrar_seccion_metodologia_y_uml()</text>

  <!-- Capa Ejecución UCN: ejecutar_experimentos.py -->
  <rect x="620" y="55" width="420" height="145" rx="6" fill="#ecfdf5" stroke="#047857" stroke-width="2"/>
  <rect x="620" y="55" width="420" height="32" rx="6" fill="#047857"/>
  <text x="830" y="76" text-anchor="middle" font-size="14" font-weight="bold" fill="#ffffff">«Script UCN» ejecutar_experimentos.py</text>
  <text x="635" y="106" font-size="12" fill="#1e293b">+ crear_parser()</text>
  <text x="635" y="124" font-size="12" fill="#1e293b">+ main()</text>
  <text x="635" y="146" font-size="11" fill="#065f46">Orquesta carga de 2.148 imágenes, extracción CV,</text>
  <text x="635" y="164" font-size="11" fill="#065f46">análisis PCA, comparación con/sin PCA y exportación</text>
  <text x="635" y="182" font-size="11" fill="#065f46">de archivos CSV y configuración en JSON.</text>

  <!-- Capa Diagramas: src/diagramas.py -->
  <rect x="60" y="245" width="290" height="105" rx="6" fill="#f5f3ff" stroke="#6d28d9" stroke-width="2"/>
  <rect x="60" y="245" width="290" height="30" rx="6" fill="#6d28d9"/>
  <text x="205" y="265" text-anchor="middle" font-size="13" font-weight="bold" fill="#ffffff">«Visualización» src/diagramas.py</text>
  <text x="75" y="294" font-size="12" fill="#1e293b">+ generar_svg_pipeline()</text>
  <text x="75" y="314" font-size="12" fill="#1e293b">+ generar_svg_uml()</text>

  <!-- Capa Lógica PCA: src/experimentos_pca.py -->
  <rect x="405" y="245" width="335" height="155" rx="6" fill="#fff7ed" stroke="#c2410c" stroke-width="2"/>
  <rect x="405" y="245" width="335" height="30" rx="6" fill="#c2410c"/>
  <text x="572" y="265" text-anchor="middle" font-size="13" font-weight="bold" fill="#ffffff">«Modelado y PCA» src/experimentos_pca.py</text>
  <text x="420" y="294" font-size="12" fill="#1e293b">+ construir_tabla_dataset()</text>
  <text x="420" y="312" font-size="12" fill="#1e293b">+ dividir_y_estandarizar()</text>
  <text x="420" y="330" font-size="12" fill="#1e293b">+ analizar_varianza_pca()</text>
  <text x="420" y="348" font-size="12" fill="#1e293b">+ evaluar_cantidad_componentes()</text>
  <text x="420" y="366" font-size="12" fill="#1e293b">+ comparar_con_y_sin_pca()</text>
  <text x="420" y="384" font-size="12" fill="#1e293b">+ generar_tabla_casos_prueba()</text>

  <!-- Capa Visión por Computador: src/vision_computador.py -->
  <rect x="780" y="245" width="290" height="155" rx="6" fill="#fefce8" stroke="#a16207" stroke-width="2"/>
  <rect x="780" y="245" width="290" height="30" rx="6" fill="#a16207"/>
  <text x="925" y="265" text-anchor="middle" font-size="13" font-weight="bold" fill="#ffffff">«Visión» src/vision_computador.py</text>
  <text x="795" y="294" font-size="12" fill="#1e293b">+ cargar_imagen_rgb()</text>
  <text x="795" y="312" font-size="12" fill="#1e293b">+ preprocesar_imagen()</text>
  <text x="795" y="330" font-size="12" fill="#1e293b">+ segmentar_pistacho()</text>
  <text x="795" y="348" font-size="12" fill="#1e293b">+ obtener_contorno_principal()</text>
  <text x="795" y="366" font-size="12" fill="#1e293b">+ calcular_caracteristicas_*()</text>
  <text x="795" y="384" font-size="12" fill="#1e293b">+ procesar_imagen_completo()</text>

  <!-- Capa Persistencia: src/manejo_archivos.py -->
  <rect x="330" y="445" width="440" height="115" rx="6" fill="#f1f5f9" stroke="#334155" stroke-width="2"/>
  <rect x="330" y="445" width="440" height="30" rx="6" fill="#334155"/>
  <text x="550" y="465" text-anchor="middle" font-size="13" font-weight="bold" fill="#ffffff">«Persistencia» src/manejo_archivos.py</text>
  <text x="345" y="494" font-size="12" fill="#1e293b">+ obtener_rutas_imagenes(ruta_dataset)</text>
  <text x="345" y="512" font-size="12" fill="#1e293b">+ guardar_dataframe_csv() / cargar_dataframe_csv()</text>
  <text x="345" y="530" font-size="12" fill="#1e293b">+ guardar_json() / cargar_json()</text>
  <text x="345" y="548" font-size="12" fill="#1e293b">+ asegurar_carpeta_salida(ruta_salida)</text>

  <!-- Relaciones / Dependencias -->
  <line x1="205" y1="200" x2="205" y2="240" stroke="#475569" stroke-width="1.8" stroke-dasharray="5,4" marker-end="url(#flecha_uml)"/>
  <line x1="350" y1="200" x2="830" y2="242" stroke="#475569" stroke-width="1.8" stroke-dasharray="5,4" marker-end="url(#flecha_uml)"/>
  <line x1="270" y1="200" x2="360" y2="440" stroke="#475569" stroke-width="1.8" stroke-dasharray="5,4" marker-end="url(#flecha_uml)"/>

  <line x1="740" y1="200" x2="610" y2="240" stroke="#475569" stroke-width="1.8" stroke-dasharray="5,4" marker-end="url(#flecha_uml)"/>
  <line x1="830" y1="200" x2="680" y2="440" stroke="#475569" stroke-width="1.8" stroke-dasharray="5,4" marker-end="url(#flecha_uml)"/>

  <line x1="740" y1="322" x2="775" y2="322" stroke="#475569" stroke-width="1.8" stroke-dasharray="5,4" marker-end="url(#flecha_uml)"/>
</svg>
"""
    return svg.strip()
