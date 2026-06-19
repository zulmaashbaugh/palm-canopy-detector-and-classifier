import os
import math
import rasterio
from rasterio.windows import Window
import geopandas as gpd
from shapely.geometry import box
from tqdm import tqdm

# =====================================================================
# 1. CONFIGURACIÓN DE RUTAS Y PARÁMETROS
# =====================================================================
RUTA_TIF_GIGANTE = "/Users/reidzul/Documents/fundo/portafolio_qfield/Yolo_IA/satelital_yolo.tif"
RUTA_CUADRADOS_QGIS = "/Users/reidzul/Documents/fundo/portafolio_qfield/Yolo_IA/tiles_yolo.geojson"
DIRECTORIO_SALIDA = "./dataset_yolo"

TAMANO_TILE = 640       # Tamaño del trozo en píxeles (ancho y alto)
SOLAPE = 128            # Píxeles de solapamiento entre trozos (overlap)

# Crear estructura de carpetas estándar para YOLOv8
for carpeta in ['images/train', 'labels/train']:
    os.makedirs(os.path.join(DIRECTORIO_SALIDA, carpeta), exist_ok=True)

# =====================================================================
# 2. CARGA DE DATOS VECTORIALES
# =====================================================================
print("Cargando cuadrados de QGIS...")
gdf_cuadrados = gpd.read_file(RUTA_CUADRADOS_QGIS)

# =====================================================================
# 3. PROCESAMIENTO DEL RÁSTER Y GENERACIÓN DE TILES
# =====================================================================
print("Abriendo imagen satelital ráster...")
with rasterio.open(RUTA_TIF_GIGANTE) as src:
    ancho_total = src.width
    alto_total = src.height
    transform_global = src.transform
    crs_global = src.crs

    # Asegurar que los vectores y el ráster estén en el mismo sistema de coordenadas
    if gdf_cuadrados.crs != crs_global:
        print(f"Reproyectando vectores de {gdf_cuadrados.crs} a {crs_global}...")
        gdf_cuadrados = gdf_cuadrados.to_crs(crs_global)

    # Calcular pasos del desplazamiento de la ventana
    paso = TAMANO_TILE - SOLAPE
    num_columnas = math.ceil((ancho_total - SOLAPE) / paso)
    num_filas = math.ceil((alto_total - SOLAPE) / paso)
    
    total_tiles = num_columnas * num_filas
    print(f"Se generarán aproximadamente {total_tiles} trozos (tiles).")

    tile_id = 0
    # Comenzar el barrido de ventana deslizante
    for fila in tqdm(range(num_filas), desc="Procesando filas"):
        for col in range(num_columnas):
            
            # Calcular coordenadas en píxeles de la ventana actual
            x_min = col * paso
            y_min = fila * paso
            
            # Ajustar los bordes exteriores de la imagen
            x_max = min(x_min + TAMANO_TILE, ancho_total)
            y_max = min(y_min + TAMANO_TILE, alto_total)
            
            ancho_real_tile = x_max - x_min
            alto_real_tile = y_max - y_min
            
            if ancho_real_tile < 100 or alto_real_tile < 100:
                continue # Ignorar trozos residuales extremadamente pequeños en los bordes

            # Definir la ventana de lectura de Rasterio
            ventana = Window(x_min, y_min, ancho_real_tile, alto_real_tile)
            
            # Obtener las coordenadas geoespaciales extremas de este trozo
            bounds_tile = rasterio.windows.bounds(ventana, transform_global)
            geom_tile_caja = box(*bounds_tile)

            # Filtrar los cuadrados de QGIS que intersectan con este trozo
            cuadrados_en_tile = gdf_cuadrados[gdf_cuadrados.intersects(geom_tile_caja)]

            # SI NO HAY PALMAS EN ESTE TROZO, LO IGNORAMOS (Ahorra espacio en el dataset)
            if cuadrados_en_tile.empty:
                continue

            # Nombres de los archivos de salida para este trozo específico
            nombre_base = f"tile_{tile_id:05d}"
            ruta_imagen_salida = os.path.join(DIRECTORIO_SALIDA, "images/train", f"{nombre_base}.jpg")
            ruta_txt_salida = os.path.join(DIRECTORIO_SALIDA, "labels/train", f"{nombre_base}.txt")

            # ---------------------------------------------------------
            # GUARDAR LA IMAGEN DEL TROZO (Convertir .tif local a .jpg)
            # ---------------------------------------------------------
            # Leemos las primeras 3 bandas (RGB) asumidas de tu satélite
            datos_tile = src.read([1, 2,4], window=ventana)
            
            # Crear un perfil de salida ráster JPEG simple
            perfil_salida = {
                'driver': 'JPEG',
                'count': 3,
                'dtype': 'uint8',
                'width': ancho_real_tile,
                'height': alto_real_tile
            }
            
            with rasterio.open(ruta_imagen_salida, 'w', **perfil_salida) as dst_tile:
                dst_tile.write(datos_tile)

            # ---------------------------------------------------------
            # GENERAR EL ARCHIVO DE ANOTACIÓN YOLO (.txt)
            # ---------------------------------------------------------
            transform_local = rasterio.windows.transform(ventana, transform_global)
            
            lineas_anotacion = []
            for _, fila_vector in cuadrados_en_tile.iterrows():
                # Obtener los límites geográficos del cuadrado mapeado en QGIS
                v_xmin, v_ymin, v_xmax, v_ymax = fila_vector.geometry.bounds
                
                # Convertir coordenadas geográficas reales a píxeles locales del trozo
                px_xmin, px_ymax = ~transform_local * (v_xmin, v_ymin)
                px_xmax, px_ymin = ~transform_local * (v_xmax, v_ymax)
                
                # Calcular centro, ancho y alto en píxeles dentro del trozo
                ancho_px = px_xmax - px_xmin
                alto_px = px_ymax - px_ymin
                x_centro_px = px_xmin + (ancho_px / 2.0)
                y_centro_px = px_ymin + (alto_px / 2.0)
                
                # NORMALIZAR coordenadas (YOLO las pide estrictamente entre 0.0 y 1.0)
                x_centro_norm = x_centro_px / ancho_real_tile
                y_centro_norm = y_centro_px / alto_real_tile
                ancho_norm = ancho_px / ancho_real_tile
                alto_norm = alto_px / alto_real_tile
                
                # Leer el campo de clase (mapear Grupo 1 -> clase 0, Grupo 2 -> clase 1)
                clase_yolo = int(fila_vector['grupo_general']) - 1 
                
                # Controlar que los valores normalizados no se salgan del límite por decimales
                x_centro_norm = max(0.0, min(1.0, x_centro_norm))
                y_centro_norm = max(0.0, min(1.0, y_centro_norm))
                ancho_norm = max(0.0, min(1.0, ancho_norm))
                alto_norm = max(0.0, min(1.0, alto_norm))

                lineas_anotacion.append(f"{clase_yolo} {x_centro_norm:.6f} {y_centro_norm:.6f} {ancho_norm:.6f} {alto_norm:.6f}")

            # Escribir el archivo .txt de etiquetas YOLO
            with open(ruta_txt_salida, 'w') as f_txt:
                f_txt.write("\n".join(lineas_anotacion))

            tile_id += 1

print(f"\n¡Listo! Tu dataset YOLO ha sido creado exitosamente en: '{DIRECTORIO_SALIDA}'")
print(f"Se procesaron un total de {tile_id} trozos que contenían palmas.")