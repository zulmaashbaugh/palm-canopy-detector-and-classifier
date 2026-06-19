import json
import rasterio
from rasterio.windows import Window
import numpy as np
from ultralytics import YOLO

# 1. Cargar tu modelo entrenado de YOLOv8
model = YOLO('best.pt')

# 2. Ruta de tu imagen satelital georreferenciada
ruta_imagen = "/Users/reidzul/Documents/fundo/portafolio_qfield/Yolo_IA/satelital_yolo.tif"

# Tamaño del cuadro que espera la IA
TAMAÑO_CUADRO = 640  

with rasterio.open(ruta_imagen) as src:
    transform_global = src.transform
    crs_imagen = src.crs.to_string() if src.crs else "EPSG:32718"
    
    ancho_total = src.width
    alto_total = src.height
    
    print(f"🌍 Imagen cargada: {ancho_total}x{alto_total} píxeles.")
    print(f"📐 Proyección: {crs_imagen}")
    print(f"✂️ Procesando bloques... Ajustado a confianza baja para buscar Clase 1.")

    geojson = {
        "type": "FeatureCollection",
        "crs": {
            "type": "name",
            "properties": {"name": crs_imagen}
        },
        "features": []
    }

    conteo_clase_0 = 0
    conteo_clase_1 = 0

    # Recorrer la imagen en una cuadrícula
    for y in range(0, alto_total, TAMAÑO_CUADRO):
        for x in range(0, ancho_total, TAMAÑO_CUADRO):
            
            ancho_bloque = min(TAMAÑO_CUADRO, ancho_total - x)
            alto_bloque = min(TAMAÑO_CUADRO, alto_total - y)
            
            ventana = Window(x, y, ancho_bloque, alto_bloque)
            img_data = src.read([1, 2, 3], window=ventana)
            
            if img_data.max() == 0:
                continue
                
            img_rgb = np.moveaxis(img_data, 0, -1).astype(np.float32)

            # Normalizar bloque
            min_val, max_val = img_rgb.min(), img_rgb.max()
            if max_val - min_val > 0:
                img_rgb = ((img_rgb - min_val) / (max_val - min_val) * 255).astype(np.uint8)
            else:
                img_rgb = img_rgb.astype(np.uint8)

            if ancho_bloque < TAMAÑO_CUADRO or alto_bloque < TAMAÑO_CUADRO:
                img_pad = np.zeros((TAMAÑO_CUADRO, TAMAÑO_CUADRO, 3), dtype=np.uint8)
                img_pad[:alto_bloque, :ancho_bloque, :] = img_rgb
                img_rgb = img_pad

            # TRUCO: Bajamos la confianza a 0.15 para capturar detecciones débiles de la Clase 1
            resultados = model.predict(source=img_rgb, conf=0.15, imgsz=TAMAÑO_CUADRO, verbose=False)

            for result in resultados:
                boxes = result.boxes
                for box in boxes:
                    x_pixel_bloque, y_pixel_bloque, _, _ = box.xywh[0].tolist()
                    
                    if x_pixel_bloque >= ancho_bloque or y_pixel_bloque >= alto_bloque:
                        continue
                        
                    clase = int(box.cls[0].item())  # 0 o 1 puro de la IA
                    # Mapeo idéntico al YAML corto para QGIS:
                    if clase == 0:
                        nombre_clase = "1" 
                        codigo_num = 1
                    else:
                        nombre_clase = "2" 
                        codigo_num = 2

                    confianza = float(box.conf[0].item())

                    x_pixel_global = x + x_pixel_bloque
                    y_pixel_global = y + y_pixel_bloque
                    x_mapa, y_mapa = transform_global * (x_pixel_global, y_pixel_global)

                    # Mapeo directo y transparente usando los nombres reales de tu modelo
                    if clase == 0:
                        nombre_clase = "Copa_Pequena_Mediana"
                        codigo_num = 1
                        conteo_clase_0 += 1
                    else:
                        nombre_clase = "Copa_Grande"
                        codigo_num = 2
                        conteo_clase_1 += 1

                    feature = {
                        "type": "Feature",
                        "geometry": {
                            "type": "Point",
                            "coordinates": [x_mapa, y_mapa]
                        },
                        "properties": {
                            "Clase_IA": nombre_clase,
                            "Codigo_Num": codigo_num,
                            "Confianza": round(confianza, 2)
                        }
                    }
                    geojson["features"].append(feature)

# 6. Guardar archivo
nombre_salida = 'palmas_detectadas_georreferenciadas.geojson'
with open(nombre_salida, 'w') as f:
    json.dump(geojson, f)

print(f"\n📊 --- RESUMEN DE INVENTARIO REAL ---")
print(f"🌴 Palmas Pequeñas/Medianas (Clase 0): {conteo_clase_0}")
print(f"🌳 Palmas Grandes (Clase 1): {conteo_clase_1}")
print(f"Total indexado: {len(geojson['features'])} palmas.")