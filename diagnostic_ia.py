import rasterio
import numpy as np
from ultralytics import YOLO

# 1. Ver qué clases tiene el modelo guardadas en su memoria
model = YOLO('best.pt')
print("--- 📦 DATOS DEL MODELO ---")
print("Clases registradas en tu modelo 'best.pt':", model.names)

# 2. Ver qué números de clase está escupiendo la IA en un bloque real
ruta_imagen = "/Users/reidzul/Documents/fundo/portafolio_qfield/Yolo_IA/satelital_yolo.tif"

with rasterio.open(ruta_imagen) as src:
    # Leemos un bloque central donde sepamos que hay palmas grandes
    img_data = src.read([1, 2, 3], window=rasterio.windows.Window(0, 0, 1000, 1000))
    img_rgb = np.moveaxis(img_data, 0, -1).astype(np.float32)
    
    # Normalizar rápido
    min_val, max_val = img_rgb.min(), img_rgb.max()
    if max_val - min_val > 0:
        img_rgb = ((img_rgb - min_val) / (max_val - min_val) * 255).astype(np.uint8)
    
    resultados = model.predict(source=img_rgb, conf=0.20, imgsz=640, verbose=False)
    
    clases_detectadas = []
    for r in resultados:
        for box in r.boxes:
            clases_detectadas.append(int(box.cls[0].item()))
            
    print("\n--- 🎯 RESULTADOS DE LA PREDICCIÓN ---")
    print(f"Números de clase puros detectados en este bloque: {set(clases_detectadas)}")
    print(f"Lista de las primeras 20 clases detectadas: {clases_detectadas[:20]}")