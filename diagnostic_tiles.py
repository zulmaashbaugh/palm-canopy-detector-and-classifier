import os
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# Rutas a tus archivos generados (ajusta el número si no tienes el tile_00000)
img_path = "./dataset_yolo/images/train/tile_00000.jpg"
txt_path = "./dataset_yolo/labels/train/tile_00000.txt"

if os.path.exists(img_path) and os.path.exists(txt_path):
    # Abrir la imagen con PIL
    img = Image.open(img_path)
    w, h = img.size
    
    # Crear la figura de Matplotlib
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(img)
    
    # Leer el archivo de texto de YOLO
    with open(txt_path, "r") as f:
        for line in f.readlines():
            partes = line.split()
            clase = int(partes[0])
            x_c, y_c, ancho, alto = [float(x) for x in partes[1:]]
            
            # Convertir coordenadas normalizadas de YOLO a píxeles de la pantalla
            ancho_px = ancho * w
            alto_px = alto * h
            x1 = (x_c - ancho / 2) * w
            y1 = (y_c - alto / 2) * h
            
            # Color: Verde para Grupo 1 (clase 0), Azul para Grupo 2 (clase 1)
            color = 'edgecolor'
            color_vivido = '#00FF00' if clase == 0 else '#0000FF'
            
            # Crear el rectángulo
            rect = patches.Rectangle(
                (x1, y1), ancho_px, alto_px, 
                linewidth=2, edgecolor=color_vivido, facecolor='none'
            )
            ax.add_patch(rect)
            
            # Añadir texto con el grupo
            ax.text(
                x1, y1 - 5, f"G:{clase + 1}", 
                color='white', bbox=dict(facecolor=color_vivido, alpha=0.7, edgecolor='none'),
                fontsize=8, weight='bold'
            )
            
    plt.title(f"Verificación Visual: {os.path.basename(img_path)}")
    plt.axis('off')
    
    # Guardar el resultado en un archivo para que lo abras
    plt.savefig("prueba_visual.jpg", bbox_inches='tight', dpi=150)
    plt.close()
    print("¡Listo! Se ha creado 'prueba_visual.jpg' en tu carpeta. Ábrela para confirmar.")
else:
    print("No se encontró el tile_00000.txt o .jpg, verifica los nombres en tu carpeta.")