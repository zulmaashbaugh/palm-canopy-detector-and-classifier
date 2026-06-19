# Palm Canopy Detector and Classifier (YOLOv8 & QGIS)

An end-to-end precision agriculture and Computer Vision workflow designed to automatically detect and classify oil palm (*Elaeis guineensis*) canopies into two distinct morphological categories: **Class 1 (Small/Medium Canopy)** and **Class 2 (Large Canopy)**. 

This system bridges the gap between Deep Learning and Geographic Information Systems (GIS), allowing users to process high-resolution satellite imagery or orthomosaics and convert raw pixel detections back into georeferenced GIS vector layers (GeoJSON).

---

## 🌟 Key Features
- **Spatial Tiling Pipeline:** Automatically segments large satellite rasters into normalized 10-meter square training tiles based on QGIS vector samples.
- **Class-Imbalance Optimization:** Uses advanced YOLOv8 loss weight tuning (`cls=2.0`) to prevent the model from ignoring minority classes (e.g., fields with fewer large palms).
- **Inverse Georeferencing:** Translates pure AI pixel coordinates ($X, Y$) back into real-world geographic coordinates (meters, UTM) natively compatible with QGIS.
- **Lightweight Production Inference:** Uses a local window-sliding detector to scan large terrains seamlessly without crashing system memory.

---

## 🌐 The Data Circle & Coordinate System (CRS)

To ensure spatial accuracy, the dataset relies on a strict **Projected Coordinate Reference System (e.g., WGS 84 / UTM Zone)** where units are explicitly measured in **meters** rather than decimal degrees. This allows the Python scripts to generate geometrically perfect 10m boundaries around each tree crown.

The data undergoes a precise coordinate and structural loop:
1. **QGIS Vectors (CRS Projected):** Features are labeled as Group `1` and `2`.
2. **YOLO Training Format:** Python shifts classes to `0` and `1` ($Class = Group - 1$).
3. **YOLO Inference Output:** The model detects pure classes `0` and `1` with custom confidence tuning.
4. **QGIS Final Render:** The local pipeline re-maps classes `0` and `1` back to `"1"` and `"2"` text attributes for seamless, clean GIS styling.

---

## 📁 Repository Architecture & Scripts

- **`prepare_yolo_dataset.py`** The preprocessing script executed on the local machine. It extracts bounding boxes from target vector rings, crops the imagery, and formats the dataset into the split `.txt` layout required by Ultralytics. 
  
- **`data.yaml`** The dataset pointer file managing training paths and human-readable class mappings:
  ```yaml
  path: /content/dataset_yolo
  train: images/train
  val: images/train
  nc: 2
  names:
    0: '1'
    1: '2'


- ** `georeferenced_detector.py`** The core production script. It loads the optimized best.pt weights, applies a flexible confidence threshold tuned for minority classes (e.g., conf=0.15), calculates the geometric affine transformation matrix from the raster metadata, and writes the output directly into an attributed GeoJSON file.

## 🛠️ Environment & Tooling Stack
GIS Environment: QGIS (Vector generation, validation, and Categorized Symbology styling).

Package Manager: Miniconda (geo_env environment utilizing the conda-forge channel for stable Apple Silicon Mac mini deployment).

Core Python Libraries: ultralytics (YOLOv8 framework), rasterio (Geospatial raster manipulation), geopandas (Vector spatial dataframes).

Training Infrastructure: Google Colab (GPU-accelerated runtime for training iterations over 100 epochs).

## 🚀 Future Roadmap & Enhancements
Fine-tune boundary conditions on transitionary tree sizes to minimize human annotation variance.

Scale training image resolution up to imgsz=1024 with lower batch sizes to extract fine-grained frond leaf textures.

Automate multi-sector administrative boundaries integration directly into the spatial prediction dataframe.