"""
fire_ai_simple.py
Pipeline COMPLETO que funciona SIN PyTorch - solo crea dataset YOLO
"""

import os
import sys
import shutil
import random
from pathlib import Path

# ==================== IMPORTS BÁSICOS ====================
try:
    import cv2
    import numpy as np
    from PIL import Image
    import yaml
    print("✓ Todas las dependencias básicas cargadas")
except ImportError as e:
    print(f"✗ Error: {e}")
    sys.exit(1)

# ==================== CONFIGURACIÓN ====================
SCRIPT_DIR = Path(__file__).resolve().parent

# Carpetas de entrada
INPUT_FOLDERS = ["infra", "normales", "inversas", "bosques_en_llamas", "bosques_normales"]

# Carpetas de salida
OUT_DIR = SCRIPT_DIR / "fire_ai_output"
VIS_DIR = OUT_DIR / "visualizaciones"
DATASET_DIR = OUT_DIR / "yolo_dataset"

# Clases para detección
CLASSES = ["fire", "smoke", "clouds", "vegetation", "terrain"]
CLASS_ID = {c: i for i, c in enumerate(CLASSES)}

# Extensiones de imagen válidas
VALID_EXT = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")

# ==================== FUNCIONES PRINCIPALES ====================
def crear_carpetas():
    """Crea todas las carpetas necesarias"""
    try:
        # Crear carpetas de entrada si no existen
        for carpeta in INPUT_FOLDERS:
            (SCRIPT_DIR / carpeta).mkdir(exist_ok=True)
            print(f"✓ Carpeta lista: {carpeta}")

        # Crear carpetas de salida
        for carpeta in [OUT_DIR, VIS_DIR, DATASET_DIR]:
            carpeta.mkdir(parents=True, exist_ok=True)

        # Estructura YOLO
        for split in ["train", "val", "test"]:
            (DATASET_DIR / split / "images").mkdir(parents=True, exist_ok=True)
            (DATASET_DIR / split / "labels").mkdir(parents=True, exist_ok=True)

        print("✓ Todas las carpetas creadas")
        return True
    except Exception as e:
        print(f"✗ Error creando carpetas: {e}")
        return False

def buscar_imagenes():
    """Busca imágenes en todas las carpetas de entrada"""
    imagenes = []
    for carpeta_nombre in INPUT_FOLDERS:
        carpeta_path = SCRIPT_DIR / carpeta_nombre
        if carpeta_path.exists():
            for ext in VALID_EXT:
                imagenes.extend(carpeta_path.glob(f"*{ext}"))
                imagenes.extend(carpeta_path.glob(f"*{ext.upper()}"))
    
    # Eliminar duplicados
    imagenes = list(set(imagenes))
    return imagenes

def convertir_imagen(archivo_orig, archivo_dest):
    """Convierte cualquier imagen a JPG"""
    try:
        with Image.open(archivo_orig) as img:
            if img.mode != 'RGB':
                img = img.convert('RGB')
            img.save(archivo_dest, "JPEG", quality=90)
        return True
    except Exception as e:
        print(f"  ✗ Error convirtiendo {archivo_orig.name}: {e}")
        return False

def detectar_fuego(img):
    """Detección simple de fuego basada en color rojo"""
    try:
        b, g, r = cv2.split(img)
        
        # Fuego = rojo intenso
        mascara = (
            (r > 150) & 
            (r > g + 30) & 
            (r > b + 30)
        ).astype(np.uint8) * 255
        
        # Suavizar máscara
        kernel = np.ones((5,5), np.uint8)
        mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, kernel)
        mascara = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, kernel)
        
        return mascara
    except Exception:
        return np.zeros(img.shape[:2], dtype=np.uint8)

def detectar_humo(img):
    """Detección simple de humo"""
    try:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        s = hsv[:,:,1]
        v = hsv[:,:,2]
        
        # Humo = baja saturación, media luminosidad
        mascara = (
            (s < 70) & 
            (v > 80) & 
            (v < 200)
        ).astype(np.uint8) * 255
        
        return mascara
    except Exception:
        return np.zeros(img.shape[:2], dtype=np.uint8)

def detectar_vegetacion(img):
    """Detección simple de vegetación"""
    try:
        b, g, r = cv2.split(img)
        
        # Vegetación = verde dominante
        mascara = (
            (g > r + 20) & 
            (g > b + 20)
        ).astype(np.uint8) * 255
        
        return mascara
    except Exception:
        return np.zeros(img.shape[:2], dtype=np.uint8)

def detectar_nubes(img):
    """Detección simple de nubes"""
    try:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        v = hsv[:,:,2]
        
        # Nubes = alta luminosidad
        mascara = (v > 180).astype(np.uint8) * 255
        
        kernel = np.ones((9,9), np.uint8)
        mascara = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, kernel)
        
        return mascara
    except Exception:
        return np.zeros(img.shape[:2], dtype=np.uint8)

def extraer_bboxes(mascara, area_minima=400):
    """Extrae bounding boxes de una máscara"""
    try:
        contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        
        for contorno in contornos:
            area = cv2.contourArea(contorno)
            if area >= area_minima:
                x, y, w, h = cv2.boundingRect(contorno)
                boxes.append((x, y, x + w, y + h))
        
        return boxes
    except Exception:
        return []

def escribir_anotaciones_yolo(archivo_imagen, boxes, clase_id):
    """Escribe anotaciones en formato YOLO"""
    try:
        img = cv2.imread(str(archivo_imagen))
        if img is None:
            return
            
        alto, ancho = img.shape[:2]
        archivo_txt = archivo_imagen.with_suffix('.txt')
        
        with open(archivo_txt, 'a') as f:
            for (x1, y1, x2, y2) in boxes:
                x_centro = ((x1 + x2) / 2) / ancho
                y_centro = ((y1 + y2) / 2) / alto
                ancho_norm = (x2 - x1) / ancho
                alto_norm = (y2 - y1) / alto
                
                f.write(f"{clase_id} {x_centro:.6f} {y_centro:.6f} {ancho_norm:.6f} {alto_norm:.6f}\n")
                    
    except Exception as e:
        print(f"  ✗ Error escribiendo anotaciones: {e}")

def procesar_imagen(archivo_original):
    """Procesa una imagen y genera anotaciones automáticas"""
    try:
        nombre_base = archivo_original.stem
        archivo_jpg = OUT_DIR / f"{nombre_base}.jpg"
        archivo_vis = VIS_DIR / f"{nombre_base}_vis.jpg"
        
        # Convertir a JPG si es necesario
        if not archivo_jpg.exists():
            if not convertir_imagen(archivo_original, archivo_jpg):
                return False

        # Cargar imagen
        img = cv2.imread(str(archivo_jpg))
        if img is None:
            return False

        # Crear imagen de visualización
        img_vis = img.copy()
        
        # Aplicar detectores
        boxes_fuego = extraer_bboxes(detectar_fuego(img))
        boxes_humo = extraer_bboxes(detectar_humo(img), 600)
        boxes_vegetacion = extraer_bboxes(detectar_vegetacion(img))
        boxes_nubes = extraer_bboxes(detectar_nubes(img), 800)
        
        # Colores para visualización
        colores = {
            "fire": (0, 0, 255),
            "smoke": (128, 128, 128),
            "vegetation": (0, 255, 0),
            "clouds": (255, 255, 255)
        }
        
        # Escribir anotaciones y dibujar
        if boxes_fuego:
            escribir_anotaciones_yolo(archivo_jpg, boxes_fuego, CLASS_ID["fire"])
            for x1, y1, x2, y2 in boxes_fuego:
                cv2.rectangle(img_vis, (x1, y1), (x2, y2), colores["fire"], 3)
                cv2.putText(img_vis, "FIRE", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colores["fire"], 2)
        
        if boxes_humo:
            escribir_anotaciones_yolo(archivo_jpg, boxes_humo, CLASS_ID["smoke"])
            for x1, y1, x2, y2 in boxes_humo:
                cv2.rectangle(img_vis, (x1, y1), (x2, y2), colores["smoke"], 2)
                cv2.putText(img_vis, "SMOKE", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colores["smoke"], 2)
        
        if boxes_vegetacion:
            escribir_anotaciones_yolo(archivo_jpg, boxes_vegetacion, CLASS_ID["vegetation"])
            for x1, y1, x2, y2 in boxes_vegetacion:
                cv2.rectangle(img_vis, (x1, y1), (x2, y2), colores["vegetation"], 2)
                cv2.putText(img_vis, "VEG", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colores["vegetation"], 2)
        
        if boxes_nubes:
            escribir_anotaciones_yolo(archivo_jpg, boxes_nubes, CLASS_ID["clouds"])
            for x1, y1, x2, y2 in boxes_nubes:
                cv2.rectangle(img_vis, (x1, y1), (x2, y2), colores["clouds"], 2)
                cv2.putText(img_vis, "CLOUDS", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colores["clouds"], 2)
        
        # Guardar visualización
        cv2.imwrite(str(archivo_vis), img_vis)
        return True
        
    except Exception as e:
        print(f"  ✗ Error procesando {archivo_original.name}: {e}")
        return False

def crear_dataset_yolo():
    """Crea el dataset YOLO dividido en train/val/test"""
    try:
        # Buscar todas las imágenes JPG procesadas
        imagenes_procesadas = list(OUT_DIR.glob("*.jpg"))
        
        if not imagenes_procesadas:
            print("✗ No hay imágenes procesadas")
            return False
        
        print(f"📊 Creando dataset con {len(imagenes_procesadas)} imágenes...")
        
        # Mezclar aleatoriamente
        random.shuffle(imagenes_procesadas)
        
        # Dividir 70-20-10
        total = len(imagenes_procesadas)
        train_count = int(total * 0.7)
        val_count = int(total * 0.2)
        
        splits = {
            "train": imagenes_procesadas[:train_count],
            "val": imagenes_procesadas[train_count:train_count + val_count],
            "test": imagenes_procesadas[train_count + val_count:]
        }
        
        # Copiar imágenes y etiquetas
        for split_name, imagenes in splits.items():
            print(f"  📁 {split_name}: {len(imagenes)} imágenes")
            
            for img_path in imagenes:
                # Copiar imagen
                dest_img = DATASET_DIR / split_name / "images" / img_path.name
                shutil.copy2(img_path, dest_img)
                
                # Copiar etiquetas
                label_src = img_path.with_suffix('.txt')
                label_dest = DATASET_DIR / split_name / "labels" / label_src.name
                
                if label_src.exists():
                    shutil.copy2(label_src, label_dest)
                else:
                    # Crear archivo vacío
                    open(label_dest, 'w').close()
        
        # Crear archivo dataset.yaml
        yaml_content = {
            "path": str(DATASET_DIR),
            "train": "train/images",
            "val": "val/images", 
            "test": "test/images",
            "names": CLASSES
        }
        
        with open(DATASET_DIR / "dataset.yaml", "w") as f:
            yaml.dump(yaml_content, f)
        
        print("✅ Dataset YOLO creado exitosamente")
        return True
        
    except Exception as e:
        print(f"✗ Error creando dataset: {e}")
        return False

# ==================== PROGRAMA PRINCIPAL ====================
def main():
    print("🔥 FIRE AI - GENERADOR DE DATASET YOLO")
    print("=" * 50)
    
    # 1. Preparar carpetas
    if not crear_carpetas():
        return
    
    # 2. Buscar imágenes
    print("\n📁 Buscando imágenes...")
    imagenes = buscar_imagenes()
    
    if not imagenes:
        print("✗ No se encontraron imágenes.")
        print("💡 Coloca imágenes en estas carpetas:")
        for nombre in INPUT_FOLDERS:
            print(f"   📂 {nombre}/")
        return
    
    print(f"✅ Encontradas: {len(imagenes)} imágenes")
    
    # 3. Procesar imágenes
    print("\n🔄 Procesando imágenes...")
    exitos = 0
    
    for i, img_path in enumerate(imagenes, 1):
        print(f"  [{i}/{len(imagenes)}] {img_path.name}")
        if procesar_imagen(img_path):
            exitos += 1
    
    print(f"✅ Procesadas exitosamente: {exitos}/{len(imagenes)}")
    
    # 4. Crear dataset YOLO
    if exitos > 0:
        print("\n📦 Creando dataset YOLO...")
        if crear_dataset_yolo():
            print("\n🎯 DATASET LISTO PARA ENTRENAR")
            print(f"📂 Ubicación: {DATASET_DIR}")
            print(f"📊 Imágenes: {exitos}")
            print(f"🏷️  Clases: {CLASSES}")
            print("\n💡 Para entrenar después:")
            print("   1. Arregla PyTorch: pip install torch==2.0.1 ultralytics")
            print(f"   2. Entrena: yolo train data={DATASET_DIR}/dataset.yaml model=yolov8n.pt epochs=50")
    else:
        print("✗ No se pudo procesar ninguna imagen")

if __name__ == "__main__":
    main()