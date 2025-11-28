"""
analizador_imagenes_termicas.py
Analizador COMPLETO de imágenes térmicas - Datos detallados
"""

import cv2
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image
import pandas as pd
import json
from datetime import datetime

# ==================== CONFIGURACIÓN ====================
SCRIPT_DIR = Path(__file__).resolve().parent
INPUT_DIR = SCRIPT_DIR / "imagenes_test"
RESULTS_DIR = SCRIPT_DIR / "resultados_analisis"
RESULTS_DIR.mkdir(exist_ok=True)

# Umbrales térmicos (personalizables)
UMBRAL_FRIO = 80
UMBRAL_CALOR = 180

def cargar_imagen_compatible(ruta_imagen):
    """Carga cualquier tipo de imagen (TIFF 32-bit, JPEG, PNG, etc.)"""
    try:
        print(f"📁 Cargando: {ruta_imagen.name}")
        
        # Intentar con OpenCV primero
        img = cv2.imread(str(ruta_imagen), cv2.IMREAD_UNCHANGED)
        
        if img is not None:
            print(f"   ✅ OpenCV - Formato: {img.shape}, Tipo: {img.dtype}")
            return img
        
        # Si OpenCV falla, usar PIL para formatos especiales
        print("   ⚠ OpenCV falló, usando PIL...")
        with Image.open(ruta_imagen) as img_pil:
            img_array = np.array(img_pil)
            print(f"   ✅ PIL - Formato: {img_array.shape}, Tipo: {img_array.dtype}")
            return img_array
            
    except Exception as e:
        print(f"   ❌ Error cargando imagen: {e}")
        return None

def convertir_a_escala_gris(img):
    """Convierte imagen a escala de grises normalizada (0-255)"""
    try:
        # Si ya es escala de grises
        if len(img.shape) == 2:
            gris = img
        else:
            # Convertir BGR a grises
            if img.shape[2] == 3:
                gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            else:
                gris = img[:,:,0]  # Tomar primer canal
        
        # Normalizar a 8-bit según el tipo de datos
        if gris.dtype == np.float32 or gris.dtype == np.float64:
            if np.max(gris) > 1.0:
                # Asumir rango 0-100 (temperaturas) o similar
                gris = np.clip(gris, 0, 100)
                gris = (gris / 100.0 * 255).astype(np.uint8)
            else:
                # Rango 0-1
                gris = (gris * 255).astype(np.uint8)
        elif gris.dtype == np.uint16:
            gris = (gris / 256).astype(np.uint8)
        elif gris.dtype != np.uint8:
            gris = cv2.normalize(gris, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        
        print(f"   🔄 Convertido a: {gris.shape}, uint8, Rango: {np.min(gris)}-{np.max(gris)}")
        return gris
        
    except Exception as e:
        print(f"   ❌ Error en conversión: {e}")
        return None

def analizar_estadisticas_completas(gris, nombre_imagen):
    """Analiza estadísticas completas de la imagen"""
    try:
        # Estadísticas básicas
        stats = {
            'nombre': nombre_imagen,
            'dimensiones': f"{gris.shape[1]}x{gris.shape[0]}",
            'pixeles_totales': gris.shape[0] * gris.shape[1],
            'minimo': int(np.min(gris)),
            'maximo': int(np.max(gris)),
            'media': float(np.mean(gris)),
            'mediana': float(np.median(gris)),
            'desviacion_estandar': float(np.std(gris)),
            'rango_dinamico': int(np.max(gris) - np.min(gris))
        }
        
        # Análisis de zonas térmicas
        mascara_frio = (gris < UMBRAL_FRIO)
        mascara_calor = (gris > UMBRAL_CALOR)
        mascara_normal = ((gris >= UMBRAL_FRIO) & (gris <= UMBRAL_CALOR))
        
        stats.update({
            'pixeles_frios': int(np.sum(mascara_frio)),
            'pixeles_calientes': int(np.sum(mascara_calor)),
            'pixeles_normales': int(np.sum(mascara_normal)),
            'porcentaje_frio': float(np.sum(mascara_frio) / stats['pixeles_totales'] * 100),
            'porcentaje_calor': float(np.sum(mascara_calor) / stats['pixeles_totales'] * 100),
            'porcentaje_normal': float(np.sum(mascara_normal) / stats['pixeles_totales'] * 100),
            'umbral_frio': UMBRAL_FRIO,
            'umbral_calor': UMBRAL_CALOR
        })
        
        # Temperaturas en zonas específicas
        if np.sum(mascara_frio) > 0:
            stats['temp_promedio_fria'] = float(np.mean(gris[mascara_frio]))
        else:
            stats['temp_promedio_fria'] = 0
            
        if np.sum(mascara_calor) > 0:
            stats['temp_promedio_caliente'] = float(np.mean(gris[mascara_calor]))
        else:
            stats['temp_promedio_caliente'] = 0
        
        # Análisis de histograma
        hist = cv2.calcHist([gris], [0], None, [256], [0, 256])
        moda = np.argmax(hist)
        stats['moda'] = int(moda)
        stats['valor_mas_comun'] = int(hist[moda][0])
        
        print(f"   📊 Estadísticas calculadas")
        return stats
        
    except Exception as e:
        print(f"   ❌ Error en análisis estadístico: {e}")
        return None

def detectar_zonas_extremas(gris):
    """Detecta y analiza zonas extremas de frío y calor"""
    try:
        resultados = {}
        
        # Zonas más frías (blobs)
        mascara_frio = (gris < UMBRAL_FRIO).astype(np.uint8)
        contornos_frio, _ = cv2.findContours(mascara_frio, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        zonas_frias = []
        for i, contorno in enumerate(contornos_frio[:5]):  # Top 5 zonas más frías
            if cv2.contourArea(contorno) > 100:  # Área mínima
                x, y, w, h = cv2.boundingRect(contorno)
                roi = gris[y:y+h, x:x+w]
                zonas_frias.append({
                    'id': i+1,
                    'area': int(cv2.contourArea(contorno)),
                    'temperatura_promedio': float(np.mean(roi)),
                    'temperatura_minima': float(np.min(roi)),
                    'ubicacion': f"({x},{y}) - ({x+w},{y+h})",
                    'dimensiones': f"{w}x{h}"
                })
        
        # Zonas más calientes (blobs)
        mascara_calor = (gris > UMBRAL_CALOR).astype(np.uint8)
        contornos_calor, _ = cv2.findContours(mascara_calor, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        zonas_calientes = []
        for i, contorno in enumerate(contornos_calor[:5]):  # Top 5 zonas más calientes
            if cv2.contourArea(contorno) > 100:  # Área mínima
                x, y, w, h = cv2.boundingRect(contorno)
                roi = gris[y:y+h, x:x+w]
                zonas_calientes.append({
                    'id': i+1,
                    'area': int(cv2.contourArea(contorno)),
                    'temperatura_promedio': float(np.mean(roi)),
                    'temperatura_maxima': float(np.max(roi)),
                    'ubicacion': f"({x},{y}) - ({x+w},{y+h})",
                    'dimensiones': f"{w}x{h}"
                })
        
        resultados['zonas_frias'] = zonas_frias
        resultados['zonas_calientes'] = zonas_calientes
        resultados['total_zonas_frias'] = len(zonas_frias)
        resultados['total_zonas_calientes'] = len(zonas_calientes)
        
        print(f"   🔍 Detectadas: {len(zonas_frias)} zonas frías, {len(zonas_calientes)} zonas calientes")
        return resultados
        
    except Exception as e:
        print(f"   ❌ Error detectando zonas extremas: {e}")
        return {}

def crear_visualizacion_completa(img_original, gris, stats, zonas, nombre_imagen):
    """Crea visualización completa del análisis"""
    try:
        fig = plt.figure(figsize=(20, 12))
        fig.suptitle(f'ANÁLISIS TÉRMICO COMPLETO: {nombre_imagen}', fontsize=16, fontweight='bold')
        
        # 1. Imagen original en grises
        ax1 = plt.subplot(2, 3, 1)
        ax1.imshow(gris, cmap='gray')
        ax1.set_title('IMAGEN ORIGINAL (Escala de Grises)', fontweight='bold')
        ax1.axis('off')
        
        # 2. Mapa de calor
        ax2 = plt.subplot(2, 3, 2)
        mapa_calor = cv2.applyColorMap(gris, cv2.COLORMAP_HOT)
        ax2.imshow(cv2.cvtColor(mapa_calor, cv2.COLOR_BGR2RGB))
        ax2.set_title('MAPA DE CALOR', fontweight='bold')
        ax2.axis('off')
        
        # 3. Detección de zonas
        ax3 = plt.subplot(2, 3, 3)
        deteccion = cv2.cvtColor(gris, cv2.COLOR_GRAY2BGR)
        
        # Marcar zonas frías en azul
        mascara_frio = (gris < UMBRAL_FRIO)
        deteccion[mascara_frio] = [255, 0, 0]
        
        # Marcar zonas calientes en rojo
        mascara_calor = (gris > UMBRAL_CALOR)
        deteccion[mascara_calor] = [0, 0, 255]
        
        # Dibujar bounding boxes de zonas extremas
        for zona in zonas.get('zonas_frias', [])[:3]:  # Top 3 zonas frías
            coords = zona['ubicacion'].split(' - ')
            x1, y1 = map(int, coords[0][1:-1].split(','))
            x2, y2 = map(int, coords[1][1:-1].split(','))
            cv2.rectangle(deteccion, (x1, y1), (x2, y2), (255, 255, 0), 2)
            cv2.putText(deteccion, f"F{zona['id']}", (x1, y1-5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        
        for zona in zonas.get('zonas_calientes', [])[:3]:  # Top 3 zonas calientes
            coords = zona['ubicacion'].split(' - ')
            x1, y1 = map(int, coords[0][1:-1].split(','))
            x2, y2 = map(int, coords[1][1:-1].split(','))
            cv2.rectangle(deteccion, (x1, y1), (x2, y2), (0, 255, 255), 2)
            cv2.putText(deteccion, f"C{zona['id']}", (x1, y1-5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        
        ax3.imshow(deteccion)
        ax3.set_title('DETECCIÓN DE ZONAS EXTREMAS\nAzul=Frío, Rojo=Caliente', fontweight='bold')
        ax3.axis('off')
        
        # 4. Histograma detallado
        ax4 = plt.subplot(2, 3, 4)
        hist = cv2.calcHist([gris], [0], None, [256], [0, 256])
        ax4.plot(hist, color='black', alpha=0.7)
        ax4.axvline(UMBRAL_FRIO, color='blue', linestyle='--', linewidth=2, label=f'Umbral Frío ({UMBRAL_FRIO})')
        ax4.axvline(UMBRAL_CALOR, color='red', linestyle='--', linewidth=2, label=f'Umbral Calor ({UMBRAL_CALOR})')
        ax4.fill_between(range(256), hist.ravel(), alpha=0.3, color='gray')
        ax4.set_title('HISTOGRAMA DE INTENSIDADES', fontweight='bold')
        ax4.set_xlabel('Intensidad (0-255)')
        ax4.set_ylabel('Frecuencia')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        # 5. Estadísticas numéricas
        ax5 = plt.subplot(2, 3, 5)
        ax5.axis('off')
        
        texto_estadisticas = [
            "📊 ESTADÍSTICAS PRINCIPALES:",
            f"Dimensiones: {stats['dimensiones']}",
            f"Píxeles totales: {stats['pixeles_totales']:,}",
            f"Temperatura mínima: {stats['minimo']}°",
            f"Temperatura máxima: {stats['maximo']}°",
            f"Temperatura promedio: {stats['media']:.1f}°",
            f"Desviación estándar: {stats['desviacion_estandar']:.1f}°",
            "",
            "🌡️ DISTRIBUCIÓN TÉRMICA:",
            f"Zonas frías (<{UMBRAL_FRIO}°): {stats['porcentaje_frio']:.1f}%",
            f"Zonas normales: {stats['porcentaje_normal']:.1f}%",
            f"Zonas calientes (>{UMBRAL_CALOR}°): {stats['porcentaje_calor']:.1f}%",
            "",
            "🔍 ZONAS EXTREMAS:",
            f"Zonas frías detectadas: {zonas.get('total_zonas_frias', 0)}",
            f"Zonas calientes detectadas: {zonas.get('total_zonas_calientes', 0)}"
        ]
        
        for i, texto in enumerate(texto_estadisticas):
            if "📊" in texto or "🌡️" in texto or "🔍" in texto:
                ax5.text(0.1, 0.95 - i*0.05, texto, transform=ax5.transAxes, 
                        fontsize=10, fontweight='bold', verticalalignment='top')
            else:
                ax5.text(0.1, 0.95 - i*0.05, texto, transform=ax5.transAxes, 
                        fontsize=9, verticalalignment='top')
        
        # 6. Distribución porcentual
        ax6 = plt.subplot(2, 3, 6)
        categorias = ['Frías', 'Normales', 'Calientes']
        porcentajes = [stats['porcentaje_frio'], stats['porcentaje_normal'], stats['porcentaje_calor']]
        colores = ['blue', 'green', 'red']
        
        bars = ax6.bar(categorias, porcentajes, color=colores, alpha=0.7)
        ax6.set_title('DISTRIBUCIÓN PORCENTUAL', fontweight='bold')
        ax6.set_ylabel('Porcentaje (%)')
        
        # Agregar valores en las barras
        for bar, porcentaje in zip(bars, porcentajes):
            height = bar.get_height()
            ax6.text(bar.get_x() + bar.get_width()/2., height + 1,
                    f'{porcentaje:.1f}%', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / f'analisis_completo_{nombre_imagen}.png', 
                   dpi=150, bbox_inches='tight', facecolor='white')
        plt.close()
        
        print(f"   💾 Visualización guardada: analisis_completo_{nombre_imagen}.png")
        return True
        
    except Exception as e:
        print(f"   ❌ Error creando visualización: {e}")
        return False

def generar_reporte_json(todos_datos):
    """Genera reporte JSON con todos los datos"""
    try:
        reporte = {
            'fecha_analisis': datetime.now().isoformat(),
            'total_imagenes_analizadas': len(todos_datos),
            'configuracion_umbrales': {
                'umbral_frio': UMBRAL_FRIO,
                'umbral_calor': UMBRAL_CALOR
            },
            'imagenes': todos_datos
        }
        
        with open(RESULTS_DIR / 'reporte_completo.json', 'w', encoding='utf-8') as f:
            json.dump(reporte, f, indent=2, ensure_ascii=False)
        
        print(f"📄 Reporte JSON guardado: reporte_completo.json")
        return True
        
    except Exception as e:
        print(f"❌ Error generando reporte JSON: {e}")
        return False

def generar_reporte_excel(todos_datos):
    """Genera reporte en Excel"""
    try:
        # Crear DataFrame principal
        df_principal = pd.DataFrame([d['estadisticas'] for d in todos_datos])
        
        # Crear DataFrames para zonas detalladas
        zonas_frias = []
        zonas_calientes = []
        
        for datos in todos_datos:
            nombre = datos['estadisticas']['nombre']
            for zona in datos['zonas_extremas'].get('zonas_frias', []):
                zona['imagen'] = nombre
                zonas_frias.append(zona)
            for zona in datos['zonas_extremas'].get('zonas_calientes', []):
                zona['imagen'] = nombre
                zonas_calientes.append(zona)
        
        # Guardar en Excel con múltiples hojas
        with pd.ExcelWriter(RESULTS_DIR / 'reporte_detallado.xlsx') as writer:
            df_principal.to_excel(writer, sheet_name='Estadisticas_Principales', index=False)
            
            if zonas_frias:
                pd.DataFrame(zonas_frias).to_excel(writer, sheet_name='Zonas_Frias', index=False)
            if zonas_calientes:
                pd.DataFrame(zonas_calientes).to_excel(writer, sheet_name='Zonas_Calientes', index=False)
        
        print(f"📊 Reporte Excel guardado: reporte_detallado.xlsx")
        return True
        
    except Exception as e:
        print(f"❌ Error generando reporte Excel: {e}")
        return False

def main():
    print("🔥 ANALIZADOR DE IMÁGENES TÉRMICAS")
    print("=" * 60)
    print(f"📁 Carpeta de entrada: {INPUT_DIR}")
    print(f"📊 Carpeta de resultados: {RESULTS_DIR}")
    print(f"🌡️  Umbral Frío: {UMBRAL_FRIO} | Umbral Calor: {UMBRAL_CALOR}")
    print("=" * 60)
    
    # Verificar carpeta de entrada
    if not INPUT_DIR.exists():
        print(f"❌ No existe la carpeta: {INPUT_DIR}")
        print("💡 Creando carpeta... Coloca tus imágenes allí.")
        INPUT_DIR.mkdir()
        return
    
    # Buscar imágenes
    extensiones = ['.tif', '.tiff', '.jpg', '.jpeg', '.png', '.bmp', '.webp']
    archivos_imagen = []
    for ext in extensiones:
        archivos_imagen.extend(INPUT_DIR.glob(f"*{ext}"))
        archivos_imagen.extend(INPUT_DIR.glob(f"*{ext.upper()}"))
    
    if not archivos_imagen:
        print("❌ No se encontraron imágenes en la carpeta de entrada")
        print("💡 Formatos soportados: TIFF, JPEG, PNG, BMP, WEBP")
        return
    
    print(f"🖼️  Imágenes encontradas: {len(archivos_imagen)}")
    
    # Procesar cada imagen
    todos_datos = []
    
    for img_path in archivos_imagen:
        print(f"\n{'='*50}")
        print(f"🔬 ANALIZANDO: {img_path.name}")
        print('='*50)
        
        try:
            # 1. Cargar imagen
            img_original = cargar_imagen_compatible(img_path)
            if img_original is None:
                continue
            
            # 2. Convertir a escala de grises
            gris = convertir_a_escala_gris(img_original)
            if gris is None:
                continue
            
            # 3. Analizar estadísticas
            stats = analizar_estadisticas_completas(gris, img_path.stem)
            if stats is None:
                continue
            
            # 4. Detectar zonas extremas
            zonas = detectar_zonas_extremas(gris)
            
            # 5. Crear visualización
            crear_visualizacion_completa(img_original, gris, stats, zonas, img_path.stem)
            
            # Guardar datos
            datos_imagen = {
                'estadisticas': stats,
                'zonas_extremas': zonas
            }
            todos_datos.append(datos_imagen)
            
            print(f"✅ Análisis completado: {img_path.name}")
            
        except Exception as e:
            print(f"❌ Error procesando {img_path.name}: {e}")
            continue
    
    # Generar reportes finales
    if todos_datos:
        print(f"\n{'='*60}")
        print("📈 GENERANDO REPORTES FINALES")
        print('='*60)
        
        generar_reporte_json(todos_datos)
        generar_reporte_excel(todos_datos)
        
        print(f"\n🎉 ANÁLISIS COMPLETADO EXITOSAMENTE!")
        print(f"📁 Resultados en: {RESULTS_DIR}")
        print(f"📊 Total imágenes analizadas: {len(todos_datos)}")
        
        # Resumen rápido
        print(f"\n📋 RESUMEN RÁPIDO:")
        temp_promedio = np.mean([d['estadisticas']['media'] for d in todos_datos])
        zonas_calientes_total = sum([d['zonas_extremas']['total_zonas_calientes'] for d in todos_datos])
        print(f"   🌡️  Temperatura promedio general: {temp_promedio:.1f}°")
        print(f"   🔥 Total zonas calientes detectadas: {zonas_calientes_total}")
        
    else:
        print("\n❌ No se pudo analizar ninguna imagen")

if __name__ == "__main__":
    main()