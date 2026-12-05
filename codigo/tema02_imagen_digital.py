# Tema 2. La imagen digital
# Procesamiento de imagenes con Python y OpenCV - IES Lomo de La Herradura
from pathlib import Path
import cv2

RUTA = Path(__file__).resolve().parent.parent / "img" / "costa.jpg"

img = cv2.imread(str(RUTA))
if img is None:
    raise SystemExit(f"No se ha podido abrir {RUTA}")

print(img.shape)   # (1932, 2576, 3): 1932 filas, 2576 columnas y 3 canales
print(img.dtype)   # uint8
print(img.size)    # 14930496 valores en total (1932 * 2576 * 3)

# Leer un pixel: primero la fila (y) y despues la columna (x)
b, g, r = img[100, 200]
print("Azul:", b, "Verde:", g, "Rojo:", r)

# Cambiar un pixel a rojo y pintar de blanco un cuadrado de 50x50
img[100, 200] = (0, 0, 255)
img[0:50, 0:50] = (255, 255, 255)

# Desbordamiento de uint8: con NumPy 250 + 10 da 4, con cv2.add se queda en 255
import numpy as np
a = np.uint8([[250]])
b10 = np.uint8([[10]])
print("NumPy:", (a + b10)[0, 0], "  cv2.add:", cv2.add(a, b10)[0, 0])   # NumPy: 4   cv2.add: 255
