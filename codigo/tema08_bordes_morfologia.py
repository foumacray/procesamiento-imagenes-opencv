# Tema 8. Bordes y operaciones morfologicas
from pathlib import Path
import cv2
import numpy as np

RUTA = Path(__file__).resolve().parent.parent / "img" / "costa.jpg"
img = cv2.imread(str(RUTA))
if img is None:
    raise SystemExit(f"No se ha podido abrir {RUTA}")

img = cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# 8.1 Canny
suave = cv2.GaussianBlur(gris, (5, 5), 0)
bordes = cv2.Canny(suave, 50, 150)

# 8.2 Sobel y Laplaciano
sobel_x = cv2.Sobel(gris, cv2.CV_64F, 1, 0, ksize=3)   # bordes verticales
sobel_y = cv2.Sobel(gris, cv2.CV_64F, 0, 1, ksize=3)   # bordes horizontales
magnitud = np.uint8(np.clip(cv2.magnitude(sobel_x, sobel_y), 0, 255))
laplaciano = cv2.convertScaleAbs(cv2.Laplacian(gris, cv2.CV_64F))

# 8.3 Morfologia sobre la mascara de las rocas (tema 7)
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
mascara = cv2.inRange(hsv, np.array([0, 0, 0]), np.array([179, 255, 60]))

kernel = np.ones((5, 5), np.uint8)
erosion = cv2.erode(mascara, kernel, iterations=1)
dilatacion = cv2.dilate(mascara, kernel, iterations=1)
apertura = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, kernel)
cierre = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, kernel)
gradiente = cv2.morphologyEx(mascara, cv2.MORPH_GRADIENT, kernel)

for nombre, im in [("canny", bordes), ("sobel_x", cv2.convertScaleAbs(sobel_x)),
                   ("sobel_y", cv2.convertScaleAbs(sobel_y)), ("apertura", apertura), ("cierre", cierre)]:
    cv2.imwrite(f"t08_{nombre}.png", im)
print("Imagenes guardadas")
