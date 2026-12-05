# Tema 7. Umbralizacion y segmentacion
from pathlib import Path
import cv2
import numpy as np

RUTA = Path(__file__).resolve().parent.parent / "img" / "costa.jpg"
img = cv2.imread(str(RUTA))
if img is None:
    raise SystemExit(f"No se ha podido abrir {RUTA}")

gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# 7.1 Umbral simple
ret, binaria = cv2.threshold(gris, 127, 255, cv2.THRESH_BINARY)
ret, binaria_inv = cv2.threshold(gris, 127, 255, cv2.THRESH_BINARY_INV)

# 7.2 Umbral automatico de Otsu
suave = cv2.GaussianBlur(gris, (5, 5), 0)
ret, otsu = cv2.threshold(suave, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
print("Umbral calculado por Otsu:", ret)

# 7.3 Umbral adaptativo
adaptativa = cv2.adaptiveThreshold(gris, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, 11, 2)

# 7.4 Segmentacion por color: la franja anaranjada del cielo
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
naranja_bajo = np.array([5, 40, 150])
naranja_alto = np.array([25, 255, 255])
mascara_naranja = cv2.inRange(hsv, naranja_bajo, naranja_alto)
solo_naranja = cv2.bitwise_and(img, img, mask=mascara_naranja)

# Las rocas oscuras: cualquier tono, cualquier saturacion, brillo muy bajo
mascara_rocas = cv2.inRange(hsv, np.array([0, 0, 0]), np.array([179, 255, 60]))

print("Porcentaje de pixeles naranjas:", round(100 * np.count_nonzero(mascara_naranja) / mascara_naranja.size, 1))
print("Porcentaje de pixeles de roca:", round(100 * np.count_nonzero(mascara_rocas) / mascara_rocas.size, 1))

for nombre, im in [("otsu", otsu), ("adaptativa", adaptativa),
                   ("naranja", mascara_naranja), ("rocas", mascara_rocas)]:
    cv2.imwrite(f"t07_{nombre}.png", im)
