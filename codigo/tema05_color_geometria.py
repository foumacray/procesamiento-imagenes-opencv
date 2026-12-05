# Tema 5. Transformaciones de color y geometricas
from pathlib import Path
import cv2
import numpy as np

RUTA = Path(__file__).resolve().parent.parent / "img" / "costa.jpg"
img = cv2.imread(str(RUTA))
if img is None:
    raise SystemExit(f"No se ha podido abrir {RUTA}")

# 5.1 Espacios de color
gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

# 5.2 Separar y unir canales
b, g, r = cv2.split(img)
sin_azul = cv2.merge([b * 0, g, r])

# 5.3 Redimensionar
peque = cv2.resize(img, (640, 480))                 # (ancho, alto): deforma la imagen
mitad = cv2.resize(img, None, fx=0.5, fy=0.5)
nuevo_ancho = 800
nuevo_alto = int(img.shape[0] * nuevo_ancho / img.shape[1])
img_800 = cv2.resize(img, (nuevo_ancho, nuevo_alto), interpolation=cv2.INTER_AREA)
print("Tamano con 800 de ancho:", img_800.shape)

# Ampliamos 8 veces un recorte de 50x50 pixeles (el avion) con tres interpolaciones
avion = img[515:565, 1895:1945]
vecino = cv2.resize(avion, None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST)
lineal = cv2.resize(avion, None, fx=8, fy=8, interpolation=cv2.INTER_LINEAR)
cubica = cv2.resize(avion, None, fx=8, fy=8, interpolation=cv2.INTER_CUBIC)

# 5.4 Recortar una region de interes (ROI): rocas y espuma
detalle = img[1350:1750, 300:1000]
detalle_copia = img[1350:1750, 300:1000].copy()

# 5.5 Voltear, rotar y desplazar
espejo = cv2.flip(img, 1)
girada = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
alto, ancho = img.shape[:2]
M = cv2.getRotationMatrix2D((ancho // 2, alto // 2), 30, 1.0)
rotada = cv2.warpAffine(img, M, (ancho, alto))
T = np.float32([[1, 0, 100], [0, 1, 50]])
desplazada = cv2.warpAffine(img, T, (ancho, alto))

for nombre, im in [("gris", gris), ("sin_azul", sin_azul), ("detalle", detalle),
                   ("espejo", espejo), ("rotada", rotada)]:
    cv2.imwrite(f"t05_{nombre}.jpg", im)
print("Imagenes guardadas")
