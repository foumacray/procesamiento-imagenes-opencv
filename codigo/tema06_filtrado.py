# Tema 6. Filtrado y mejora de la imagen
from pathlib import Path
import cv2
import numpy as np

RUTA = Path(__file__).resolve().parent.parent / "img" / "costa.jpg"
img = cv2.imread(str(RUTA))
if img is None:
    raise SystemExit(f"No se ha podido abrir {RUTA}")

detalle = img[1350:1750, 300:1000]   # rocas y espuma (tema 5)

# 6.2 Filtros de suavizado
media = cv2.blur(detalle, (15, 15))
gaussiano = cv2.GaussianBlur(detalle, (15, 15), 0)
mediana = cv2.medianBlur(detalle, 15)
bilateral = cv2.bilateralFilter(detalle, 15, 75, 75)

# 6.3 Enfocar con un kernel propio
kernel_enfoque = np.array([[0, -1, 0],
                           [-1, 5, -1],
                           [0, -1, 0]])
enfocada = cv2.filter2D(detalle, -1, kernel_enfoque)

# 6.4 Mejorar el contraste (solo con imagenes de un canal)
gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
ecualizada = cv2.equalizeHist(gris)
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
mejorada = clahe.apply(gris)

# CLAHE en color: se aplica solo al canal de luminosidad (L) del espacio LAB
lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
l, a, b = cv2.split(lab)
color_mejorada = cv2.cvtColor(cv2.merge([clahe.apply(l), a, b]), cv2.COLOR_LAB2BGR)

for nombre, im in [("gaussiano", gaussiano), ("bilateral", bilateral), ("enfocada", enfocada),
                   ("ecualizada", ecualizada), ("clahe", mejorada), ("clahe_color", color_mejorada)]:
    cv2.imwrite(f"t06_{nombre}.jpg", im)
print("Imagenes guardadas")
