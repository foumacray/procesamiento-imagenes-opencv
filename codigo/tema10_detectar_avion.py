# Tema 10. Ejemplo completo: detectar el avion en el cielo
from pathlib import Path
import cv2
import numpy as np

RUTA = Path(__file__).resolve().parent.parent / "img" / "costa.jpg"

# ---------- 1. Adquisicion ----------
img = cv2.imread(str(RUTA))
if img is None:
    raise SystemExit(f"No se encuentra la imagen {RUTA}")

# ---------- 2. Preprocesamiento ----------
gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
LIMITE_CIELO = 900                      # por debajo empiezan los aerogeneradores
cielo = gris[0:LIMITE_CIELO, :]         # region de interes: solo el cielo
suave = cv2.GaussianBlur(cielo, (5, 5), 0)

# ---------- 3. Segmentacion ----------
# El cielo es un degradado: un umbral fijo no sirve. Estimamos el fondo con
# un filtro de mediana muy grande (borra los objetos pequenos) y restamos.
fondo = cv2.medianBlur(cielo, 51)
diferencia = cv2.subtract(fondo, suave)          # lo que es mas oscuro que el fondo
UMBRAL = 25
_, mascara = cv2.threshold(diferencia, UMBRAL, 255, cv2.THRESH_BINARY)

# ---------- 4. Limpieza de la mascara ----------
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
mascara = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, kernel)   # une las piezas del avion

# ---------- 5. Extraccion de caracteristicas ----------
contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
AREA_MINIMA = 30
objetos = [c for c in contornos if cv2.contourArea(c) > AREA_MINIMA]
print("Contornos encontrados:", len(contornos))
print("Objetos detectados en el cielo:", len(objetos))

# ---------- 6. Analisis y presentacion ----------
salida = img.copy()
for c in objetos:
    x, y, w, h = cv2.boundingRect(c)
    print(f"Objeto en x={x}, y={y}, tamano {w}x{h} px, area {cv2.contourArea(c):.0f} px")
    margen = 30
    cv2.rectangle(salida, (x - margen, y - margen), (x + w + margen, y + h + margen), (0, 0, 255), 4)
    cv2.putText(salida, "Avion", (x - margen, y - margen - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)

cv2.imwrite("t10_resultado.jpg", salida)
cv2.imwrite("t10_mascara.png", mascara)
cv2.imshow("Resultado", cv2.resize(salida, None, fx=0.4, fy=0.4))
cv2.waitKey(0)
cv2.destroyAllWindows()
