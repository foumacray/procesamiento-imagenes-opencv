# Tema 9. Contornos y dibujo sobre la imagen
from pathlib import Path
import cv2
import numpy as np

RUTA = Path(__file__).resolve().parent.parent / "img" / "costa.jpg"
img = cv2.imread(str(RUTA))
if img is None:
    raise SystemExit(f"No se ha podido abrir {RUTA}")

img = cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
mascara = cv2.inRange(hsv, np.array([0, 0, 0]), np.array([179, 255, 60]))   # rocas

# 9.1 Buscar contornos
contornos, jerarquia = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
print("Contornos encontrados:", len(contornos))

# Nos quedamos con los grandes
grandes = [c for c in contornos if cv2.contourArea(c) > 500]
print("Contornos con area mayor de 500:", len(grandes))

# 9.2 Medir los contornos
for c in grandes:
    area = cv2.contourArea(c)
    perimetro = cv2.arcLength(c, True)
    x, y, w, h = cv2.boundingRect(c)
    (cx, cy), radio = cv2.minEnclosingCircle(c)
    M = cv2.moments(c)
    if M["m00"] != 0:
        centro = (int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"]))
    aprox = cv2.approxPolyDP(c, 0.02 * perimetro, True)
    print(f"Area: {area:8.0f}   Rectangulo: {x:4d} {y:4d} {w:4d} {h:4d}   Vertices: {len(aprox)}")

# 9.3 Dibujar sobre una copia
salida = img.copy()
cv2.drawContours(salida, grandes, -1, (0, 255, 0), 2)
mayor = max(grandes, key=cv2.contourArea)
x, y, w, h = cv2.boundingRect(mayor)
(cx, cy), radio = cv2.minEnclosingCircle(mayor)
cv2.rectangle(salida, (x, y), (x + w, y + h), (255, 0, 0), 2)
cv2.circle(salida, (int(cx), int(cy)), 6, (0, 0, 255), -1)
cv2.line(salida, (0, 475), (img.shape[1], 475), (0, 255, 255), 2)
cv2.putText(salida, "Roca mayor", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
cv2.imwrite("t09_dibujo.jpg", salida)
