# Tema 11. Imagenes y modelos de inteligencia artificial
from pathlib import Path
import cv2
import numpy as np

RUTA = Path(__file__).resolve().parent.parent / "img" / "costa.jpg"
img = cv2.imread(str(RUTA))                     # BGR, uint8, valores 0-255
if img is None:
    raise SystemExit(f"No se ha podido abrir {RUTA}")

# 11.1 Preparacion paso a paso con NumPy
rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)      # pasamos a RGB
rgb = cv2.resize(rgb, (224, 224))               # tamano de entrada del modelo
x = rgb.astype(np.float32) / 255.0              # decimales entre 0 y 1

x_keras = np.expand_dims(x, axis=0)                     # (1, 224, 224, 3)
x_torch = np.expand_dims(x.transpose(2, 0, 1), axis=0)  # (1, 3, 224, 224)
print("Keras:", x_keras.shape, " PyTorch/ONNX:", x_torch.shape)

# 11.2 La forma rapida: blobFromImage
blob = cv2.dnn.blobFromImage(img, scalefactor=1 / 255.0, size=(224, 224),
                             mean=(0, 0, 0), swapRB=True, crop=False)
print("blob:", blob.shape)
print("Diferencia maxima con la version manual:", float(np.abs(blob - x_torch).max()))

# Recortar el centro para no deformar la imagen
alto, ancho = img.shape[:2]
lado = min(alto, ancho)
y0, x0 = (alto - lado) // 2, (ancho - lado) // 2
centro = img[y0:y0 + lado, x0:x0 + lado]
print("Recorte central cuadrado:", centro.shape)

# 11.3 Aumento de datos
variantes = [
    cv2.flip(img, 1),                                  # espejo
    cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE),          # girada 90 grados
    cv2.convertScaleAbs(img, alpha=1.2, beta=30),      # mas contraste y brillo
    cv2.GaussianBlur(img, (5, 5), 0),                  # ligeramente desenfocada
]
print("Variantes generadas:", len(variantes))
