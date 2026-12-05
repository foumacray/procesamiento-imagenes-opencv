# Tema 12 (parte B). Clasificar con un modelo preentrenado: ResNet50 (ImageNet)
# La primera ejecucion descarga los pesos del modelo (unos 100 MB).
from pathlib import Path
import cv2
import numpy as np
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input, decode_predictions

RUTA = Path(__file__).resolve().parent.parent / "img" / "costa.jpg"
img = cv2.imread(str(RUTA))
if img is None:
    raise SystemExit(f"No se ha podido abrir {RUTA}")

# Modelo completo, con la capa final que distingue las 1000 clases de ImageNet
modelo = ResNet50(weights="imagenet")


def clasificar(imagen_bgr, titulo, top=5):
    """Prepara una imagen BGR de OpenCV y muestra las clases mas probables."""
    rgb = cv2.cvtColor(imagen_bgr, cv2.COLOR_BGR2RGB)            # ResNet50 espera RGB...
    rgb = cv2.resize(rgb, (224, 224)).astype("float32")
    x = preprocess_input(np.expand_dims(rgb, axis=0))            # ...y este preprocesado propio
    pred = modelo.predict(x, verbose=0)
    print(f"\n{titulo}")
    for _, clase, prob in decode_predictions(pred, top=top)[0]:
        print(f"  {clase:<20} {prob:6.1%}")


# 1. La imagen completa
clasificar(img, "Imagen completa")

# 2. Solo el avion (recorte con margen alrededor de la deteccion del tema 10)
x, y, w, h = 1895, 534, 50, 11
margen = 60
avion = img[y - margen:y + h + margen, x - margen:x + w + margen]
clasificar(avion, "Recorte del avion")

# 3. Un trozo de rocas y espuma (tema 5)
clasificar(img[1350:1750, 300:1000], "Rocas y espuma")


# ---------- Ampliacion: aprendizaje por transferencia ----------
# Se reutiliza ResNet50 sin su capa final como extractor de caracteristicas
# y se entrena solo una capa nueva con las clases cielo, mar y roca del tema 12A.
def modelo_transferencia(num_clases=3, tam=64):
    from tensorflow import keras
    from tensorflow.keras import layers
    base = ResNet50(weights="imagenet", include_top=False, input_shape=(tam, tam, 3), pooling="avg")
    base.trainable = False                        # congelamos los pesos aprendidos con ImageNet
    entrada = keras.Input(shape=(tam, tam, 3))    # parches en RGB, valores 0-255
    x = preprocess_input(entrada)
    x = base(x, training=False)
    salida = layers.Dense(num_clases, activation="softmax")(x)
    m = keras.Model(entrada, salida)
    m.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return m
