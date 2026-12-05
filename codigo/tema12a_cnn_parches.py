# Tema 12 (parte A). Clasificar trozos de la imagen con una red convolucional propia
# Clases: cielo, mar y roca. Los datos etiquetados salen de la propia foto.
from pathlib import Path
import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

RUTA = Path(__file__).resolve().parent.parent / "img" / "costa.jpg"
img = cv2.imread(str(RUTA))
if img is None:
    raise SystemExit(f"No se ha podido abrir {RUTA}")
rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

np.random.seed(42)
tf.random.set_seed(42)

# ---------- 1. Datos etiquetados ----------
# Zonas de la foto en las que sabemos con seguridad que hay cielo, mar o roca
# Cada zona: (y_inicio, y_fin, x_inicio, x_fin)
CLASES = ["cielo", "mar", "roca"]
ZONAS = {
    "cielo": [(0, 900, 0, 2576)],
    "mar":   [(1200, 1290, 0, 2576), (1300, 1550, 0, 700)],
    "roca":  [(1450, 1620, 900, 1450), (1650, 1780, 1500, 2300)],
}
TAM = 64          # cada trozo (parche) mide 64x64 pixeles
PASO = 32         # distancia entre parches consecutivos
MAX_POR_CLASE = 300

X, y = [], []
for indice, clase in enumerate(CLASES):
    parches = []
    for (y0, y1, x0, x1) in ZONAS[clase]:
        for fy in range(y0, y1 - TAM + 1, PASO):
            for fx in range(x0, x1 - TAM + 1, PASO):
                parches.append(rgb[fy:fy + TAM, fx:fx + TAM])
    np.random.shuffle(parches)
    parches = parches[:MAX_POR_CLASE]          # como maximo 300 ejemplos por clase
    X.extend(parches)
    y.extend([indice] * len(parches))
    print(f"{clase}: {len(parches)} parches")

X = np.array(X, dtype=np.float32)
y = np.array(y)

# ---------- 2. Entrenamiento, validacion y prueba (70 / 15 / 15) ----------
orden = np.random.permutation(len(X))
X, y = X[orden], y[orden]
n = len(X)
n_ent, n_val = int(0.70 * n), int(0.15 * n)
X_ent, y_ent = X[:n_ent], y[:n_ent]
X_val, y_val = X[n_ent:n_ent + n_val], y[n_ent:n_ent + n_val]
X_test, y_test = X[n_ent + n_val:], y[n_ent + n_val:]
print("Entrenamiento:", len(X_ent), " Validacion:", len(X_val), " Prueba:", len(X_test))

# ---------- 3. Definicion del modelo ----------
modelo = keras.Sequential([
    keras.Input(shape=(TAM, TAM, 3)),
    layers.Rescaling(1.0 / 255),                       # normalizacion 0-1
    layers.Conv2D(16, 3, activation="relu"),           # 16 filtros de 3x3
    layers.MaxPooling2D(),
    layers.Conv2D(32, 3, activation="relu"),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dense(32, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(len(CLASES), activation="softmax"),   # una salida por clase
])
modelo.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
modelo.summary()

# ---------- 4. Entrenamiento ----------
historial = modelo.fit(X_ent, y_ent, validation_data=(X_val, y_val), epochs=10, batch_size=32, verbose=2)

# ---------- 5. Evaluacion con los datos de prueba ----------
perdida, exactitud = modelo.evaluate(X_test, y_test, verbose=0)
print(f"Exactitud con los datos de prueba: {exactitud:.3f}")

pred = np.argmax(modelo.predict(X_test, verbose=0), axis=1)
matriz = np.zeros((len(CLASES), len(CLASES)), dtype=int)
for real, predicha in zip(y_test, pred):
    matriz[real, predicha] += 1
print("Matriz de confusion (filas = clase real, columnas = clase predicha):")
print("        " + "  ".join(f"{c:>6}" for c in CLASES))
for i, c in enumerate(CLASES):
    print(f"{c:>6}  " + "  ".join(f"{v:>6}" for v in matriz[i]))

# ---------- 6. Prediccion sobre toda la imagen ----------
COLORES = {0: (0, 215, 255), 1: (255, 120, 0), 2: (0, 0, 220)}   # BGR: cielo amarillo, mar azul, roca rojo
mapa = img.copy()
capa = img.copy()
for fy in range(0, img.shape[0] - TAM + 1, TAM):
    fila = np.array([rgb[fy:fy + TAM, fx:fx + TAM] for fx in range(0, img.shape[1] - TAM + 1, TAM)], dtype=np.float32)
    clases_fila = np.argmax(modelo.predict(fila, verbose=0), axis=1)
    for j, c in enumerate(clases_fila):
        fx = j * TAM
        cv2.rectangle(capa, (fx, fy), (fx + TAM, fy + TAM), COLORES[int(c)], -1)
mapa = cv2.addWeighted(img, 0.5, capa, 0.5, 0)
cv2.imwrite("t12_mapa_clases.jpg", mapa)

modelo.save("modelo_parches.keras")
print("Modelo guardado en modelo_parches.keras")
