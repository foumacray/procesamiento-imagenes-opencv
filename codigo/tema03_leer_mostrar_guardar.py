# Tema 3. Leer, mostrar y guardar imagenes (ciclo basico)
from pathlib import Path
import cv2

RUTA = Path(__file__).resolve().parent.parent / "img" / "costa.jpg"

# Cargamos la imagen (en color, formato BGR)
img = cv2.imread(str(RUTA))

# imread NO da error si no encuentra el archivo: devuelve None
if img is None:
    print("Error: no se ha podido abrir", RUTA)
    raise SystemExit

# La imagen es grande (2576x1932): la reducimos a la mitad solo para verla
img = cv2.resize(img, None, fx=0.5, fy=0.5)

# Procesamos (de momento, solo pasamos a grises)
resultado = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Mostramos las dos imagenes en ventanas separadas
cv2.imshow("Original", img)
cv2.imshow("Resultado", resultado)
cv2.waitKey(0)   # esperamos a que se pulse una tecla

# Guardamos y cerramos
cv2.imwrite("costa_gris.png", resultado)
cv2.imwrite("costa_mitad.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
cv2.destroyAllWindows()
