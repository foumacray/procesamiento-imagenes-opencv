# Tema 4. Video y webcam: fotograma y bordes unidos en horizontal
import cv2

cap = cv2.VideoCapture(0)   # 0 = webcam. Para un archivo: cv2.VideoCapture("video.mp4")
if not cap.isOpened():
    raise SystemExit("No se ha podido abrir la camara")

ancho = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
alto = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS) or 30   # algunas webcams devuelven 0

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
# La imagen combinada mide el doble de ancho que la de la camara
out = cv2.VideoWriter("salida.mp4", fourcc, fps, (ancho * 2, alto))

while True:
    ok, frame = cap.read()   # ok vale False cuando no hay mas fotogramas
    if not ok:
        break

    gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    bordes = cv2.Canny(gris, 100, 200)

    # Para unir las dos imagenes tienen que tener los mismos canales
    bordes_bgr = cv2.cvtColor(bordes, cv2.COLOR_GRAY2BGR)
    combinada = cv2.hconcat([frame, bordes_bgr])

    cv2.imshow("Camara y bordes", combinada)
    out.write(combinada)

    # Salimos al pulsar la tecla q
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
out.release()
cv2.destroyAllWindows()
