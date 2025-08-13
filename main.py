import cv2
import numpy as np
from vo import VisualOdometry
from draw import TrajectoryDrawer

# Iniciar cámara
cap = cv2.VideoCapture(0)
ret, frame = cap.read()
if not ret:
    print("No se pudo iniciar la cámara")
    exit()

alto, ancho = frame.shape[:2]
focal = 0.9 * max(ancho, alto)
K = np.array([[focal, 0, ancho/2], [0, focal, alto/2], [0, 0, 1]])

# Inicializar módulos
vo = VisualOdometry(K)
drawer = TrajectoryDrawer()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    t = vo.process_frame(frame)
    if t is not None:
        drawer.update(t)

    drawer.show()
    cv2.imshow("Video", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or key == 27:
        break

cap.release()
cv2.destroyAllWindows()
