import cv2
import numpy as np

# 1) Abrir la cámara (o poner un video en vez de 0)
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("No pude abrir la cámara")
    exit()

# 2) Leer un frame para saber tamaño
ret, frame = cap.read()
if not ret:
    print("No pude leer de la cámara")
    exit()

alto, ancho = frame.shape[:2]

# 3) Matriz de cámara aproximada (sin calibrar)
#    Sirve para que la función de pose funcione
focal = 0.9 * max(ancho, alto)  # valor inventado aproximado
K = np.array([
    [focal, 0, ancho / 2],
    [0, focal, alto / 2],
    [0,      0,         1]
])

# 4) Crear detector ORB
orb = cv2.ORB_create(nfeatures=1500)
matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

# Variables para guardar frame anterior
prev_gray = None
prev_kp = None
prev_des = None

while True:
    # 5) Leer frame actual
    ret, frame = cap.read()
    if not ret:
        break

    # Pasar a escala de grises
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # 6) Detectar puntos clave y descriptores
    kp, des = orb.detectAndCompute(gray, None)

    if prev_gray is not None:
        # 7) Comparar puntos entre frame anterior y actual
        matches_knn = matcher.knnMatch(prev_des, des, k=2)

        # Filtrar con ratio test de Lowe (para quitar malos matches)
        good_matches = []
        for m, n in matches_knn:
            if m.distance < 0.85 * n.distance:
                good_matches.append(m)

        # 8) Calcular movimiento de la cámara si hay suficientes puntos
        if len(good_matches) > 8:
            # Obtener coordenadas de puntos coincidentes
            pts1 = np.float32([prev_kp[m.queryIdx].pt for m in good_matches])
            pts2 = np.float32([kp[m.trainIdx].pt for m in good_matches])

            # Calcular matriz esencial y recuperar rotación y traslación
            E, _ = cv2.findEssentialMat(pts1, pts2, K, method=cv2.RANSAC, prob=0.999, threshold=1.0)
            if E is not None:
                _, R, t, _ = cv2.recoverPose(E, pts1, pts2, K)
                # Por ahora solo imprimimos el vector de traslación
                print("Movimiento estimado:", t.ravel())

        # 9) Dibujar coincidencias en pantalla
        img_matches = cv2.drawMatches(prev_gray, prev_kp, gray, kp, good_matches, None, flags=2)
        cv2.imshow("Coincidencias", img_matches)

    # Guardar datos para el siguiente ciclo
    prev_gray = gray
    prev_kp = kp
    prev_des = des

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or key == 27:
        break

cap.release()
cv2.destroyAllWindows()
k = cv.waitKey(0)