import cv2
import numpy as np

class VisualOdometry:
    def __init__(self, K):
        """
        Inicializa el sistema de Odómetro Visual.
        :param K: Matriz intrínseca de la cámara (3x3).
        """
        self.K = K  # Matriz intrínseca de la cámara

        # Detector y descriptor ORB
        self.orb = cv2.ORB_create(nfeatures=1500)

        # Matcher de características (Brute Force con Hamming)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

        # Variables para almacenar el frame anterior
        self.prev_gray = None
        self.prev_kp = None
        self.prev_des = None

        # Posición y rotación acumuladas
        self.R_f = np.eye(3)           # Rotación inicial = identidad
        self.t_f = np.zeros((3, 1))    # Traslación inicial = vector cero

    def process_frame(self, frame):
        """
        Procesa un frame de video y estima el movimiento relativo.
        :param frame: Imagen BGR de la cámara.
        :return: Vector de traslación acumulada o None si no hay suficiente información.
        """
        # Convertir a escala de grises
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detectar y describir características con ORB
        kp, des = self.orb.detectAndCompute(gray, None)

        movement = None  # Resultado a devolver

        # Si hay frame anterior, buscar movimiento
        if self.prev_gray is not None:
            # Coincidencias usando KNN (k=2)
            matches_knn = self.matcher.knnMatch(self.prev_des, des, k=2)

            # Filtrado de buenas coincidencias usando ratio test (Lowe's ratio)
            good_matches = [
                m for m, n in matches_knn
                if m.distance < 0.85 * n.distance
            ]

            # Continuar solo si hay suficientes puntos buenos
            if len(good_matches) > 8:
                # Extraer coordenadas de puntos correspondientes
                pts1 = np.float32([self.prev_kp[m.queryIdx].pt for m in good_matches])
                pts2 = np.float32([kp[m.trainIdx].pt for m in good_matches])

                # Calcular matriz esencial
                E, _ = cv2.findEssentialMat(
                    pts1, pts2, self.K,
                    method=cv2.RANSAC,
                    prob=0.999,
                    threshold=1.0
                )

                if E is not None:
                    # Recuperar rotación y traslación relativas
                    _, R, t, _ = cv2.recoverPose(E, pts1, pts2, self.K)

                    # Acumular movimiento
                    self.t_f += self.R_f @ t
                    self.R_f = R @ self.R_f

                    # Guardar traslación acumulada como salida
                    movement = self.t_f.copy()

        # Actualizar variables para el próximo frame
        self.prev_gray = gray
        self.prev_kp = kp
        self.prev_des = des

        return movement
