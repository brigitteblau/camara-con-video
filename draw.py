import cv2
import numpy as np

class TrajectoryDrawer:
    def __init__(self, size=600, scale=50):
        """
        Inicializa el lienzo para dibujar la trayectoria.
        :param size: Tamaño del lienzo en pixeles (cuadrado).
        :param scale: Factor de escala para aumentar/disminuir el movimiento.
        """
        self.size = size
        self.scale = scale

        # Crear imagen negra para dibujar la trayectoria
        self.traj = np.zeros((size, size, 3), dtype=np.uint8)

        # Coordenadas del origen (centro de la imagen)
        self.origin_x = size // 2
        self.origin_y = size // 2

        # Última posición conocida (comenzando en el origen)
        self.last_pos = (self.origin_x, self.origin_y)

    def update(self, t):
        """
        Dibuja la nueva posición en la trayectoria.
        :param t: Vector de traslación (3x1) en coordenadas del mundo.
        """
        # Convertir coordenadas 3D a coordenadas 2D del lienzo
        draw_x = int(self.origin_x + t[0] * self.scale)  # X horizontal
        draw_y = int(self.origin_y - t[2] * self.scale)  # Z vertical (invertido para la pantalla)

        # Dibujar línea desde la última posición hasta la nueva
        cv2.line(self.traj, self.last_pos, (draw_x, draw_y), (0, 255, 0), 2)

        # Actualizar la última posición
        self.last_pos = (draw_x, draw_y)

    def show(self):
        """
        Muestra la trayectoria acumulada en una ventana.
        """
        cv2.imshow("Trayectoria", self.traj)
