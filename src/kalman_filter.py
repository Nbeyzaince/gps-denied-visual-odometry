import cv2
import numpy as np


class TrajectoryKalmanFilter:
    """Visual Odometry'den gelen gürültülü (X, Z) konum ölçümlerini

    hız modeliyle birleştirerek pürüzsüzleştiren 4-Durumlu Kalman Filtresi.
    Durum Vektörü: [x, z, vx, vz]
    """

    def __init__(self, process_noise=1e-2, measurement_noise=1e-1):
        self.kf = cv2.KalmanFilter(4, 2)

        # Geçiş Matrisi (F): x_yeni = x + vx, z_yeni = z + vz
        self.kf.transitionMatrix = np.array(
            [
                [1, 0, 1, 0],
                [0, 1, 0, 1],
                [0, 0, 1, 0],
                [0, 0, 0, 1],
            ],
            dtype=np.float32,
        )

        # Ölçüm Matrisi (H): Sadece (x, z) konumlarını gözlemliyoruz
        self.kf.measurementMatrix = np.array(
            [
                [1, 0, 0, 0],
                [0, 1, 0, 0],
            ],
            dtype=np.float32,
        )

        self.kf.processNoiseCov = np.eye(4, dtype=np.float32) * process_noise
        self.kf.measurementNoiseCov = (
            np.eye(2, dtype=np.float32) * measurement_noise
        )
        self.kf.errorCovPost = np.eye(4, dtype=np.float32)

        self.initialized = False
        self.filtered_trajectory = [(0.0, 0.0)]

    def update(self, raw_x, raw_z):
        """Ham Visual Odometry koordinatını alır, tahmin ve düzeltme adımlarını uygular."""
        measurement = np.array([[np.float32(raw_x)], [np.float32(raw_z)]])

        if not self.initialized:
            self.kf.statePost = np.array(
                [[np.float32(raw_x)], [np.float32(raw_z)], [0.0], [0.0]],
                dtype=np.float32,
            )
            self.initialized = True
            return raw_x, raw_z

        self.kf.predict()
        estimated = self.kf.correct(measurement)
        est_x, est_z = float(estimated[0, 0]), float(estimated[1, 0])

        self.filtered_trajectory.append((est_x, est_z))
        return est_x, est_z