import cv2
import numpy as np


class MotionEstimator:
    """Eşleşen 2B görüntü noktalarından drone'un 3B uzaydaki dönme (Rotation - R)

    ve öteleme (Translation - t) hareketini hesaplayan sınıf.
    """

    def __init__(self, camera):
        self.camera = camera
        # Başlangıç pozisyonu: Birim matris (dönme yok) ve sıfır noktası (0, 0, 0)
        self.cur_R = np.eye(3, dtype=np.float64)
        self.cur_t = np.zeros((3, 1), dtype=np.float64)
        self.trajectory = [(0.0, 0.0, 0.0)]

    def estimate_motion(self, pts1, pts2):
        """İki ardışık karedeki eşleşen noktalardan Essential Matrix ve Pose (R, t) bulur."""
        if len(pts1) < 8 or len(pts2) < 8:
            return False, 0

        # 1. Essential Matrix (E) Hesabı + RANSAC ile hatalı eşleşmeleri (outlier) eleme
        E, mask = cv2.findEssentialMat(
            pts2,
            pts1,
            self.camera.K,
            method=cv2.RANSAC,
            prob=0.999,
            threshold=1.0,
        )

        if E is None or E.shape != (3, 3):
            return False, 0

        # 2. Essential Matrix'i parçalayarak Dönme (R) ve Öteleme (t) vektörlerini çıkarma
        inliers, R, t, mask_pose = cv2.recoverPose(
            E, pts2, pts1, self.camera.K, mask=mask
        )

        # Yeterli sayıda güvenilir nokta (inlier) varsa global konumu güncelle
        if inliers > 15:
            # Hareketi biriktirerek drone'un dünya koordinatındaki yeni konumunu bul
            self.cur_t = self.cur_t + self.cur_R.dot(t)
            self.cur_R = R.dot(self.cur_R)

            x, y, z = self.cur_t[0, 0], self.cur_t[1, 0], self.cur_t[2, 0]
            self.trajectory.append((x, y, z))
            return True, inliers

        return False, inliers