import cv2
import numpy as np


class FlightVisualizer:
    """Sol tarafta drone kamerası üzerindeki hareket vektörlerini ve HUD bilgilerini,

    sağ tarafta ise canlı kuş bakışı uçuş rotasını (Trajectory Map) çizer.
    """

    def __init__(self, map_size=600):
        self.map_size = map_size
        self.traj_canvas = np.zeros((map_size, map_size, 3), dtype=np.uint8)
        self.center = map_size // 2
        self.scale = 4.0  # Rota çizim ölçeği

    def draw_optical_flow_vectors(self, frame, pts1, pts2):
        """Bir önceki karedeki noktadan yeni karedeki noktaya doğru hareket okları çizer."""
        vis_frame = frame.copy()
        for p1, p2 in zip(pts1, pts2):
            x1, y1 = int(p1[0]), int(p1[1])
            x2, y2 = int(p2[0]), int(p2[1])
            # Hareket çizgisi (Sarı) ve güncel nokta (Yeşil)
            cv2.line(vis_frame, (x1, y1), (x2, y2), (0, 255, 255), 1)
            cv2.circle(vis_frame, (x2, y2), 2, (0, 255, 0), -1)
        return vis_frame

    def draw_hud(self, frame, inliers, position, fps):
        """Kamera görüntüsü üzerine askeri/otonom İHA bilgi ekranı (HUD) ekler."""
        h, w, _ = frame.shape
        x, y, z = position

        # Merkez nişangahı (Crosshair)
        cv2.line(
            frame, (w // 2 - 20, h // 2), (w // 2 + 20, h // 2), (255, 255, 0), 1
        )
        cv2.line(
            frame, (w // 2, h // 2 - 20), (w // 2, h // 2 + 20), (255, 255, 0), 1
        )

        # Durum kontrolü (Failsafe uyarısı)
        status_text = (
            "GPS: DENIED | VISUAL ODOMETRY: LOCKED"
            if inliers > 15
            else "WARNING: LOW VISUAL TRACKING"
        )
        status_color = (0, 255, 0) if inliers > 15 else (0, 0, 255)

        cv2.putText(
            frame, status_text, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, status_color, 2
        )
        cv2.putText(
            frame,
            f"Inliers (Guvenilir Nokta): {inliers} | FPS: {int(fps)}",
            (15, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
        )
        cv2.putText(
            frame,
            f"Konum -> X: {x:.2f}  Y: {y:.2f}  Z: {z:.2f}",
            (15, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            1,
        )
        return frame

    def update_trajectory_map(self, trajectory):
        """Sağ panelde kuş bakışı (X-Z düzlemi) canlı uçuş rotasını çizer."""
        self.traj_canvas.fill(15)  # Koyu radar arka planı

        # Izgara (Grid) çizgileri
        for i in range(0, self.map_size, 50):
            cv2.line(
                self.traj_canvas, (i, 0), (i, self.map_size), (35, 35, 35), 1
            )
            cv2.line(
                self.traj_canvas, (0, i), (self.map_size, i), (35, 35, 35), 1
            )

        # Başlangıç noktası (Mavi)
        cv2.circle(
            self.traj_canvas, (self.center, self.center), 5, (255, 100, 0), -1
        )

        # Rota çizimi
        for i in range(1, len(trajectory)):
            x1, _, z1 = trajectory[i - 1]
            x2, _, z2 = trajectory[i]

            px1 = int(self.center + x1 * self.scale)
            pz1 = int(self.center - z1 * self.scale)
            px2 = int(self.center + x2 * self.scale)
            pz2 = int(self.center - z2 * self.scale)

            cv2.line(self.traj_canvas, (px1, pz1), (px2, pz2), (0, 255, 0), 2)

        # Güncel drone konumu (Kırmızı nokta)
        if len(trajectory) > 0:
            cx, _, cz = trajectory[-1]
            cur_px = int(self.center + cx * self.scale)
            cur_pz = int(self.center - cz * self.scale)
            cv2.circle(self.traj_canvas, (cur_px, cur_pz), 5, (0, 0, 255), -1)

        cv2.putText(
            self.traj_canvas,
            "KUS BAKISI ROTA HARITASI (X-Z)",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
        )
        return self.traj_canvas