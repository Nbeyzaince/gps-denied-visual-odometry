import cv2
import numpy as np


class FlightVisualizer:

    def __init__(self, map_size=480):
        self.map_size = map_size
        self.traj_canvas = np.zeros((map_size, map_size, 3), dtype=np.uint8)
        self.center = map_size // 2
        self.scale = 1.8

    def draw_optical_flow_vectors(self, frame, pts1, pts2):
        vis_frame = frame.copy()
        for p1, p2 in zip(pts1, pts2):
            x1, y1 = int(p1[0]), int(p1[1])
            x2, y2 = int(p2[0]), int(p2[1])
            cv2.line(vis_frame, (x1, y1), (x2, y2), (0, 255, 255), 1)
            cv2.circle(vis_frame, (x2, y2), 2, (0, 255, 0), -1)
        return vis_frame

    def draw_hud(self, frame, inliers, position, fps, gps_jammed):
        h, w, _ = frame.shape
        x, y, z = position

        # Merkez nişangahı
        cv2.line(
            frame, (w // 2 - 20, h // 2), (w // 2 + 20, h // 2), (255, 255, 0), 1
        )
        cv2.line(
            frame, (w // 2, h // 2 - 20), (w // 2, h // 2 + 20), (255, 255, 0), 1
        )

        # GPS Durum Bandı
        if not gps_jammed:
            gps_text = "MODE: GPS + VISUAL NAVIGATION (NORMAL)"
            gps_color = (255, 200, 0)
        else:
            gps_text = "ALERT: GPS JAMMING! -> AUTONOMOUS VO + KALMAN ACTIVE"
            gps_color = (0, 0, 255)
            cv2.rectangle(frame, (5, 5), (w - 5, h - 5), (0, 0, 255), 3)

        cv2.putText(
            frame, gps_text, (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, gps_color, 2
        )
        cv2.putText(
            frame,
            f"Inliers: {inliers} | FPS: {int(fps)}",
            (15, 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 255, 255),
            1,
        )
        cv2.putText(
            frame,
            f"VO Konum -> X: {x:.2f}  Z: {z:.2f}",
            (15, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (0, 255, 255),
            1,
        )
        return frame

    def update_trajectory_map(self, raw_trajectory, kf_trajectory):
        self.traj_canvas.fill(15)

        for i in range(0, self.map_size, 40):
            cv2.line(
                self.traj_canvas, (i, 0), (i, self.map_size), (32, 32, 32), 1
            )
            cv2.line(
                self.traj_canvas, (0, i), (self.map_size, i), (32, 32, 32), 1
            )

        cv2.circle(
            self.traj_canvas, (self.center, self.center), 5, (255, 120, 0), -1
        )

        # Ham VO Rotası (Kırmızı ince çizgi)
        for i in range(1, len(raw_trajectory)):
            x1, _, z1 = raw_trajectory[i - 1]
            x2, _, z2 = raw_trajectory[i]
            px1 = int(self.center + x1 * self.scale)
            pz1 = int(self.center - z1 * self.scale)
            px2 = int(self.center + x2 * self.scale)
            pz2 = int(self.center - z2 * self.scale)
            cv2.line(self.traj_canvas, (px1, pz1), (px2, pz2), (0, 0, 220), 1)

        # Kalman Filtreli Pürüzsüz Rota (Parlak Yeşil kalın çizgi)
        for i in range(1, len(kf_trajectory)):
            x1, z1 = kf_trajectory[i - 1]
            x2, z2 = kf_trajectory[i]
            px1 = int(self.center + x1 * self.scale)
            pz1 = int(self.center - z1 * self.scale)
            px2 = int(self.center + x2 * self.scale)
            pz2 = int(self.center - z2 * self.scale)
            cv2.line(self.traj_canvas, (px1, pz1), (px2, pz2), (0, 255, 0), 2)

        if len(kf_trajectory) > 0:
            cx, cz = kf_trajectory[-1]
            cur_px = int(self.center + cx * self.scale)
            cur_pz = int(self.center - cz * self.scale)
            cv2.circle(self.traj_canvas, (cur_px, cur_pz), 5, (0, 255, 255), -1)

        cv2.putText(
            self.traj_canvas,
            "CANLI ROTA HARITASI (X-Z)",
            (15, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            self.traj_canvas,
            "Yesil: Kalman VO | Kirmizi: Ham VO",
            (15, 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (180, 255, 180),
            1,
        )
        return self.traj_canvas