import time
import cv2
from src.camera import PinholeCamera
from src.feature_tracker import FeatureTracker
from src.motion_estimator import MotionEstimator
from src.visualizer import FlightVisualizer


def main():
    # Eğer data/ klasörüne drone_flight.mp4 koyarsan onu açar, yoksa webcam açar
    video_source = "data/drone_flight.mp4"
    cap = cv2.VideoCapture(video_source)

    if not cap.isOpened():
        print("Bilgi: data/drone_flight.mp4 bulunamadi, webcam aciliyor...")
        cap = cv2.VideoCapture(0)

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480

    # Kamera parametreleri (Standart geniş açı lens yaklaşımı)
    camera = PinholeCamera(
        width=width,
        height=height,
        fx=718.856,
        fy=718.856,
        cx=width / 2.0,
        cy=height / 2.0,
    )

    tracker = FeatureTracker(max_features=2000)
    estimator = MotionEstimator(camera)
    visualizer = FlightVisualizer(map_size=height)

    ret, prev_frame = cap.read()
    if not ret:
        print("Hata: Goruntu okunamadi!")
        return

    prev_kp, prev_desc = tracker.detect_and_compute(prev_frame)
    prev_time = time.time()

    while True:
        ret, curr_frame = cap.read()
        if not ret:
            break

        curr_kp, curr_desc = tracker.detect_and_compute(curr_frame)
        pts1, pts2, _ = tracker.match_features(
            prev_kp, prev_desc, curr_kp, curr_desc
        )

        success, inliers = estimator.estimate_motion(pts1, pts2)

        # FPS hesapla
        curr_time = time.time()
        fps = 1.0 / (curr_time - prev_time + 1e-6)
        prev_time = curr_time

        # Görselleştirme: Hareket okları + HUD + Canlı Rota Haritası
        vis_frame = visualizer.draw_optical_flow_vectors(curr_frame, pts1, pts2)
        vis_frame = visualizer.draw_hud(
            vis_frame, inliers, estimator.trajectory[-1], fps
        )
        traj_map = visualizer.update_trajectory_map(estimator.trajectory)

        # İki ekranı yan yana birleştir
        combined_dashboard = cv2.hconcat([vis_frame, traj_map])
        cv2.imshow(
            "GPS-Denied Drone Visual Odometry (Cikis: 'q')", combined_dashboard
        )

        prev_kp, prev_desc = curr_kp, curr_desc

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()