import os
import tkinter as tk
from src.aerial_simulator import AerialFlightSimulator
from src.camera import PinholeCamera
from src.feature_tracker import FeatureTracker
from src.gcs_dashboard import UAVGroundControlStation
from src.kalman_filter import TrajectoryKalmanFilter
from src.motion_estimator import MotionEstimator


def main():
    video_path = "data/drone_flight.mp4.mp4"

    # Eğer data/ klasörüne henüz gerçek video atılmadıysa yedek simülasyonu kullanır
    if not os.path.exists(video_path):
        print("Uyari: data/drone_flight.mp4 bulunamadi, yedek video olusturuluyor...")
        sim = AerialFlightSimulator(map_size=2400, frame_w=640, frame_h=480)
        sim.generate_flight_data(video_path=video_path, gt_path="data/ground_truth.csv")

    camera = PinholeCamera(
        width=640, height=420, fx=718.856, fy=718.856, cx=320.0, cy=210.0
    )
    tracker = FeatureTracker(max_features=1500)
    estimator = MotionEstimator(camera)
    kalman = TrajectoryKalmanFilter(process_noise=1e-2, measurement_noise=1e-1)

    root = tk.Tk()
    app = UAVGroundControlStation(
        root=root,
        video_path=video_path,
        camera=camera,
        tracker=tracker,
        estimator=estimator,
        kalman=kalman,
    )
    root.mainloop()


if __name__ == "__main__":
    main()