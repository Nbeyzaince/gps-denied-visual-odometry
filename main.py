import cv2
import numpy as np
from src.camera import PinholeCamera
from src.feature_tracker import FeatureTracker


def main():
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Hata: Kamera açılamadı!")
        return

    tracker = FeatureTracker(max_features=1000)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        keypoints, _ = tracker.detect_and_compute(frame)

        output_frame = cv2.drawKeypoints(
            frame,
            keypoints,
            None,
            color=(0, 255, 0),
            flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
        )

        cv2.putText(
            output_frame,
            f"Bulunan Nokta Sayisi: {len(keypoints)}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
        )

        cv2.imshow("Asama 1: Ozellik Tespiti (Cikis icin 'q' tusuna bas)", output_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()