import cv2
import numpy as np


class FeatureTracker:

    def __init__(self, max_features=2000, ratio_thresh=0.75):
        self.orb = cv2.ORB_create(nfeatures=max_features)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        self.ratio_thresh = ratio_thresh

    def detect_and_compute(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        keypoints, descriptors = self.orb.detectAndCompute(gray, None)
        return keypoints, descriptors

    def match_features(self, kp1, desc1, kp2, desc2):
        if desc1 is None or desc2 is None:
            return np.array([]), np.array([]), []

        raw_matches = self.matcher.knnMatch(desc1, desc2, k=2)

        good_matches = []
        pts1 = []
        pts2 = []

        for match_pair in raw_matches:
            if len(match_pair) == 2:
                m, n = match_pair
                if m.distance < self.ratio_thresh * n.distance:
                    good_matches.append(m)
                    pts1.append(kp1[m.queryIdx].pt)
                    pts2.append(kp2[m.trainIdx].pt)

        return (
            np.array(pts1, dtype=np.float32),
            np.array(pts2, dtype=np.float32),
            good_matches,
        )