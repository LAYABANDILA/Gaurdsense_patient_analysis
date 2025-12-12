# pose_utils.py - lightweight wrapper (keeps same API as before)
import mediapipe as mp
import numpy as np
mp_pose = mp.solutions.pose

class PoseExtractor:
    def __init__(self, static_image_mode=False, model_complexity=1, min_detection_confidence=0.5):
        self.pose = mp_pose.Pose(static_image_mode=static_image_mode,
                                 model_complexity=model_complexity,
                                 min_detection_confidence=min_detection_confidence,
                                 min_tracking_confidence=0.5)
    def extract(self, image_rgb):
        res = self.pose.process(image_rgb)
        if not res.pose_landmarks:
            return None
        lm = res.pose_landmarks.landmark
        return np.array([(l.x, l.y, l.z, l.visibility) for l in lm])

def extract_frame_features(lm):
    # Return 5 simple features per frame; if no landmarks return zeros
    if lm is None:
        return np.zeros(5, dtype=float)
    xs, ys = lm[:,0], lm[:,1]
    w = max(xs.max()-xs.min(), 1e-6)
    h = max(ys.max()-ys.min(), 1e-6)
    hw = h / w
    # use hip/shoulder y positions as proxies
    left_sh = 11; right_sh = 12; left_hip = 23; right_hip = 24; nose = 0
    torso_y = (lm[left_sh,1] + lm[right_sh,1]) / 2.0
    hip_y = (lm[left_hip,1] + lm[right_hip,1]) / 2.0
    head_y = lm[nose,1]
    return np.array([torso_y, hip_y, head_y, hw, lm[left_sh,0]], dtype=float)
