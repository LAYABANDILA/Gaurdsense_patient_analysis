# process_video.py
import os
import cv2
import mediapipe as mp
import numpy as np
from statistics import mean
import time

mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose

# Ensure static exists so annotated video can be written there
STATIC_DIR = "static"
os.makedirs(STATIC_DIR, exist_ok=True)


def process_video_file(video_path, fall_model_path=None, behavior_model_path=None, annotated_out=True):
    """
    Process a video and write annotated copy to static/annotated_<name>.mp4 (if annotated_out True).
    Returns a summary dict and prints debug logs about the writer and final file.
    """

    print(f"[DEBUG] process_video_file called for: {video_path}")
    start_time = time.time()

    # Open video capture
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("[ERROR] Unable to open video:", video_path)
        return {"error": "Unable to open video"}

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    print(f"[DEBUG] video FPS: {fps}")

    # Mediapipe pose
    pose = mp_pose.Pose(static_image_mode=False, min_detection_confidence=0.45, min_tracking_confidence=0.45)

    frame_count = 0
    beh_scores = []
    fall_scores = []
    posture_votes = []

    writer2 = None
    annotated_path = None
    frames_written = 0

    if annotated_out:
        annotated_path = os.path.join(STATIC_DIR, f"annotated_{os.path.basename(video_path)}")
        # remove existing file if present
        if os.path.exists(annotated_path):
            try:
                os.remove(annotated_path)
                print(f"[DEBUG] removed old annotated file: {annotated_path}")
            except Exception as e:
                print(f"[WARN] could not remove old annotated file: {e}")

    # temporal fall confirmation params (kept conservative)
    potential_fall_frame = None
    POTENTIAL_WINDOW = int(max(10, fps * 1.0))
    HEAD_DROP_SPIKE = 120.0
    TORSO_ANGLE_CONFIRM = 40.0
    DH_LYING = -0.01

    def compute_torso_angle(ls, rs, lh, rh):
        try:
            top_x = (ls[0] + rs[0]) / 2.0
            top_y = (ls[1] + rs[1]) / 2.0
            bot_x = (lh[0] + rh[0]) / 2.0
            bot_y = (lh[1] + rh[1]) / 2.0
            vx = top_x - bot_x
            vy = top_y - bot_y
            norm = (vx ** 2 + vy ** 2) ** 0.5
            if norm == 0:
                return 0.0
            dot = vx * 0.0 + vy * -1.0
            cosv = max(-1.0, min(1.0, dot / norm))
            ang = np.degrees(np.arccos(cosv))
            return float(ang)
        except Exception:
            return 0.0

    last_head_y = None

    # Main loop
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1
        h, w = frame.shape[:2]

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose.process(rgb)

        beh_score = 0.0
        fall_score = 0.0
        posture_label = "unknown"

        if not res.pose_landmarks:
            beh_scores.append(beh_score)
            fall_scores.append(fall_score)
            posture_votes.append(posture_label)
            last_head_y = None
            # write raw frame if writer exists (to keep frame counts consistent)
            if annotated_out and writer2:
                writer2.write(frame)
                frames_written += 1
            continue

        lm = res.pose_landmarks.landmark

        def xy(i): p = lm[i]; return (p.x * w, p.y * h)

        nose = xy(mp_pose.PoseLandmark.NOSE)
        ls = xy(mp_pose.PoseLandmark.LEFT_SHOULDER)
        rs = xy(mp_pose.PoseLandmark.RIGHT_SHOULDER)
        lh = xy(mp_pose.PoseLandmark.LEFT_HIP)
        rh = xy(mp_pose.PoseLandmark.RIGHT_HIP)
        lw = xy(mp_pose.PoseLandmark.LEFT_WRIST)
        rw = xy(mp_pose.PoseLandmark.RIGHT_WRIST)

        torso_height = abs(((ls[1] + rs[1]) / 2.0) - ((lh[1] + rh[1]) / 2.0))
        posture_label = "standing" if torso_height > 50 else "lying"
        posture_votes.append(posture_label)

        # behavior scoring
        wrist_energy = abs(lw[1] - rw[1])
        hands_above = 0
        if lw[1] < ls[1]:
            hands_above += 1
        if rw[1] < rs[1]:
            hands_above += 1
        hands_ratio = hands_above / max(1, 2 * 10)

        if wrist_energy > 900:
            beh_score += 0.6
        elif wrist_energy > 350:
            beh_score += 0.25
        beh_score += hands_ratio * 0.6
        beh_score = min(1.0, beh_score)
        beh_scores.append(beh_score)

        # head drop speed
        head_y = nose[1]
        head_drop_speed = None
        if last_head_y is not None:
            dy = head_y - last_head_y
            head_drop_speed = dy * fps
        last_head_y = head_y

        torso_angle = compute_torso_angle(ls, rs, lh, rh)
        hip_mean = (lh[1] + rh[1]) / 2.0
        dh_norm = (hip_mean - head_y) / float(h) if h > 0 else 0.0

        # temporal fall detection
        if head_drop_speed is not None and head_drop_speed > HEAD_DROP_SPIKE:
            potential_fall_frame = frame_count

        fscore = 0.0
        if potential_fall_frame is not None:
            if (frame_count - potential_fall_frame) <= POTENTIAL_WINDOW:
                if (dh_norm is not None and dh_norm < DH_LYING) or (torso_angle is not None and torso_angle > TORSO_ANGLE_CONFIRM):
                    fscore = 1.0
                    potential_fall_frame = None
            else:
                potential_fall_frame = None

        if fscore == 0.0:
            if (dh_norm is not None and dh_norm < DH_LYING) or (torso_angle is not None and torso_angle > TORSO_ANGLE_CONFIRM):
                fscore = 1.0

        if head_drop_speed is not None and head_drop_speed > (HEAD_DROP_SPIKE * 0.6):
            fscore = max(fscore, 0.6)

        fall_score = min(1.0, fscore)
        fall_scores.append(fall_score)

        # write annotated frame
        if annotated_out:
            if writer2 is None:
                try:
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer2 = cv2.VideoWriter(annotated_path, fourcc, fps, (w, h))
                    # There is no explicit isOpened check for writer in all builds, so test by writing one frame soon after
                    print(f"[DEBUG] created VideoWriter at {annotated_path}, writer object: {writer2}")
                except Exception as e:
                    print(f"[ERROR] could not create VideoWriter: {e}")
                    writer2 = None

            if writer2 is not None:
                overlay = frame.copy()
                labels = []
                if beh_score > 0.35:
                    labels.append("AGGRESSIVE")
                if fall_score > 0.5:
                    labels.append("FALL")
                if posture_label == "lying":
                    labels.append("LYING")
                text = " | ".join(labels) if labels else "NORMAL"
                cv2.rectangle(overlay, (0, 0), (w, 40), (0, 0, 0), -1)
                cv2.putText(overlay, f"{text}  beh:{beh_score:.2f}  fall:{fall_score:.2f}", (10, 28),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                out = cv2.addWeighted(overlay, 0.85, frame, 0.15, 0)
                try:
                    writer2.write(out)
                    frames_written += 1
                except Exception as e:
                    print(f"[ERROR] writing frame {frame_count} to writer: {e}")

    # end loop
    cap.release()
    if writer2:
        try:
            writer2.release()
            print(f"[DEBUG] writer released after writing {frames_written} frames")
        except Exception as e:
            print(f"[WARN] error releasing writer: {e}")
    pose.close()

    # final debug: existence and size
    if annotated_out:
        exists = os.path.exists(annotated_path)
        size = os.path.getsize(annotated_path) if exists else 0
        print(f"[DEBUG] annotated_path = {annotated_path}  exists={exists}  size_bytes={size}  frames_written={frames_written}")

    # aggregate signals
    avg_beh = float(mean(beh_scores)) if len(beh_scores) > 0 else 0.0
    avg_fall = float(mean(fall_scores)) if len(fall_scores) > 0 else 0.0
    max_fall = float(np.max(fall_scores)) if len(fall_scores) > 0 else 0.0

    beh_label = "AGGRESSIVE" if avg_beh > 0.35 else "NORMAL"
    fall_label = "FALL" if (max_fall > 0.45 or avg_fall > 0.35) else "NO FALL"
    final_posture = max(set(posture_votes), key=posture_votes.count) if posture_votes else "unknown"

    reasons = []
    if avg_beh > 0.5:
        reasons.append("High limb motion and raised hands detected.")
    elif avg_beh > 0.25:
        reasons.append("Moderate limb movement detected.")
    else:
        reasons.append("No strong agitation or aggressive gestures detected.")

    if final_posture == "lying":
        reasons.append("Torso/hip alignment suggests lying down or low posture.")
    if max_fall > 0.45:
        reasons.append(f"Strong fall-like spike detected (peak score {max_fall:.2f}).")

    precautions = []
    if beh_label == "AGGRESSIVE":
        precautions += [
            "Keep a safe distance and remove nearby dangerous objects.",
            "Alert medical staff or security immediately.",
            "Use calming verbal techniques and a slow voice."
        ]
    else:
        precautions += ["Monitor patient; no immediate aggressive behavior detected."]

    if fall_label == "FALL":
        precautions += [
            "Check for injuries, call for immediate medical assistance.",
            "Do not move the patient unless trained."
        ]

    summary = {
        "n_frames": frame_count,
        "fps": fps,
        "behavior": {
            "label": beh_label,
            "confidence": round(avg_beh, 3),
            "reasons": reasons,
            "precautions": precautions
        },
        "fall": {"label": fall_label, "confidence": round(max_fall if max_fall > avg_fall else avg_fall, 3)},
        "posture": {"label": final_posture},
        "annotated_path": annotated_path if annotated_out else None
    }

    end_time = time.time()
    print(f"[DEBUG] processing finished in {end_time - start_time:.2f}s, frames={frame_count}")
    return summary
