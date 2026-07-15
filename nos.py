
import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
import joblib
import pandas as pd
import re
from collections import deque, Counter
from pathlib import Path

mp_pose = mp.solutions.pose

# ============================================================================
# CONFIGURATION
# ============================================================================

SEQUENCE_LENGTH    = 30
CONFIDENCE_THRESH  = 0.85
SQUAT_KNEE_ANGLE   = 130
STAND_KNEE_ANGLE   = 155
RESULT_HOLD_FRAMES = 30

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# ============================================================================
# LOAD MODEL
# ============================================================================

print("Loading trained GRU model...")
model        = tf.keras.models.load_model("squat_gru_model.keras")
scaler       = joblib.load("squat_gru_scaler.pkl")
feature_cols = joblib.load("squat_feature_cols.pkl")

# ============================================================================
# ANGLE HELPERS
# ============================================================================

def get_joint_angle(a, b, c):
    a = np.array([a.x, a.y])
    b = np.array([b.x, b.y])
    c = np.array([c.x, c.y])
    ba, bc = a - b, c - b
    cosine = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    return round(float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))), 2)


def get_angle_to_vertical(point, joint):
    vector   = np.array([point.x - joint.x, point.y - joint.y])
    vertical = np.array([0.0, -1.0])
    cosine   = np.dot(vector, vertical) / (
        np.linalg.norm(vector) * np.linalg.norm(vertical) + 1e-6
    )
    return round(float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))), 2)


def natural_sort_key(path):
    numbers = re.findall(r'\d+', path.stem)
    return int(numbers[-1]) if numbers else 0


# ============================================================================
# ANGLE EXTRACTION — shared by all modes
# ============================================================================

def extract_angles_from_frame(frame, pose):
    """
    Returns (angles_dict, landmarks) or (None, None) if detection failed.
    Uses brightness variations for static images to improve detection rate.
    """
    rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(rgb)

    if not results.pose_landmarks:
        return None, None

    lm = results.pose_landmarks.landmark
    L  = mp_pose.PoseLandmark

    left_vis = np.mean([
        lm[L.LEFT_SHOULDER.value].visibility,
        lm[L.LEFT_HIP.value].visibility,
        lm[L.LEFT_KNEE.value].visibility,
        lm[L.LEFT_ANKLE.value].visibility,
    ])
    right_vis = np.mean([
        lm[L.RIGHT_SHOULDER.value].visibility,
        lm[L.RIGHT_HIP.value].visibility,
        lm[L.RIGHT_KNEE.value].visibility,
        lm[L.RIGHT_ANKLE.value].visibility,
    ])

    if left_vis >= right_vis:
        S = lm[L.LEFT_SHOULDER.value];  E = lm[L.LEFT_ELBOW.value]
        W = lm[L.LEFT_WRIST.value];     H = lm[L.LEFT_HIP.value]
        K = lm[L.LEFT_KNEE.value];      A = lm[L.LEFT_ANKLE.value]
        F = lm[L.LEFT_FOOT_INDEX.value]
    else:
        S = lm[L.RIGHT_SHOULDER.value]; E = lm[L.RIGHT_ELBOW.value]
        W = lm[L.RIGHT_WRIST.value];    H = lm[L.RIGHT_HIP.value]
        K = lm[L.RIGHT_KNEE.value];     A = lm[L.RIGHT_ANKLE.value]
        F = lm[L.RIGHT_FOOT_INDEX.value]

    if any(j.visibility < 0.3 for j in [S, H, K, A]):
        return None, None

    angles = {
        'Shoulder_Angle'    : get_joint_angle(E, S, H),
        'Elbow_Angle'       : get_joint_angle(S, E, W),
        'Hip_Angle'         : get_joint_angle(S, H, K),
        'Knee_Angle'        : get_joint_angle(H, K, A),
        'Ankle_Angle'       : get_joint_angle(K, A, F),
        'Trunk_Angle'       : get_angle_to_vertical(S, H),
        'Trunk_Thigh_Angle' : get_joint_angle(S, H, A),
    }
    return angles, results.pose_landmarks


def extract_angles_from_image(image_path: Path, pose):
    """
    Extract angles from a single static image with brightness variations
    (matches the original feature extraction script approach).
    Returns averaged angles dict or None.
    """
    img = cv2.imread(str(image_path))
    if img is None:
        print(f"  SKIP — could not read: {image_path.name}")
        return None

    variations = [
        img,
        cv2.convertScaleAbs(img, alpha=1.05, beta=10),
        cv2.convertScaleAbs(img, alpha=0.95, beta=-10),
    ]

    all_angles    = []
    detected_side = None

    for var in variations:
        angles, _ = extract_angles_from_frame(var, pose)
        if angles is None:
            continue

        # Lock to first detected side (reuse visibility logic inside extract_angles_from_frame)
        all_angles.append(angles)

    if len(all_angles) < 1:
        print(f"  SKIP — no detection: {image_path.name}")
        return None

    # Average across successful detections, filter outliers >8° from mean
    def clean_avg(key):
        values = [a[key] for a in all_angles]
        mean   = np.mean(values)
        filt   = [v for v in values if abs(v - mean) <= 8] or values
        return round(float(np.mean(filt)), 2)

    return {k: clean_avg(k) for k in all_angles[0].keys()}


# ============================================================================
# PREDICTION HELPER — used by Mode 3
# ============================================================================

def predict_from_sequence(angle_rows: list) -> dict:
    """
    Given a list of angle dicts (length = SEQUENCE_LENGTH),
    scale and run GRU inference. Returns result dict.
    """
    label_names = ['bad_back', 'lifted_heel', 'correct']

    sequence = np.array([[row[col] for col in feature_cols] for row in angle_rows])
    seq_flat  = sequence.reshape(-1, sequence.shape[1])
    seq_sc    = scaler.transform(seq_flat)
    seq_in    = seq_sc.reshape(1, SEQUENCE_LENGTH, len(feature_cols))

    probs   = model.predict(seq_in, verbose=0)[0]
    idx     = int(np.argmax(probs))

    return {
        'prediction' : label_names[idx],
        'confidence' : round(float(probs[idx]), 4),
        'bad_back'   : round(float(probs[0]), 4),
        'lifted_heel': round(float(probs[1]), 4),
        'correct'    : round(float(probs[2]), 4),
        'all_probs'  : probs,
    }


# ============================================================================
# PHASE TRACKER
# ============================================================================

class PhaseTracker:
    STANDING   = "STANDING"
    DESCENDING = "DESCENDING"
    SQUATTING  = "SQUATTING"
    ASCENDING  = "ASCENDING"

    def __init__(self):
        self.phase   = self.STANDING
        self.rep_num = 0

    def update(self, knee_angle: float):
        rep_done = False
        if self.phase == self.STANDING:
            if knee_angle < SQUAT_KNEE_ANGLE:
                self.phase = self.DESCENDING
        elif self.phase == self.DESCENDING:
            if knee_angle < SQUAT_KNEE_ANGLE:
                self.phase = self.SQUATTING
        elif self.phase == self.SQUATTING:
            if knee_angle > SQUAT_KNEE_ANGLE:
                self.phase = self.ASCENDING
        elif self.phase == self.ASCENDING:
            if knee_angle > STAND_KNEE_ANGLE:
                self.phase    = self.STANDING
                self.rep_num += 1
                rep_done      = True
        return self.phase, rep_done

    def in_squat(self):
        return self.phase in (self.SQUATTING, self.DESCENDING, self.ASCENDING)


# ============================================================================
# SQUAT DETECTOR — used by modes 1 & 2
# ============================================================================

class SquatDetector:
    def __init__(self):
        self.label_names   = ['bad_back', 'lifted_heel', 'correct']
        self.angle_buffer  = deque(maxlen=SEQUENCE_LENGTH)
        self.pred_buffer   = deque(maxlen=10)
        self.phase_tracker = PhaseTracker()
        self.last_label    = None
        self.last_conf     = 0.0
        self.last_probs    = None
        self.hold_left     = 0
        self.rep_log       = []

    def process_frame(self, angles):
        knee_angle          = angles['Knee_Angle']
        phase, rep_done     = self.phase_tracker.update(knee_angle)

        if phase == PhaseTracker.DESCENDING:
            self.angle_buffer.clear()
            self.pred_buffer.clear()

        self.angle_buffer.append([angles[col] for col in feature_cols])

        if self.phase_tracker.in_squat() and len(self.angle_buffer) >= SEQUENCE_LENGTH:
            result = predict_from_sequence(
                [{col: v for col, v in zip(feature_cols, row)}
                 for row in self.angle_buffer]
            )
            if result['confidence'] >= CONFIDENCE_THRESH:
                self.last_label = result['prediction']
                self.last_conf  = result['confidence']
                self.last_probs = result['all_probs']
                self.hold_left  = RESULT_HOLD_FRAMES

        if rep_done and self.last_label:
            self.rep_log.append({
                'rep'        : self.phase_tracker.rep_num,
                'prediction' : self.last_label,
                'confidence' : round(self.last_conf, 4),
            })
            self.hold_left = RESULT_HOLD_FRAMES

        if self.hold_left > 0:
            self.hold_left -= 1

        return {
            'phase'       : phase,
            'rep_num'     : self.phase_tracker.rep_num,
            'label'       : self.last_label if self.hold_left > 0 else None,
            'confidence'  : self.last_conf,
            'probs'       : self.last_probs,
            'buffer_fill' : len(self.angle_buffer),
        }


# ============================================================================
# HUD
# ============================================================================

LABEL_COLOR = {
    'bad_back'    : (0,   0,   255),
    'lifted_heel' : (0,   200, 220),
    'correct'     : (0,   210, 0),
}
LABEL_TEXT = {
    'bad_back'    : "BAD BACK — keep torso upright!",
    'lifted_heel' : "LIFTED HEEL — heels on ground!",
    'correct'     : "CORRECT FORM",
}
PHASE_COLOR = {
    PhaseTracker.STANDING   : (180, 180, 180),
    PhaseTracker.DESCENDING : (100, 200, 255),
    PhaseTracker.SQUATTING  : (255, 200, 0),
    PhaseTracker.ASCENDING  : (100, 255, 180),
}


def draw_hud(frame, state):
    h, w = frame.shape[:2]

    fill  = state['buffer_fill'] / SEQUENCE_LENGTH
    bar_w = int(fill * 200)
    cv2.rectangle(frame, (10, 8),  (210, 28), (50, 50, 50), -1)
    cv2.rectangle(frame, (10, 8),  (10 + bar_w, 28), (80, 170, 80), -1)
    cv2.putText(frame, f"Buffer {state['buffer_fill']}/{SEQUENCE_LENGTH}",
                (14, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    pcol = PHASE_COLOR.get(state['phase'], (180, 180, 180))
    cv2.rectangle(frame, (10, 35), (200, 58), pcol, -1)
    cv2.putText(frame, f"Phase: {state['phase']}",
                (16, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
    cv2.putText(frame, f"Reps: {state['rep_num']}",
                (210, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

    label = state['label']
    if label:
        color = LABEL_COLOR.get(label, (200, 200, 200))
        cv2.rectangle(frame, (10, 65), (400, 145), color, -1)
        cv2.putText(frame, label.upper().replace('_', ' '),
                    (18, 105), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        cv2.putText(frame, f"Confidence: {state['confidence']:.1%}",
                    (18, 135), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.rectangle(frame, (0, h - 40), (w, h), color, -1)
        cv2.putText(frame, LABEL_TEXT.get(label, ""),
                    (12, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        if state['probs'] is not None:
            for i, (lname, prob) in enumerate(
                    zip(['bad_back', 'lifted_heel', 'correct'], state['probs'])):
                bw = int(float(prob) * 140)
                y0 = 155 + i * 26
                cv2.rectangle(frame, (10, y0), (150, y0 + 18), (50, 50, 50), -1)
                cv2.rectangle(frame, (10, y0), (10 + bw, y0 + 18),
                              LABEL_COLOR.get(lname, (120, 120, 120)), -1)
                cv2.putText(frame, f"{lname}: {float(prob):.0%}",
                            (14, y0 + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
    else:
        msg = ("Waiting for squat..." if state['phase'] == PhaseTracker.STANDING
               else "Analysing...")
        cv2.putText(frame, msg, (10, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1)
    return frame


def _save_rep_log(rep_log, stem):
    if rep_log:
        df   = pd.DataFrame(rep_log)
        path = f"{stem}_rep_summary.csv"
        df.to_csv(path, index=False)
        print(f"\nPer-rep summary ({len(df)} reps): {path}")
        print(df[['rep', 'prediction', 'confidence']].to_string(index=False))
    else:
        print("\nNo completed reps detected.")
        print(f"  Tip: tune SQUAT_KNEE_ANGLE ({SQUAT_KNEE_ANGLE}) / "
              f"STAND_KNEE_ANGLE ({STAND_KNEE_ANGLE}) at top of file.")


# ============================================================================
# MODE 1: WEBCAM
# ============================================================================

def run_webcam_detection():
    print("\n" + "=" * 60)
    print("REAL-TIME SQUAT DETECTION  (Q to quit, S to save frame)")
    print("=" * 60)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: could not open webcam"); return

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Webcam: {w}x{h} @ {fps:.0f} FPS")

    fourcc   = cv2.VideoWriter_fourcc(*'mp4v')
    out      = cv2.VideoWriter('squat_output.mp4', fourcc, fps, (w, h))
    detector = SquatDetector()
    frame_count = 0

    with mp_pose.Pose(static_image_mode=False, model_complexity=2,
                      min_detection_confidence=0.7, min_tracking_confidence=0.5) as pose:
        while True:
            ret, frame = cap.read()
            if not ret: break
            frame_count += 1

            angles, lm = extract_angles_from_frame(frame, pose)
            if lm:
                mp.solutions.drawing_utils.draw_landmarks(
                    frame, lm, mp_pose.POSE_CONNECTIONS)

            state = (detector.process_frame(angles) if angles else {
                'phase': PhaseTracker.STANDING, 'rep_num': detector.phase_tracker.rep_num,
                'label': None, 'confidence': 0.0, 'probs': None,
                'buffer_fill': len(detector.angle_buffer)})

            draw_hud(frame, state)
            out.write(frame)
            cv2.imshow('Squat Form Detector', frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'): break
            if key == ord('s'):
                cv2.imwrite(f'squat_frame_{frame_count}.jpg', frame)
                print(f"Saved: squat_frame_{frame_count}.jpg")

    cap.release(); out.release(); cv2.destroyAllWindows()
    _save_rep_log(detector.rep_log, "webcam")
    print(f"Done — {frame_count} frames.")


# ============================================================================
# MODE 2: VIDEO FILE
# ============================================================================

def process_video_file(video_path: str):
    video_path = Path(video_path)
    if not video_path.exists():
        print(f"ERROR: not found — {video_path}"); return

    print(f"\nProcessing: {video_path.name}")
    cap = cv2.VideoCapture(str(video_path))
    fps          = cap.get(cv2.CAP_PROP_FPS) or 30
    w            = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h            = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Video: {w}x{h} @ {fps:.0f} FPS, {total_frames} frames")

    out_path = video_path.stem + "_output.mp4"
    fourcc   = cv2.VideoWriter_fourcc(*'mp4v')
    out      = cv2.VideoWriter(out_path, fourcc, fps, (w, h))
    detector = SquatDetector()
    frame_log   = []
    frame_count = 0

    with mp_pose.Pose(static_image_mode=False, model_complexity=2,
                      min_detection_confidence=0.7, min_tracking_confidence=0.5) as pose:
        while True:
            ret, frame = cap.read()
            if not ret: break
            frame_count += 1

            angles, lm = extract_angles_from_frame(frame, pose)
            if lm:
                mp.solutions.drawing_utils.draw_landmarks(
                    frame, lm, mp_pose.POSE_CONNECTIONS)

            state = (detector.process_frame(angles) if angles else {
                'phase': PhaseTracker.STANDING, 'rep_num': detector.phase_tracker.rep_num,
                'label': None, 'confidence': 0.0, 'probs': None,
                'buffer_fill': len(detector.angle_buffer)})

            if angles and detector.phase_tracker.in_squat() and state['label']:
                frame_log.append({
                    'frame'      : frame_count,
                    'phase'      : state['phase'],
                    'rep'        : state['rep_num'],
                    'prediction' : state['label'],
                    'confidence' : round(state['confidence'], 4),
                    'knee_angle' : round(angles['Knee_Angle'], 2),
                })

            draw_hud(frame, state)
            out.write(frame)
            if frame_count % 100 == 0:
                print(f"  {frame_count}/{total_frames} frames done")

    cap.release(); out.release()
    print(f"\nOutput saved: {out_path}")
    _save_rep_log(detector.rep_log, video_path.stem)

    if frame_log:
        df = pd.DataFrame(frame_log)
        csv = video_path.stem + "_frame_predictions.csv"
        df.to_csv(csv, index=False)
        print(f"Frame log: {csv}")
        print(f"\nFrame-level summary:\n{df['prediction'].value_counts().to_string()}")


# ============================================================================
# MODE 3: IMAGE FOLDER  ← NEW
# ============================================================================

def process_image_folder(folder_path: str):
    """
    Predict squat form from a folder of images (or exactly 30 frames).

    Behaviour:
      - Collects all images in the folder, sorted naturally (matches training order)
      - Extracts angles from each image using brightness-variation averaging
        (identical to the original feature extraction script)
      - If > 30 images: slides a window across them and predicts each window
      - If exactly 30 images: one prediction
      - If < 30 images: pads by repeating the last frame (with a warning)
      - Saves per-image angle CSV + prediction results CSV
      - Shows each image with its prediction overlaid (press any key to advance,
        Q to quit early)
    """
    folder = Path(folder_path)
    if not folder.exists() or not folder.is_dir():
        print(f"ERROR: folder not found — {folder}"); return

    images = sorted(
        [f for f in folder.iterdir() if f.suffix.lower() in VALID_EXTENSIONS],
        key=natural_sort_key
    )

    if not images:
        print(f"ERROR: no images found in {folder}"); return

    print(f"\n{'='*60}")
    print(f"IMAGE FOLDER MODE")
    print(f"Folder : {folder}")
    print(f"Images : {len(images)} found")
    print(f"{'='*60}")

    # ── Step 1: extract angles from every image ───────────────────────────
    angle_rows = []
    skipped    = 0

    with mp_pose.Pose(static_image_mode=True, model_complexity=2,
                      min_detection_confidence=0.7) as pose:

        for i, img_path in enumerate(images):
            angles = extract_angles_from_image(img_path, pose)
            if angles:
                angles['_image'] = img_path.name
                angle_rows.append(angles)
                print(f"  [{i+1:>3}/{len(images)}] OK   — knee={angles['Knee_Angle']}°  "
                      f"trunk={angles['Trunk_Angle']}°  {img_path.name}")
            else:
                skipped += 1
                print(f"  [{i+1:>3}/{len(images)}] SKIP — {img_path.name}")

    print(f"\nExtracted: {len(angle_rows)} / {len(images)}  (skipped {skipped})")

    if not angle_rows:
        print("ERROR: no angles extracted. Check image quality / pose visibility.")
        return

    # Save angle CSV
    df_angles = pd.DataFrame(angle_rows)
    angle_csv = folder.stem + "_angles.csv"
    df_angles.to_csv(angle_csv, index=False)
    print(f"Angle CSV saved: {angle_csv}")

    # ── Step 2: pad or slice into sequences ──────────────────────────────
    n = len(angle_rows)

    if n < SEQUENCE_LENGTH:
        print(f"\nWARNING: only {n} valid images — need {SEQUENCE_LENGTH}.")
        print(f"  Padding by repeating last frame {SEQUENCE_LENGTH - n} times.")
        pad_count = SEQUENCE_LENGTH - n
        angle_rows = angle_rows + [angle_rows[-1]] * pad_count
        windows = [(0, angle_rows)]    # one window, padded

    elif n == SEQUENCE_LENGTH:
        print(f"\nExactly {SEQUENCE_LENGTH} images — one prediction.")
        windows = [(0, angle_rows)]

    else:
        # Sliding window: every 5 frames for efficiency
        step = max(1, SEQUENCE_LENGTH // 6)
        windows = []
        for start in range(0, n - SEQUENCE_LENGTH + 1, step):
            windows.append((start, angle_rows[start: start + SEQUENCE_LENGTH]))
        print(f"\n{len(windows)} sliding windows (step={step}) across {n} images.")

    # ── Step 3: predict each window ──────────────────────────────────────
    print(f"\nRunning GRU predictions...")
    results = []

    for start_idx, window in windows:
        result = predict_from_sequence(window)
        end_idx = start_idx + SEQUENCE_LENGTH - 1
        img_range = (f"{angle_rows[start_idx]['_image']} → "
                     f"{angle_rows[min(end_idx, len(angle_rows)-1)]['_image']}")
        results.append({
            'window_start' : start_idx,
            'window_end'   : end_idx,
            'images'       : img_range,
            'prediction'   : result['prediction'],
            'confidence'   : result['confidence'],
            'bad_back'     : result['bad_back'],
            'lifted_heel'  : result['lifted_heel'],
            'correct'      : result['correct'],
        })
        print(f"  Window [{start_idx:>3}–{end_idx:>3}]  →  "
              f"{result['prediction'].upper():15s}  "
              f"conf={result['confidence']:.1%}  "
              f"(bad_back={result['bad_back']:.2f} "
              f"lifted_heel={result['lifted_heel']:.2f} "
              f"correct={result['correct']:.2f})")

    # ── Step 4: majority vote overall summary ────────────────────────────
    all_preds  = [r['prediction'] for r in results]
    vote       = Counter(all_preds).most_common(1)[0][0]
    avg_conf   = np.mean([r['confidence'] for r in results if r['prediction'] == vote])

    print(f"\n{'='*60}")
    print(f"OVERALL VERDICT:  {vote.upper().replace('_',' ')}")
    print(f"Avg confidence :  {avg_conf:.1%}")
    print(f"Window votes   :  {dict(Counter(all_preds))}")
    print(f"{'='*60}")

    # ── Step 5: save prediction CSV ──────────────────────────────────────
    df_results = pd.DataFrame(results)
    pred_csv   = folder.stem + "_predictions.csv"
    df_results.to_csv(pred_csv, index=False)
    print(f"Predictions CSV: {pred_csv}")

    # ── Step 6: display images with verdict overlay ───────────────────────
    show = input("\nShow images with overlay? (y/n): ").strip().lower()
    if show != 'y':
        return

    color_map = {
        'bad_back'    : (0,   0,   255),
        'lifted_heel' : (0,   200, 220),
        'correct'     : (0,   210, 0),
    }

    # Map each image to the prediction of the LAST window it belongs to
    img_to_pred = {}
    for r in results:
        for idx in range(r['window_start'], min(r['window_end'] + 1, n)):
            img_to_pred[idx] = r

    print("Press any key to advance, Q to quit.")

    for i, img_path in enumerate(images[:n]):
        frame = cv2.imread(str(img_path))
        if frame is None: continue

        pred_info = img_to_pred.get(i)
        fh, fw    = frame.shape[:2]

        if pred_info:
            label  = pred_info['prediction']
            conf   = pred_info['confidence']
            color  = color_map.get(label, (200, 200, 200))

            cv2.rectangle(frame, (0, fh - 70), (fw, fh), color, -1)
            cv2.putText(frame, label.upper().replace('_', ' '),
                        (12, fh - 38), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
            cv2.putText(frame, f"Confidence: {conf:.1%}  |  Image {i+1}/{n}",
                        (12, fh - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

            # Probability bars top-left
            for j, (lname, prob) in enumerate(
                    zip(['bad_back', 'lifted_heel', 'correct'],
                        [pred_info['bad_back'], pred_info['lifted_heel'], pred_info['correct']])):
                bw = int(float(prob) * 180)
                y0 = 10 + j * 28
                cv2.rectangle(frame, (10, y0), (190, y0 + 20), (40, 40, 40), -1)
                cv2.rectangle(frame, (10, y0), (10 + bw, y0 + 20),
                              color_map.get(lname, (120, 120, 120)), -1)
                cv2.putText(frame, f"{lname}: {float(prob):.0%}",
                            (14, y0 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

        # Overall verdict badge
        ov_color = color_map.get(vote, (200, 200, 200))
        cv2.rectangle(frame, (fw - 260, 10), (fw - 10, 45), ov_color, -1)
        cv2.putText(frame, f"VERDICT: {vote.upper().replace('_',' ')}",
                    (fw - 254, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

        cv2.imshow('Squat Image Analysis', frame)
        key = cv2.waitKey(0) & 0xFF
        if key == ord('q'):
            break

    cv2.destroyAllWindows()
    print("Display complete.")


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":

    Check=0

    while Check==0:
        print("""
╔══════════════════════════════════════════════════════╗
║       SQUAT FORM DETECTION v3                        ║
╠══════════════════════════════════════════════════════╣
║  1. Real-time webcam                                 ║
║  2. Video file          (squat-gated, per-rep CSV)   ║
║  3. Image folder / 30 frames  ← NEW                  ║
║  4. Exit                                             ║
╚══════════════════════════════════════════════════════╝
        """)

        mode = input("Enter mode (1 / 2 / 3/ 4): ").strip()

        if mode == '1':

            run_webcam_detection()

        elif mode == '2':
            path = input("Video file path: ").strip()
            process_video_file(path)

        elif mode == '3':
            folder = input(
                "Folder path containing images (jpg/png):\n"
                "  — put exactly 30 images for one prediction\n"
                "  — or more for sliding-window analysis\n"
                "> "
            ).strip()
            process_image_folder(folder)
    
        elif mode == '4':
            print("Exiting...")
            Check=1
        else:
            print("Invalid choice — enter 1, 2, 3, or 4.")


    
    