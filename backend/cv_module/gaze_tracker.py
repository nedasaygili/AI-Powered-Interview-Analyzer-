import cv2
import numpy as np

IDX_NOSE_TIP = 1
IDX_CHIN = 152
IDX_LEFT_EYE_OUTER = 33
IDX_RIGHT_EYE_OUTER = 263
IDX_LEFT_MOUTH = 61
IDX_RIGHT_MOUTH = 291


def _lm_xy(face_landmarks, idx, w, h):
    lm = face_landmarks.landmark[idx]
    return np.array([lm.x * w, lm.y * h], dtype=np.float64)


def estimate_head_pose(face_landmarks, w, h):
    # 2D image points
    image_points = np.array(
        [
            _lm_xy(face_landmarks, IDX_NOSE_TIP, w, h),
            _lm_xy(face_landmarks, IDX_CHIN, w, h),
            _lm_xy(face_landmarks, IDX_LEFT_EYE_OUTER, w, h),
            _lm_xy(face_landmarks, IDX_RIGHT_EYE_OUTER, w, h),
            _lm_xy(face_landmarks, IDX_LEFT_MOUTH, w, h),
            _lm_xy(face_landmarks, IDX_RIGHT_MOUTH, w, h),
        ],
        dtype=np.float64,
    )

    # 3D model points (generic)
    model_points = np.array(
        [
            (0.0, 0.0, 0.0),          # Nose tip
            (0.0, -63.6, -12.5),      # Chin
            (-43.3, 32.7, -26.0),     # Left eye outer
            (43.3, 32.7, -26.0),      # Right eye outer
            (-28.9, -28.9, -24.1),    # Left mouth
            (28.9, -28.9, -24.1),     # Right mouth
        ],
        dtype=np.float64,
    )

    focal_length = w
    center = (w / 2, h / 2)
    camera_matrix = np.array(
        [[focal_length, 0, center[0]],
         [0, focal_length, center[1]],
         [0, 0, 1]],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    ok, rvec, tvec = cv2.solvePnP(
        model_points,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        return None, None, None

    R, _ = cv2.Rodrigues(rvec)

    # OpenCV'nin stabil Euler ayrıştırması
    # RQDecomp3x3 -> angles: (rx, ry, rz) degrees
    angles, _, _, _, _, _ = cv2.RQDecomp3x3(R)
    pitch = float(angles[0])  # x rotation
    yaw = float(angles[1])    # y rotation
    roll = float(angles[2])   # z rotation

    # Bazı durumlarda 180 çevresinde wrap olur; [-90, 90] 
    def normalize(a):
        a = ((a + 180.0) % 360.0) - 180.0  # [-180,180]
        if a > 90.0:
            a = 180.0 - a
        if a < -90.0:
            a = -180.0 - a
        return float(a)

    pitch = normalize(pitch)
    yaw = ((yaw + 180.0) % 360.0) - 180.0
    roll = ((roll + 180.0) % 360.0) - 180.0

    return yaw, pitch, roll


def is_looking_at_camera(face_landmarks, w, h, yaw_thresh=20.0, pitch_thresh=15.0):
    yaw, pitch, roll = estimate_head_pose(face_landmarks, w, h)
    if yaw is None:
        return False, 0.0, (None, None, None)

    looking = (abs(yaw) <= yaw_thresh) and (abs(pitch) <= pitch_thresh)

    score = 1.0 - min(1.0, (abs(yaw) / yaw_thresh + abs(pitch) / pitch_thresh) / 2.0)
    score = float(max(0.0, score))

    return looking, score, (yaw, pitch, roll)