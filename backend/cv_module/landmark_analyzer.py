from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional
import numpy as np

# ---------------------------------------------------------------------------
# MediaPipe landmark indices
# ---------------------------------------------------------------------------
# Upper / lower eyelid landmarks for blink detection
# Left eye: upper=159, lower=145  |  Right eye: upper=386, lower=374
_LEFT_EYE_UPPER  = 159
_LEFT_EYE_LOWER  = 145
_RIGHT_EYE_UPPER = 386
_RIGHT_EYE_LOWER = 374

# Eye corners for EAR (Eye Aspect Ratio) normalisation
_LEFT_EYE_LEFT   = 33
_LEFT_EYE_RIGHT  = 133
_RIGHT_EYE_LEFT  = 362
_RIGHT_EYE_RIGHT = 263

# Mouth corners for smile detection
_MOUTH_LEFT  = 61
_MOUTH_RIGHT = 291
_MOUTH_TOP   = 13
_MOUTH_BOTTOM= 14

# EAR threshold — below this value the eye is considered closed
EAR_BLINK_THRESHOLD = 0.21
# Mouth aspect ratio threshold for smile/open mouth
MAR_SMILE_THRESHOLD = 0.04


# ---------------------------------------------------------------------------
# Per-frame stats dataclass (filled by process_frame)
# ---------------------------------------------------------------------------
@dataclass
class FaceStats:
    """Accumulated statistics across all processed video frames."""

    total_frames: int = 0
    face_detected_frames: int = 0

    # Eye contact / gaze
    gaze_frames_looking: int = 0
    gaze_scores: list[float] = field(default_factory=list)

    # Blink tracking
    blink_count: int = 0
    _prev_eye_closed: bool = False          # internal state — do not serialise

    # Smile / mouth openness
    smile_frames: int = 0
    mouth_open_frames: int = 0

    # Head pose stability (lower std = more stable = more confident)
    yaw_values:   list[float] = field(default_factory=list)
    pitch_values: list[float] = field(default_factory=list)

    # ------------------------------------------------------------------
    # Derived properties
    # ------------------------------------------------------------------

    @property
    def face_detected_ratio(self) -> float:
        if self.total_frames == 0:
            return 0.0
        return round(self.face_detected_frames / self.total_frames, 4)

    @property
    def eye_contact_score(self) -> float:
        """Fraction of face-detected frames where the candidate was looking at camera."""
        if self.face_detected_frames == 0:
            return 0.0
        return round(self.gaze_frames_looking / self.face_detected_frames, 4)

    @property
    def avg_gaze_score(self) -> float:
        """Mean continuous gaze score (0–1) across all face-detected frames."""
        if not self.gaze_scores:
            return 0.0
        return round(float(np.mean(self.gaze_scores)), 4)

    @property
    def blink_rate_per_minute(self) -> float:
        """Estimated blinks per minute based on total frames and assumed FPS."""
        if self.total_frames == 0:
            return 0.0
        # We don't store fps here; caller should scale if needed.
        # Returned as blinks-per-total-frames for now; report_builder scales.
        return float(self.blink_count)

    @property
    def smile_ratio(self) -> float:
        if self.face_detected_frames == 0:
            return 0.0
        return round(self.smile_frames / self.face_detected_frames, 4)

    @property
    def head_stability_score(self) -> float:
        """
        Score 0–1 indicating how stable the head position was.
        Computed as 1 - normalised standard deviation of yaw + pitch.
        More stable head movement → higher confidence signal.
        """
        if len(self.yaw_values) < 2:
            return 1.0
        yaw_std   = float(np.std(self.yaw_values))
        pitch_std = float(np.std(self.pitch_values))
        # Normalise: assume ±30° is max reasonable movement → std of ~15
        normalised = min(1.0, (yaw_std + pitch_std) / 30.0)
        return round(1.0 - normalised, 4)

    @property
    def confidence_score(self) -> float:
        """
        Composite confidence score (0.0 – 1.0) combining:
          - Eye contact (40%)
          - Head stability (30%)
          - Smile ratio (20%)
          - Face presence (10%)

        This is a heuristic proxy for interview confidence.
        """
        score = (
            self.eye_contact_score  * 0.40 +
            self.head_stability_score * 0.30 +
            self.smile_ratio          * 0.20 +
            self.face_detected_ratio  * 0.10
        )
        return round(min(1.0, max(0.0, score)), 4)


# ---------------------------------------------------------------------------
# Frame-level processing helpers
# ---------------------------------------------------------------------------

def _landmark_xy(face_landmarks, idx: int, w: int, h: int) -> tuple[float, float]:
    lm = face_landmarks.landmark[idx]
    return lm.x * w, lm.y * h


def _eye_aspect_ratio(face_landmarks, upper: int, lower: int,
                      left: int, right: int, w: int, h: int) -> float:
    """EAR = vertical distance / horizontal distance of the eye."""
    ux, uy = _landmark_xy(face_landmarks, upper, w, h)
    lx, ly = _landmark_xy(face_landmarks, lower, w, h)
    ax, ay = _landmark_xy(face_landmarks, left,  w, h)
    bx, by = _landmark_xy(face_landmarks, right, w, h)
    vertical   = abs(uy - ly)
    horizontal = abs(ax - bx) or 1e-6
    return vertical / horizontal


def _mouth_aspect_ratio(face_landmarks, w: int, h: int) -> float:
    """MAR = mouth vertical opening / mouth width."""
    lx, ly = _landmark_xy(face_landmarks, _MOUTH_LEFT,   w, h)
    rx, ry = _landmark_xy(face_landmarks, _MOUTH_RIGHT,  w, h)
    tx, ty = _landmark_xy(face_landmarks, _MOUTH_TOP,    w, h)
    bx, by = _landmark_xy(face_landmarks, _MOUTH_BOTTOM, w, h)
    vertical   = abs(ty - by)
    horizontal = abs(lx - rx) or 1e-6
    return vertical / horizontal


def process_frame(
    stats: FaceStats,
    face_landmarks,
    frame_w: int,
    frame_h: int,
    gaze_looking: bool,
    gaze_score: float,
    yaw: Optional[float],
    pitch: Optional[float],
) -> None:
    """
    Update FaceStats in-place with data from a single detected frame.

    Call this once per frame where a face was detected, AFTER running
    gaze_tracker.is_looking_at_camera().

    Args:
        stats:          The FaceStats accumulator to update.
        face_landmarks: MediaPipe face_landmarks object for this frame.
        frame_w/h:      Frame dimensions in pixels.
        gaze_looking:   Boolean from is_looking_at_camera().
        gaze_score:     Float score from is_looking_at_camera().
        yaw/pitch:      Head pose angles from estimate_head_pose().
    """
    stats.face_detected_frames += 1

    # --- Gaze ---
    if gaze_looking:
        stats.gaze_frames_looking += 1
    stats.gaze_scores.append(gaze_score)

    # --- Head pose ---
    if yaw is not None:
        stats.yaw_values.append(yaw)
    if pitch is not None:
        stats.pitch_values.append(pitch)

    # --- Blink detection (EAR) ---
    left_ear  = _eye_aspect_ratio(face_landmarks, _LEFT_EYE_UPPER,  _LEFT_EYE_LOWER,
                                  _LEFT_EYE_LEFT,  _LEFT_EYE_RIGHT,  frame_w, frame_h)
    right_ear = _eye_aspect_ratio(face_landmarks, _RIGHT_EYE_UPPER, _RIGHT_EYE_LOWER,
                                  _RIGHT_EYE_LEFT, _RIGHT_EYE_RIGHT, frame_w, frame_h)
    avg_ear = (left_ear + right_ear) / 2.0
    eye_closed = avg_ear < EAR_BLINK_THRESHOLD

    # Count a blink on the rising edge (closed → open transition)
    if stats._prev_eye_closed and not eye_closed:
        stats.blink_count += 1
    stats._prev_eye_closed = eye_closed

    # --- Smile detection (mouth aspect ratio) ---
    mar = _mouth_aspect_ratio(face_landmarks, frame_w, frame_h)
    if mar > MAR_SMILE_THRESHOLD:
        stats.smile_frames += 1


def landmark_stats_to_dict(stats: FaceStats, video_fps: float = 30.0) -> dict:
    """
    Serialise FaceStats to a plain dict for the report builder / API.

    Args:
        stats:     The accumulated FaceStats.
        video_fps: Video FPS needed to convert blink count → blinks/minute.
    """
    duration_minutes = (stats.total_frames / video_fps / 60.0) if video_fps > 0 else 1.0
    blinks_per_min = round(stats.blink_count / duration_minutes, 2) if duration_minutes > 0 else 0.0

    return {
        "face_detected_ratio":  stats.face_detected_ratio,
        "eye_contact_score":    stats.eye_contact_score,
        "avg_gaze_score":       stats.avg_gaze_score,
        "head_stability_score": stats.head_stability_score,
        "smile_ratio":          stats.smile_ratio,
        "blink_count":          stats.blink_count,
        "blinks_per_minute":    blinks_per_min,
        "confidence_score":     stats.confidence_score,
    }