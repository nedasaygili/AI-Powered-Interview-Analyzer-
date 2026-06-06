from __future__ import annotations

import cv2
import numpy as np
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from deepface import DeepFace

# All emotion labels DeepFace can return
EMOTION_LABELS: list[str] = [
    "angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"
]

# Emotions that indicate positive engagement in an interview context
POSITIVE_EMOTIONS: set[str] = {"happy", "neutral", "surprise"}
NEGATIVE_EMOTIONS: set[str] = {"angry", "disgust", "fear", "sad"}

# ---------------------------------------------------------------------------
# Mouth-movement filter
# ---------------------------------------------------------------------------
# DeepFace was trained on posed/still expressions. During speech, mouth
# movements cause massive misclassification (sad, fear, surprise scores spike).
# We detect mouth openness via landmark distance and skip frames where the
# person is actively talking.
#
# MediaPipe landmark indices for mouth openness:
_MOUTH_TOP_IDX    = 13   # upper lip inner
_MOUTH_BOTTOM_IDX = 14   # lower lip inner
_MOUTH_LEFT_IDX   = 78   # left corner
_MOUTH_RIGHT_IDX  = 308  # right corner

# MAR (Mouth Aspect Ratio) = vertical / horizontal opening
# Above this value → mouth is open (person talking) → skip DeepFace
MAR_TALKING_THRESHOLD = 0.08

# Emotions that are speech-artifact emotions — remap to neutral
# "fear" during talking = raised brows/open mouth misread
# "surprise" during talking = open mouth misread
SPEECH_ARTIFACT_EMOTIONS: set[str] = {"fear", "surprise"}


@dataclass
class EmotionResult:
    """Results from emotion analysis of a single frame."""
    frame_idx: int
    dominant_emotion: str
    emotion_scores: dict[str, float]
    mouth_open: bool = False


@dataclass
class EmotionSummary:
    """Aggregated emotion statistics across all sampled frames."""
    total_frames_sampled: int = 0
    frames_with_face: int = 0
    frames_skipped_talking: int = 0

    emotion_counts: dict[str, int] = field(default_factory=lambda: Counter())
    avg_emotion_scores: dict[str, float] = field(default_factory=dict)
    frame_results: list[EmotionResult] = field(default_factory=list)

    @property
    def dominant_emotion(self) -> Optional[str]:
        if not self.emotion_counts:
            return None
        return max(self.emotion_counts, key=self.emotion_counts.get)

    @property
    def emotion_distribution(self) -> dict[str, float]:
        total = sum(self.emotion_counts.values())
        if total == 0:
            return {e: 0.0 for e in EMOTION_LABELS}
        return {e: round(self.emotion_counts.get(e, 0) / total, 4) for e in EMOTION_LABELS}

    @property
    def positivity_ratio(self) -> float:
        dist = self.emotion_distribution
        return round(sum(dist.get(e, 0.0) for e in POSITIVE_EMOTIONS), 4)

    @property
    def face_detection_ratio(self) -> float:
        if self.total_frames_sampled == 0:
            return 0.0
        return round(self.frames_with_face / self.total_frames_sampled, 4)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_mouth_aspect_ratio(face_landmarks, w: int, h: int) -> float:
    """
    Compute mouth aspect ratio from MediaPipe face landmarks.
    Returns vertical / horizontal mouth opening (0 = closed, higher = open).
    """
    def lm(idx):
        p = face_landmarks.landmark[idx]
        return np.array([p.x * w, p.y * h])

    top    = lm(_MOUTH_TOP_IDX)
    bottom = lm(_MOUTH_BOTTOM_IDX)
    left   = lm(_MOUTH_LEFT_IDX)
    right  = lm(_MOUTH_RIGHT_IDX)

    vertical   = float(np.linalg.norm(top - bottom))
    horizontal = float(np.linalg.norm(left - right)) or 1e-6
    return vertical / horizontal


def _correct_emotion(dominant: str, normalised: dict[str, float]) -> str:
    """
    Final correction pass on DeepFace dominant emotion.
    Handles residual misclassification on quiet/still frames.
    """
    # If sad wins but neutral is reasonably close → neutral
    if dominant == "sad":
        sad     = normalised.get("sad", 0.0)
        neutral = normalised.get("neutral", 0.0)
        happy   = normalised.get("happy", 0.0)
        if (sad - neutral) < 0.25:
            return "neutral"
        if (neutral + happy) > sad:
            return "neutral" if neutral >= happy else "happy"
    return dominant


# ---------------------------------------------------------------------------
# Main analysis function
# ---------------------------------------------------------------------------

def analyze_emotions(
    video_path: str,
    sample_every_n_frames: int = 15,
    detector_backend: str = "opencv",
    enforce_detection: bool = False,
    face_landmarks_per_frame: Optional[dict[int, object]] = None,
    frame_size: Optional[tuple[int, int]] = None,
) -> EmotionSummary:
    """
    Analyze emotions across a video by sampling every N frames.

    Args:
        video_path:               Path to the input video file.
        sample_every_n_frames:    Sample rate (lower = slower but more accurate).
        detector_backend:         DeepFace backend: 'opencv', 'ssd', 'mtcnn'.
        enforce_detection:        Raise on missing face if True.
        face_landmarks_per_frame: Optional dict {frame_idx: mediapipe_landmarks}
                                  passed from the CV pipeline. Used to detect
                                  mouth movement and skip talking frames.
        frame_size:               (width, height) of video frames.

    Returns:
        EmotionSummary with aggregated emotion statistics.
    """
    video_path = str(Path(video_path))
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Video acilamadi: {video_path}")

    summary = EmotionSummary()
    running_scores: dict[str, list[float]] = {e: [] for e in EMOTION_LABELS}
    frame_idx = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if frame_idx % sample_every_n_frames != 0:
                frame_idx += 1
                continue

            summary.total_frames_sampled += 1
            h_frame, w_frame = frame.shape[:2]
            fw = frame_size[0] if frame_size else w_frame
            fh = frame_size[1] if frame_size else h_frame

            # --- Mouth-movement filter ---
            mouth_open = False
            if face_landmarks_per_frame and frame_idx in face_landmarks_per_frame:
                landmarks = face_landmarks_per_frame[frame_idx]
                mar = _get_mouth_aspect_ratio(landmarks, fw, fh)
                mouth_open = mar > MAR_TALKING_THRESHOLD
                if mouth_open:
                    summary.frames_skipped_talking += 1
                    frame_idx += 1
                    continue   # skip — mouth is moving, DeepFace unreliable

            try:
                analysis = DeepFace.analyze(
                    img_path=frame,
                    actions=["emotion"],
                    detector_backend=detector_backend,
                    enforce_detection=enforce_detection,
                    silent=True,
                )

                face_data = analysis[0] if isinstance(analysis, list) else analysis
                dominant  = face_data["dominant_emotion"]
                scores: dict[str, float] = face_data["emotion"]

                total_score = sum(scores.values()) or 1.0
                normalised  = {k: round(v / total_score, 4) for k, v in scores.items()}

                # Apply correction
                dominant = _correct_emotion(dominant, normalised)

                summary.frames_with_face += 1
                summary.emotion_counts[dominant] = (
                    summary.emotion_counts.get(dominant, 0) + 1
                )

                for label in EMOTION_LABELS:
                    running_scores[label].append(normalised.get(label, 0.0))

                summary.frame_results.append(
                    EmotionResult(
                        frame_idx=frame_idx,
                        dominant_emotion=dominant,
                        emotion_scores=normalised,
                        mouth_open=mouth_open,
                    )
                )

            except Exception:
                pass

            frame_idx += 1

    finally:
        cap.release()

    summary.avg_emotion_scores = {
        label: round(float(np.mean(vals)), 4) if vals else 0.0
        for label, vals in running_scores.items()
    }

    return summary


def emotion_summary_to_dict(summary: EmotionSummary) -> dict:
    return {
        "dominant_emotion":       summary.dominant_emotion,
        "positivity_ratio":       summary.positivity_ratio,
        "face_detection_ratio":   summary.face_detection_ratio,
        "emotion_distribution":   summary.emotion_distribution,
        "avg_emotion_scores":     summary.avg_emotion_scores,
        "frames_sampled":         summary.total_frames_sampled,
        "frames_with_face":       summary.frames_with_face,
        "frames_skipped_talking": summary.frames_skipped_talking,
    }