import cv2
from dataclasses import dataclass
from pathlib import Path


@dataclass
class VideoInfo:
    path: str
    fps: float
    frame_count: int
    width: int
    height: int
    duration_sec: float


def get_video_info(video_path: str) -> VideoInfo:
    video_path = str(Path(video_path))
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Video açılamadı: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    duration_sec = (frame_count / fps) if fps > 0 else 0.0
    cap.release()

    return VideoInfo(
        path=video_path,
        fps=fps,
        frame_count=frame_count,
        width=width,
        height=height,
        duration_sec=duration_sec,
    )


def iter_frames(video_path: str):
    cap = cv2.VideoCapture(str(Path(video_path)))
    if not cap.isOpened():
        raise FileNotFoundError(f"Video açılamadı: {video_path}")

    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield idx, frame
            idx += 1
    finally:
        cap.release()


def preview_video(video_path: str, max_frames: int = 300):
    for i, frame in iter_frames(video_path):
        cv2.imshow("preview", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
        if i >= max_frames:
            break
    cv2.destroyAllWindows()