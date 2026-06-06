from pathlib import Path
from moviepy import VideoFileClip


def extract_audio(video_path: str, out_audio_path: str) -> str:
    video_path = str(Path(video_path))
    out_audio_path = str(Path(out_audio_path))

    Path(out_audio_path).parent.mkdir(parents=True, exist_ok=True)

    clip = VideoFileClip(video_path)
    if clip.audio is None:
        raise ValueError("Videoda audio track bulunamadı.")

    clip.audio.write_audiofile(out_audio_path, fps=16000, codec="pcm_s16le")
    clip.close()
    return out_audio_path