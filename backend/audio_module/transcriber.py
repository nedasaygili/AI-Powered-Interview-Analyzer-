from pathlib import Path
import whisper


def transcribe(audio_path: str, model_size: str = "base", language: str | None = None) -> dict:
    audio_path = str(Path(audio_path))
    model = whisper.load_model(model_size)

    result = model.transcribe(audio_path, language=language)
    return result


def save_transcript(result: dict, out_txt_path: str) -> str:
    out_txt_path = str(Path(out_txt_path))
    Path(out_txt_path).parent.mkdir(parents=True, exist_ok=True)

    text = result.get("text", "").strip()
    with open(out_txt_path, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    return out_txt_path