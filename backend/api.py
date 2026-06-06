from __future__ import annotations

"""
api.py  —  FastAPI entry point for the Interview Analyzer backend.

Run with:
    uvicorn api:app --reload --host 0.0.0.0 --port 8000

Endpoints:
    POST /analyze          — upload a video, get full analysis JSON back
    GET  /report/{job_id}  — retrieve a previously saved report by job ID
    GET  /health           — liveness check
"""

import os
import uuid
import shutil
import traceback
from pathlib import Path

from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# --- Project modules ---
from cv_module.video_reader      import get_video_info, iter_frames
from cv_module.face_detector     import FaceMeshDetector
from cv_module.gaze_tracker      import is_looking_at_camera
from cv_module.landmark_analyzer import FaceStats, process_frame

from audio_module.audio_extractor  import extract_audio
from audio_module.transcriber      import transcribe
from audio_module.emotion_analyzer import analyze_emotions

from report_builder import build_report, report_to_dict, save_report_json
from nlp_analyzer   import analyze_transcript, nlp_report_to_dict

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Interview Analyzer API",
    description="AI-powered video interview analysis using CV, DeepFace and Whisper.",
    version="1.0.0",
)

# Allow the React frontend (any origin in dev; tighten in production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Directory layout
# ---------------------------------------------------------------------------
BASE_DIR    = Path("data")
UPLOAD_DIR  = BASE_DIR / "uploads"
AUDIO_DIR   = BASE_DIR / "extracted_audio"
REPORT_DIR  = BASE_DIR / "reports"
TRANSCRIPT_DIR = BASE_DIR / "transcripts"

for d in [UPLOAD_DIR, AUDIO_DIR, REPORT_DIR, TRANSCRIPT_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# In-memory job status store (replace with Redis/DB in production)
_job_status: dict[str, dict] = {}

# ---------------------------------------------------------------------------
# Config (can be moved to .env / pydantic Settings later)
# ---------------------------------------------------------------------------
WHISPER_MODEL    = os.getenv("WHISPER_MODEL", "base")
WHISPER_LANGUAGE = os.getenv("WHISPER_LANGUAGE", None)   # None = auto-detect
EMOTION_SAMPLE_N = int(os.getenv("EMOTION_SAMPLE_N", "15"))


# ---------------------------------------------------------------------------
# Core analysis pipeline (runs in background)
# ---------------------------------------------------------------------------
def _run_analysis(job_id: str, video_path: Path) -> None:
    """
    Full analysis pipeline. Called as a FastAPI BackgroundTask so the
    /analyze endpoint returns immediately with the job_id.
    """
    try:
        _job_status[job_id] = {"status": "processing", "step": "reading video"}

        # --- 1. Video metadata ---
        info = get_video_info(str(video_path))

        # --- 2. CV pipeline ---
        _job_status[job_id]["step"] = "cv analysis"
        detector   = FaceMeshDetector()
        face_stats = FaceStats()
        landmarks_per_frame: dict[int, object] = {}

        try:
            for i, frame in iter_frames(str(video_path)):
                face_stats.total_frames += 1
                results = detector.process_bgr(frame)
                if results.multi_face_landmarks:
                    face_lm = results.multi_face_landmarks[0]
                    if i % EMOTION_SAMPLE_N == 0:
                        landmarks_per_frame[i] = face_lm
                    look_bool, gaze_score, angles = is_looking_at_camera(
                        face_lm, info.width, info.height,
                        yaw_thresh=20.0, pitch_thresh=15.0,
                    )
                    yaw, pitch, _ = angles
                    process_frame(
                        stats=face_stats,
                        face_landmarks=face_lm,
                        frame_w=info.width,
                        frame_h=info.height,
                        gaze_looking=look_bool,
                        gaze_score=gaze_score,
                        yaw=yaw,
                        pitch=pitch,
                    )
        finally:
            detector.close()

        # --- 3. Audio pipeline ---
        _job_status[job_id]["step"] = "transcription"
        audio_path = AUDIO_DIR / f"{job_id}.wav"
        extract_audio(str(video_path), str(audio_path))
        whisper_result = transcribe(
            str(audio_path),
            model_size=WHISPER_MODEL,
            language=WHISPER_LANGUAGE,
        )

        # --- 4. Emotion pipeline ---
        _job_status[job_id]["step"] = "emotion analysis"
        emotion_summary = analyze_emotions(
            video_path=str(video_path),
            sample_every_n_frames=EMOTION_SAMPLE_N,
            detector_backend="opencv",
            enforce_detection=False,
            face_landmarks_per_frame=landmarks_per_frame,
            frame_size=(info.width, info.height),
        )

        # --- 5. NLP pipeline ---
        _job_status[job_id]["step"] = "nlp analysis"
        transcript_text = whisper_result.get("text", "").strip()
        nlp_report      = analyze_transcript(transcript_text)

        # --- 6. Build final report ---
        _job_status[job_id]["step"] = "building report"
        report = build_report(
            video_path=str(video_path),
            face_stats=face_stats,
            emotion_summary=emotion_summary,
            whisper_result=whisper_result,
            video_fps=info.fps,
            video_duration_sec=info.duration_sec,
        )
        report_dict = report_to_dict(report)

        # Merge NLP section into report dict
        report_dict["nlp"] = nlp_report_to_dict(nlp_report)

        # Save JSON
        report_path = REPORT_DIR / f"{job_id}.json"
        save_report_json(report, str(report_path))

        _job_status[job_id] = {
            "status": "done",
            "job_id": job_id,
            "report": report_dict,
        }

    except Exception as exc:
        _job_status[job_id] = {
            "status": "error",
            "job_id": job_id,
            "detail": str(exc),
            "trace":  traceback.format_exc(),
        }


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
def health_check():
    """Simple liveness probe — returns 200 if the server is running."""
    return {"status": "ok", "version": "1.0.0"}


@app.post("/analyze")
async def analyze_video(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
):
    """
    Upload a video file and start the analysis pipeline.

    Returns a job_id immediately. Poll GET /report/{job_id} to check
    status and retrieve the result when done.

    Accepted formats: mp4, mov, avi, mkv, webm
    """
    allowed = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
    suffix  = Path(file.filename).suffix.lower()
    if suffix not in allowed:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{suffix}'. Allowed: {allowed}",
        )

    job_id     = str(uuid.uuid4())
    video_path = UPLOAD_DIR / f"{job_id}{suffix}"

    # Save uploaded file to disk
    with video_path.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    _job_status[job_id] = {"status": "queued", "job_id": job_id}

    # Run analysis in background so we can return immediately
    background_tasks.add_task(_run_analysis, job_id, video_path)

    return JSONResponse(
        status_code=202,
        content={
            "job_id": job_id,
            "status": "queued",
            "message": "Analysis started. Poll /report/{job_id} for results.",
        },
    )


@app.get("/report/{job_id}")
def get_report(job_id: str):
    """
    Retrieve analysis status and results for a given job_id.

    Response status field:
      - "queued"     — job accepted, not started yet
      - "processing" — pipeline is running (includes current step)
      - "done"       — analysis complete, full report in response
      - "error"      — something went wrong (detail field has the reason)
    """
    job = _job_status.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return JSONResponse(content=job)


@app.delete("/report/{job_id}")
def delete_job(job_id: str):
    """Clean up a job and its associated files."""
    if job_id not in _job_status:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")

    # Remove files
    for folder in [UPLOAD_DIR, AUDIO_DIR, REPORT_DIR]:
        for f in folder.glob(f"{job_id}*"):
            f.unlink(missing_ok=True)

    del _job_status[job_id]
    return {"deleted": job_id}