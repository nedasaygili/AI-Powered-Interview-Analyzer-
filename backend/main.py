import cv2
import json
from pathlib import Path

from cv_module.video_reader      import get_video_info, iter_frames
from cv_module.face_detector     import FaceMeshDetector
from cv_module.gaze_tracker      import is_looking_at_camera
from cv_module.landmark_analyzer import FaceStats, process_frame

from audio_module.audio_extractor  import extract_audio
from audio_module.transcriber      import transcribe, save_transcript
from audio_module.emotion_analyzer import analyze_emotions

from report_builder import build_report, save_report_json, report_to_dict
from nlp_analyzer   import analyze_transcript, nlp_report_to_dict

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
VIDEO_PATH   = "data/input_videos/sample.mp4"
AUDIO_OUT    = "data/extracted_audio/sample.wav"
TXT_OUT      = "data/transcripts/sample.txt"
REPORT_OUT   = "data/reports/sample_report.json"

WHISPER_MODEL    = "base"
WHISPER_LANGUAGE = "tr"
EMOTION_SAMPLE_N = 15
SHOW_PREVIEW     = True
# ---------------------------------------------------------------------------


def run_cv_analysis(video_path: str, info) -> tuple[FaceStats, dict]:
    """
    Run CV pipeline. Returns (FaceStats, landmarks_per_frame).
    landmarks_per_frame is a dict {frame_idx: mediapipe_landmarks} used
    by the emotion analyzer to detect mouth movement.
    """
    detector = FaceMeshDetector()
    stats    = FaceStats()
    landmarks_per_frame: dict[int, object] = {}

    print(f"[CV] Processing video: {info.frame_count} frames @ {info.fps:.1f} fps")

    try:
        for i, frame in iter_frames(video_path):
            stats.total_frames += 1
            frame_drawn = frame.copy()

            results = detector.process_bgr(frame)

            if results.multi_face_landmarks:
                face_lm = results.multi_face_landmarks[0]

                # Store landmarks for every sampled frame (emotion filter uses these)
                if i % EMOTION_SAMPLE_N == 0:
                    landmarks_per_frame[i] = face_lm

                look_bool, gaze_score, angles = is_looking_at_camera(
                    face_lm, info.width, info.height,
                    yaw_thresh=20.0, pitch_thresh=15.0,
                )
                yaw, pitch, roll = angles

                process_frame(
                    stats=stats,
                    face_landmarks=face_lm,
                    frame_w=info.width,
                    frame_h=info.height,
                    gaze_looking=look_bool,
                    gaze_score=gaze_score,
                    yaw=yaw,
                    pitch=pitch,
                )

                if SHOW_PREVIEW:
                    frame_drawn = detector.draw_landmarks(frame_drawn, results)
                    color = (0, 255, 0) if look_bool else (0, 0, 255)
                    cv2.putText(
                        frame_drawn,
                        f"gaze={gaze_score:.2f} look={look_bool} "
                        f"yaw={yaw:.1f} pitch={pitch:.1f}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2,
                    )

            if SHOW_PREVIEW:
                cv2.imshow("Interview Analyzer — CV", frame_drawn)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("[CV] Preview closed by user.")
                    break

    finally:
        detector.close()
        if SHOW_PREVIEW:
            cv2.destroyAllWindows()

    print(f"[CV] Done. Faces detected in "
          f"{stats.face_detected_frames}/{stats.total_frames} frames.")
    print(f"[CV] Eye contact score : {stats.eye_contact_score:.3f}")
    print(f"[CV] Confidence score  : {stats.confidence_score:.3f}")
    print(f"[CV] Blinks detected   : {stats.blink_count}")
    return stats, landmarks_per_frame


def run_audio_analysis(video_path: str, audio_out: str, txt_out: str) -> dict:
    print("[Audio] Extracting audio track...")
    audio_path = extract_audio(video_path, audio_out)
    print(f"[Audio] Saved to: {audio_path}")

    print(f"[Audio] Transcribing with Whisper ({WHISPER_MODEL})...")
    result = transcribe(audio_path, model_size=WHISPER_MODEL, language=WHISPER_LANGUAGE)
    txt_path = save_transcript(result, txt_out)
    print(f"[Audio] Transcript saved to: {txt_path}")
    print(f"[Audio] Detected language : {result.get('language', 'unknown')}")
    print(f"[Audio] Word count        : {len(result.get('text','').split())}")
    return result


def run_emotion_analysis(video_path: str, info,
                         landmarks_per_frame: dict):
    print(f"[Emotion] Analysing emotions (every {EMOTION_SAMPLE_N} frames, "
          f"skipping talking frames)...")
    summary = analyze_emotions(
        video_path=video_path,
        sample_every_n_frames=EMOTION_SAMPLE_N,
        detector_backend="opencv",
        enforce_detection=False,
        face_landmarks_per_frame=landmarks_per_frame,
        frame_size=(info.width, info.height),
    )
    print(f"[Emotion] Dominant emotion  : {summary.dominant_emotion}")
    print(f"[Emotion] Positivity ratio  : {summary.positivity_ratio:.3f}")
    print(f"[Emotion] Frames analysed   : {summary.frames_with_face} "
          f"(skipped talking: {summary.frames_skipped_talking})")
    return summary


def main():
    info = get_video_info(VIDEO_PATH)
    print("=" * 55)
    print(f"[Info] Video   : {VIDEO_PATH}")
    print(f"[Info] Size    : {info.width}x{info.height}")
    print(f"[Info] FPS     : {info.fps:.2f}")
    print(f"[Info] Frames  : {info.frame_count}")
    print(f"[Info] Duration: {info.duration_sec:.1f}s")
    print("=" * 55)

    # 1. CV pipeline — also collects landmarks for emotion filter
    face_stats, landmarks_per_frame = run_cv_analysis(VIDEO_PATH, info)

    # 2. Audio pipeline
    whisper_result = run_audio_analysis(VIDEO_PATH, AUDIO_OUT, TXT_OUT)

    # 3. NLP
    print("[NLP] Analysing transcript...")
    nlp_report = analyze_transcript(whisper_result.get("text", ""))
    print(f"[NLP] Fluency score    : {nlp_report.fluency_score:.3f}")
    print(f"[NLP] Vocabulary rich  : {nlp_report.vocabulary_richness:.3f}")
    print(f"[NLP] Filler words     : {nlp_report.filler_word_count} "
          f"({nlp_report.filler_words_found})")
    print(f"[NLP] Top keywords     : {[w for w, _ in nlp_report.top_keywords[:5]]}")

    # 4. Emotion pipeline — pass landmarks so talking frames are skipped
    emotion_summary = run_emotion_analysis(VIDEO_PATH, info, landmarks_per_frame)

    # 5. Build report
    print("[Report] Building final report...")
    report = build_report(
        video_path=VIDEO_PATH,
        face_stats=face_stats,
        emotion_summary=emotion_summary,
        whisper_result=whisper_result,
        video_fps=info.fps,
        video_duration_sec=info.duration_sec,
    )

    # Merge NLP into report dict and save
    report_dict = report_to_dict(report)
    report_dict["nlp"] = nlp_report_to_dict(nlp_report)
    Path(REPORT_OUT).parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_OUT, "w", encoding="utf-8") as f:
        json.dump(report_dict, f, ensure_ascii=False, indent=2)
    print(f"[Report] Saved to: {REPORT_OUT}")

    # 6. Console summary
    print()
    print("=" * 55)
    print("  INTERVIEW ANALYSIS RESULTS")
    print("=" * 55)
    print(f"  Overall score   : {report.overall_score:.2f} / 1.00  "
          f"(Grade: {report.overall_grade})")
    print(f"  Eye contact     : {report.eye_contact_score:.2f}")
    print(f"  Confidence      : {report.confidence_score:.2f}")
    print(f"  Dominant emotion: {report.dominant_emotion}")
    print(f"  Positivity      : {report.positivity_ratio:.2f}")
    print(f"  Words spoken    : {report.word_count}  "
          f"({report.words_per_minute:.0f} wpm)")
    print(f"  Fluency score   : {nlp_report.fluency_score:.2f}")
    print(f"  Vocab richness  : {nlp_report.vocabulary_richness:.2f}")
    print("=" * 55)
    print()
    print("[Feedback]")
    for note in report.notes:
        print(f"  * {note}")
    print()
    print("[Transcript]")
    preview = report.transcript_text
    print(preview[:500] + ("..." if len(preview) > 500 else ""))


if __name__ == "__main__":
    main()