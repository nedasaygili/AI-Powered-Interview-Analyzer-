from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

from cv_module.landmark_analyzer import FaceStats, landmark_stats_to_dict
from audio_module.emotion_analyzer import EmotionSummary, emotion_summary_to_dict

# ---------------------------------------------------------------------------
# Scoring weights for the overall interview score
# ---------------------------------------------------------------------------
_WEIGHT_EYE_CONTACT  = 0.30
_WEIGHT_CONFIDENCE   = 0.30
_WEIGHT_POSITIVITY   = 0.25
_WEIGHT_FACE_PRESENT = 0.15

# ---------------------------------------------------------------------------
# Emotion scoring
# ---------------------------------------------------------------------------
EMOTION_POSITIVITY_WEIGHT: dict[str, float] = {
    "happy":    1.0,
    "neutral":  0.8,
    "surprise": 0.6,
    "sad":      0.5,
    "fear":     0.3,
    "angry":    0.1,
    "disgust":  0.0,
}

SAD_RESTING_FACE_THRESHOLD = 0.25


@dataclass
class InterviewReport:
    """Final structured report combining all analysis modules."""
    video_path: str = ""
    analyzed_at: str = field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")
    video_duration_sec: float = 0.0

    face_detected_ratio: float = 0.0
    eye_contact_score: float = 0.0
    avg_gaze_score: float = 0.0
    head_stability_score: float = 0.0
    smile_ratio: float = 0.0
    blink_count: int = 0
    blinks_per_minute: float = 0.0
    confidence_score: float = 0.0

    dominant_emotion: Optional[str] = None
    positivity_ratio: float = 0.0
    adjusted_positivity: float = 0.0
    emotion_distribution: dict[str, float] = field(default_factory=dict)
    avg_emotion_scores: dict[str, float] = field(default_factory=dict)
    emotion_frames_sampled: int = 0
    emotion_frames_with_face: int = 0
    emotion_frames_skipped_talking: int = 0

    transcript_text: str = ""
    transcript_language: Optional[str] = None
    word_count: int = 0
    words_per_minute: float = 0.0

    overall_score: float = 0.0
    overall_grade: str = ""
    score_breakdown: dict[str, float] = field(default_factory=dict)

    notes: list[str] = field(default_factory=list)


def _score_to_grade(score: float) -> str:
    if score >= 0.85: return "A"
    if score >= 0.70: return "B"
    if score >= 0.55: return "C"
    if score >= 0.40: return "D"
    return "F"


def _adjusted_positivity(emotion_summary: EmotionSummary) -> float:
    if not emotion_summary.emotion_counts:
        return 0.5

    total = sum(emotion_summary.emotion_counts.values())
    score = sum(
        (count / total) * EMOTION_POSITIVITY_WEIGHT.get(emotion, 0.5)
        for emotion, count in emotion_summary.emotion_counts.items()
    )
    return round(min(1.0, max(0.0, score)), 4)


def _generate_notes(report: "InterviewReport") -> list[str]:
    """Mülakat analiz sonuçlarına göre Türkçe geri bildirim notları üretir."""
    notes = []

    # Göz teması
    if report.eye_contact_score >= 0.75:
        notes.append("Mülakat boyunca iyi göz teması kuruldu.")
    elif report.eye_contact_score >= 0.50:
        notes.append("Orta düzeyde göz teması - kameraya daha tutarlı bakmaya çalışın.")
    else:
        notes.append("Düşük göz teması tespit edildi - göz teması özgüven algısını güçlendirir.")

    # Özgüven
    if report.confidence_score >= 0.75:
        notes.append("Güçlü özgüven sinyalleri: sabit baş pozisyonu ve aktif ifade.")
    elif report.confidence_score >= 0.50:
        notes.append("Orta düzey özgüven. Başınızı sabit tutmak ve daha fazla gülümsemek yardımcı olabilir.")
    else:
        notes.append("Düşük özgüven skoru - dik duruş ve gergin hareketleri azaltmaya çalışın.")

    # Yüz ifadesi (dinlenme yüzü yanlılığı)
    if (report.dominant_emotion == "sad"
            and report.positivity_ratio < SAD_RESTING_FACE_THRESHOLD):
        notes.append(
            "Baskın duygu 'üzgün' olarak tespit edildi - bu, gerçek bir olumsuz duygudan ziyade "
            "nötr dinlenme ifadesini yansıtıyor olabilir. Duraksamalarda hafifçe gülümsemek yardımcı olabilir."
        )

    # Konuşma hızı
    if report.words_per_minute > 160:
        notes.append("Konuşma hızı yüksek (>160 kpm). Yavaşlamak anlaşılırlığı artırır.")
    elif report.words_per_minute < 90:
        notes.append("Konuşma hızı düşük (<90 kpm). Biraz daha hızlı konuşmak daha enerjik bir izlenim yaratır.")
    else:
        notes.append(f"Konuşma hızı doğal ({report.words_per_minute:.0f} kpm).")

    # Göz kırpma oranı
    if report.blinks_per_minute > 30:
        notes.append("Yüksek göz kırpma oranı tespit edildi - gerginliğe işaret ediyor olabilir.")
    elif report.blinks_per_minute < 10:
        notes.append("Çok düşük göz kırpma oranı - doğal görünmek için rahat bir şekilde göz kırpmaya özen gösterin.")

    return notes


def build_report(
    video_path: str,
    face_stats: FaceStats,
    emotion_summary: EmotionSummary,
    whisper_result: dict,
    video_fps: float = 30.0,
    video_duration_sec: float = 0.0,
) -> InterviewReport:
    report = InterviewReport(
        video_path=str(Path(video_path)),
        video_duration_sec=round(video_duration_sec, 2),
    )

    lm = landmark_stats_to_dict(face_stats, video_fps=video_fps)
    report.face_detected_ratio  = lm["face_detected_ratio"]
    report.eye_contact_score    = lm["eye_contact_score"]
    report.avg_gaze_score       = lm["avg_gaze_score"]
    report.head_stability_score = lm["head_stability_score"]
    report.smile_ratio          = lm["smile_ratio"]
    report.blink_count          = lm["blink_count"]
    report.blinks_per_minute    = lm["blinks_per_minute"]
    report.confidence_score     = lm["confidence_score"]

    em = emotion_summary_to_dict(emotion_summary)
    report.dominant_emotion              = em["dominant_emotion"]
    report.positivity_ratio              = em["positivity_ratio"]
    report.adjusted_positivity           = _adjusted_positivity(emotion_summary)
    report.emotion_distribution          = em["emotion_distribution"]
    report.avg_emotion_scores            = em["avg_emotion_scores"]
    report.emotion_frames_sampled        = em["frames_sampled"]
    report.emotion_frames_with_face      = em["frames_with_face"]
    report.emotion_frames_skipped_talking = em.get("frames_skipped_talking", 0)

    text  = whisper_result.get("text", "").strip()
    words = text.split() if text else []
    wpm   = round(len(words) / (video_duration_sec / 60.0), 1) if video_duration_sec > 0 else 0.0
    report.transcript_text     = text
    report.transcript_language = whisper_result.get("language")
    report.word_count          = len(words)
    report.words_per_minute    = wpm

    weighted = (
        report.eye_contact_score    * _WEIGHT_EYE_CONTACT  +
        report.confidence_score     * _WEIGHT_CONFIDENCE   +
        report.adjusted_positivity  * _WEIGHT_POSITIVITY   +
        report.face_detected_ratio  * _WEIGHT_FACE_PRESENT
    )
    report.overall_score = round(min(1.0, max(0.0, weighted)), 4)
    report.overall_grade = _score_to_grade(report.overall_score)
    report.score_breakdown = {
        "eye_contact":   round(report.eye_contact_score   * _WEIGHT_EYE_CONTACT,  4),
        "confidence":    round(report.confidence_score    * _WEIGHT_CONFIDENCE,   4),
        "positivity":    round(report.adjusted_positivity * _WEIGHT_POSITIVITY,   4),
        "face_presence": round(report.face_detected_ratio * _WEIGHT_FACE_PRESENT, 4),
    }

    report.notes = _generate_notes(report)

    return report


def report_to_dict(report: InterviewReport) -> dict:
    return {
        "meta": {
            "video_path":         report.video_path,
            "analyzed_at":        report.analyzed_at,
            "video_duration_sec": report.video_duration_sec,
        },
        "overall": {
            "score":           report.overall_score,
            "grade":           report.overall_grade,
            "score_breakdown": report.score_breakdown,
            "notes":           report.notes,
        },
        "eye_contact": {
            "eye_contact_score":   report.eye_contact_score,
            "avg_gaze_score":      report.avg_gaze_score,
            "face_detected_ratio": report.face_detected_ratio,
        },
        "confidence": {
            "confidence_score":     report.confidence_score,
            "head_stability_score": report.head_stability_score,
            "smile_ratio":          report.smile_ratio,
            "blink_count":          report.blink_count,
            "blinks_per_minute":    report.blinks_per_minute,
        },
        "emotion": {
            "dominant_emotion":        report.dominant_emotion,
            "positivity_ratio":        report.positivity_ratio,
            "adjusted_positivity":     report.adjusted_positivity,
            "emotion_distribution":    report.emotion_distribution,
            "avg_emotion_scores":      report.avg_emotion_scores,
            "frames_sampled":          report.emotion_frames_sampled,
            "frames_with_face":        report.emotion_frames_with_face,
            "frames_skipped_talking":  report.emotion_frames_skipped_talking,
        },
        "transcript": {
            "text":             report.transcript_text,
            "language":         report.transcript_language,
            "word_count":       report.word_count,
            "words_per_minute": report.words_per_minute,
        },
    }


def save_report_json(report: InterviewReport, out_path: str) -> str:
    out_path = str(Path(out_path))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report_to_dict(report), f, ensure_ascii=False, indent=2)
    return out_path