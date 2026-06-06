from __future__ import annotations

"""
nlp_analyzer.py
---------------
Lightweight NLP analysis of the Whisper transcript.
No heavy dependencies — uses only the Python standard library + a small
filler-word list. Add spaCy or transformers later if you need deeper analysis.
"""

import re
from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------------------
# Filler word list (Turkish + English, expandable)
# ---------------------------------------------------------------------------
FILLER_WORDS: set[str] = {
    # Turkish
    "yani", "falan", "filan", "sey", "şey", "hani", "evet", "tamam",
    "aslında", "yok", "işte", "ee", "eee", "mmm", "hmm", "aa",
    # English (for mixed-language interviews)
    "um", "uh", "like", "you know", "basically", "literally",
    "actually", "so", "right", "okay", "well",
}

# Sentences that end in ?, indicating a question (nervous habit marker)
_QUESTION_RE = re.compile(r"\?")

# Repeated word pattern — "very very good", "çok çok iyi"
_REPEAT_RE = re.compile(r"\b(\w+)\s+\1\b", re.IGNORECASE | re.UNICODE)


@dataclass
class NLPReport:
    """NLP analysis results derived from the transcript text."""

    # Basic stats
    word_count: int = 0
    sentence_count: int = 0
    unique_word_count: int = 0
    vocabulary_richness: float = 0.0   # unique / total words (0-1)
    avg_sentence_length: float = 0.0   # words per sentence

    # Speaking quality signals
    filler_word_count: int = 0
    filler_word_ratio: float = 0.0     # fillers / total words (lower = better)
    filler_words_found: list[str] = field(default_factory=list)

    repeated_phrases: list[str] = field(default_factory=list)
    question_count: int = 0            # how many sentences end with ?

    # Keyword extraction (top N most frequent content words)
    top_keywords: list[tuple[str, int]] = field(default_factory=list)

    # Derived score: fluency proxy (0-1, higher = more fluent)
    fluency_score: float = 0.0


# ---------------------------------------------------------------------------
# Stop words (Turkish + English) — excluded from keyword extraction
# ---------------------------------------------------------------------------
_STOP_WORDS: set[str] = {
    # Turkish
    "bir", "bu", "ve", "de", "da", "ile", "için", "ben", "sen", "o",
    "biz", "siz", "onlar", "mi", "mu", "mı", "mü", "ki", "ne", "en",
    "çok", "daha", "gibi", "kadar", "ama", "fakat", "ya", "veya",
    "olan", "olan", "olan", "olarak", "değil", "var", "yok", "hem",
    "ise", "bile", "her", "hiç", "beni", "bana", "bende", "bizim",
    # English
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to",
    "for", "of", "with", "is", "are", "was", "were", "be", "been",
    "have", "has", "had", "do", "does", "did", "will", "would",
    "i", "you", "he", "she", "it", "we", "they", "my", "your",
    "his", "her", "its", "our", "their", "that", "this", "from",
}


def _tokenize(text: str) -> list[str]:
    """Lowercase and split into word tokens, stripping punctuation."""
    text = text.lower()
    tokens = re.findall(r"\b[a-züşğıöçâêîûa-z]+\b", text, re.UNICODE)
    return tokens


def _split_sentences(text: str) -> list[str]:
    """Split transcript into sentences on . ! ? boundaries."""
    parts = re.split(r"[.!?]+", text)
    return [p.strip() for p in parts if p.strip()]


def analyze_transcript(
    text: str,
    top_n_keywords: int = 10,
) -> NLPReport:
    """
    Run NLP analysis on a transcript string.

    Args:
        text:             The raw transcript text from Whisper.
        top_n_keywords:   How many top keywords to extract.

    Returns:
        A populated NLPReport dataclass.
    """
    report = NLPReport()

    if not text or not text.strip():
        return report

    tokens    = _tokenize(text)
    sentences = _split_sentences(text)

    # --- Basic counts ---
    report.word_count      = len(tokens)
    report.sentence_count  = len(sentences)
    unique_words           = set(tokens)
    report.unique_word_count   = len(unique_words)
    report.vocabulary_richness = round(
        len(unique_words) / len(tokens), 4
    ) if tokens else 0.0
    report.avg_sentence_length = round(
        len(tokens) / len(sentences), 2
    ) if sentences else 0.0

    # --- Filler words ---
    found_fillers: list[str] = []
    for token in tokens:
        if token in FILLER_WORDS:
            found_fillers.append(token)
    report.filler_word_count  = len(found_fillers)
    report.filler_words_found = sorted(set(found_fillers))
    report.filler_word_ratio  = round(
        len(found_fillers) / len(tokens), 4
    ) if tokens else 0.0

    # --- Repeated phrases ---
    matches = _REPEAT_RE.findall(text.lower())
    report.repeated_phrases = list(set(matches))

    # --- Question count ---
    report.question_count = len(_QUESTION_RE.findall(text))

    # --- Keyword extraction (frequency-based, stop-words removed) ---
    content_tokens = [t for t in tokens if t not in _STOP_WORDS and len(t) > 2]
    freq: dict[str, int] = {}
    for t in content_tokens:
        freq[t] = freq.get(t, 0) + 1
    report.top_keywords = sorted(freq.items(), key=lambda x: x[1], reverse=True)[:top_n_keywords]

    # --- Fluency score (0-1) ---
    # Penalise high filler ratio and low vocabulary richness.
    # fluency = (1 - filler_penalty) * vocab_weight
    filler_penalty = min(1.0, report.filler_word_ratio * 5)   # 20%+ fillers → full penalty
    fluency = (1.0 - filler_penalty) * 0.6 + report.vocabulary_richness * 0.4
    report.fluency_score = round(min(1.0, max(0.0, fluency)), 4)

    return report


def nlp_report_to_dict(report: NLPReport) -> dict:
    """Serialise NLPReport to a plain dict for the report builder / API."""
    return {
        "word_count":          report.word_count,
        "sentence_count":      report.sentence_count,
        "unique_word_count":   report.unique_word_count,
        "vocabulary_richness": report.vocabulary_richness,
        "avg_sentence_length": report.avg_sentence_length,
        "filler_word_count":   report.filler_word_count,
        "filler_word_ratio":   report.filler_word_ratio,
        "filler_words_found":  report.filler_words_found,
        "repeated_phrases":    report.repeated_phrases,
        "question_count":      report.question_count,
        "top_keywords":        [{"word": w, "count": c} for w, c in report.top_keywords],
        "fluency_score":       report.fluency_score,
    }