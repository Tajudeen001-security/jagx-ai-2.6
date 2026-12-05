"""Transparent, deterministic first-pass task classification."""

from __future__ import annotations

from enum import Enum


class TaskIntent(str, Enum):
    GENERAL = "general"
    RESEARCH = "research"
    CODING = "coding"
    EDUCATION = "education"
    VISION = "vision"
    AUDIO = "audio"
    ROBOTICS = "robotics"


_KEYWORDS = {
    TaskIntent.CODING: ("code", "debug", "python", "javascript", "function", "repository", "compile", "bug"),
    TaskIntent.RESEARCH: ("research", "sources", "cite", "investigate", "compare", "evidence", "latest"),
    TaskIntent.EDUCATION: ("explain", "teach", "lesson", "study", "exam", "homework", "practice", "quiz"),
    TaskIntent.VISION: ("image", "photo", "picture", "visual", "screenshot", "diagram"),
    TaskIntent.AUDIO: ("audio", "speech", "voice", "transcribe", "pronunciation"),
    TaskIntent.ROBOTICS: ("robot", "robotics", "sensor", "actuator", "drone", "motion control"),
}


def classify_task(prompt: str) -> TaskIntent:
    """Classify by explicit keyword signals; general is the safe default."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    text = prompt.casefold()
    scores = {
        intent: sum(1 for keyword in keywords if keyword in text)
        for intent, keywords in _KEYWORDS.items()
    }
    best_intent = max(scores, key=scores.get)
    return best_intent if scores[best_intent] else TaskIntent.GENERAL
