"""GLiNER-based skill extraction for PathPilot."""

from __future__ import annotations

import logging
import re
from typing import Any

from gliner import GLiNER

logger = logging.getLogger(__name__)

_model: GLiNER | None = None

MODEL_NAME = "urchade/gliner_small-v2.1"
EXTRACTION_THRESHOLD = 0.40
CHUNK_SIZE = 180
CHUNK_OVERLAP = 30

LABELS = [
    "programming language",
    "software framework",
    "software library",
    "database technology",
    "developer tool",
    "cloud and DevOps technology",
    "web development technology",
    "API and web service technology",
    "programming concept",
    "data structure and algorithm",
    "software engineering concept",
    "technical competency",
    "technical skill",
    "soft skill",
    "professional skill",
    "interpersonal skill",
]

# Normalize equivalent skill names to one canonical name.
ALIASES = {
    "css3": "css",
    "html5": "html",
    "reactjs": "react",
    "bootstrap5": "bootstrap",
    "java17": "java",
    "javascriptes6": "javascript",
    "restapi": "restapis",
    "restapis": "restapis",
    "restfulapi": "restapis",
    "restfulapis": "restapis",
    "objectorientedprogrammingconcepts": "objectorientedprogramming",
}

# Consistent display names for normalized skills.
DISPLAY_NAMES = {
    "css": "CSS",
    "html": "HTML",
    "react": "React",
    "bootstrap": "Bootstrap",
    "java": "Java",
    "javascript": "JavaScript",
    "restapis": "REST APIs",
    "objectorientedprogramming": "Object-Oriented Programming",
    "sql": "SQL",
    "git": "Git",
    "github": "GitHub",
    "springboot": "Spring Boot",
    "springmvc": "Spring MVC",
    "springdatajpa": "Spring Data JPA",
    "springsecurity": "Spring Security",
    "mysql": "MySQL",
    "postgresql": "PostgreSQL",
    "html5": "HTML",
    "css3": "CSS",
}


def get_model() -> GLiNER:
    """Load GLiNER once and reuse it."""

    global _model

    if _model is None:
        logger.info("Loading GLiNER model: %s", MODEL_NAME)
        _model = GLiNER.from_pretrained(MODEL_NAME)

    return _model


def split_into_chunks(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """Split resume text into overlapping chunks."""

    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Require chunk_size > overlap >= 0.")

    words = str(text or "").split()

    if not words:
        return []

    chunks: list[str] = []
    start = 0

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append(" ".join(words[start:end]))

        if end == len(words):
            break

        start = end - overlap

    return chunks


def _clean_entity_text(value: str) -> str:
    """Clean extracted entity text."""

    return re.sub(
        r"\s+",
        " ",
        str(value or ""),
    ).strip(" \t\r\n,;:|•·-")


def _entity_key(value: str) -> str:
    """Create a normalized comparison key."""

    value = str(value or "").casefold()
    value = value.replace("&", "and")

    return re.sub(r"[^a-z0-9+#]", "", value)


def _canonical_key(value: str) -> str:
    """Return the canonical key for a skill."""

    key = _entity_key(value)
    return ALIASES.get(key, key)


def _display_name(skill: str) -> str:
    """Return a consistent display name."""

    key = _canonical_key(skill)

    return DISPLAY_NAMES.get(
        key,
        skill.strip(),
    )


def _is_valid_entity(
    skill: str,
    category: str,
) -> bool:
    """Validate the extracted entity structure."""

    if not skill:
        return False

    if len(skill) < 2 or len(skill) > 65:
        return False

    if category not in LABELS:
        return False

    return True


def extract_skill_entities(
    text: str,
) -> list[dict[str, Any]]:
    """
    Extract technical and soft skills using GLiNER.

    Returns:
        [
            {
                "skill": "Java",
                "category": "programming language",
                "score": 0.95
            }
        ]
    """

    if not text or not text.strip():
        return []

    chunks = split_into_chunks(text)

    if not chunks:
        return []

    model = get_model()

    batch_results = model.inference(
        texts=chunks,
        labels=LABELS,
        threshold=EXTRACTION_THRESHOLD,
        batch_size=8,
    )

    extracted: dict[str, dict[str, Any]] = {}

    for chunk_results in batch_results:
        for result in chunk_results:
            skill = _clean_entity_text(
                result.get("text", "")
            )

            category = str(
                result.get("label", "")
            ).strip().casefold()

            try:
                score = float(
                    result.get("score", 0.0) or 0.0
                )
            except (TypeError, ValueError):
                continue

            if not _is_valid_entity(skill, category):
                continue

            if score < EXTRACTION_THRESHOLD:
                continue

            key = _canonical_key(skill)

            if not key:
                continue

            previous = extracted.get(key)

            if previous is None or score > previous["score"]:
                extracted[key] = {
                    "skill": _display_name(skill),
                    "category": category,
                    "score": round(score, 4),
                }

    return sorted(
        extracted.values(),
        key=lambda item: item["skill"].casefold(),
    )


def find_skills(text: str) -> list[str]:
    """Backward-compatible string-only extraction interface."""

    return [
        item["skill"]
        for item in extract_skill_entities(text)
    ]