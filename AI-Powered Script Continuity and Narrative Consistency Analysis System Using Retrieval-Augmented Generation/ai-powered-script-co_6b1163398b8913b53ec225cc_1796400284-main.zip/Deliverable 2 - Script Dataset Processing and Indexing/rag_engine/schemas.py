"""Pydantic schemas for script scenes and consistency analysis reports."""

from typing import Any, List, Literal
from pydantic import BaseModel, Field, field_validator, model_validator


ContradictionType = Literal["character", "object", "dialogue", "timeline", "storyline"]
SeverityLevel = Literal["low", "medium", "high"]


class ScriptScene(BaseModel):
    """Represents a single scene in a script JSON file."""

    episode: int = Field(..., ge=1, description="Episode number (1-indexed)")
    scene: int = Field(..., ge=1, description="Scene number within the episode (1-indexed)")
    timeline_day: int = Field(..., ge=1, description="Story timeline day number")
    location: str = Field(..., min_length=1, description="Scene location")
    characters: List[str] = Field(default_factory=list, description="Characters present in the scene")
    dialogue: str = Field(default="", description="Dialogue spoken in the scene")
    description: str = Field(..., min_length=1, description="Action and narrative description")

    @model_validator(mode="before")
    @classmethod
    def normalize_text_field(cls, data: Any) -> Any:
        """Support alternate script format that provides a single 'text' field."""
        if isinstance(data, dict) and "description" not in data and "text" in data:
            copied = dict(data)
            copied["description"] = copied["text"]
            copied.setdefault("dialogue", "")
            return copied
        return data

    @field_validator("location", "description")
    @classmethod
    def strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be empty or whitespace only.")
        return cleaned

    @field_validator("characters")
    @classmethod
    def clean_characters(cls, value: List[str]) -> List[str]:
        return [c.strip() for c in value if c and c.strip()]


class SceneReference(BaseModel):
    """Reference to a specific episode and scene."""

    episode: int = Field(..., ge=0)
    scene: int = Field(..., ge=0)


class ContradictionItem(BaseModel):
    """A single detected contradiction across retrieved scenes."""

    type: ContradictionType
    severity: SeverityLevel
    explanation: str = Field(..., min_length=1)
    related_scenes: List[SceneReference] = Field(default_factory=list)
    suggested_fix: str = Field(..., min_length=1)
    confidence_score: float = Field(..., ge=0.0, le=1.0)


class ConsistencyReport(BaseModel):
    """Structured consistency analysis output returned by Gemini and validated by Pydantic."""

    query: str
    contradiction_found: bool
    contradictions: List[ContradictionItem] = Field(default_factory=list)


class RetrievedScene(BaseModel):
    """A scene retrieved from Qdrant via LlamaIndex with similarity score."""

    episode: int
    scene: int
    timeline_day: int
    location: str
    characters: List[str]
    dialogue: str
    description: str
    score: float = 0.0
