from enum import Enum

from pydantic import BaseModel, Field, field_validator


class SummaryLanguage(str, Enum):
    auto = "auto"
    english = "english"
    vietnamese = "vietnamese"


class SummaryQuality(str, Enum):
    fast = "fast"
    high = "high"


class ProcessingProfile(str, Enum):
    research_paper = "research_paper"
    textbook = "textbook"
    meeting_notes = "meeting_notes"


class SummarizeRequest(BaseModel):
    text: str = Field(min_length=1)
    targetRatio: float = Field(default=0.1, ge=0.0, le=1.0)
    language: SummaryLanguage = SummaryLanguage.auto
    quality: SummaryQuality = SummaryQuality.fast
    processingProfile: ProcessingProfile = ProcessingProfile.research_paper

    @field_validator("language", "quality", "processingProfile", mode="before")
    @classmethod
    def normalize_enum_value(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().lower()

        return value


class SummarySection(BaseModel):
    id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    body: str = ""


class SummarizeResponse(BaseModel):
    summary: str
    chunks: int
    model: str
    originalWordCount: int
    summaryWordCount: int
    fileName: str | None = None
    extractedText: str | None = None
    sections: list[SummarySection] = Field(default_factory=list)


class HealthResponse(BaseModel):
    ok: bool
    environment: str
