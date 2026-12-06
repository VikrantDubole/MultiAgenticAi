
from pydantic import BaseModel, Field, model_validator


class Source(BaseModel):
    # Common source fields
    type: str | None = None
    title: str | None = None
    url: str | None = None
    snippet: str | None = None

    # Video transcript metadata
    video_id: str | None = None
    chunk_id: int | None = None
    content: str | None = None

        # Document metadata
    filename: str | None = None
    page: int | None = None

    # Video transcript metadata
    start_time: float | None = None
    end_time: float | None = None
    video_id: str | None = None



class AnalysisPoint(BaseModel):
    statement: str
    source: Source | list[Source] | str | None = None
    sources: list[Source | str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def normalize_point(cls, value):
        if isinstance(value, str):
            return {"statement": value}

        if isinstance(value, dict):
            value = value.copy()

            if "statement" not in value:
                value["statement"] = (
                    value.get("finding")
                    or value.get("issue")
                    or value.get("advice")
                    or ""
                )

            return value

        return value


class AnalysisResult(BaseModel):
    key_findings: list[AnalysisPoint] = Field(default_factory=list)
    insights: list[AnalysisPoint] = Field(default_factory=list)
    trends: list[AnalysisPoint] = Field(default_factory=list)
    contradictions: list[AnalysisPoint] = Field(default_factory=list)
    recommendations: list[AnalysisPoint] = Field(default_factory=list)
