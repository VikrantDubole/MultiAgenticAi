#This will keep the analysis done by the LLM.

from pydantic import BaseModel, Field

class AnalysisResult(BaseModel):
    key_findings: list[str] = Field(
        description = "The most important findings from the research."
    )
    insights: list[str] = Field(
        description="Interpretations and insights derived from the findings."
    )

    trends: list[str] = Field(
        description="Important trends identified across the research."
    )

    contradictions: list[str] = Field(
        default_factory=list,
        description="Contradictions or disagreements between sources."
    )

    recommendations: list[str] = Field(
        default_factory=list,
        description="Useful recommendations or implications for the writer."
    )
