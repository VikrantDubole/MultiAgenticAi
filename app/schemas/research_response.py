from pydantic import BaseModel, Field

class ResearchSource(BaseModel):
    title:str
    url:str
    snippet:str

class ResearchResult(BaseModel):
    query:str
    summary:str
    sources: list[ResearchSource] = Field(default_factory=list)