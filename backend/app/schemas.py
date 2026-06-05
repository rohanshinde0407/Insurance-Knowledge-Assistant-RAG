"""Request / response models shared across the API."""
from typing import List, Optional
from pydantic import BaseModel


class AskRequest(BaseModel):
    question: str


class Source(BaseModel):
    id: int  # 1-based citation number shown to the user
    chunk_id: str
    source: str  # original file name
    page: Optional[int] = None
    text: str
    vector_score: Optional[float] = None
    bm25_score: Optional[float] = None
    rerank_score: Optional[float] = None


class AskResponse(BaseModel):
    answer: str
    answer_found: bool
    used_sources: List[int]  # citation numbers the answer actually relied on
    sources: List[Source]  # the reranked candidates (with text) for the UI


class DocumentInfo(BaseModel):
    source: str
    chunks: int


class HealthResponse(BaseModel):
    api_key_set: bool
    chat_model: str
    embed_model: str
    num_documents: int
    num_chunks: int
    metrics_db_ok: bool = False


class EvalCaseResult(BaseModel):
    question: str
    expected: str
    answer: str
    answer_found: bool
    factual_score: float       # 0..1 from LLM judge
    citation_grounded: bool    # did the answer cite supporting context
    used_sources: List[int]
    reasoning: str


class EvalReport(BaseModel):
    num_cases: int
    avg_factual_score: float
    citation_grounding_rate: float
    pass_threshold: float
    passed: bool
    results: List[EvalCaseResult]
