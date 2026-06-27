
from typing import List, Optional, Literal
from pydantic import BaseModel, Field

VerifierType = Literal['visual', 'coverage', 'logic']

class ThoughtStep(BaseModel):
    step_index: int
    content: str
    score: float = 0.0
    trace_id: Optional[str] = None

class VerificationResult(BaseModel):
    verifier_type: VerifierType
    is_valid: bool
    confidence: float
    feedback: str
    from_cache: bool = False

class SearchState(BaseModel):
    image_id: str
    question: str
    current_depth: int = 0
    max_depth: int = 3
    active_branches: List[List[ThoughtStep]] = []
    final_answer: Optional[str] = None
    trace_id: Optional[str] = None

class SolveRequest(BaseModel):
    question: str = Field(..., description="User question")
    image_id: str = Field(..., description="Image identifier/path")
    max_depth: Optional[int] = Field(None, description="Override depth")
    beam_size: Optional[int] = Field(None, description="Override beam size")

class SolveResponse(BaseModel):
    answer: str
    trace_id: str
    latency: float
    reasoning_chain: List[str]
