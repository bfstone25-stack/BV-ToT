from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field

# 树推理验证初始化
class ThoughtStep(BaseModel):
    """A single reasoning step in a tree-of-thoughts branch."""

    step_index: int = Field(..., description="Depth index of this thought.")
    content: str = Field(..., description="Natural language content.")
    score: float = Field(
        0.0,
        description="Aggregated verification score for this step.",
    )

# 状态初始化
class SearchState(BaseModel):
    """Shared reasoning state flowing through LangGraph."""

    trace_id: str = Field(..., description="Request correlation ID.")
    image_id: str = Field(..., description="Identifier of the input images.")
    question: str = Field(..., description="User question text.")

    current_depth: int = 0
    max_depth: int = 3

    active_branches: List[List[ThoughtStep]] = Field(
        default_factory=list,
        description="Frontier of active thought chains.",
    )
    final_answer: Optional[str] = Field(
        default=None,
        description="Final answer if already decided.",
    )

# 答案（响应）返回初始化
class ReasoningResponse(BaseModel):
    """HTTP response model returned by the gateway /reason endpoint."""

    trace_id: str
    answer: str
    branches: List[List[ThoughtStep]]
