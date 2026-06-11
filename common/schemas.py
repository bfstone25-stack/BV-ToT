"""
Shared data models / 共享数据模型

These Pydantic models define the data contracts between all services:
the gateway, the LangGraph state machine, and the HTTP API.
这些 Pydantic 模型定义了所有服务间的数据契约：
gateway、LangGraph 状态机和 HTTP API 之间传递的数据结构。

Why Pydantic? / 为什么用 Pydantic？
  - Automatic validation at the boundary: wrong types are caught immediately.
    在边界自动校验：类型错误会立刻被捕获。
  - .dict() / .model_dump() serialization required by LangGraph's state flow.
    LangGraph 状态流需要 .dict() 序列化。
  - Auto-generated JSON Schema for FastAPI's OpenAPI docs.
    FastAPI 自动生成 OpenAPI 文档需要 JSON Schema。
"""
from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


class ThoughtStep(BaseModel):
    """
    One reasoning step inside a ToT branch.
    ToT 分支中的一个推理步骤。

    A branch is a list of ThoughtSteps, each representing one layer of reasoning.
    一条分支就是一个 ThoughtStep 列表，每个元素代表一层推理。
    """
    # Which depth level this step was generated at / 这个步骤是在第几层生成的
    step_index: int = Field(..., description="Depth index of this thought / 推理深度索引")
    # The natural language reasoning content / 推理的自然语言内容
    content: str = Field(..., description="Natural language reasoning content / 推理内容文本")
    # Aggregated score from the three verifiers (Vv + Vt + Vl)
    # 三个验证器的加权综合分数（Vv + Vt + Vl）
    score: float = Field(
        0.0,
        description="Weighted verification score from Vv + Vt + Vl / 三验证器加权综合分数",
    )


class CandidateItem(BaseModel):
    """
    A generated-but-not-yet-verified candidate answer.
    已生成但尚未验证的候选答案。

    This model is the "hand-off object" between the Generate node and the
    VerifyAndScore node in the LangGraph graph. The Generate node produces
    CandidateItems; the VerifyAndScore node consumes them.
    这个模型是 LangGraph 图中 Generate 节点和 VerifyAndScore 节点之间的"交接对象"。
    Generate 节点生产 CandidateItem，VerifyAndScore 节点消费它们。
    """
    # The reasoning branch that this candidate extends / 这个候选答案所延伸的推理分支
    branch: List[ThoughtStep] = Field(default_factory=list)
    # The generated answer text / 模型生成的候选答案文本
    answer: str = Field(..., description="Generated candidate answer text / 模型生成的候选答案")


class SearchState(BaseModel):
    """
    The shared state that flows through the entire LangGraph state machine.
    流经整个 LangGraph 状态机的共享状态。

    LangGraph passes this state (as a dict) from node to node. Each node
    reads the fields it needs and returns a dict of fields to update.
    LangGraph 把这个状态（dict 格式）在节点间传递。每个节点读取它需要的字段，
    并返回一个包含需要更新字段的 dict。

    State lifecycle / 状态生命周期：
      init → Generate node fills pending_candidates
           → VerifyAndScore node clears pending_candidates, updates active_branches
           → [loop back to Generate if not done]
           → final_answer is set when done
    """
    # Unique request ID for log correlation / 唯一请求 ID，用于日志关联追踪
    trace_id: str = Field(..., description="Request correlation ID / 请求唯一追踪 ID")
    # MinIO key or local path of the input image / 输入图片的 MinIO key 或本地路径
    image_id: str = Field(..., description="Input image identifier / 输入图片标识符")
    # The question to answer about the image / 针对图片要回答的问题
    question: str = Field(..., description="User question about the image / 针对图片的提问")

    # Current depth level (0-indexed) / 当前推理深度（从 0 开始）
    current_depth: int = 0
    # Maximum depth before termination / 终止前允许的最大深度
    max_depth: int = 3

    # ── Inter-node hand-off / 节点间交接 ──────────────────────────────────────
    # Generated-but-unverified candidates from the current Generate step.
    # Generate 节点刚生成、尚未经过验证器评分的候选答案列表。
    # Cleared by VerifyAndScore after processing. / VerifyAndScore 处理完后清空。
    pending_candidates: List[CandidateItem] = Field(
        default_factory=list,
        description="Unverified candidates from current Generate step / 当前轮次待验证的候选答案",
    )

    # ── Search tree state / 搜索树状态 ────────────────────────────────────────
    # Branches that survived the last pruning step and will expand next round.
    # 上一轮剪枝后幸存的分支，下一轮 Generate 会在这些分支上继续扩展。
    active_branches: List[List[ThoughtStep]] = Field(
        default_factory=list,
        description="Active branches surviving last pruning / 上一轮剪枝后的活跃分支",
    )

    # Set when the search terminates (at max_depth or all branches pruned)
    # 搜索终止时（到达最大深度或所有分支被剪枝）设置为最终答案
    final_answer: Optional[str] = Field(
        default=None,
        description="Final answer after search completes / 搜索完成后的最终答案",
    )


class ReasoningResponse(BaseModel):
    """
    HTTP response model returned by the gateway's POST /reason endpoint.
    Gateway POST /reason 接口返回的 HTTP 响应模型。
    """
    trace_id: str
    answer: str
    # All surviving branches — useful for debugging and research analysis
    # 所有幸存的推理分支——方便调试和研究分析推理过程
    branches: List[List[ThoughtStep]]
